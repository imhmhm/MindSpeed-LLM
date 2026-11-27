# -*- coding: utf-8 -*-
"""Admission tests for --hybrid-layer-pattern 'c' (gated short conv) layers.

Contract under test (d-group of the s1-v2 structure matrix):
  - the megatron conv mixer (CustomGatedShortConvAttention) is NUMERICALLY
    IDENTICAL to the admission-tested torch reference
    experiments/structure/conv/gated_short_conv.py (itself verified bit-level
    against HF transformers Lfm2ShortConv) when weights are shared;
  - --hybrid-layer-pattern 'c' positions build the conv mixer and get a
    per-layer FFN (--conv-ffn-hidden-size) while every other layer keeps the
    global FFN size and config.ffn_hidden_size is restored after the build;
  - feature argument validation rejects bad patterns.

Run on NPU:  python experiments/structure/tests/test_hybrid_pattern_conv.py
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "conv"))  # reference

import torch
import torch_npu  # noqa: F401
from torch_npu.contrib import transfer_to_npu  # noqa: F401  (torch.cuda.* -> torch.npu.*)
import torch.nn.functional as F

import megatron.training.global_vars as _gv
from megatron.core.transformer import ModuleSpec, TransformerConfig
from megatron.core.transformer.transformer_config import init_method_normal, scaled_init_method_normal
from megatron.core.transformer.transformer_block import TransformerBlock, TransformerBlockSubmodules

# ---- single-process distributed / parallel state for build_module (TP=1) ----
import torch.distributed as dist

torch.npu.set_device(0)  # before model_parallel_cuda_manual_seed (rng tracker)

if not dist.is_initialized():
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "60699")
    dist.init_process_group(backend="gloo", rank=0, world_size=1,
                            init_method=f"file:///tmp/hpc_test_{os.getpid()}")
from megatron.core import parallel_state
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

if parallel_state.model_parallel_is_initialized():
    parallel_state.destroy_model_parallel()
parallel_state.initialize_model_parallel(1, 1)
model_parallel_cuda_manual_seed(42)

H, K = 1024, 7          # production dims (d-group: h1024, conv k7)
SEQ, B = 256, 2
MINI_H, MINI_FFN, MINI_CONV_FFN = 128, 512, 640  # wiring-test dims
D1_PATTERN = "ccsfccsfccsf"  # d1: [conv x2, swa, full] x3
D1T_PATTERN = "ccfcscfcscfc"  # d1t: LFM3-1.7B layer_types exact first half (7c+3f+2s)


class _Args:
    """Args namespace with 'unset -> None' semantics (megatron treats most
    unparsed args as None/False), so module-level get_args() consumers in the
    build chain never AttributeError on fields this test doesn't care about."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __getattr__(self, name):
        return None


def seed_args(**kw):
    base = dict(
        num_layers=12, hidden_size=H, ffn_hidden_size=4096, num_attention_heads=16,
        hybrid_layer_pattern=None, sliding_window=None,
        conv_kernel_size=K, conv_ffn_hidden_size=None,
        num_experts=None, moe_grouped_gemm=False, qk_layernorm=True, shared_expert_gate=False,
        first_k_dense_replace=None, moe_layer_freq=None, full_attention_interval=None,
        noop_layers=None, tensor_model_parallel_size=1, context_parallel_size=1,
        pipeline_model_parallel_size=1, virtual_pipeline_model_parallel_size=None,
        mtp_num_layers=None, enable_mhc=False, transformer_impl="local",
        shape_order="SBH", use_flash_attn=True, micro_batch_size=1,
        llama=_Args(fc_type="gate_silu"),
    )
    base.update(kw)
    args = _Args(**base)
    _gv._GLOBAL_ARGS = args
    return args


def base_config(hidden, ffn, dtype, num_layers=12, heads=None):
    return TransformerConfig(
        hidden_size=hidden,
        ffn_hidden_size=ffn,
        num_layers=num_layers,
        num_attention_heads=heads or (hidden // 128 if hidden % 128 == 0 else 4),
        gated_linear_unit=True,
        activation_func=F.silu,
        init_method=init_method_normal(0.02),
        output_layer_init_method=scaled_init_method_normal(0.02, num_layers),
        params_dtype=dtype,
        bias_activation_fusion=False,
        add_bias_linear=False,
    )


def t1_conv_module_matches_reference():
    """CustomGatedShortConvAttention == torch reference with shared weights."""
    from gated_short_conv import GatedShortConv
    from mindspeed_llm.tasks.models.transformer.gated_short_conv_attention import (
        CustomGatedShortConvAttention, CustomGatedShortConvSubmodules,
    )
    from megatron.core.tensor_parallel import ColumnParallelLinear, RowParallelLinear

    for dtype, tol in [(torch.float32, 1e-5), (torch.bfloat16, 2e-3)]:
        seed_args()
        cfg = base_config(H, 4096, dtype)
        sub = CustomGatedShortConvSubmodules(in_proj=ColumnParallelLinear, out_proj=RowParallelLinear)
        meg = CustomGatedShortConvAttention(cfg, sub, layer_number=1).to("npu")
        ref = GatedShortConv(H, kernel_size=K, dtype=dtype, device="npu")

        # share weights (TP=1: megatron linear weight layout == nn.Linear [out, in])
        with torch.no_grad():
            meg.in_proj.weight.copy_(ref.in_proj.weight.to(dtype))
            meg.conv1d.weight.copy_(ref.conv.weight.to(dtype))
            meg.out_proj.weight.copy_(ref.out_proj.weight.to(dtype))

        assert meg.conv1d.weight.dtype == dtype, "conv1d must follow config.params_dtype"
        assert tuple(meg.conv1d.weight.shape) == (H, 1, K)

        g = torch.Generator(device="cpu").manual_seed(7)
        x = (0.1 * torch.randn(B, SEQ, H, generator=g)).to("npu").to(dtype)

        y_ref, _ = ref.prefill(x)                       # [B, S, H]
        out, bias = meg(x.transpose(0, 1))              # in/out [S, B, H]
        assert bias is None and tuple(out.shape) == (SEQ, B, H)
        assert torch.allclose(out.transpose(0, 1).float(), y_ref.float(), atol=tol), \
            f"T1 conv mixer != reference (dtype={dtype})"
    print(f"T1 conv mixer == reference PASS (fp32 1e-5 exact, bf16 2e-3; k={K})")


def t1b_cascade_module_matches_reference():
    """--conv-cascade k4k4: CustomGatedShortConvAttention == CascadeShortConv
    reference with shared weights (production aclnn k4 x2 path)."""
    from cascade_short_conv import CascadeShortConv, compose_k4k4
    from gated_short_conv import GatedShortConv
    from mindspeed_llm.tasks.models.transformer.gated_short_conv_attention import (
        CustomGatedShortConvAttention, CustomGatedShortConvSubmodules,
    )
    from megatron.core.tensor_parallel import ColumnParallelLinear, RowParallelLinear

    for dtype, tol in [(torch.float32, 1e-5), (torch.bfloat16, 4e-3)]:
        seed_args(conv_cascade="k4k4")
        cfg = base_config(H, 4096, dtype)
        sub = CustomGatedShortConvSubmodules(in_proj=ColumnParallelLinear, out_proj=RowParallelLinear)
        meg = CustomGatedShortConvAttention(cfg, sub, layer_number=1).to("npu")
        ref = CascadeShortConv(H, dtype=dtype, device="npu")

        with torch.no_grad():
            meg.in_proj.weight.copy_(ref.in_proj.weight.to(dtype))
            meg.conv1.weight.copy_(ref.conv1.weight.to(dtype))
            meg.conv2.weight.copy_(ref.conv2.weight.to(dtype))
            meg.out_proj.weight.copy_(ref.out_proj.weight.to(dtype))

        assert tuple(meg.conv1.weight.shape) == (H, 1, 4) and tuple(meg.conv2.weight.shape) == (H, 1, 4)
        assert meg.kernel_size == K, "cascade must keep the EFFECTIVE kernel (halo anchor)"

        g = torch.Generator(device="cpu").manual_seed(7)
        x = (0.1 * torch.randn(B, SEQ, H, generator=g)).to("npu").to(dtype)

        y_ref, _ = ref.prefill(x)
        out, bias = meg(x.transpose(0, 1))
        assert bias is None and tuple(out.shape) == (SEQ, B, H)
        assert torch.allclose(out.transpose(0, 1).float(), y_ref.float(), atol=tol), \
            f"T1b cascade mixer != reference (dtype={dtype})"

        # and the composed kernel reproduces the single-k7 module with wf
        single = GatedShortConv(H, kernel_size=K, dtype=dtype, device="npu")
        with torch.no_grad():
            single.in_proj.weight.copy_(ref.in_proj.weight.to(dtype))
            single.conv.weight.copy_(compose_k4k4(ref.conv1.weight.to(dtype), ref.conv2.weight.to(dtype)))
            single.out_proj.weight.copy_(ref.out_proj.weight.to(dtype))
        y_single, _ = single.prefill(x)
        assert torch.allclose(out.transpose(0, 1).float(), y_single.float(), atol=tol), \
            f"T1b cascade != composed single-k7 (dtype={dtype})"
    print(f"T1b cascade mixer == reference == composed single-k7 PASS (fp32 1e-5, bf16 4e-3)")


def t2_pattern_builds_conv_and_per_layer_ffn():
    """A real GPTTransformerBlock with D1_PATTERN builds conv mixers at 'c'
    positions, per-layer FFN only there, and restores config afterwards."""
    from mindspeed_llm.core.transformer.transformer_block import _transformer_block_build_layers
    from mindspeed_llm.tasks.models.transformer.gated_short_conv_attention import (
        CustomGatedShortConvAttention,
    )
    from mindspeed_llm.tasks.models.spec import qwen3_spec

    args = seed_args(hybrid_layer_pattern=D1_PATTERN, sliding_window=256,
                     conv_ffn_hidden_size=MINI_CONV_FFN, hidden_size=MINI_H,
                     ffn_hidden_size=MINI_FFN, num_attention_heads=4)
    cfg = base_config(MINI_H, MINI_FFN, torch.float32, heads=4)

    GPTTransformerBlock = TransformerBlock
    GPTTransformerBlock._build_layers = _transformer_block_build_layers
    block = GPTTransformerBlock(
        cfg,
        TransformerBlockSubmodules(
            layer_specs=[qwen3_spec.layer_spec] * 12,
            layer_norm=None,
        ),
        pre_process=True, post_process=True,
    )

    conv_pos = {i for i, ch in enumerate(D1_PATTERN) if ch == "c"}
    swa_pos = {i for i, ch in enumerate(D1_PATTERN) if ch == "s"}
    full_pos = {i for i, ch in enumerate(D1_PATTERN) if ch == "f"}
    assert len(conv_pos) == 6 and len(swa_pos) == 3 and len(full_pos) == 3

    for i, layer in enumerate(block.layers):
        sa = layer.self_attention
        if i in conv_pos:
            assert isinstance(sa, CustomGatedShortConvAttention), \
                f"layer {i + 1} ('c') did not build the conv mixer: {type(sa).__name__}"
            assert sa.kernel_size == K
            # per-layer iso-param FFN: swiglu doubles fc1 out-features
            assert layer.mlp.linear_fc1.weight.shape[0] == 2 * MINI_CONV_FFN, \
                f"conv layer {i + 1} fc1 {layer.mlp.linear_fc1.weight.shape} != 2*{MINI_CONV_FFN}"
            core = getattr(sa, "core_attention", None)
            assert core is None or not hasattr(core, "hybrid_sliding_window")
        else:
            assert not isinstance(sa, CustomGatedShortConvAttention), \
                f"layer {i + 1} ('{'s' if i in swa_pos else 'f'}') unexpectedly built a conv mixer"
            assert layer.mlp.linear_fc1.weight.shape[0] == 2 * MINI_FFN, \
                f"non-conv layer {i + 1} fc1 {layer.mlp.linear_fc1.weight.shape} != 2*{MINI_FFN}"
            core = getattr(sa, "core_attention", None)
            if core is not None and hasattr(core, "layer_number"):
                expect = 256 if i in swa_pos else None
                assert getattr(core, "hybrid_sliding_window", "unset") == expect, \
                    f"layer {i + 1} window attr wrong"

    # global config restored after the build loop
    assert cfg.ffn_hidden_size == MINI_FFN, "config.ffn_hidden_size leaked the conv override"
    print(f"T2 wiring PASS ({D1_PATTERN}: conv@{sorted(i + 1 for i in conv_pos)} per-layer ffn "
          f"{MINI_CONV_FFN}, others {MINI_FFN}, config restored)")


def t3_feature_validation():
    """HybridLayerPatternFeature.validate_args accepts d-patterns, rejects bad ones."""
    from mindspeed_llm.features_manager.transformer.hybrid_layer_pattern.hybrid_layer_pattern_feature import (
        HybridLayerPatternFeature,
    )
    feat = HybridLayerPatternFeature()

    def ns(pattern, conv_ffn=None, window=None, k=K, num_layers=None, cascade=None):
        return SimpleNamespace(hybrid_layer_pattern=pattern,
                               num_layers=num_layers if num_layers is not None else 12,
                               sliding_window=window, conv_ffn_hidden_size=conv_ffn,
                               conv_kernel_size=k, conv_cascade=cascade)

    feat.validate_args(ns(D1_PATTERN, conv_ffn=4480, window=256))          # ok
    feat.validate_args(ns(D1T_PATTERN, conv_ffn=4480, window=256))        # d1t (LFM3 first half) ok
    feat.validate_args(ns("cscscscscscs", conv_ffn=4480, window=256))     # d2 ok
    feat.validate_args(ns(None))                                          # disabled ok
    feat.validate_args(ns(D1_PATTERN, conv_ffn=4480, window=256, cascade="k4k4"))  # cascade ok

    for bad in [
        ns(D1_PATTERN, conv_ffn=None, window=256),   # 'c' without conv ffn
        ns(D1_PATTERN, conv_ffn=4480, window=None),  # 's' without window
        ns(D1_PATTERN + "c", conv_ffn=4480, window=256),  # wrong length
        ns("ccg", conv_ffn=4480, window=256),        # unsupported char
        ns("ccc", conv_ffn=4480, window=256, k=1),   # kernel < 2
        ns(D1_PATTERN, conv_ffn=4480, window=256, cascade="k4k4", k=8),  # cascade needs k7 anchor
        ns(D1_PATTERN, conv_ffn=4480, window=256, cascade="k5k5"),       # unsupported cascade
        ns("sfsfsfsfsfsf", window=256, cascade="k4k4"),  # cascade without 'c' layers
    ]:
        try:
            feat.validate_args(bad)
            raise SystemExit(f"T3 FAIL: pattern {bad.hybrid_layer_pattern!r} (ffn={bad.conv_ffn_hidden_size}, "
                             f"w={bad.sliding_window}, k={bad.conv_kernel_size}) was accepted")
        except AssertionError:
            pass
    print("T3 feature validation PASS (d1/d1t/d2/cascade accepted; 8 bad configs rejected)")


if __name__ == "__main__":
    torch.npu.set_device(0)
    t1_conv_module_matches_reference()
    t1b_cascade_module_matches_reference()
    t2_pattern_builds_conv_and_per_layer_ffn()
    t3_feature_validation()
    print("ALL PASS")
