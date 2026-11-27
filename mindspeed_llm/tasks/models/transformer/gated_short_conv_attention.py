# Copyright (c) 2024, HUAWEI CORPORATION.  All rights reserved.

"""Gated short convolution (LFM2/LFM3 family) as a Megatron self-attention slot.

Math is kept bit-identical to the admission-tested torch reference
experiments/structure/conv/gated_short_conv.py (HF transformers Lfm2ShortConv
semantics, slow_forward path):

    BCx = in_proj(x)                      # H -> 3H, chunked into B / C / xg
    Bx  = B * xg                          # elementwise gate, no extra activation
    c   = causal_depthwise_conv1d(Bx)     # k = --conv-kernel-size, pads k-1 left, keeps [:T]
    y   = out_proj(C * c)                 # H -> H

Training only (no decode cache here): megatron pretrain feeds full sequences.
Any fast Ascend kernel for the conv must reproduce this module's output within
bf16 tolerance against the same reference (test suite:
experiments/structure/tests/test_hybrid_pattern_conv.py).
"""
from dataclasses import dataclass
from typing import Union

import os

import torch
import torch.distributed
from torch import nn
from torch.utils.checkpoint import checkpoint

from megatron.core.transformer import ModuleSpec, build_module
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.enums import AttnMaskType
from megatron.core import mpu
from megatron.core.tensor_parallel import ColumnParallelLinear, RowParallelLinear
from megatron.core.tensor_parallel.layers import (
    Parameter,
    linear_with_grad_accumulation_and_async_allreduce as linear_with_accum,
)
from megatron.training import get_args

from mindspeed_llm.core.context_parallel.halo_exchange import HaloPrefixCat

# CONV_INTERIOR_RECOMPUTE=1 (11-13): wrap the conv interior (gate -> dwconv ->
# gate) in torch.utils.checkpoint so backward recomputes bx/conv_out instead
# of retaining them. Block-level bench (structure/scripts/bench_conv_block_
# npu.py): saves 2H/token/layer of retained activation (134MB per layer at
# B8/S4K/h1024) for ~+1.3% iter time — the lever that unblocks the d-group
# 4K mbs8 logits wall (conv layers hold ~2.4GiB more activations than attn
# at mbs8). Forward math unchanged (checkpoint reruns the same ops); default
# OFF so all ladder numbers stay reproducible until the A/B is admitted.
_INTERIOR_RECOMPUTE = os.environ.get("CONV_INTERIOR_RECOMPUTE", "0") == "1"

# --conv-cascade k4k4 (11-16): structure-variant arm — two k=4 stages in
# place of the single k conv (effective kernel 7 via FIR composition
# wf[j]=sum_i w1[i]w2[j-i], 8H params/layer vs 7H = +0.003% over d1).
# Function class is a PROPER SUBSET of the k7 class: every cascade IS some
# k7 conv (wf = w2*w1), and a full-support k7 kernel is reachable iff its
# delay polynomial has >=2 real roots (real cubics need one each; exact
# statement + proofs in structure/docs/conv_cascade_equivalence.md).
# Training trajectories differ (bilinear reparameterization, 1-dim scale
# gauge) -> arm loss is NOT directly comparable to a0. Interior math is
# admission-tested vs the composed single-k7 reference (experiments/
# structure/conv/test_cascade_short_conv.py, 9/9 CPU). CONV_CASCADE_IMPL=fla
# switches the two hops to fla-npu k4 kernels under the isolated env
# (PYTHONPATH + custom OPP + LD_PRELOAD, docs/conv_interior_recompute.md
# 13.1(10)): chain 0.69-0.78x fwd / 0.56-0.62x full-train vs aclnn k7.
_CASCADE_IMPL = os.environ.get("CONV_CASCADE_IMPL", "aclnn")
if _CASCADE_IMPL not in ("aclnn", "fla"):
    raise AssertionError(f"CONV_CASCADE_IMPL must be aclnn or fla, got '{_CASCADE_IMPL}'")
# CONV_SINGLE_IMPL=fla (11-17): engineering replacement of the single-k conv
# interior by the fork's DIRECT fla-npu kernel (width 5..8 unlocked, fork
# c50cec1d; W7 train-step microbench 4515us vs aclnn k7 5858us = -23%). Same
# math, same module weights, same k -> engineering A/B: loss must track the
# aclnn base arm within bf16 kernel-numerics noise (unlike the cascade arm,
# a structure variant whose loss is NOT directly comparable).
_SINGLE_IMPL = os.environ.get("CONV_SINGLE_IMPL", "aclnn")
if _SINGLE_IMPL not in ("aclnn", "fla"):
    raise AssertionError(f"CONV_SINGLE_IMPL must be aclnn or fla, got '{_SINGLE_IMPL}'")
if _CASCADE_IMPL == "fla" or _SINGLE_IMPL == "fla":
    # fla-npu CausalConv1d custom op: the binding import AND one benign call
    # must happen in-process, and the call must land AFTER the whole
    # pretrain_gpt import chain settles. A call here (mid-chain) does NOT
    # inoculate — the rest of the chain resets the op host state and the
    # first training conv then dies with 561002/EZ1008 + GetAttrsInfo tiling
    # error on 4/4 ranks (11-16 A/B: mid-chain warm 0/1, chain-tail warm via
    # entry wrapper 2/2 PASS). The inoculating call therefore lives at the
    # bottom of pretrain_gpt.py (import-chain end) and invokes
    # _fla_conv_prewarm below. The import-time call here stays as a fail-fast
    # env check: a misconfigured isolation env crashes at startup, not
    # mid-run. Tensors are built on CPU from a private generator so the
    # warm-up touches no global RNG state (arms stay bitwise-comparable).
    from fla_npu.ops import ascendc  # noqa: F401,E402

    def _fla_conv_prewarm():
        import torch_npu  # noqa: F401,E402  (torch is already npu-aware here)

        g = torch.Generator(device="cpu").manual_seed(20261116)
        x = torch.randn(1, 8, 64, generator=g, dtype=torch.bfloat16).npu()
        # one k4 call (cascade arms) + one k7 call (single-k direct arm):
        # inoculation is op-host-state-wide, both widths are cheap to cover,
        # and the k7 call doubles as a fail-fast that the FORK build is loaded
        # (the release wheel still gates fn width at [2,4] — a stale embedded
        # OPP dies here at startup instead of at the first training conv).
        for width in (4, 7):
            w = (0.25 * torch.randn(width, 64, generator=g, dtype=torch.float32)).to(torch.bfloat16).npu()
            ascendc.causal_conv1d_fn(x, w, None, activation=None)
        torch.npu.synchronize()

    _fla_conv_prewarm()


class _FlaConv1dK(torch.autograd.Function):
    """fla-npu causal_conv1d as an autograd piece (fn itself has no
    autograd). Width-agnostic: any k the fork build admits (fn [2,8] after
    c50cec1d; wheel release was k4-only). Numerics vs fp32 autograd
    (bench_flanpu_w7_unlock.py, W2..8): fwd rel_err 2.6e-3~3.2e-3,
    W7 bwd dy/dw ~3e-3 — bf16 band. x dim-last [B,S,H], weight (k,H)."""

    @staticmethod
    def forward(ctx, x, w):
        from fla_npu.ops import ascendc
        y = ascendc.causal_conv1d_fn(x, w, None, activation=None)
        ctx.save_for_backward(x, y, w)
        return y

    @staticmethod
    def backward(ctx, dy):
        from fla_npu.ops import ascendc
        x, y, w = ctx.saved_tensors
        dx, dw, _, _ = ascendc.npu_causal_conv1d_bwd(
            x, y, w, dy, activation=0, input_layout="BSND")
        return dx, dw


def _conv_interior_cascade(bcx, w1, w2):
    """bcx [B,S,3H] -> y [B,S,H]: chunk-gate, causal k4 x2 (aclnn), gate."""
    b, c, xg = bcx.chunk(3, dim=-1)
    bx = (b * xg).transpose(1, 2)                    # [B,H,S]
    S = bx.shape[2]
    u = torch.nn.functional.conv1d(
        bx, w1, padding=3, groups=bx.shape[1])[..., :S]
    c2 = torch.nn.functional.conv1d(
        u, w2, padding=3, groups=bx.shape[1])[..., :S]
    return c * c2.transpose(1, 2)


def _conv_interior_cascade_fla(bcx, w1, w2):
    """Same math on fla-npu k4 kernels, dim-last (no transposes)."""
    b, c, xg = bcx.chunk(3, dim=-1)
    H = bcx.shape[-1] // 3
    u = _FlaConv1dK.apply(b * xg, w1.reshape(H, 4).t().contiguous())
    c2 = _FlaConv1dK.apply(u, w2.reshape(H, 4).t().contiguous())
    return c * c2


def _conv_interior_fla(bcx, weight, k):
    """Single-k interior on the fla-npu direct kernel, dim-last (no
    transposes). Same math as _conv_interior; weight is the nn.Conv1d
    weight (H, 1, k)."""
    b, c, xg = bcx.chunk(3, dim=-1)
    H = weight.shape[0]
    w = weight.reshape(H, k).t().contiguous()        # (k, H)
    return c * _FlaConv1dK.apply(b * xg, w)


def _conv_interior(bcx, weight, k):
    """bcx [B,S,3H] -> y [B,S,H]: chunk-gate, causal depthwise conv, gate."""
    b, c, xg = bcx.chunk(3, dim=-1)
    bx = (b * xg).transpose(1, 2)                    # [B,H,S] view
    conv_out = torch.nn.functional.conv1d(
        bx, weight, padding=k - 1, groups=bx.shape[1])[..., : bx.shape[2]]
    return c * conv_out.transpose(1, 2)


class _AllGatherSeqForCP(torch.autograd.Function):
    """Sequence-shard baseline exchange for causal conv: all-gather the full
    sequence before the mixer, slice the local shard out of the result
    afterwards. Works for any sequence-sharding group (CP group, or the TP
    group under SP — both shard the sequence dim in rank order, which is
    what all_gather_into_tensor concatenates along).

    Exactness (not an approximation): every rank runs the same
    full-sequence conv, so rank r slicing its own shard reproduces the
    non-CP forward bitwise (all_gather_into_tensor concatenates shards in
    rank order = the contiguous sequence as split on input).

    Backward: each rank's grad w.r.t. the full input is nonzero only where
    its downstream shard contributed (causal k7 keeps that within k-1 tokens
    of the shard); the true input grad is the sum over ranks — exactly
    reduce_scatter over the group (the mcore _gather_along_first_dim
    fwd-gather / bwd-reduce-scatter pattern).
    """

    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        world = torch.distributed.get_world_size(group)
        out = torch.empty(
            input_.shape[0] * world, *input_.shape[1:],
            dtype=input_.dtype, device=input_.device,
        )
        torch.distributed.all_gather_into_tensor(out, input_.contiguous(), group=group)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        group = ctx.group
        world = torch.distributed.get_world_size(group)
        grad = torch.empty(
            grad_output.shape[0] // world, *grad_output.shape[1:],
            dtype=grad_output.dtype, device=grad_output.device,
        )
        torch.distributed.reduce_scatter_tensor(grad, grad_output.contiguous(), group=group)
        return grad, None


@dataclass
class CustomGatedShortConvSubmodules:
    in_proj: Union[ModuleSpec, type] = None
    out_proj: Union[ModuleSpec, type] = None


class CustomGatedShortConvAttention(MegatronModule):
    """Token mixer slot replacement: gated short conv, no attention math."""

    def __init__(
        self,
        config,
        submodules: CustomGatedShortConvSubmodules,
        layer_number: int,
        attn_mask_type=AttnMaskType.padding,
        cp_comm_type: str = None,
    ):
        super().__init__(config)
        args = get_args()
        if args.context_parallel_size > 1 and args.context_parallel_algo != 'ulysses_cp_algo':
            raise AssertionError(
                "CustomGatedShortConvAttention under CP requires ulysses_cp_algo "
                "(full-sequence all-gather baseline; halo variant later)"
            )
        self.cp_size = args.context_parallel_size
        self.tp_size = args.tensor_model_parallel_size
        # SP shards the sequence across the TP group in rank order (mappings.
        # py _gather/_split_along_first_dim) — the same sharding contract CP
        # uses, so the exchange code below is group-agnostic.
        self.sp_enabled = bool(getattr(args, 'sequence_parallel', False)) and self.tp_size > 1
        if self.cp_size > 1 and self.sp_enabled:
            # With CP*TP the sequence order is cp-outer x tp-inner and the
            # left boundary of a tp-shard inside a cp group is not the simple
            # rank-1 neighbor; support one sequence-sharding axis at a time.
            raise AssertionError(
                "CustomGatedShortConvAttention: sharding the sequence by both "
                "CP and TP+SP at once is not supported (pick one)"
            )
        self.cp_conv_mode = getattr(args, 'cp_conv_mode', 'gather')
        self.layer_number = layer_number
        self.hidden_size = config.hidden_size
        self.kernel_size = args.conv_kernel_size

        if self.tp_size > 1:
            # Duplicated (non-sharded) weights under TP: the conv block is
            # token-wise linear + per-channel depthwise + elementwise gating,
            # so on ANY sequence shard local compute is exact — the forward
            # path needs no TP communication at all (halo fetches only the
            # k-1 left-neighbor tokens). Weight grads are per-shard partials,
            # summed by the TP-group all-reduce in finalize_model_grads.
            # _allreduce_layernorm_grads (the same hook megatron uses for
            # replicated layernorm weights under SP).
            self.in_proj_weight = Parameter(
                torch.empty(3 * self.hidden_size, self.hidden_size, dtype=config.params_dtype),
                requires_grad=True,
            )
            self.out_proj_weight = Parameter(
                torch.empty(self.hidden_size, self.hidden_size, dtype=config.params_dtype),
                requires_grad=True,
            )
            if config.perform_initialization:
                config.init_method(self.in_proj_weight)
                config.output_layer_init_method(self.out_proj_weight)
        else:
            self.in_proj = build_module(
                submodules.in_proj,
                self.hidden_size,
                3 * self.hidden_size,
                config=config,
                init_method=config.init_method,
                gather_output=False,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                tp_comm_buffer_name='fc1',
            )
            self.out_proj = build_module(
                submodules.out_proj,
                self.hidden_size,
                self.hidden_size,
                config=config,
                init_method=config.output_layer_init_method,
                bias=False,
                input_is_parallel=True,
                skip_bias_add=True,
                is_expert=False,
                tp_comm_buffer_name='fc2',
            )
        # Depthwise causal conv; explicit params_dtype so bf16 runs never see a
        # fp32 weight (F.conv1d refuses mixed dtypes; there is no global cast
        # guaranteed before the first forward).
        # --conv-cascade k4k4: two k=4 stages instead (self.kernel_size keeps
        # the EFFECTIVE kernel 7 — halo width and iso-param anchor to it).
        self.cascade = bool(getattr(args, 'conv_cascade', None))
        conv_params = ()
        if self.cascade:
            self.conv1 = nn.Conv1d(
                in_channels=self.hidden_size, out_channels=self.hidden_size,
                bias=False, kernel_size=4, groups=self.hidden_size,
                padding=3, dtype=config.params_dtype)
            self.conv2 = nn.Conv1d(
                in_channels=self.hidden_size, out_channels=self.hidden_size,
                bias=False, kernel_size=4, groups=self.hidden_size,
                padding=3, dtype=config.params_dtype)
            conv_params = (self.conv1.weight, self.conv2.weight)
        else:
            self.conv1d = nn.Conv1d(
                in_channels=self.hidden_size,
                out_channels=self.hidden_size,
                bias=False,
                kernel_size=self.kernel_size,
                groups=self.hidden_size,
                padding=self.kernel_size - 1,
                dtype=config.params_dtype,
            )
            conv_params = (self.conv1d.weight,)
        if self.tp_size > 1:
            # Replicated-on-TP parameters need their grads summed across the
            # TP group (each rank sees a different sequence shard). The
            # `sequence_parallel` attr is the existing hook filter for
            # exactly this replicated-weight case (layernorms under SP).
            for p in (self.in_proj_weight, self.out_proj_weight, *conv_params):
                p.sequence_parallel = True

    def _cached_loop_interior(self, bcx, context):
        """Preserve the k-1 gated inputs of each logical visit in static decoding."""
        if self.training or not context.is_static_batching() or self.cp_size != 1 or self.tp_size != 1 or self.cascade:
            raise ValueError("Cached loop convolution requires eval, static batching, TP1/CP1 and a single FIR")
        left = self.kernel_size - 1
        b, c, x = bcx.chunk(3, dim=-1)
        bx = (b * x).transpose(0, 1)  # sequence, batch, channels
        slot = context.decoder_loop_visit
        buffers = context.key_value_memory_dict
        if slot not in buffers:
            if context.sequence_len_offset:
                raise ValueError("Missing gated-convolution prefix for this logical visit")
            history = bx.new_zeros((left, context.max_batch_size, self.hidden_size))
            # Both buffers follow StaticInferenceContext's time-major batch-reorder API.
            buffers[slot] = (history, bx.new_empty((0, context.max_batch_size)))
        start = context.batch_size_offset
        history = buffers[slot][0][:, start:start + bx.size(1)]
        if context.sequence_len_offset == 0:
            history.zero_()
        inputs = torch.cat((history, bx), dim=0)
        y = torch.nn.functional.conv1d(inputs.permute(1, 2, 0), self.conv1d.weight,
                                       groups=self.hidden_size)
        if left:
            history.copy_(inputs[-left:].detach())
        return c * y.transpose(1, 2)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        key_value_states=None,
        inference_context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        attention_bias=None,
        packed_seq_params=None,
        sequence_len_offset=None,
        cache_params=None,
        cache_position=None,
        *,
        inference_params=None,
    ):
        # hidden_states: [S, B, H] (megatron local impl) -> [B, S, H]
        # Sequence-shard exchange (CP group, or the TP group under SP — same
        # rank-order sharding contract), two modes:
        #   gather (baseline): restore the full sequence (_AllGatherSeqForCP),
        #     compute on it, slice this rank's shard back out (bwd zero-pads).
        #   halo: prepend only the left neighbor's last k-1 tokens
        #     (HaloPrefixCat; exact — every output row's conv window is fully
        #     contained). rank 0 has no left neighbor and keeps its shard
        #     as-is: no prefix to trim (pinned by test_cp_halo.py T-H1).
        if self.cp_size > 1:
            seq_group = mpu.get_context_parallel_group()
            seq_mode = self.cp_conv_mode
        elif self.sp_enabled:
            seq_group = mpu.get_tensor_model_parallel_group()
            seq_mode = self.cp_conv_mode
        else:
            seq_group = None
            seq_mode = None
        seq_sharded = seq_group is not None
        halo_mode = seq_sharded and seq_mode == 'halo'
        if seq_sharded and not halo_mode:
            hidden_states = _AllGatherSeqForCP.apply(hidden_states, seq_group)
        prefix = 0
        if halo_mode:
            halo = self.kernel_size - 1
            assert halo < hidden_states.shape[0], "conv halo needs shard size > k-1"
            hidden_states = HaloPrefixCat.apply(hidden_states, halo, seq_group)
            prefix = halo if torch.distributed.get_rank(seq_group) > 0 else 0
        x = hidden_states.transpose(0, 1)
        seq_len = x.shape[1]

        if self.tp_size > 1:
            # replicated linear: no ag/rs, no dgrad all-reduce — each rank's
            # shard computes itself; wgrad goes to main_grad via the fused
            # path exactly like a ColumnParallelLinear weight would.
            bcx = linear_with_accum(
                x, self.in_proj_weight, None,
                get_args().gradient_accumulation_fusion, False, False,
            )
        else:
            bcx, _ = self.in_proj(x)                 # [B, S, 3H]
        if self.cascade:
            interior = (_conv_interior_cascade_fla if _CASCADE_IMPL == "fla"
                        else _conv_interior_cascade)
            interior_args = (self.conv1.weight, self.conv2.weight)
        else:
            # single-k interior; implementation switch is pure engineering
            # (same math/weights/k): aclnn F.conv1d on the transposed view vs
            # the fla-npu direct dim-last kernel (CONV_SINGLE_IMPL=fla).
            interior = (_conv_interior_fla if _SINGLE_IMPL == "fla"
                        else _conv_interior)
            interior_args = (self.conv1d.weight, self.kernel_size)
        context = inference_context if inference_context is not None else inference_params
        if context is not None and hasattr(context, "decoder_loop_visit"):
            y = self._cached_loop_interior(bcx, context)
        elif _INTERIOR_RECOMPUTE and torch.is_grad_enabled() and bcx.requires_grad:
            # same math, recompute-on-backward: frees bx/conv_out (see header)
            y = checkpoint(interior, bcx, *interior_args, use_reentrant=False)
        else:
            y = interior(bcx, *interior_args)

        if self.tp_size > 1:
            out = (linear_with_accum(
                y, self.out_proj_weight, None,
                get_args().gradient_accumulation_fusion, False, False,
            ), None)
        else:
            out = self.out_proj(y)
        out0 = out[0]
        if halo_mode:
            if prefix:
                out0 = out0[:, prefix:]
        elif seq_sharded:
            shard = out0.shape[1] // torch.distributed.get_world_size(seq_group)
            rank = torch.distributed.get_rank(seq_group)
            out0 = out0[:, rank * shard:(rank + 1) * shard]
        return (out0.transpose(0, 1), out[1])


gated_short_conv_attention_spec = ModuleSpec(
    module=CustomGatedShortConvAttention,
    params={"attn_mask_type": AttnMaskType.causal},
    submodules=CustomGatedShortConvSubmodules(
        in_proj=ColumnParallelLinear,
        out_proj=RowParallelLinear,
    ),
)
