# Copyright (c) 2024, HUAWEI CORPORATION.  All rights reserved.
import os
from dataclasses import dataclass
from typing import Union

import torch
from torch import nn
import torch.nn.functional as F

from megatron.core.transformer import TransformerConfig, ModuleSpec, build_module
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.enums import AttnMaskType
from megatron.training import get_args

try:
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
except ImportError:
    causal_conv1d_update, causal_conv1d_fn = None, None


@dataclass
class CustomQwen3NextGatedDeltaNetAttentionSubmodules:
    """Submodules for the Qwen3NextGatedDeltaNet self-attention layer with NPU."""

    in_proj_qkvz: Union[ModuleSpec, type] = None
    in_proj_ba: Union[ModuleSpec, type] = None
    out_proj: Union[ModuleSpec, type] = None


class Qwen3NextRMSNormGated(nn.Module):
    def __init__(self, hidden_size, eps=1e-6, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states, gate=None):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        # Norm before gate
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * F.silu(gate.to(torch.float32))

        return hidden_states.to(input_dtype)


def apply_mask_to_padding_states(hidden_states, attention_mask):
    """
    Tunes out the hidden states for padding tokens.
    """
    if attention_mask is not None and attention_mask.shape[1] > 1 and attention_mask.shape[0] > 1:
        dtype = hidden_states.dtype
        hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)

    return hidden_states


def torch_causal_conv1d_update(
    hidden_states,
    conv_state,
    weight,
    bias=None,
    activation=None,
):
    _, hidden_size, seq_len = hidden_states.shape
    state_len = conv_state.shape[-1]

    hidden_states_new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    conv_state.copy_(hidden_states_new[:, :, -state_len:])
    out = F.conv1d(hidden_states_new, weight.unsqueeze(1), bias, padding=0, groups=hidden_size)
    out = F.silu(out[:, :, -seq_len:])
    out = out.to(hidden_states.dtype)
    return out


def l2norm(x: torch.FloatTensor, dim: int = -1, eps: float = 1e-6):
    """This function is intended to align with the l2norm implementation in the FLA library."""
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def torch_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, sequence_length, num_heads, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - num_heads % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    tot_heads = num_heads + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    # reshape to chunks
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    # chunk decay
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, sequence_length, k_head_dim, v_head_dim).to(value)
        if initial_state is None
        else initial_state.to(value)
    )

    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    # for each chunk
    for i in range(0, tot_heads // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :num_heads]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def torch_recurrent_gated_delta_rule(
    query, key, value, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel=False
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, sequence_length, num_heads, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    core_attn_out = torch.zeros(batch_size, sequence_length, num_heads, v_head_dim).to(value)
    last_recurrent_state = (
        torch.zeros(batch_size, sequence_length, k_head_dim, v_head_dim).to(value)
        if initial_state is None
        else initial_state.to(value)
    )

    for i in range(num_heads):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)

        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


# GDN_IMPL=fla (11-17): engineering replacement of the chunk GDN core by the
# fla-npu fused AscendC kernel (fork c50cec1d == upstream HEAD; survey:
# structure/docs/fla_npu_gdn_survey.md). 910B hard walls: K=V=128, chunk 64,
# BF16, dense — b1' (b1p) resharded to 8h@128 precisely to sit inside them;
# arms with other shapes must keep the triton path (per-call asserts below).
# Clean-regime microbench B4 T4096 H4: train step 3.0 vs 9.8 ms = 3.3x; fwd o
# rel 4.1e-3 vs fp64 gold, bwd all in band. Same math, same weights ->
# engineering A/B: loss must track the triton base arm within bf16
# kernel-numerics noise.
_GDN_IMPL = os.environ.get("GDN_IMPL", "triton")
if _GDN_IMPL not in ("triton", "fla"):
    raise AssertionError(f"GDN_IMPL must be triton or fla, got '{_GDN_IMPL}'")
if _GDN_IMPL == "fla":
    # fla-npu fused GDN custom op: same import-order rule as the conv kernel
    # (gated_short_conv_attention.py). The MindSpeed-LLM import chain PREPENDS
    # stale vllm-ascend vendors (which ship their own old
    # ChunkGatedDeltaRule* ops) to ASCEND_CUSTOM_OPP_PATH; whoever sits AHEAD
    # at NPU-context init wins every symbol. fla_npu's import re-prepends its
    # embedded OPP, so importing it after the MS chain keeps the fork build
    # first — and one benign call must land at the import-chain END
    # (pretrain_gpt.py module body bottom), because later chain activity
    # resets the op host state. The import-time call below is only the
    # fail-fast startup check; the inoculating call is the chain-tail one.
    # Both run a NUMERICAL self-check: for GDN a poisoned vendor resolution
    # is SILENT (o rel ~1.0, no error code), unlike conv W7's 561002.
    from fla_npu.ops import ascendc as _ascendc  # noqa: F401,E402

    class _FlaGDN(torch.autograd.Function):
        """fla-npu fused chunk GDN as an autograd piece (fwd has none).

        The composite bwd must be fed the fwd's RECOMPUTED inputs, not the
        raw ones (survey §3.2): q/k = q_hat/k_hat (out[6]/out[7]), g =
        g_cumsum (out[2]), A as-is (out[3]) plus q_rstd/k_rstd (out[8]/out[9]);
        do stays bf16. Feeding raw q/k/g yields gradients off by 1e2..1e9.
        """

        @staticmethod
        def forward(ctx, q, k, v, g, beta, scale, chunk_size):
            out = _ascendc.npu_chunk_gated_delta_rule_fwd(
                q, k, v, g, beta, chunk_size=chunk_size, scale=scale,
                use_qk_l2norm_in_kernel=True, layout="BSND")
            ctx.scale, ctx.chunk_size = scale, chunk_size
            ctx.save_for_backward(
                out[6], out[7], v, out[2], beta, out[3], out[8], out[9])
            ctx.q_dtype, ctx.k_dtype, ctx.v_dtype = q.dtype, k.dtype, v.dtype
            ctx.g_dtype, ctx.beta_dtype = g.dtype, beta.dtype
            return out[0].to(q.dtype)

        @staticmethod
        def backward(ctx, d_o):
            qh, kh, v, gc, beta, A, q_rstd, k_rstd = ctx.saved_tensors
            # aclnn layer takes d_o as given (no contiguity guard); the grad
            # reaching here crosses norm/reshape views upstream, so pin it.
            d_o = d_o.contiguous()
            gr = _ascendc.npu_chunk_gated_delta_rule_bwd(
                qh, kh, v, gc, beta, A, d_o, ctx.scale, chunk_size=ctx.chunk_size,
                q_rstd=q_rstd, k_rstd=k_rstd, use_qk_l2norm_in_kernel=True,
                layout="BSND")
            return (gr[0].to(ctx.q_dtype), gr[1].to(ctx.k_dtype),
                    gr[2].to(ctx.v_dtype), gr[4].to(ctx.g_dtype),
                    gr[3].to(ctx.beta_dtype), None, None)

    def _fla_chunk_gated_delta_rule(query, key, value, g, beta, initial_state=None,
                                    output_final_state=False,
                                    use_qk_l2norm_in_kernel=True, chunk_size=64):
        """Drop-in for the triton chunk_gated_delta_rule on the training path."""
        assert query.shape[-1] == 128 and value.shape[-1] == 128, \
            "fla-npu fused GDN 910B wall: K=V=128 (b1p resharded for this)"
        assert chunk_size == 64 and query.dtype == torch.bfloat16, \
            "fla-npu fused GDN 910B wall: chunk 64 / BF16"
        # All production lengths are chunk-aligned; the aclnn wrapper derives
        # ceil(T/64) chunks without visible tail handling, so refuse the
        # untested remainder case instead of guessing (triton path also
        # reshapes T to chunk multiples).
        assert query.shape[1] % chunk_size == 0, \
            "fla arm: seq len must be a multiple of chunk_size (64)"
        assert initial_state is None and not output_final_state, \
            "fla arm: pretraining path only (no initial/final state)"
        assert use_qk_l2norm_in_kernel, \
            "fused kernel always l2norms q/k in-kernel"
        scale = float(key.shape[-1]) ** -0.5
        o = _FlaGDN.apply(*(x.contiguous() for x in (query, key, value, g, beta)),
                          scale, chunk_size)
        return o, None

    def _fla_gdn_prewarm():
        """One benign fwd+bwd plus a NUMERICAL self-check vs the torch ref.

        A poisoned vendor resolution is silent for GDN (o rel ~1.0), so unlike
        the conv prewarm the numerical check is not optional: clean regime
        sits at ~4e-3, a vllm-vendor hijack at ~1.0 — the 2e-2 threshold
        separates both ways by >25x. CPU-generator tensors touch no global
        RNG state (arms stay bitwise-comparable).
        """
        import torch_npu  # noqa: F401,E402  (torch is npu-aware here)

        gen = torch.Generator(device="cpu").manual_seed(20261117)
        B, T, H, K = 1, 64, 8, 128   # minimal shapes inside the 910B walls
        mk = lambda *s, dt=torch.bfloat16: torch.randn(
            *s, generator=gen, dtype=dt).npu().requires_grad_(True)
        q, k, v = mk(B, T, H, K), mk(B, T, H, K), mk(B, T, H, K)
        beta = torch.rand(B, T, H, generator=gen, dtype=torch.bfloat16).npu().requires_grad_(True)
        g = torch.nn.functional.logsigmoid(
            torch.rand(B, T, H, generator=gen, dtype=torch.float32)).npu().requires_grad_(True)
        o = _FlaGDN.apply(q, k, v, g, beta, float(K) ** -0.5, 64)
        o.backward(torch.randn(B, T, H, K, generator=gen, dtype=torch.bfloat16).npu())
        torch.npu.synchronize()
        ref, _ = torch_chunk_gated_delta_rule(
            q.detach(), k.detach(), v.detach(), g=g.detach(), beta=beta.detach(),
            initial_state=None, output_final_state=False,
            use_qk_l2norm_in_kernel=True, chunk_size=64)
        rel = ((o.float() - ref.float()).norm() / ref.float().norm()).item()
        if not rel < 2e-2:
            raise AssertionError(
                f"fla-npu fused GDN prewarm self-check FAILED: o rel {rel:.3e} "
                f"(clean ~4e-3, poisoned ~1.0) — stale-vendor hijack of "
                f"ASCEND_CUSTOM_OPP_PATH; see structure/docs/fla_npu_gdn_survey.md §3")
        torch.npu.synchronize()

    _fla_gdn_prewarm()


class CustomQwen3NextGatedDeltaNetAttention(MegatronModule):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(
        self,
        config: TransformerConfig,
        submodules: CustomQwen3NextGatedDeltaNetAttentionSubmodules,
        layer_number: int,
        attn_mask_type=AttnMaskType.padding,
        cp_comm_type: str = None,
    ):
        super().__init__(config)
        args = get_args()
        if args.tensor_model_parallel_size > 1 or args.context_parallel_size > 1:
            raise AssertionError(
                "Qwen3-next's CustomQwen3NextGatedDeltaNetAttention does not support tensor parallel and context parallel"
            )
        self.use_flash_attn = config.use_flash_attn
        self.shape_order = config.shape_order

        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads

        self.conv_kernel_size = config.mamba_d_conv
        self.layer_number = layer_number
        self.activation = "silu"
        self.act = nn.SiLU()
        self.layer_norm_epsilon = config.norm_epsilon

        # QKV
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )

        # projection of the input hidden states
        projection_size_qkvz = self.key_dim * 2 + self.value_dim * 2
        projection_size_ba = self.num_v_heads * 2
        self.in_proj_qkvz = build_module(
            submodules.in_proj_qkvz,
            self.hidden_size,
            projection_size_qkvz,
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name='fc1',
        )

        self.in_proj_ba = build_module(
            submodules.in_proj_ba,
            self.hidden_size,
            projection_size_ba,
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name='fc1',
        )

        # time step projection (discretization)
        # instantiate once and copy inv_dt in init_weights of PretrainedModel
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))

        A = torch.empty(self.num_v_heads).uniform_(0, 16)
        self.A_log = nn.Parameter(torch.log(A))

        self.norm = Qwen3NextRMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)

        self.out_proj = build_module(
            submodules.out_proj,
            self.value_dim,
            self.hidden_size,
            config=self.config,
            init_method=self.config.output_layer_init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=True,
            is_expert=False,
            tp_comm_buffer_name='fc2',
        )

        self.causal_conv1d_fn = causal_conv1d_fn or None
        self.causal_conv1d_update = causal_conv1d_update or torch_causal_conv1d_update
        if args.use_triton_gdn:
            from mindspeed_llm.tasks.models.transformer.chunk_gated_delta_rule import chunk_gated_delta_rule

            self.chunk_gated_delta_rule = chunk_gated_delta_rule
        else:
            self.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
        if _GDN_IMPL == "fla":
            # fused AscendC kernel replaces the chunk core (11-17); the 910B
            # walls (K=V=128/chunk64/BF16, pretraining path) are asserted
            # per-call in the wrapper, so a mis-shaped arm fails at its first
            # GDN layer instead of silently running a different kernel.
            self.chunk_gated_delta_rule = _fla_chunk_gated_delta_rule

        self.recurrent_gated_delta_rule = torch_recurrent_gated_delta_rule

    def fix_query_key_value_ordering(self, mixed_qkvz, mixed_ba):
        """
        Derives `query`, `key` and `value` tensors from `mixed_qkvz` and `mixed_ba`.
        """

        new_tensor_shape_qkvz = mixed_qkvz.size()[:-1] + (
            self.num_k_heads,
            2 * self.head_k_dim + 2 * self.head_v_dim * self.num_v_heads // self.num_k_heads,
        )
        new_tensor_shape_ba = mixed_ba.size()[:-1] + (self.num_k_heads, 2 * self.num_v_heads // self.num_k_heads)

        mixed_qkvz = mixed_qkvz.view(*new_tensor_shape_qkvz)
        mixed_ba = mixed_ba.view(*new_tensor_shape_ba)
        split_arg_list_qkvz = [
            self.head_k_dim,
            self.head_k_dim,
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
        ]
        split_arg_list_ba = [self.num_v_heads // self.num_k_heads, self.num_v_heads // self.num_k_heads]
        query, key, value, z = torch.split(mixed_qkvz, split_arg_list_qkvz, dim=3)
        b, a = torch.split(mixed_ba, split_arg_list_ba, dim=3)
        # [b, sq, ng, np/ng * hn] -> [b, sq, np, hn]
        value = value.reshape(value.size(0), value.size(1), -1, self.head_v_dim)
        z = z.reshape(z.size(0), z.size(1), -1, self.head_v_dim)
        b = b.reshape(b.size(0), b.size(1), self.num_v_heads)
        a = a.reshape(a.size(0), a.size(1), self.num_v_heads)
        return query, key, value, z, b, a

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
        """
        Do patch for repeating KV so that GQA+Ulysses is better supported.
        """
        hidden_states = hidden_states.transpose(0, 1)
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)

        # Set up dimensions for reshapes later
        batch_size, seq_len, _ = hidden_states.shape

        use_precomputed_states = (
            cache_params is not None and cache_params.has_previous_state and seq_len == 1 and cache_position is not None
        )

        conv_state = None
        recurrent_state = None

        # getting projected states from cache if it exists
        if cache_params is not None:
            conv_state = cache_params.conv_states[self.layer_idx]
            recurrent_state = cache_params.recurrent_states[self.layer_idx]

        projected_states_qkvz, _ = self.in_proj_qkvz(hidden_states)
        projected_states_ba, _ = self.in_proj_ba(hidden_states)
        query, key, value, z, b, a = self.fix_query_key_value_ordering(projected_states_qkvz, projected_states_ba)
        query, key, value = (x.reshape(x.shape[0], x.shape[1], -1) for x in (query, key, value))

        mixed_qkv = torch.cat((query, key, value), dim=-1)
        mixed_qkv = mixed_qkv.transpose(1, 2)

        if use_precomputed_states:
            # 2. Convolution sequence transformation
            # NOTE: the conv state is updated in `causal_conv1d_update`
            mixed_qkv = self.causal_conv1d_update(
                mixed_qkv,
                conv_state,
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                self.activation,
            )
        else:
            if cache_params is not None:
                conv_state = F.pad(mixed_qkv, (self.conv_kernel_size - mixed_qkv.shape[-1], 0))
                cache_params.conv_states[self.layer_idx] = conv_state
            if self.causal_conv1d_fn is not None:
                mixed_qkv = self.causal_conv1d_fn(
                    x=mixed_qkv,
                    weight=self.conv1d.weight.squeeze(1),
                    bias=self.conv1d.bias,
                    activation=self.activation,
                    seq_idx=None,
                )
            else:
                mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len])

        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(
            mixed_qkv,
            [
                self.key_dim,
                self.key_dim,
                self.value_dim,
            ],
            dim=-1,
        )
        query = query.reshape(query.shape[0], query.shape[1], -1, self.head_k_dim)
        key = key.reshape(key.shape[0], key.shape[1], -1, self.head_k_dim)
        value = value.reshape(value.shape[0], value.shape[1], -1, self.head_v_dim)

        beta = b.sigmoid()
        # If the model is loaded in fp16, without the .float() here, A might be -inf

        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        if not use_precomputed_states:
            args = get_args()
            core_attn_out, last_recurrent_state = self.chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=cache_params is not None,
                use_qk_l2norm_in_kernel=True,
                chunk_size=args.mamba_chunk_size,
            )

        else:
            core_attn_out, last_recurrent_state = self.recurrent_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=cache_params is not None,
                use_qk_l2norm_in_kernel=True,
            )

        # Update cache
        if cache_params is not None:
            cache_params.recurrent_states[self.layer_idx] = last_recurrent_state

        z_shape_og = z.shape
        # reshape input data into 2D tensor
        core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
        z = z.reshape(-1, z.shape[-1])
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1)

        output = self.out_proj(core_attn_out)
        return (output[0].transpose(0, 1), output[1])
