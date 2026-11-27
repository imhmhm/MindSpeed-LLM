# Inkling-style short convolutions inside attention (s2 e-group arms).
#
# Survey 2026-11-20 (docs/inkling2_sconv_survey_ab.md): Thinking Machines'
# Inkling places 4 causal depthwise short convs (k=4) in EVERY decoder layer:
#   k_sconv / v_sconv after the K / V projections (before attention, giving
#   each key/value a W-token local neighborhood summary), and attn_sconv /
#   mlp_sconv on the two residual-branch outputs before the residual add.
# Contrast with the d-group (LFM3): there the gated short conv REPLACES the
# token mixer; here it decorates a standard attention layer (additive, and by
# construction overhead-only on the throughput axis).
#
# Arms (--sconv-mode): full = 4 convs/layer (e1); kv = K/V convs only (e1kv).
# All convs share one shape contract: causal depthwise, kernel k (default 4,
# Inkling/Kimi Linear both use 4), residual add-back y = conv(x) + x, and
# ZERO initialization as constants — conv(x)=0, so y == x bitwise at iter 1,
# the a0 RNG stream is untouched, and any loss divergence is learned.

import os

import torch
from torch.nn.parameter import Parameter
from torch.utils.checkpoint import checkpoint

from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.training import get_args

# SCONV_RECOMPUTE (default 1, the e-group record tier): wrap each sconv
# (transposes -> conv -> add-back) in torch.utils.checkpoint, same flavor as
# the d-group CONV_INTERIOR_RECOMPUTE. Without it the per-conv autograd
# graph retains ~4 extra [sq,b,C] copies (~21 GiB at 4K/mbs8 over 28 layers
# x 4 convs) and OOMs the fp32-logits loss against a0's full-memory point.
# Recompute math unchanged; checkpoint inputs (k/v, sublayer outputs) are
# tensors the baseline retains anyway, so extra activation memory ~ 0.
_SCONV_RECOMPUTE = os.environ.get("SCONV_RECOMPUTE", "1") == "1"


def _sconv_seq(x_bcs, weight, k):
    """Causal depthwise conv on [B, C, S] + residual add-back.

    F.conv1d pads BOTH sides by k-1; slicing [..., :S] drops the right-padded
    (future) taps, leaving exactly the causal window (same construction as
    the d-group interior and HF Lfm2ShortConv).
    """
    S = x_bcs.shape[2]
    out = torch.nn.functional.conv1d(
        x_bcs, weight, padding=k - 1, groups=x_bcs.shape[1]
    )[..., :S]
    return out + x_bcs


def _sconv_3d(x_sb2, weight, k):
    """Apply _sconv_seq to a [sq, b, C] tensor, returning the same shape.

    Under _SCONV_RECOMPUTE the whole body runs inside checkpoint(use_reentrant=
    False) so backward recomputes the layout copies + conv instead of storing
    them; forward math is unchanged.
    """
    def body(x):
        sq, b = x.shape[0], x.shape[1]
        y = _sconv_seq(x.reshape(sq, b, -1).transpose(0, 1).transpose(1, 2),
                       weight, k)
        return y.transpose(1, 2).transpose(0, 1).reshape(x.shape)

    if _SCONV_RECOMPUTE and torch.is_grad_enabled() and x_sb2.requires_grad:
        return checkpoint(body, x_sb2, use_reentrant=False)
    return body(x_sb2)


def _zero_sconv_weight(channels, k, dtype):
    # Zero taps + residual add-back => y = 0 + x == x bitwise at init (the
    # RepVGG/LayerScale trick), so iter-1 forward equals a0 exactly and the
    # global RNG stream stays untouched.
    return Parameter(torch.zeros(channels, 1, k, dtype=dtype), requires_grad=True)


class InklingSConvAttention(SelfAttention):
    """GQA attention + k_sconv/v_sconv right after the QKV split (pre-RoPE).

    Hooked via get_query_key_value_tensors — the single choke point every
    forward path (train/inference, packed or not) funnels through — so the
    parent Attention.forward is untouched.
    """

    def __init__(self, config, submodules, layer_number, **kwargs):
        args = get_args()
        self._sconv_kv = (
            getattr(args, 'sconv_mode', 'none') in ('full', 'kv')
            and getattr(args, 'tensor_model_parallel_size', 1) == 1
        )
        super().__init__(config, submodules, layer_number, **kwargs)
        if not self._sconv_kv:
            return
        self._sconv_k = args.sconv_kernel_size
        # Depthwise channels C = kv_heads * head_dim (NOT query heads): the
        # conv summary lives in K/V space, matching Inkling's k_sconv/v_sconv.
        c_kv = self.num_query_groups_per_partition * self.hidden_size_per_attention_head
        self.k_sconv_weight = _zero_sconv_weight(c_kv, self._sconv_k, config.params_dtype)
        self.v_sconv_weight = _zero_sconv_weight(c_kv, self._sconv_k, config.params_dtype)

    def get_query_key_value_tensors(self, hidden_states, key_value_states=None):
        query, key, value = super().get_query_key_value_tensors(
            hidden_states, key_value_states
        )
        if not self._sconv_kv:
            return query, key, value
        # key/value: [sq, b, ng, hn] (any strides) -> conv -> same shape.
        key = _sconv_3d(key, self.k_sconv_weight, self._sconv_k)
        value = _sconv_3d(value, self.v_sconv_weight, self._sconv_k)
        return query, key, value


def _hybrid_layer_kind(layer_number):
    """hybrid-layer-pattern char for this layer ('' when the feature is off).

    Mirrors transformer_block.build_layer's global numbering
    (_get_layer_offset + local layer_number). Lazy import: mindspeed.core
    pulls heavy deps; this path only matters for the d×e arms.
    """
    args = get_args()
    pattern = getattr(args, 'hybrid_layer_pattern', None)
    if not pattern:
        return ''
    from mindspeed.core.transformer.transformer_block import _get_layer_offset
    idx = _get_layer_offset(args) + layer_number - 1
    return pattern[idx] if 0 <= idx < len(pattern) else ''


class InklingTransformerLayer(TransformerLayer):
    """TransformerLayer + attn_sconv/mlp_sconv on the residual-branch outputs.

    The two output convs are applied to the sublayer output (after o_proj /
    after MLP, before bias-dropout-add & residual) by instance-wrapping the
    submodule forwards — zero copies of mcore internals, transparent to
    layer-level recompute (checkpoint re-runs module __call__ which
    dispatches to the instance forward).

    d×e arms (hybrid-layer-pattern + sconv): 'c' layers (gated short conv
    mixer) are left untouched — their mixer is already a conv, so decorating
    them would confound the d-vs-e attribution (and double-pay overhead).
    Inkling2 itself keeps output convs on every sublayer; that variant is a
    follow-up, not this ablation. K/V convs need no such guard: build_layer
    swaps 'c' layers' self_attention away from InklingSConvAttention, so the
    K/V hook only ever lands on f/s (attention) layers.
    """

    def __init__(self, config, submodules, layer_number, **kwargs):
        super().__init__(config, submodules, layer_number, **kwargs)
        args = get_args()
        # Output-branch convs belong to the full arm only: e1kv isolates the
        # K/V path, so the residual-branch convs must stay off there.
        mode = getattr(args, 'sconv_mode', 'none')
        if mode != 'full' or getattr(args, 'tensor_model_parallel_size', 1) != 1:
            return
        if _hybrid_layer_kind(layer_number) == 'c':
            return
        self._sconv_k = args.sconv_kernel_size
        self.attn_sconv_weight = _zero_sconv_weight(
            config.hidden_size, self._sconv_k, config.params_dtype)
        self.mlp_sconv_weight = _zero_sconv_weight(
            config.hidden_size, self._sconv_k, config.params_dtype)

        # attn_sconv on the attention sublayer output ([sq, b, h]).
        orig_sa_fwd = self.self_attention.forward

        def sa_fwd(*a, **kw):
            out, bias = orig_sa_fwd(*a, **kw)
            if out is not None:
                out = _sconv_3d(out, self.attn_sconv_weight, self._sconv_k)
            return out, bias

        self.self_attention.forward = sa_fwd

        # mlp_sconv on the MLP sublayer output ([sq, b, h]).
        orig_mlp_fwd = self.mlp.forward

        def mlp_fwd(*a, **kw):
            out, bias = orig_mlp_fwd(*a, **kw)
            if out is not None:
                out = _sconv_3d(out, self.mlp_sconv_weight, self._sconv_k)
            return out, bias

        self.mlp.forward = mlp_fwd
