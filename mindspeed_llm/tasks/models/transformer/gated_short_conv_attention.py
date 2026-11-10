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

import torch
import torch.distributed
from torch import nn

from megatron.core.transformer import ModuleSpec, build_module
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.enums import AttnMaskType
from megatron.core import mpu
from megatron.core.tensor_parallel import ColumnParallelLinear, RowParallelLinear
from megatron.training import get_args

from mindspeed_llm.core.context_parallel.halo_exchange import HaloPrefixCat


class _AllGatherSeqForCP(torch.autograd.Function):
    """CP baseline exchange for causal conv: all-gather the full sequence
    before the mixer, slice the local shard out of the result afterwards.

    Exactness (not an approximation): every rank runs the same
    full-sequence conv, so rank r slicing its own shard reproduces the
    non-CP forward bitwise (all_gather_into_tensor concatenates cp chunks in
    rank order = the contiguous sequence as split by
    _get_batch_on_this_cp_rank_in_ulysses_cp).

    Backward: each rank's grad w.r.t. the full input is nonzero only where
    its downstream shard contributed (causal k7 keeps that within k-1 tokens
    of the shard); the true input grad is the sum over ranks — exactly
    reduce_scatter over the CP group (the mcore _gather_along_first_dim
    fwd-gather / bwd-reduce-scatter pattern).
    """

    @staticmethod
    def forward(ctx, input_):
        ctx.group = mpu.get_context_parallel_group()
        world = torch.distributed.get_world_size(ctx.group)
        out = torch.empty(
            input_.shape[0] * world, *input_.shape[1:],
            dtype=input_.dtype, device=input_.device,
        )
        torch.distributed.all_gather_into_tensor(out, input_.contiguous(), group=ctx.group)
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
        return grad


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
        if args.tensor_model_parallel_size > 1:
            raise AssertionError(
                "CustomGatedShortConvAttention does not support tensor parallel"
            )
        if args.context_parallel_size > 1 and args.context_parallel_algo != 'ulysses_cp_algo':
            raise AssertionError(
                "CustomGatedShortConvAttention under CP requires ulysses_cp_algo "
                "(full-sequence all-gather baseline; halo variant later)"
            )
        self.cp_size = args.context_parallel_size
        self.cp_conv_mode = getattr(args, 'cp_conv_mode', 'gather')
        self.layer_number = layer_number
        self.hidden_size = config.hidden_size
        self.kernel_size = args.conv_kernel_size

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
        self.conv1d = nn.Conv1d(
            in_channels=self.hidden_size,
            out_channels=self.hidden_size,
            bias=False,
            kernel_size=self.kernel_size,
            groups=self.hidden_size,
            padding=self.kernel_size - 1,
            dtype=config.params_dtype,
        )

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
        # CP exchange, two modes:
        #   gather (baseline): restore the full sequence (_AllGatherSeqForCP),
        #     compute on it, slice this rank's shard back out (bwd zero-pads).
        #   halo: prepend only the left neighbor's last k-1 tokens
        #     (HaloPrefixCat; exact — every output row's conv window is fully
        #     contained). rank 0 has no left neighbor and keeps its shard
        #     as-is: no prefix to trim (pinned by test_cp_halo.py T-H1).
        cp_halo = self.cp_size > 1 and self.cp_conv_mode == 'halo'
        if self.cp_size > 1 and not cp_halo:
            hidden_states = _AllGatherSeqForCP.apply(hidden_states)
        prefix = 0
        if cp_halo:
            halo = self.kernel_size - 1
            assert halo < hidden_states.shape[0], "conv halo needs shard size > k-1"
            hidden_states = HaloPrefixCat.apply(hidden_states, halo, mpu.get_context_parallel_group())
            prefix = halo if mpu.get_context_parallel_rank() > 0 else 0
        x = hidden_states.transpose(0, 1)
        seq_len = x.shape[1]

        bcx, _ = self.in_proj(x)                    # [B, S, 3H]
        b, c, xg = bcx.chunk(3, dim=-1)              # each [B, S, H]
        bx = (b * xg).transpose(1, 2)                # [B, H, S]
        conv_out = self.conv1d(bx)[..., :seq_len]    # causal: left pad k-1, keep [:S]
        y = c * conv_out.transpose(1, 2)             # [B, S, H]

        out = self.out_proj(y)
        out0 = out[0]
        if cp_halo:
            if prefix:
                out0 = out0[:, prefix:]
        elif self.cp_size > 1:
            shard = out0.shape[1] // self.cp_size
            cp_rank = mpu.get_context_parallel_rank()
            out0 = out0[:, cp_rank * shard:(cp_rank + 1) * shard]
        return (out0.transpose(0, 1), out[1])


gated_short_conv_attention_spec = ModuleSpec(
    module=CustomGatedShortConvAttention,
    params={"attn_mask_type": AttnMaskType.causal},
    submodules=CustomGatedShortConvSubmodules(
        in_proj=ColumnParallelLinear,
        out_proj=RowParallelLinear,
    ),
)
