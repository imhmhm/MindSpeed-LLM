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
from torch import nn

from megatron.core.transformer import ModuleSpec, build_module
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.tensor_parallel import ColumnParallelLinear, RowParallelLinear
from megatron.training import get_args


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
        if args.tensor_model_parallel_size > 1 or args.context_parallel_size > 1:
            raise AssertionError(
                "CustomGatedShortConvAttention does not support tensor parallel and context parallel"
            )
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
        x = hidden_states.transpose(0, 1)
        seq_len = x.shape[1]

        bcx, _ = self.in_proj(x)                    # [B, S, 3H]
        b, c, xg = bcx.chunk(3, dim=-1)              # each [B, S, H]
        bx = (b * xg).transpose(1, 2)                # [B, H, S]
        conv_out = self.conv1d(bx)[..., :seq_len]    # causal: left pad k-1, keep [:S]
        y = c * conv_out.transpose(1, 2)             # [B, S, H]

        out = self.out_proj(y)
        return (out[0].transpose(0, 1), out[1])


gated_short_conv_attention_spec = ModuleSpec(
    module=CustomGatedShortConvAttention,
    params={"attn_mask_type": AttnMaskType.causal},
    submodules=CustomGatedShortConvSubmodules(
        in_proj=ColumnParallelLinear,
        out_proj=RowParallelLinear,
    ),
)
