"""SMELT's 1/r residual updates on the repeated physical span of the local top-2 MoE."""
from copy import copy
from dataclasses import replace

import torch
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.training import get_args
from mindspeed_llm.tasks.models.spec.qwen3_spec import layer_spec as qwen_spec


def half_add(output_with_bias, residual, dropout):
    update,bias=output_with_bias
    if bias is not None or dropout!=0:
        raise ValueError('This experiment requires bias-free sublayers and zero residual dropout')
    return torch.add(residual.to(update.dtype), update, alpha=0.5)


def get_half_add(training, fused):
    return half_add


class MiddleScaledLayer(TransformerLayer):
    def __init__(self, config, submodules, layer_number=1, **kwargs):
        args=get_args()
        if args.decoder_loop!='middle' or config.num_layers%4 or config.pipeline_model_parallel_size!=1:
            raise ValueError('Middle residual scaling expects the PP1 middle-half two-pass schedule')
        quarter=config.num_layers//4
        if quarter<layer_number<=3*quarter:
            submodules=replace(submodules,self_attn_bda=get_half_add,mlp_bda=get_half_add)
        super().__init__(config,submodules,layer_number=layer_number,**kwargs)


layer_spec=copy(qwen_spec)
layer_spec.module=MiddleScaledLayer
