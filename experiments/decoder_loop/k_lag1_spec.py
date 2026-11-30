"""Apply exactly one trainable lag on K, only in the full and sliding d2 layers."""
from copy import deepcopy

import torch
from megatron.core.transformer.attention import SelfAttention
from mindspeed_llm.tasks.models.spec.qwen3_spec import layer_spec as qwen3_spec
from mindspeed_llm.tasks.models.transformer.k_lag1 import mix_key


class KeyLagAttention(SelfAttention):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.config.tensor_model_parallel_size != 1 or self.config.context_parallel_size != 1:
            raise ValueError("The dense K lag-1 experiment requires TP1 and CP1")
        width = self.num_query_groups_per_partition * self.hidden_size_per_attention_head
        self.k_lag1_weight = torch.nn.Parameter(torch.zeros(width, dtype=self.config.params_dtype))
        self._key_history_context = None

    def forward(self, hidden_states, attention_mask, key_value_states=None, inference_context=None,
                rotary_pos_emb=None, rotary_pos_cos=None, rotary_pos_sin=None, attention_bias=None,
                packed_seq_params=None, sequence_len_offset=None, *, inference_params=None):
        if packed_seq_params is not None:
            raise ValueError("K lag-1 requires independent fixed-length batch rows")
        context = inference_context if inference_context is not None else inference_params
        self._key_history_context = context
        try:
            return super().forward(hidden_states, attention_mask, key_value_states, context,
                                   rotary_pos_emb, rotary_pos_cos, rotary_pos_sin, attention_bias,
                                   packed_seq_params, sequence_len_offset)
        finally:
            self._key_history_context = None

    def get_query_key_value_tensors(self, hidden_states, key_value_states=None):
        q, k, v = super().get_query_key_value_tensors(hidden_states, key_value_states)
        return q, mix_key(k, self.k_lag1_weight, self._key_history_context, self.layer_number), v


layer_spec = deepcopy(qwen3_spec)
layer_spec.submodules.self_attention.module = KeyLagAttention
