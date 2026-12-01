"""Check repeated hybrid layers against unrolled training and incremental static decoding."""
from pathlib import Path
import json
import os

import torch
from experiments.decoder_loop import parity, middle_residual_parity
from megatron.core.inference.contexts.static_context import StaticInferenceContext
from megatron.training import get_args


@torch.no_grad()
def check_hybrid_mode(model):
    from experiments.decoder_loop.middle_residual_spec import get_half_add
    args = get_args()
    if args.hybrid_layer_pattern != "fcsf":
        raise ValueError("Probe requires full, convolution, sliding window, full")
    layers = model.decoder.layers
    scaled = all(fn is get_half_add for layer in layers[1:3] for fn in (layer.self_attn_bda, layer.mlp_bda))
    if scaled != (os.environ["RESIDUAL_FACTOR"] == "0.5"):
        raise ValueError("Residual scaling mismatch")
    if any(fn is get_half_add for layer in (layers[0], layers[3]) for fn in (layer.self_attn_bda, layer.mlp_bda)):
        raise ValueError("Unexpected residual scaling outside the repeated span")
    assert layers[0].self_attention.core_attention.hybrid_sliding_window is None
    assert layers[2].self_attention.core_attention.hybrid_sliding_window == args.sliding_window
    assert layers[1].self_attention.kernel_size == 7
    model.eval()
    context = StaticInferenceContext(1, 128)
    device = next(model.parameters()).device
    gen = torch.Generator().manual_seed(3669)
    tokens = torch.randint(args.padded_vocab_size, (1, 72), generator=gen).to(device)
    positions = torch.arange(72, device=device)[None]
    original_dtype = model.config.moe_router_dtype
    original_cache = args.use_kv_cache
    errors = {}
    try:
        model.config.moe_router_dtype = "fp32"
        args.use_kv_cache = False
        full = model(tokens, positions, None).float()
        args.use_kv_cache = True
        prompt_ctx = StaticInferenceContext(1, 128)
        prompt = model(tokens[:, :32].contiguous(), positions[:, :32], None, inference_context=prompt_ctx).float()
        expected = full[:, :32]
        errors["long_prefill"] = float(((prompt-expected).norm(dim=-1) / expected.norm(dim=-1).clamp_min(1e-12)).max())
        start = 0
        for end in (3, 24, 25, 61, 72):
            context.sequence_len_offset = start
            part = model(tokens[:, start:end].contiguous(), positions[:, start:end], None,
                         inference_context=context).float()
            expected = full[:, start:end]
            by_position = (part-expected).norm(dim=-1) / expected.norm(dim=-1).clamp_min(1e-12)
            errors[f"{start}:{end}"] = float(by_position.max())
            start = end
        conv_slots = [2, 4] if args.decoder_loop else [2]
        attn_slots = [1, 3, 5, 6] if args.decoder_loop else [1, 3, 4]
        conv = [context.key_value_memory_dict[key][0] for key in conv_slots]
        assert all(v.shape == (6, 1, args.hidden_size) for v in conv)
        assert len({v.data_ptr() for v in conv}) == len(conv)
        assert set(context.key_value_memory_dict) == set(conv_slots + attn_slots)
        evidence = dict(cached_logits_max_token_relative_l2=errors, residual_factor=0.5 if scaled else 1.0,
                        conv_slots=conv_slots, attention_slots=attn_slots, cache_router_dtype="fp32")
        if max(errors.values()) > 0.02:
            raise ValueError(f"Cached logits differ from full sequence: {errors}")
    finally:
        args.use_kv_cache = original_cache
        model.config.moe_router_dtype = original_dtype
        model.train()
    return evidence


def check_hybrid(model):
    args = get_args()
    loop = args.decoder_loop
    try:
        repeated = check_hybrid_mode(model)
        args.decoder_loop = None
        ordinary = check_hybrid_mode(model)
    finally:
        args.decoder_loop = loop
    evidence = dict(**repeated, ordinary_hybrid=ordinary)
    Path(os.environ["PARITY_RESULT"]).with_suffix(".cache.json").write_text(json.dumps(evidence, indent=2)+"\n")
    return evidence


if __name__ == "__main__":
    reference = middle_residual_parity.explicit_reference if os.environ["RESIDUAL_FACTOR"] == "0.5" else None
    parity.main(check_tied=check_hybrid, configure_reference=reference)
