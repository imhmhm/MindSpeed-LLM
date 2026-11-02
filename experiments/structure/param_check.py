#!/usr/bin/env python
# Exact parameter counting for stage-1 structure candidates.
#
# Instantiates real HF models on the meta device (no memory cost, no random init)
# and sums numel over parameters — no hand-derived formulas. Counts include the
# (tied or untied) embedding/head exactly as the config specifies.
#
# Usage: PYTHONPATH=<repo> python experiments/structure/param_check.py
import torch
from transformers import AutoConfig, AutoModelForCausalLM

VOCAB = 64512
H = 1024


def count_qwen3(num_layers, ffn, kv=4, head_dim=128, tie=True):
    """Plain-GQA family (qwen3). Attention block = q(H*hd) + k(H_kv*hd) + v + o."""
    cfg = AutoConfig.for_model(
        'qwen3', vocab_size=VOCAB, hidden_size=H, num_hidden_layers=num_layers,
        intermediate_size=ffn, num_attention_heads=16, num_key_value_heads=kv,
        head_dim=head_dim, tie_word_embeddings=tie, max_position_embeddings=4096,
        rms_norm_eps=1e-6, rope_parameters={'rope_type': 'default', 'rope_theta': 100000})
    with torch.device('meta'):
        m = AutoModelForCausalLM.from_config(cfg)
    return sum(p.numel() for p in m.parameters())


def count_qwen3_next(num_layers, ffn, interval=3, kv=4, head_dim=64, tie=True,
                     lnk=4, lnkd=256, lnv=4, lnvd=256):
    """GDN hybrid family (qwen3-next, dense). Its full-attn layers use a gated
    double-width q (2*heads*head_dim), so head_dim is half the qwen3 anchor's
    to keep the q width identical (2048)."""
    layer_types = ['full_attention' if (i + 1) % interval == 0 else 'linear_attention'
                   for i in range(num_layers)]
    cfg = AutoConfig.for_model(
        'qwen3_next', vocab_size=VOCAB, hidden_size=H, num_hidden_layers=num_layers,
        intermediate_size=ffn, num_attention_heads=16, num_key_value_heads=kv,
        head_dim=head_dim, linear_num_key_heads=lnk, linear_key_head_dim=lnkd,
        linear_num_value_heads=lnv, linear_value_head_dim=lnvd, linear_conv_kernel_dim=4,
        num_experts=0, tie_word_embeddings=tie, layer_types=layer_types,
        max_position_embeddings=4096, rms_norm_eps=1e-6, partial_rotary_factor=0.25,
        rope_parameters={'rope_type': 'default', 'rope_theta': 10000})
    with torch.device('meta'):
        m = AutoModelForCausalLM.from_config(cfg)
    return sum(p.numel() for p in m.parameters())


def B(x):
    return f'{x/1e9:.4f}B'


def main():
    print('=== anchor: production v2 (ailab_slm____v2, stage-2 GQA baseline) ===')
    v2 = count_qwen3(28, 4096)
    print(f'v2   28L/h1024/ffn4096/GQA16:4@128/tied   {B(v2)}   (config-verified vs hf_model)')

    print('\n=== stage-1 GQA anchors (0.2-0.3B band, v2 attention geometry, tied) ===')
    for L, ffn in [(12, 4096), (13, 3840), (14, 3584), (16, 2816), (16, 3072), (20, 2048)]:
        print(f'a0   {L:2d}L/h1024/ffn{ffn}/GQA16:4@128/tied   {B(count_qwen3(L, ffn))}')

    print('\n=== FINAL candidates @ 12L/ffn4096 anchor (v2 exactly halved in depth) ===')
    a0 = count_qwen3(12, 4096)
    print(f'a0        GQA 16:4@128 plain-q, tied                     {B(a0)}')
    print(f'a1_swa    identical to a0 + window 1024                  {B(a0)}')
    for lnv, W in [(4, 1024), (5, 1280), (6, 1536)]:
        b1 = count_qwen3_next(12, 4096, interval=3, lnv=lnv)
        print(f'b1 W{W:4d}  8GDN({lnv}x256)+4attn(16:4@64 gated)      {B(b1)}   drift {100*(b1-a0)/a0:+.2f}%')
    for interval, tag in [(4, '9GDN+3attn 3:1')]:
        b2 = count_qwen3_next(12, 4096, interval=interval, lnv=5)
        print(f'b2 W1280  {tag}                            {B(b2)}   drift {100*(b2-a0)/a0:+.2f}%')

    print('\n=== per-layer anatomy at h1024 (script-verified from layer dumps) ===')
    print('qwen3 GQA16:4@128 attn block   5.24M  (q2048+k512+v512+o[1024,2048])')
    print('qwen3-next gated attn @64      3.67M  (q2048+k256+v256+o[1024,1024])')
    print('GDN block value-width 1024     5.26M  (qkvz4096+ba+conv+out1024)')
    print('GDN block value-width 1280     6.03M  (qkvz4608+ba+conv+out1280)')


if __name__ == '__main__':
    main()
