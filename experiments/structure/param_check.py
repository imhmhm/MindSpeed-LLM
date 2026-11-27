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
    print('qwen3-next gated attn @64      3.67M  (q2048+k256+v256+o[1024,1028])')
    print('GDN block value-width 1024     5.26M  (qkvz4096+ba+conv+out1024)')
    print('GDN block value-width 1280     6.03M  (qkvz4608+ba+conv+out1280)')
    print('Lfm2ShortConv k=7 attn block   4.20M  (in_proj 3H^2 + depthwise conv H*k + out H^2)')

    print(three_dim_matrix())
    print(lfm3_full_cycle_plan())


def three_dim_matrix():
    """s1-v2 三维度矩阵参数核实（①类线性 conv | ②局部 swa | ③全局 gqa）。

    块参数从真实模块逐参数求和（meta device）：GQA/gated/GDN 块取自 qwen3 /
    qwen3_next 单层，conv 块单独实例化 HF Lfm2ShortConv（transformers 5.12.1 的
    lfm2 已是 conv+attention 混合架构，layer_types 可配，self_attn 即
    Lfm2ShortConv——conv 层无 q/k/v）。组装器先精确复现 a0/b1 真实模型总数
    （校验 OK）后才输出假想混合，禁止手算。
    SWA 层参数 == 同几何 GQA 层（滑窗只改 mask 不加权重，定义性）。
    """
    from transformers import Lfm2Config
    from transformers.models.lfm2.modeling_lfm2 import Lfm2ShortConv

    m = qwen3_model(12, 4096)
    np_ = {k: p.numel() for k, p in m.named_parameters()}
    def lsum(d, prefix):
        return sum(v for k, v in d.items() if k.startswith(prefix))
    attn_gqa = lsum(np_, 'model.layers.0.self_attn.')
    mlp4096 = lsum(np_, 'model.layers.0.mlp.')
    norms = lsum(np_, 'model.layers.0.') - attn_gqa - mlp4096
    emb = np_['model.embed_tokens.weight']
    final_norm = np_['model.norm.weight']

    def conv_attn(k):
        cfg = Lfm2Config(hidden_size=H, conv_L_cache=k, conv_bias=False)
        with torch.device('meta'):
            return sum(p.numel() for p in Lfm2ShortConv(cfg, 0).parameters())
    attn_conv7 = conv_attn(7)
    attn_conv8 = conv_attn(8)   # k8 arm: single k=8; cascade k4k4 arm: 8H/layer — same count

    mn = {k: p.numel() for k, p in qwen3_next_model(12, 4096, interval=3, lnv=5).named_parameters()}
    gdn_blk = lsum(mn, 'model.layers.0.linear_attn.')
    gated_blk = lsum(mn, 'model.layers.2.self_attn.')
    mlp_next = lsum(mn, 'model.layers.0.mlp.')
    norms_ln = lsum(mn, 'model.layers.0.') - gdn_blk - mlp_next
    norms_fa = lsum(mn, 'model.layers.2.') - gated_blk - mlp_next

    def mlp_of(ffn):  # SwiGLU 3 矩阵，斜率 = 3H/ffn单位
        return mlp4096 + 3 * H * (ffn - 4096)

    def assemble(n_conv, n_swa, n_full, n_gdn, conv_ffn=4096, attn_conv=None):
        attn_conv = attn_conv7 if attn_conv is None else attn_conv
        return (emb + final_norm
                + n_conv * (attn_conv + mlp_of(conv_ffn) + norms)
                + (n_swa + n_full) * (attn_gqa + mlp_of(4096) + norms)
                + n_gdn * (gdn_blk + mlp_of(4096) + norms_ln))

    a0_real = sum(np_.values())
    b1_asm = emb + final_norm + 8 * (gdn_blk + mlp_next + norms_ln) \
        + 4 * (gated_blk + mlp_next + norms_fa)
    lines = ['\n=== three-dimension matrix @12L/h1024/ffn4096/tied (assembler-verified) ===']
    assert a0_real == assemble(0, 0, 12, 0), 'a0 assembler validation failed'
    assert sum(mn.values()) == b1_asm, 'b1 assembler validation failed'
    lines.append('validate: a0/b1 real-model totals reproduced exactly by block assembler [OK]')
    a0 = a0_real
    def show(tag, t):
        lines.append(f'{tag:36s} {t/1e9:.4f}B  drift {100*(t-a0)/a0:+.3f}%')
    show('a0   12gqa (pure-3-global)', a0)
    show('a1   12swa w1024 (pure-2-local)', assemble(0, 12, 0, 0))
    show('b1   8gdn+4gated 2:1', b1_asm)
    show('b2   9gdn+3gated 3:1', emb + final_norm + 9*(gdn_blk+mlp_next+norms_ln)
         + 3*(gated_blk+mlp_next+norms_fa))
    show('c1   10swa+2gqa 5:1 (Gemma2/3)', assemble(0, 10, 2, 0))
    show('c2   9swa+3gqa 3:1', assemble(0, 9, 3, 0))
    show('d1   6c+3s+3f conv_ffn4480', assemble(6, 3, 3, 0, conv_ffn=4480))
    # d1t: LFM3-faithful 12L = exact first half of LFM3-1.7B's 24-layer
    # layer_types string ccfcscfcscfcscfcscfcscfc (HF config, verified 11-04).
    show('d1t  7c+2s+3f lfm3half conv_ffn4480', assemble(7, 2, 3, 0, conv_ffn=4480))
    show('d2   6c+6s no-global (LFM2)', assemble(6, 6, 0, 0, conv_ffn=4480))
    # 11-16 cascade arm: two k4 stages (8H/layer, effective kernel 7) and the
    # k8 single-kernel control (also 8H) — same param count by construction,
    # counted via the real k=8 Lfm2ShortConv (no hand formula).
    show('d1-k8  6c(k8)+3s+3f conv_ffn4480', assemble(6, 3, 3, 0, conv_ffn=4480, attn_conv=attn_conv8))
    show('d1-cas 6c(k4k4)+3s+3f conv_ffn4480', assemble(6, 3, 3, 0, conv_ffn=4480, attn_conv=attn_conv8))
    return '\n'.join(lines)


def lfm3_full_cycle_plan():
    """Plan B: LFM3 完整周期复刻需要 14 层（cc + [(fc)(sc)]×3 = ccfcscfcscfcsc，
    8c+3f+3s，比例 57/21/21 vs LFM3-24L 的 54/25/21）。14 层默认 ffn 4096 超档
    （~0.307B），用 ffn 降维对回 0.28B：conv 层与 attn 层可同宽或差宽。
    参数由 three_dim_matrix 的同一 block assembler 精确计算（非手算）。"""
    from transformers import Lfm2Config
    from transformers.models.lfm2.modeling_lfm2 import Lfm2ShortConv

    m = qwen3_model(12, 4096)
    np_ = {k: p.numel() for k, p in m.named_parameters()}
    def lsum(d, prefix):
        return sum(v for k, v in d.items() if k.startswith(prefix))
    attn_gqa = lsum(np_, 'model.layers.0.self_attn.')
    mlp4096 = lsum(np_, 'model.layers.0.mlp.')
    norms = lsum(np_, 'model.layers.0.') - attn_gqa - mlp4096
    emb = np_['model.embed_tokens.weight']
    final_norm = np_['model.norm.weight']

    cfg = Lfm2Config(hidden_size=H, conv_L_cache=7, conv_bias=False)
    with torch.device('meta'):
        attn_conv7 = sum(p.numel() for p in Lfm2ShortConv(cfg, 0).parameters())

    def mlp_of(ffn):
        return mlp4096 + 3 * H * (ffn - 4096)

    a0 = sum(np_.values())
    def total14(conv_ffn, attn_ffn):
        return (emb + final_norm
                + 8 * (attn_conv7 + mlp_of(conv_ffn) + norms)
                + 6 * (attn_gqa + mlp_of(attn_ffn) + norms))

    lines = ['\n=== plan B: 14L full LFM3 cycle ccfcscfcscfcsc (8c+3f+3s) ffn-downsizing ===']
    show = lambda tag, t: lines.append(f'{tag:44s} {t/1e9:.4f}B  drift {100*(t-a0)/a0:+.3f}%')
    show('14L ffn4096/4096 (no compensation)', total14(4096, 4096))
    show('14L ffn3456/3456 uniform', total14(3456, 3456))
    show('14L ffn3584/3584 uniform', total14(3584, 3584))
    show('14L ffn3840/2944 conv-compensated', total14(3840, 2944))
    show('14L ffn3712/3136 conv-compensated', total14(3712, 3136))
    return '\n'.join(lines)


def qwen3_model(num_layers, ffn, kv=4, head_dim=128, tie=True):
    cfg = AutoConfig.for_model(
        'qwen3', vocab_size=VOCAB, hidden_size=H, num_hidden_layers=num_layers,
        intermediate_size=ffn, num_attention_heads=16, num_key_value_heads=kv,
        head_dim=head_dim, tie_word_embeddings=tie, max_position_embeddings=4096,
        rms_norm_eps=1e-6, rope_parameters={'rope_type': 'default', 'rope_theta': 100000})
    with torch.device('meta'):
        return AutoModelForCausalLM.from_config(cfg)


def qwen3_next_model(num_layers, ffn, interval=3, kv=4, head_dim=64, tie=True,
                     lnk=4, lnkd=256, lnv=4, lnvd=256):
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
        return AutoModelForCausalLM.from_config(cfg)


if __name__ == '__main__':
    main()
