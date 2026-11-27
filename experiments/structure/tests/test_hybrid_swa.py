# -*- coding: utf-8 -*-
"""Admission tests for --hybrid-layer-pattern per-layer sliding window.

Kernel semantics established empirically on 910B (S=4096, GQA 16:4 @128, bf16,
manual fp32 references):
  - sparse_mode=0 + explicit causal bool mask == full causal (noise floor)
  - sparse_mode=0 + explicit BAND bool mask (visible = causal AND i-j<W)
    == exact sliding window (noise floor)
  - sparse_mode=4 + pre=W/next=0 + COMPRESSED 2048 mask == exact sliding
    window — the production route (11x faster than the explicit band mask at
    32K/W=256: the kernel skips blocks analytically, O(S*W) vs O(S^2)). The
    compressed mask's CONTENT is a format ticket only; the window comes from
    the pre/next band params.
  - sparse_mode=2 + compressed mask == full causal ('f'-layer route; pre/next
    are inert under sm2).
  - sparse_mode=4 + explicit mask at S=4096 RAISES (kernel tiling limit).
  - sparse_mode=4 + mask=None silently computes FULL BIDIRECTIONAL attention
    (future-token leak; the bug that invalidated the s1-v1 a1_swa run).

  T1  kernel semantics : pin ALL of the above — a CANN upgrade that changes
                         sm4 band semantics must trip these asserts.
  T2  real forward path : CustomDotProductAttentionImpl.forward with seeded
                         global args + spy FA wrapper — 's' layers must feed
                         (sm=4, pre=W, next=0) + compressed mask; 'f' layers
                         (sm=2, pre=65536); a legacy layer inside a hybrid
                         stack must get its causal contract re-pinned (an
                         earlier 's' layer mutated the process-global args);
                         legacy no-pattern runs untouched.
  T3  pattern wiring   : --hybrid-layer-pattern index -> per-layer attr.

Run on NPU:  python experiments/structure/tests/test_hybrid_swa.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root

import torch
import torch_npu  # noqa: F401

import megatron.training.global_vars as _gv
from types import SimpleNamespace


def set_global_args(args):
    _gv._GLOBAL_ARGS = args


S, B, H, HKV, D, W = 4096, 1, 16, 4, 128, 1024  # production shapes of s1-v2 c-group
DT = torch.bfloat16


def make_qkv(seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = (0.1 * torch.randn(S, B, H, D, generator=g)).to("npu").to(DT)
    k = (0.1 * torch.randn(S, B, HKV, D, generator=g)).to("npu").to(DT)
    v = (0.1 * torch.randn(S, B, HKV, D, generator=g)).to("npu").to(DT)
    return q, k, v


def causal_mask(device):
    i = torch.arange(S, device=device).unsqueeze(-1)
    j = torch.arange(S, device=device).unsqueeze(0)
    return i < j  # True = masked out


def manual_ref(q, k, v, window=None):
    """[S,B,H,D] GQA attention, fp32 reference. window=None -> full causal."""
    qf = q.float().permute(1, 2, 0, 3)
    kf = k.float().permute(1, 2, 0, 3).repeat_interleave(H // HKV, 1)
    vf = v.float().permute(1, 2, 0, 3).repeat_interleave(H // HKV, 1)
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * (D ** -0.5)
    i = torch.arange(S, device=q.device).unsqueeze(-1)
    j = torch.arange(S, device=q.device).unsqueeze(0)
    visible = i >= j
    if window is not None:
        visible = visible & (i - j < window)
    out = torch.softmax(scores.masked_fill(~visible, float("-inf")), -1) @ vf
    return out.permute(2, 0, 1, 3)  # [S,B,H,D]


NOISE = 2e-3  # bf16 kernel noise floor (measured 6.2e-4 on causal baseline)
BWD_NOISE = 2e-2  # bf16 kernel backward noise floor (measured on T1b/T1c first run)


def compressed_mask(device):
    """The 2048x2048 compressed causal triangle (True above diagonal = masked)."""
    return torch.triu(torch.ones(2048, 2048, device=device, dtype=torch.bool), 1)


def t1_kernel_semantics(device):
    q, k, v = make_qkv()
    sbh = lambda t: t.reshape(S, B, -1)
    cm = causal_mask(device)
    i = torch.arange(S, device=device).unsqueeze(-1)
    j = torch.arange(S, device=device).unsqueeze(0)
    band = cm | (i - j >= W)  # True = masked out
    comp = compressed_mask(device)

    def fa(mask, pre, sm):
        return torch_npu.npu_fusion_attention(
            sbh(q), sbh(k), sbh(v), H, "SBH", pse=None, padding_mask=None, atten_mask=mask,
            actual_seq_qlen=None, actual_seq_kvlen=None, scale=D ** -0.5,
            pre_tockens=pre, next_tockens=0, keep_prob=1.0, inner_precise=0, sparse_mode=sm,
        )[0].reshape(S, B, H, D)

    # (i) causal + sm0 == full causal
    assert torch.allclose(fa(cm, S, 0).float(), manual_ref(q, k, v), atol=NOISE), "T1 causal+sm0 broken"
    # (ii) band + sm0 == exact window (reference route for the checks below)
    assert torch.allclose(fa(band, S, 0).float(), manual_ref(q, k, v, window=W), atol=NOISE), \
        "T1 band+sm0 != exact sliding window"
    # (iii) PRODUCTION 's' route: sm4 + compressed + pre=W == exact window
    assert torch.allclose(fa(comp, W, 4).float(), manual_ref(q, k, v, window=W), atol=NOISE), \
        "T1 sm4+compressed+pre=W != exact sliding window (sm4 band semantics changed — re-check kernel!)"
    # (iv) PRODUCTION 'f' route: sm2 + compressed == full causal
    assert torch.allclose(fa(comp, 65536, 2).float(), manual_ref(q, k, v), atol=NOISE), \
        "T1 sm2+compressed != full causal"
    # (v) the sm4 window comes from pre, NEVER the compressed triangle content:
    #     pre=65536 (band = causal) with the SAME triangle must be full causal
    assert torch.allclose(fa(comp, 65536, 4).float(), manual_ref(q, k, v), atol=NOISE), \
        "T1 sm4+compressed+pre=65536 != full causal (sm4 started consuming the triangle?)"
    # (vi) sm4 + explicit mask raises at S=4096 (kernel tiling limit)
    try:
        fa(cm, W, 4)
        raise SystemExit("T1 FAIL: sm4 + explicit mask did not raise at S=4096")
    except RuntimeError:
        pass
    # (vii) sm4 + mask=None == FULL BIDIRECTIONAL (the leak)
    o = fa(None, W, 4)
    qf = q.float().permute(1, 2, 0, 3)
    kf = k.float().permute(1, 2, 0, 3).repeat_interleave(H // HKV, 1)
    vf = v.float().permute(1, 2, 0, 3).repeat_interleave(H // HKV, 1)
    bidir = torch.softmax(torch.matmul(qf, kf.transpose(-1, -2)) * D ** -0.5, -1) @ vf
    assert torch.allclose(o.float(), bidir.permute(2, 0, 1, 3), atol=NOISE), \
        "T1 sm4+mask=None is no longer full-bidirectional (re-check kernel!)"
    print("T1 kernel semantics PASS (sm0 exact; sm4+compressed=band window; sm2+compressed=causal; sm4 traps pinned)")


def t2_forward_branch(device):
    from mindspeed_llm.core.transformer.custom_dot_product_attention import (
        CustomDotProductAttentionImpl,
    )

    q, k, v = make_qkv(seed=11)
    cm = causal_mask(device)
    comp = compressed_mask(device)
    ref_full = manual_ref(q, k, v)
    ref_win = manual_ref(q, k, v, window=W)

    args = SimpleNamespace(
        sliding_window=None, shape_order="SBH", mtp_num_layers=None,
        use_kv_cache=False, use_sparse_flash_attn=False, context_parallel_size=1,
        mla_fa_divide_qk=False, sparse_mode=0, pre_tockens=2147483647, next_tockens=0,
        use_flash_attn=True, micro_batch_size=B,
    )
    set_global_args(args)

    core = object.__new__(CustomDotProductAttentionImpl)
    core.num_attention_heads_per_partition = H
    core.num_query_groups_per_partition = H  # GQA expansion handled before forward
    core.layer_number = 1
    core.alibi = None
    core.scale = D ** -0.5
    core.hidden_size_per_attention_head = D
    core.attention_dropout = SimpleNamespace(p=0.0)
    core.mtp_idx = 0

    real_fa = torch_npu.npu_fusion_attention
    captured = {}

    def spy_fa(query, key, value, n_head, order, **kw):
        captured["pre_tockens"] = kw["pre_tockens"]
        captured["next_tockens"] = kw["next_tockens"]
        captured["sparse_mode"] = kw["sparse_mode"]
        return real_fa(query, key, value, n_head, order, **kw)

    torch_npu.npu_fusion_attention = spy_fa
    try:
        # (a) legacy a0: no pattern attr, no global window -> globals untouched,
        #     causal mask as passed, full-causal output
        core.attention_mask = None
        out = core.forward(q, k, v, attention_mask=cm).reshape(S, B, H, D).float()
        assert captured["sparse_mode"] == 0 and captured["pre_tockens"] == 2147483647, \
            f"(a) legacy defaults changed: {captured}"
        assert torch.allclose(out, ref_full, atol=NOISE), "(a) not full causal"

        # (b) legacy a1 (global window, no pattern): parametric sm4 band route —
        #     (sm=4, pre=W, next=0) + compressed mask, exact windowed causal
        args.sliding_window = W
        core.attention_mask = None
        out = core.forward(q, k, v, attention_mask=cm).reshape(S, B, H, D).float()
        assert (captured["sparse_mode"], captured["pre_tockens"], captured["next_tockens"]) == (4, W, 0), \
            f"(b) windowed layer must run (sm=4, pre=W, next=0): {captured}"
        assert torch.allclose(out, ref_win, atol=NOISE), "(b) not exact windowed causal"

        # (c) hybrid 's' layer: per-layer attr drives the same parametric route
        core.hybrid_sliding_window = W
        core.attention_mask = None
        out_s = core.forward(q, k, v, attention_mask=cm).reshape(S, B, H, D).float()
        assert (captured["sparse_mode"], captured["pre_tockens"], captured["next_tockens"]) == (4, W, 0), \
            f"(c) 's' layer override failed: {captured}"
        assert torch.allclose(out_s, ref_win, atol=NOISE), "(c) not exact windowed causal"

        # (d) hybrid 'f' layer right after (c): legacy sm2 + compressed causal —
        #     full causal even though (c) left the process-global args at sm4/pre=W
        core.hybrid_sliding_window = None
        core.attention_mask = comp
        out_f = core.forward(q, k, v, attention_mask=comp).reshape(S, B, H, D).float()
        assert (captured["sparse_mode"], captured["pre_tockens"], captured["next_tockens"]) == (2, 65536, 0), \
            f"(d) 'f' layer must run (sm=2, pre=65536, next=0): {captured}"
        assert torch.allclose(out_f, ref_full, atol=NOISE), "(d) 'f' layer not full-causal"

        # (e) legacy attention layer INSIDE a hybrid stack: no per-layer window
        #     attr, and an earlier 's' layer left the process globals at
        #     sm=4/pre=W — forward must re-pin the causal contract (sm=2,
        #     pre=65536) instead of silently windowing this layer.
        del core.hybrid_sliding_window  # sentinel-absent again = legacy layer
        args.sliding_window = None      # window comes only from the pattern
        args.hybrid_layer_pattern = "ccfcscfcscfcsc"
        args.sparse_mode, args.pre_tockens, args.next_tockens = 4, W, 0  # as (c) left them
        core.attention_mask = None
        out_e = core.forward(q, k, v, attention_mask=comp).reshape(S, B, H, D).float()
        assert (captured["sparse_mode"], captured["pre_tockens"], captured["next_tockens"]) == (2, 65536, 0), \
            f"(e) legacy-in-hybrid must be re-pinned to (sm=2, pre=65536, next=0): {captured}"
        assert torch.allclose(out_e, ref_full, atol=NOISE), "(e) not full causal"
    finally:
        torch_npu.npu_fusion_attention = real_fa
        args.sliding_window = None
        args.hybrid_layer_pattern = None
    print("T2 forward branch PASS (legacy untouched / sm4 band / 's' override / 'f' sm2 / legacy-in-hybrid re-pinned)")


def t3_pattern_wiring():
    """_apply_hybrid_layer_pattern maps pattern index -> per-layer attr."""
    from mindspeed_llm.core.transformer.transformer_block import _apply_hybrid_layer_pattern

    def build(idx):
        core = SimpleNamespace(layer_number=idx)
        return SimpleNamespace(self_attention=SimpleNamespace(core_attention=core)), core

    for pattern, expect_full in [("sssssfsssssf", {5, 11}),    # c1: [s x5, f] x2
                                 ("sssfsssfsssf", {3, 7, 11})]:  # c2: [s,s,s,f] x2 + s,s,s,f
        set_global_args(SimpleNamespace(hybrid_layer_pattern=pattern, sliding_window=1024))
        windows = []
        for idx in range(1, len(pattern) + 1):
            layer, core = build(idx)
            _apply_hybrid_layer_pattern(layer, idx)
            windows.append(getattr(core, "hybrid_sliding_window", "unset"))
        assert windows == [None if (i in expect_full) else 1024 for i in range(len(pattern))], \
            f"pattern {pattern} wired wrong: {windows}"
        print(f"T3 wiring PASS ({pattern}; full at {sorted(expect_full)})")

    # no pattern -> untouched (legacy)
    set_global_args(SimpleNamespace(hybrid_layer_pattern=None, sliding_window=None))
    layer, core = build(1)
    _apply_hybrid_layer_pattern(layer, 1)
    assert not hasattr(core, "hybrid_sliding_window"), "no-pattern run must not touch layers"
    # GDN-like layer (no dot-product core) -> untouched even under pattern
    set_global_args(SimpleNamespace(hybrid_layer_pattern="sssssfsssssf", sliding_window=1024))
    _apply_hybrid_layer_pattern(SimpleNamespace(self_attention=SimpleNamespace()), 1)  # must not raise
    print("T3 wiring PASS (legacy untouched / non-dot-product layer untouched)")


def t1b_kernel_backward(device):
    """Kernel BACKWARD under the production 's' route (sm4 + compressed +
    pre=W, GQA SBH flat): dq/dk/dv vs the differentiable fp32 manual_ref.

    dk/dv are the halo-path tensors (their grads are what HaloPrefixCat
    ships across ranks), so this pins the kernel half of the CP halo
    backward before the exchange shifts it. Grad-linearity makes the
    dropped-dummy-row contributions exactly zero, which t1c exercises.

    Tolerance is RELATIVE to the sm0+explicit-band backward noise floor
    (same route pairing as T1): a broken sm4 band backward is structural
    and lands far above the baseline; bf16 accumulation noise lands at it.
    """
    q, k, v = make_qkv()
    comp = compressed_mask(device)
    cm = causal_mask(device)
    i = torch.arange(S, device=device).unsqueeze(-1)
    j = torch.arange(S, device=device).unsqueeze(0)
    band = cm | (i - j >= W)
    sbh = lambda t: t.reshape(S, B, -1)

    def fa_bwd(mask, pre, sm):
        qf = sbh(q).detach().requires_grad_(True)
        kf = sbh(k).detach().requires_grad_(True)
        vf = sbh(v).detach().requires_grad_(True)
        out = torch_npu.npu_fusion_attention(
            qf, kf, vf, H, "SBH", pse=None, padding_mask=None, atten_mask=mask,
            actual_seq_qlen=None, actual_seq_kvlen=None, scale=D ** -0.5,
            pre_tockens=pre, next_tockens=0, keep_prob=1.0, inner_precise=0, sparse_mode=sm,
        )[0]
        out.sum().backward()
        return qf.grad, kf.grad, vf.grad

    qr = q.float().detach().requires_grad_(True)
    kr = k.float().detach().requires_grad_(True)
    vr = v.float().detach().requires_grad_(True)
    manual_ref(qr, kr, vr, window=W).sum().backward()
    ref = (qr.grad.reshape(S, B, -1), kr.grad.reshape(S, B, -1), vr.grad.reshape(S, B, -1))

    base = fa_bwd(band, S, 0)          # trusted route (T1's reference route)
    prod = fa_bwd(comp, W, 4)          # production 's' route
    report = []
    for name, b, p, want in zip(("dq", "dk", "dv"), base, prod, ref):
        db = (b.float() - want).abs().max().item()
        dp = (p.float() - want).abs().max().item()
        report.append((name, db, dp))
        assert dp <= max(3.0 * db, 5e-3), (
            f"T1b {name}: sm4 band backward off the sm0 noise floor "
            f"(sm4 max|d|={dp:.3e} vs sm0 baseline {db:.3e}) — re-check kernel!"
        )
    print("T1b kernel backward PASS (max|d| sm0-baseline vs sm4-route: " +
          ", ".join(f"{n} {db:.1e}/{dp:.1e}" for n, db, dp in report) + ")")


def t1c_halo_frame_kernel(device):
    """The full _swa_halo_forward composition on the REAL kernel, one process:
    simulate rank 1 of 2 (s=2048 rows, W=1024 halo of dummy q rows). The
    banded frame's outputs AND dq/dk/dv must equal the full-sequence
    reference sliced to the shard — including that the dummy rows' zero
    upstream grad contributes exactly nothing to dk/dv (grad linearity).
    """
    s = S // 2
    assert W < s, "halo frame needs W < shard"
    q, k, v = make_qkv()
    comp = compressed_mask(device)
    sbh = lambda t: t.reshape(S, B, -1)

    q_l = sbh(q)[s:].detach().requires_grad_(True)          # shard rows [s, S)
    k_l = sbh(k)[s:].detach().requires_grad_(True)
    v_l = sbh(v)[s:].detach().requires_grad_(True)
    halo_k = sbh(k)[s - W:s].detach()                       # left neighbor's tail
    halo_v = sbh(v)[s - W:s].detach()
    dummy = torch.zeros_like(sbh(q)[:W])
    q_eff = torch.cat([dummy, q_l])
    k_eff = torch.cat([halo_k, k_l])
    v_eff = torch.cat([halo_v, v_l])
    out = torch_npu.npu_fusion_attention(
        q_eff, k_eff, v_eff, H, "SBH", pse=None, padding_mask=None, atten_mask=comp,
        actual_seq_qlen=None, actual_seq_kvlen=None, scale=D ** -0.5,
        pre_tockens=W, next_tockens=0, keep_prob=1.0, inner_precise=0, sparse_mode=4,
    )[0]
    out = out[W:]                                           # drop the dummy rows
    assert torch.allclose(out.float(), manual_ref(q, k, v, window=W)[s:].reshape(S - s, B, -1), atol=NOISE), \
        "T1c halo-frame kernel output != full-sequence reference shard"

    out.sum().backward()
    qr = q.float().detach().requires_grad_(True)
    kr = k.float().detach().requires_grad_(True)
    vr = v.float().detach().requires_grad_(True)
    manual_ref(qr, kr, vr, window=W).sum().backward()
    for name, got, want in (("dq", q_l.grad, qr.grad[s:].reshape(s, B, -1)),
                            ("dk", k_l.grad, kr.grad[s:].reshape(s, B, -1)),
                            ("dv", v_l.grad, vr.grad[s:].reshape(s, B, -1))):
        d = (got.float() - want).abs().max().item()
        assert torch.allclose(got.float(), want, atol=BWD_NOISE), \
            f"T1c {name} mismatch: max|d|={d:.3e} (halo-frame kernel backward != reference shard grad)"
    print("T1c halo-frame kernel PASS (output + dq/dk/dv == full-sequence reference shard; "
          f"dv shard floor recorded vs T1b's full-seq 6.5e-2, both bf16 accumulation)")


if __name__ == "__main__":
    device = "npu"
    torch.npu.set_device(0)
    t1_kernel_semantics(device)
    t1b_kernel_backward(device)
    t1c_halo_frame_kernel(device)
    t2_forward_branch(device)
    t3_pattern_wiring()
    print("ALL PASS")
