"""Offline (CPU gloo) exactness tests for the CP halo exchange.

Two contracts against single-process full-sequence references, 4 gloo ranks,
no NPU:

  T-H1  HaloPrefixCat + causal depthwise conv (k7): shard outputs and input
        grads match the full-sequence reference bitwise/1e-5.
  T-H2  HaloPrefixCat + band-attention composition (the SWA path math:
        halo-prepended K/V, R dummy zero query rows, pre=R band, drop the
        first R output rows): matches a torch fp32 full-sequence causal
        windowed-attention reference on every shard row. This pins the
        concat-frame row alignment that would otherwise fail silently.
        Backward: q/k/v shard input grads also match the reference grads —
        pinning the cross-rank K/V path (halo-row grads sent LEFT + right
        neighbor's tail grad accumulated in), not just grad-is-not-None.
        With W < s a key row's grad spans at most two ranks (its own frame
        + the right neighbor's halo frame), so shard grads tiling the
        reference grads is the complete check.

The NPU kernel semantics themselves are pinned by test_hybrid_swa.py T1
(sm4+pre=W == exact window); the end-to-end gates are T-CP1 reruns.
Run: PYTHONPATH=<repo> python experiments/structure/tests/test_cp_halo.py
"""
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 4
K = 7       # conv kernel (halo = K-1)
H = 32
S_PER = 64  # tokens per rank; global S = 256
W = 16      # SWA window (halo); W < S_PER
B = 2
ATOL = 1e-5


def causal_depthwise(x_bsh, weight):
    bx = x_bsh.transpose(1, 2)                                  # [B, H, S]
    out = torch.nn.functional.conv1d(bx, weight, padding=K - 1, groups=H)[..., : x_bsh.shape[1]]
    return out.transpose(1, 2)


def band_attention_ref(q_sbh, k_sbh, v_sbh, heads, window):
    """fp32 causal windowed attention reference. [S,B,h*d] -> [S,B,h*d]."""
    S, Bsz, D = q_sbh.shape
    d = D // heads
    q = q_sbh.view(S, Bsz, heads, d).float()
    k = k_sbh.view(S, Bsz, heads, d).float()
    v = v_sbh.view(S, Bsz, heads, d).float()
    out = torch.empty_like(q)
    for i in range(S):
        lo = max(0, i + 1 - window)
        logits = torch.einsum('bhd,lbhd->bhl', q[i], k[lo:i + 1]) / (d ** 0.5)
        p = torch.softmax(logits, dim=-1)                        # [B, h, L]
        out[i] = torch.einsum('bhl,lbhd->bhd', p, v[lo:i + 1])
    return out.reshape(S, Bsz, D)


def init_worker(rank, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)


def _halo_cls():
    from mindspeed_llm.core.context_parallel.halo_exchange import HaloPrefixCat
    return HaloPrefixCat


def t_h1_conv(rank):
    torch.manual_seed(1234)
    global_x = torch.randn(WORLD * S_PER, B, H)                  # [S, B, H]
    weight = torch.randn(H, 1, K)

    ref_x = global_x.clone().requires_grad_(True)
    y_ref = causal_depthwise(ref_x.transpose(0, 1), weight)
    y_ref.sum().backward()
    ref_out = y_ref[:, rank * S_PER:(rank + 1) * S_PER]
    ref_grad = ref_x.grad[rank * S_PER:(rank + 1) * S_PER]

    # rank0 receives no halo: no prefix to trim (the boundary case the impl
    # must handle too).
    pre = K - 1 if rank > 0 else 0
    local = global_x[rank * S_PER:(rank + 1) * S_PER].contiguous().requires_grad_(True)
    x_eff = _halo_cls().apply(local, K - 1, dist.group.WORLD)   # [K-1+s, B, H] (rank0: [s,...])
    y = causal_depthwise(x_eff.transpose(0, 1), weight)[:, pre:]
    assert torch.allclose(y, ref_out, atol=ATOL), f"H1 rank{rank}: conv output mismatch"
    y.sum().backward()
    assert torch.allclose(local.grad, ref_grad, atol=ATOL), (
        f"H1 rank{rank}: input grad mismatch max|d|={(local.grad - ref_grad).abs().max():.3e}"
    )


def t_h2_swa(rank):
    torch.manual_seed(4321)
    S = WORLD * S_PER
    q = torch.randn(S, B, H)
    k = torch.randn(S, B, H)
    v = torch.randn(S, B, H)

    # Reference with input grads: full-sequence forward + backward. Each
    # rank's shard loss tiles the global loss (disjoint query rows), so the
    # reference shard grad for k/v includes exactly the two contributions the
    # impl must assemble (own frame + right neighbor's halo frame).
    ref_q = q.clone().requires_grad_(True)
    ref_k = k.clone().requires_grad_(True)
    ref_v = v.clone().requires_grad_(True)
    ref = band_attention_ref(ref_q, ref_k, ref_v, heads=4, window=W)
    ref.sum().backward()
    ref_rows = ref.detach()[rank * S_PER:(rank + 1) * S_PER]
    q_ref_g = ref_q.grad[rank * S_PER:(rank + 1) * S_PER]
    k_ref_g = ref_k.grad[rank * S_PER:(rank + 1) * S_PER]
    v_ref_g = ref_v.grad[rank * S_PER:(rank + 1) * S_PER]

    q_l = q[rank * S_PER:(rank + 1) * S_PER].clone().requires_grad_(True)
    k_l = k[rank * S_PER:(rank + 1) * S_PER].clone().requires_grad_(True)
    v_l = v[rank * S_PER:(rank + 1) * S_PER].clone().requires_grad_(True)

    # --- the SWA halo composition (mirrors CPDotProductAttentionImpl halo path)
    pre = W if rank > 0 else 0
    k_eff = _halo_cls().apply(k_l, W, dist.group.WORLD)          # [W+s, B, H] (rank0: [s,...])
    v_eff = _halo_cls().apply(v_l, W, dist.group.WORLD)
    q_pad = torch.cat([torch.zeros(pre, B, H), q_l]) if pre else q_l
    out = band_attention_ref(q_pad, k_eff, v_eff, heads=4, window=W)[pre:]
    assert torch.allclose(out, ref_rows, atol=1e-4), (
        f"H2 rank{rank}: halo attention mismatch max|d|={(out - ref_rows).abs().max():.3e}"
    )
    out.sum().backward()
    # Input grads vs the full-sequence reference: q grads are purely local
    # (dummy rows carry no loss); k/v shard grads must include the halo
    # grads this rank SENT LEFT (rows [0:W] of the frame belong to the left
    # neighbor's tail, so they are absent here by construction) plus the
    # tail grads RECVD from the right neighbor and accumulated in.
    for name, got, want in (("q", q_l.grad, q_ref_g), ("k", k_l.grad, k_ref_g), ("v", v_l.grad, v_ref_g)):
        assert got is not None, f"H2 rank{rank}: {name} grad is None"
        d = (got - want).abs().max()
        assert torch.allclose(got, want, atol=1e-4), (
            f"H2 rank{rank}: {name} input grad mismatch max|d|={d:.3e}"
        )


def worker(rank, port):
    init_worker(rank, port)
    t_h1_conv(rank)
    t_h2_swa(rank)
    if rank == 0:
        print(f"T-H1/T-H2 PASS: halo conv exact (1e-5), halo SWA composition exact (1e-4) "
              f"(WORLD={WORLD}, K={K}, W={W})", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    port = sys.argv[1] if len(sys.argv) > 1 else "29715"
    mp.spawn(worker, args=(port,), nprocs=WORLD, join=True)
