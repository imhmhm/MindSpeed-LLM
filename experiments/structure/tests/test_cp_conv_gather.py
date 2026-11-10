"""Offline (CPU gloo) exactness test for the CP conv baseline exchange.

Validates _AllGatherSeqForCP (fwd all-gather / bwd reduce-scatter) from
mindspeed_llm.tasks.models.transformer.gated_short_conv_attention against a
single-process full-sequence reference, using the production k7 causal
depthwise conv math. 4 gloo ranks via torch.multiprocessing — no NPU, no
model init, only the exchange layer + conv math.

T-CP2 (offline half). The end-to-end gate is T-CP1: cp4 vs dp4 loss
alignment on NPU (same-protocol A/B, iter1 diff + tail-segment noise band).

Contract pinned here:
  fwd  : all_gather into rank-ordered concat == contiguous full sequence
  bwd  : per-rank zero-padded shard grads summed via reduce_scatter ==
         the full-sequence autograd grad restricted to the local shard
Run: PYTHONPATH=<repo> python experiments/structure/tests/test_cp_conv_gather.py
"""
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 4
K = 7      # --conv-kernel-size
H = 32     # hidden (small for CPU)
S_PER = 64  # tokens per rank; global S = 256
B = 2
ATOL = 1e-5


def causal_depthwise(x_bsh, weight):
    """[B, S, H] -> [B, S, H]; mirrors nn.Conv1d(groups=H, padding=K-1)[..., :S]."""
    bx = x_bsh.transpose(1, 2)                                  # [B, H, S]
    out = torch.nn.functional.conv1d(bx, weight, padding=K - 1, groups=H)[..., : x_bsh.shape[1]]
    return out.transpose(1, 2)


def worker(rank, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)

    # Route the exchange layer's CP group at the test world group.
    import megatron.core.parallel_state as ps
    ps.get_context_parallel_group = lambda: dist.group.WORLD
    from mindspeed_llm.tasks.models.transformer.gated_short_conv_attention import _AllGatherSeqForCP

    torch.manual_seed(1234)  # identical on every rank
    global_x = torch.randn(WORLD * S_PER, B, H)                  # [S, B, H] (megatron layout)
    weight = torch.randn(H, 1, K)                                # depthwise

    # Reference: single-process full-sequence forward/backward.
    ref_x = global_x.clone().requires_grad_(True)
    y_ref = causal_depthwise(ref_x.transpose(0, 1), weight)      # [B, S, H]
    y_ref.sum().backward()
    ref_grad = ref_x.grad[rank * S_PER:(rank + 1) * S_PER]       # [S_per, B, H]

    # CP baseline path: contiguous shard -> all-gather -> conv -> local slice
    # (same layout discipline as CustomGatedShortConvAttention.forward).
    local = global_x[rank * S_PER:(rank + 1) * S_PER].contiguous().requires_grad_(True)
    full = _AllGatherSeqForCP.apply(local)                       # [S, B, H]
    assert torch.equal(full, global_x), f"rank{rank}: fwd gather != full sequence"
    y = causal_depthwise(full.transpose(0, 1), weight)[:, rank * S_PER:(rank + 1) * S_PER]
    y.sum().backward()
    assert torch.allclose(local.grad, ref_grad, atol=ATOL), (
        f"rank{rank}: bwd grad mismatch, max|d|={(local.grad - ref_grad).abs().max().item():.3e}"
    )

    # Aggregated loss check: per-rank shard losses must sum to the global loss.
    shard_loss_sum = y.sum()
    tot = shard_loss_sum.clone()
    dist.all_reduce(tot)
    assert torch.allclose(tot, y_ref.sum(), atol=ATOL), f"rank{rank}: loss sums diverge"

    if rank == 0:
        print(f"T-CP2-offline PASS: fwd bitwise, bwd max|d|<= {ATOL}, loss sum aligned (WORLD={WORLD}, K={K})",
              flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    port = sys.argv[1] if len(sys.argv) > 1 else "29711"
    mp.spawn(worker, args=(port,), nprocs=WORLD, join=True)
