# Copyright (c) 2026, Huawei Technologies Co., Ltd.  All rights reserved.

"""Halo exchange for causally-banded CP operators (short conv / SWA).

A rank computing rows [r*S/cp, (r+1)*S/cp) of a causal band operator with
radius R only depends on input tokens [start-R, end). Instead of restoring
the full sequence (all-gather baseline, _AllGatherSeqForCP), each rank
fetches just the left neighbor's last R tokens ("halo") and prepends them:

    x_eff = cat([left_tail_R, x_local])            # [R + s_local, ...]

The operator then runs on the concatenated tensor exactly as it would on
the full sequence (attention zero-pads R dummy query rows and drops their
outputs), which makes the scheme exact, not approximate: every output row's
window is fully contained. Band radius must be smaller than the shard
(asserted by callers).

Communication (per call, per tensor):
  fwd: send my tail R rows to the right neighbor, recv the left neighbor's
       tail — a single-direction shift, deadlock-free.
  bwd: the halo rows' grads belong to the left neighbor's tail: send them
       left; recv the right neighbor's grad for MY tail and add it in
       (reverse shift). Cost is the p2p latency floor (~0.6ms measured),
       independent of shard size.

HALO_COMM_MODE=ag swaps both shifts for an all-gather of every rank's
tail-slab (only the left neighbor's slice is consumed; rank 0's slab is
dead weight it never reads). Bitwise-identical data flows either way, but
the collective rides HCCL's device-side ring: ~145us vs ~360us per call on
910B x4 — see structure/docs/halo_overlap_survey.md. Default stays "p2p".
"""
import os

import torch
import torch.distributed

_COMM_MODE = None


def _comm_mode():
    global _COMM_MODE
    if _COMM_MODE is None:
        _COMM_MODE = os.environ.get("HALO_COMM_MODE", "p2p")
        assert _COMM_MODE in ("p2p", "ag"), \
            f"HALO_COMM_MODE must be p2p or ag, got {_COMM_MODE!r}"
    return _COMM_MODE


class HaloPrefixCat(torch.autograd.Function):
    """Prepend the left neighbor's last `halo_len` rows (see module docstring)."""

    @staticmethod
    def forward(ctx, x_local, halo_len, group):
        ctx.group = group
        ctx.halo_len = halo_len
        rank = torch.distributed.get_rank(group)
        size = torch.distributed.get_world_size(group)
        ctx.rank, ctx.size = rank, size

        tail = x_local[-halo_len:]
        if _comm_mode() == "ag":
            gathered = torch.empty(
                size * halo_len, *x_local.shape[1:],
                dtype=x_local.dtype, device=x_local.device)
            torch.distributed.all_gather_into_tensor(
                gathered, tail.contiguous(), group=group)
            if rank > 0:
                halo = gathered[(rank - 1) * halo_len: rank * halo_len]
                return torch.cat([halo, x_local])
            return x_local
        if rank < size - 1:
            torch.distributed.send(tail.contiguous(), rank + 1, group=group)
        if rank > 0:
            halo = torch.empty(halo_len, *x_local.shape[1:], dtype=x_local.dtype, device=x_local.device)
            torch.distributed.recv(halo, rank - 1, group=group)
            return torch.cat([halo, x_local])
        return x_local

    @staticmethod
    def backward(ctx, grad_out):
        halo_len, rank, size, group = ctx.halo_len, ctx.rank, ctx.size, ctx.group

        if _comm_mode() == "ag":
            if rank == 0:
                # No halo was consumed: grad_out maps 1:1 onto x_local rows.
                grad_local = grad_out.clone()
            else:
                grad_local = grad_out[halo_len:].clone()
            # my tail's grad is the right neighbor's head slab: all-gather
            # every rank's grad_out[:R], take slot rank+1. Slot 0 (rank 0's
            # head, which is real local grad there, not halo grad) is sent
            # but never consumed by anyone.
            heads = torch.empty(
                size * halo_len, *grad_out.shape[1:],
                dtype=grad_out.dtype, device=grad_out.device)
            torch.distributed.all_gather_into_tensor(
                heads, grad_out[:halo_len].contiguous(), group=group)
            if rank < size - 1:
                grad_local[-halo_len:] += heads[(rank + 1) * halo_len: (rank + 2) * halo_len]
            return grad_local, None, None

        if rank == 0:
            # No halo was consumed: grad_out maps 1:1 onto x_local rows.
            grad_local = grad_out.clone()
        else:
            grad_local = grad_out[halo_len:].clone()
            torch.distributed.send(grad_out[:halo_len].contiguous(), rank - 1, group=group)
        if rank < size - 1:
            tail_grad = torch.empty(halo_len, *grad_out.shape[1:], dtype=grad_out.dtype, device=grad_out.device)
            torch.distributed.recv(tail_grad, rank + 1, group=group)
            grad_local[-halo_len:] += tail_grad
        return grad_local, None, None
