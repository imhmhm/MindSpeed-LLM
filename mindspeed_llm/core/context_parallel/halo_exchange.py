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
"""
import torch
import torch.distributed


class HaloPrefixCat(torch.autograd.Function):
    """Prepend the left neighbor's last `halo_len` rows (see module docstring)."""

    @staticmethod
    def forward(ctx, x_local, halo_len, group):
        ctx.group = group
        ctx.halo_len = halo_len
        rank = torch.distributed.get_rank(group)
        size = torch.distributed.get_world_size(group)
        ctx.rank, ctx.size = rank, size

        if rank < size - 1:
            torch.distributed.send(x_local[-halo_len:].contiguous(), rank + 1, group=group)
        if rank > 0:
            halo = torch.empty(halo_len, *x_local.shape[1:], dtype=x_local.dtype, device=x_local.device)
            torch.distributed.recv(halo, rank - 1, group=group)
            return torch.cat([halo, x_local])
        return x_local

    @staticmethod
    def backward(ctx, grad_out):
        halo_len, rank, size, group = ctx.halo_len, ctx.rank, ctx.size, ctx.group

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
