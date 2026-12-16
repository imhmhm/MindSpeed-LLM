"""Differentiable band + far attention. One native causal GQA for the long-range portion."""

from functools import partial

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def near_group(q, k, v, r, projection, sink, starts, group_offset, width):
    groups, tile, heads, hd = q.shape
    # Shared lag table for every equal-sized query tile. Left-edge invalid keys are masked.
    qi = torch.arange(tile, device=q.device)
    ki = torch.arange(width + tile - 1, device=q.device)
    lag = qi[:, None] + width - 1 - ki
    bases = (torch.arange(groups, device=q.device) + group_offset) * tile
    key_ix = bases[:, None] + ki - width + 1
    kk = k[key_ix.clamp(0, len(k) - 1)].repeat_interleave(heads // k.shape[1], dim=2).transpose(1, 2)
    vv = v[key_ix.clamp(0, len(v) - 1)].repeat_interleave(heads // v.shape[1], dim=2).transpose(1, 2)
    logits = (q.transpose(1, 2) @ kk.transpose(2, 3)).float() * hd**-0.5
    table = F.linear(r.float(), projection.float()).transpose(1, 2)
    index = lag.clamp(0, width - 1).expand(groups, heads, -1, -1)
    logits = logits + table.gather(-1, index)
    valid = (lag >= 0) & (lag < width) & (key_ix[:, None, :] >= starts[:, :, None])
    logits = logits.masked_fill(~valid[:, None, :, :], float("-inf"))
    scores = torch.cat((logits, sink.transpose(1, 2).unsqueeze(-1).float()), dim=-1)
    logz = scores.logsumexp(-1)
    weights = (logits - logz.unsqueeze(-1)).exp().to(vv.dtype)
    out = (weights @ vv).transpose(1, 2)
    return out.reshape(-1, heads, hd), logz.transpose(1, 2).reshape(-1, heads)


def far_group(q, k, v, ends):
    # Add a zero-logit sentinel key/value per document. Its extra value coordinate
    # returns S/(1+Z_far) through the same autograd-supported fused attention.
    heads = q.shape[1]
    dim = q.shape[-1]
    if q.device.type == "npu":
        import torch_npu

        mask = torch.ones((2048, 2048), dtype=torch.bool, device=q.device).triu(1)
        return torch_npu.npu_fusion_attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            heads,
            "TND",
            atten_mask=mask,
            scale=(dim - 16) ** -0.5,
            keep_prob=1.0,
            pre_tockens=2147483647,
            next_tockens=0,
            sparse_mode=4,
            actual_seq_qlen=ends,
            actual_seq_kvlen=ends,
        )[0]
    rows = []
    left = 0
    for right in ends:
        qq = q[left:right].transpose(0, 1)
        kk = k[left:right].repeat_interleave(heads // k.shape[1], dim=1).transpose(0, 1)
        vv = v[left:right].repeat_interleave(heads // v.shape[1], dim=1).transpose(0, 1)
        scores = (qq @ kk.transpose(1, 2)).float() * (dim - 16) ** -0.5
        mask = torch.ones_like(scores[0], dtype=torch.bool).triu(1)
        rows.append(
            (scores.masked_fill(mask, float("-inf")).softmax(-1).to(vv.dtype) @ vv).transpose(0, 1)
        )
        left = right
    return torch.cat(rows)


def split_attention(
    q, k, v, r, projection, sinks, doc_start, doc_end, is_sliding, window, extent, use_fast_kernels=True
):
    width = min(window, extent) if is_sliding else extent
    tile = 128
    group_size = 8
    n = len(q)
    padding = (-n) % tile

    def tiles(x):
        if padding:
            x = torch.cat((x, x[-1:].expand(padding, *x.shape[1:])))
        return x.reshape(-1, tile, *x.shape[1:])

    qq, rr, ss, starts = map(tiles, (q, r, sinks, doc_start))
    outputs = []
    normalizers = []
    for g in range(0, len(qq), group_size):
        part = slice(g, g + group_size)
        fn = partial(near_group, group_offset=g, width=width)
        args = (qq[part], k, v, rr[part], projection, ss[part], starts[part])
        out, logz = checkpoint(fn, *args, use_reentrant=False) if torch.is_grad_enabled() else fn(*args)
        outputs.append(out)
        normalizers.append(logz)
    near = torch.cat(outputs)[:n]
    if is_sliding:
        if window > extent:
            raise ValueError("Published SWE recipe requires sliding window <= relative extent")
        return near
    boundaries = doc_end.unique_consecutive().tolist()
    left = 0
    take = []
    prefix = []
    ends = []
    cursor = 0
    for right in boundaries:
        length = right - left - width
        if length > 0:
            take.append(torch.arange(left + width, right, device=q.device))
            prefix.append(torch.arange(left, left + length, device=q.device))
            cursor += length + 1
            ends.append(cursor)
        left = right
    if not take:
        return near
    ix = torch.cat(take)
    ik = torch.cat(prefix)
    # A leading dummy on Q aligns row t with sentinel and real K[0:t+1].
    sentinels = [0] + ends[:-1]
    keep = torch.ones(cursor, dtype=torch.bool, device=q.device)
    keep[sentinels] = False
    valid_ix = keep.nonzero().flatten()

    def padded(x, selected):
        slab = x.new_zeros(cursor, x.shape[1], x.shape[-1] + 16)
        return slab.index_copy(0, valid_ix, F.pad(x[selected], (0, 16)))

    qf, kf, vf = padded(q, ix), padded(k, ik), padded(v, ik)
    sentinel_scale = 64.0
    vf[sentinels, :, q.shape[-1]] = sentinel_scale
    f = far_group(qf, kf, vf, tuple(ends))[valid_ix]
    inv = f[:, :, q.shape[-1]].float() / sentinel_scale
    local_logz = torch.cat(normalizers)[:n][ix]
    near_weight = (local_logz + inv.clamp_min(1e-30).log()).sigmoid().unsqueeze(-1)
    numerator = near[ix].float() * near_weight + f[:, :, : q.shape[-1]].float() * (1.0 - near_weight)
    denominator = 1.0 - (1.0 - near_weight) * inv.unsqueeze(-1)
    return near.index_copy(0, ix, (numerator / denominator).to(q.dtype))
