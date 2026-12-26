"""Exact role-weighted normalization across one SWE data-parallel update."""

from collections import deque

import torch
from objective import role_weights, valid_categories


def accumulation_steps(batch, dp, micro, *, mtp=False, rampup=None):
    if micro != 1 or dp < 1 or batch < dp or batch % dp or rampup:
        raise ValueError("SWE needs fixed GBS divisible by DP and micro-batch-size=1")
    if batch != dp and mtp:
        raise ValueError("SWE gradient accumulation needs no MTP (each horizon has a separate mask)")
    return batch // dp


def update_weights(rows, fraction, bos, eos):
    """Use the same row-end, document, and padding masks as a single DP wave."""
    table = torch.tensor(role_weights(fraction), device=rows[0][0].device, dtype=torch.float32)
    return [
        table[valid_categories(ids[0], target[0], cats[0].long(), bos, eos)] for ids, target, cats in rows
    ]


def micro_loss(numerator, global_weight, batch):
    # The schedule divides by the microbatch count and DDP averages across ranks.
    # Undo both once. The old single-wave floor is one weight unit per sequence.
    return numerator * batch / global_weight.clamp_min(float(batch))


class UpdateRows:
    """Buffer just K input rows per DP rank, never K model graphs."""

    def __init__(self):
        self.pending = deque()

    def take(self, iterator, load, count, fraction, bos, eos, group):
        if not self.pending:
            rows = [load(next(iterator)) for _ in range(count)]
            weights = update_weights(rows, fraction, bos, eos)
            total = torch.stack([w.sum() for w in weights]).sum().reshape(1)
            torch.distributed.all_reduce(total, group=group)
            self.pending.extend((row, w, total[0]) for row, w in zip(rows, weights))
            self.owner = (iterator, fraction, count)
        if self.owner[0] is not iterator or self.owner[1:] != (fraction, count):
            raise RuntimeError("SWE iterator or LR schedule changed in the middle of an update")
        value = self.pending.popleft()
        if not self.pending:
            self.owner = None
        return value
