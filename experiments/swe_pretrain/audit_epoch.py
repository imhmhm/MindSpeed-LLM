"""Exercise the real training reader at every file boundary and at DP tail padding."""

import argparse
import json
from pathlib import Path

import torch

from full_plan import prepare
from packed import Packed
from objective import valid_categories


def audit(cache, pfs):
    base = Path("ml_data__ailab_swe_r2/swe_pretrain_21mix")
    tag = Path("hf_model/ailab_swe_r2")
    local, cloud = cache / base, pfs / "ml_data" / base
    assert (local / "ready.json").read_bytes() == (cloud / "ready.json").read_bytes()
    length = 32768
    a = Packed(local, length, cache / tag, batch=8)
    b = Packed(cloud, length, pfs / tag, batch=8)
    assert a.total == b.total and a.ends == b.ends
    indices = {0}
    for boundary in a.ends[:-1]:
        # The boundary is EOS (old session), BOS (new session).
        q, pos = divmod(boundary - 1, length)
        indices.add(q)
        row = b[q]
        assert row["ids"][pos].item() == b.meta["eos"]
        assert row["targets"][pos].item() == b.meta["bos"]
        masked = valid_categories(row["ids"], row["targets"], row["cats"], b.meta["bos"], b.meta["eos"])
        assert masked[pos].item() == 9
    for i in sorted(indices):
        x, y = a[i], b[i]
        for key in x:
            assert torch.equal(x[key], y[key]), (i, key)
    tail = {}
    for world in (8, 16, 32, 64, 128):
        plan = prepare(pfs, world)
        b = Packed(cloud, length, pfs / tag, batch=world)
        assert len(b) == plan["steps"] * world
        masked_positions = 0
        for index in range(len(b) - world, len(b)):
            row = b[index]
            available = min(length, max(0, b.total - index * length))
            assert not torch.any(row["ids"][available:])
            mask = valid_categories(
                row["ids"], row["targets"], row["cats"], b.meta["bos"], b.meta["eos"]
            )
            assert torch.all(mask[max(0, available - 1) :] == 9)
            masked_positions += length - available
        assert masked_positions == plan["tail_masked"]
        tail[world] = masked_positions
    return dict(
        tokens=b.total,
        parts=len(b.parts),
        boundaries=len(b.parts) - 1,
        rows_compared=len(indices),
        identical=True,
        tail_masked=tail,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("pfs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = audit(args.cache, args.pfs)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
