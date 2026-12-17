"""Account for the contiguous training prefix consumed by Megatron's single-pass sampler."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def account(folder, source_path, steps, length, global_batch):
    budget = steps * length * global_batch
    meta = json.loads((folder / "ready.json").read_text())
    assert meta["tokens"] > budget and meta["rejected"] == 0
    ids = np.memmap(folder / "ids.u16", dtype="<u2", mode="r")
    categories = np.memmap(folder / "cats.u8", dtype="u1", mode="r")
    histogram = np.zeros(10, dtype=np.int64)
    hashes = [hashlib.sha256(), hashlib.sha256()]
    for lo in range(0, budget, length * 32):
        hi = min(lo + length * 32, budget)
        inputs = ids[lo:hi]
        targets = ids[lo + 1 : hi + 1]
        labels = categories[lo + 1 : hi + 1].copy()
        invalid = (inputs == 2) | (targets == 2) | (targets == 1)
        invalid[length - 1 :: length] = True
        labels[invalid] = 9
        histogram += np.bincount(labels, minlength=10)
        hashes[0].update(inputs)
        hashes[1].update(labels)
    assert histogram.sum() == budget
    positions, documents = Counter(), Counter()
    source_rows = iter(source_path.read_text().splitlines()) if source_path else None
    with (folder / "docs.jsonl").open() as handle:
        for line in handle:
            uid, _, offset, size, _ = json.loads(line)
            if offset >= budget:
                break
            source = "train"
            if source_rows is not None:
                expected, source = json.loads(next(source_rows))
                assert uid == expected
            positions[source] += min(size, budget - offset)
            documents[source] += 1
    assert sum(positions.values()) == budget
    return dict(
        steps=steps,
        length=length,
        global_batch=global_batch,
        positions=budget,
        targets_by_category=histogram.tolist(),
        masked=int(histogram[9]),
        argument_targets=int(histogram[6] + histogram[7]),
        unique_session_positions_by_source=positions,
        sessions_touched_by_source=documents,
        input_ids_sha256=hashes[0].hexdigest(),
        masked_categories_sha256=hashes[1].hexdigest(),
        tokenizer_sha256=meta["tokenizer_sha256"],
        template_sha256=meta["template_sha256"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("packed", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--source-order", type=Path)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--length", type=int, default=32768)
    p.add_argument("--global-batch", type=int, default=8)
    a = p.parse_args()
    result = account(a.packed, a.source_order, a.steps, a.length, a.global_batch)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
