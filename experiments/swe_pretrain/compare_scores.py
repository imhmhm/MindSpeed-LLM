"""Compute the paired Dev BPB difference, resampling whole repositories."""

import argparse
import json
from pathlib import Path

import numpy as np


def load(path):
    assert json.loads((path / "summary.json").read_text())["N"] == 495
    return {r["id"]: r for f in sorted(path.glob("rank_*.json")) for r in json.loads(f.read_text())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--labels", nargs=2, default=("d2", "inkling"))
    args = p.parse_args()
    left, right = args.labels
    assert left != right
    a, b = load(args.first), load(args.second)
    assert set(a) == set(b) and len(a) == 495
    by_repo = {}
    for uid, row in a.items():
        pair = b[uid]
        assert (row["repo"], row["argument_bytes"]) == (pair["repo"], pair["argument_bytes"])
        bits = by_repo.setdefault(row["repo"], np.zeros(3))
        bits += (row["bits"], pair["bits"], row["argument_bytes"])
    xs = np.stack(list(by_repo.values()))
    rng = np.random.default_rng(3668)
    sums = xs[rng.integers(len(xs), size=(10000, len(xs)))].sum(axis=1)
    bounds = np.quantile((sums[:, 0] - sums[:, 1]) / sums[:, 2], [0.025, 0.975]).tolist()
    total = xs.sum(axis=0)
    assert total[2] == 6968299 and len(xs) == 66
    result = dict(
        **{
            f"{left}_bpb": total[0] / total[2],
            f"{right}_bpb": total[1] / total[2],
            f"delta_{left}_minus_{right}": (total[0] - total[1]) / total[2],
        },
        paired_repository_bootstrap_95=bounds,
        replicates=10000,
        seed=3668,
        repositories=len(xs),
        sessions=len(a),
    )
    args.out.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
