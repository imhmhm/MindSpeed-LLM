"""Estimate native full-pass token count by source using the measured sample + known full bytes."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
from restore import upstream_render


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sample", type=Path)
    p.add_argument("packed", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    counts = json.loads((a.sample / "receipt.json").read_text())
    receipt = json.loads((a.packed / "ready.json").read_text())
    docs = iter((a.packed / "docs.jsonl").read_text().splitlines())
    grouped = defaultdict(list)
    with gzip.open(a.sample / "sample.jsonl.gz", "rt") as f, (
        a.sample / "source_order.jsonl"
    ).open() as sources:
        for row, marker, d in zip(f, sources, docs, strict=True):
            r = json.loads(row)
            uid, source = json.loads(marker)
            docid, _, _, tokens, _ = json.loads(d)
            assert r["id"] == uid == docid
            original = r["text"] if "text" in r else upstream_render()(r)
            grouped[source].append((len(original.encode("utf-8")), tokens))
    rng = np.random.default_rng(3668)
    boot = np.zeros(2000)
    full = 0.0
    results = []
    for s in counts["sources"]:
        name = s["source"]
        values = np.array(grouped[name])
        assert len(values) == s["sampled"]
        b, t = values.sum(axis=0)
        estimate = s["source_bytes"] * float(t) / float(b)
        results.append(
            dict(
                source=name,
                full_sessions=s["scanned"],
                sample_sessions=len(values),
                full_bytes=s["source_bytes"],
                sample_bytes=int(b),
                sample_ailab_tokens=int(t),
                estimated_full_ailab_tokens=round(estimate),
            )
        )
        xs = values[rng.integers(len(values), size=(len(boot), len(values)))].sum(axis=1)
        boot += s["source_bytes"] * xs[:, 1] / xs[:, 0]
        full += estimate
    assert len(results) == 21 and sum(r["sample_ailab_tokens"] for r in results) == receipt["tokens"]
    output = dict(
        sample_tokens=receipt["tokens"],
        estimated_full_ailab_tokens=round(full),
        session_bootstrap_95=[round(x) for x in np.quantile(boot, [0.025, 0.975])],
        source_counts=results,
    )
    a.out.write_text(json.dumps(output, indent=2))
    print(full, flush=True)


if __name__ == "__main__":
    main()
