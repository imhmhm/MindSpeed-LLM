"""Audit 21-source restoration, CJK-sensitive calls and nonstandard payloads on the published order."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import time
import numpy as np
import data
from restore import restore
from stream_v2 import Adapter, TAGS, NATIVE


@lru_cache(maxsize=80)
def handle(index):
    return (root / "raw" / f"{index:05d}.jsonl").open("rb")


def check(item):
    uid, source, i, off, size, part, offset, length = item
    h = handle(i)
    h.seek(off)
    row = json.loads(h.read(size))
    assert row["id"] == uid
    original = restore(row)
    actual = [c for m in original["messages"] for c in m.get("tool_calls", [])]
    values = [(c["name"], json.loads(c["arguments"])) for c in actual]
    ids, cats, n, partial, changed = adapter.training(row)
    # Compare the bytes in the exact shard used by the merger, including both sentinels.
    with (part / "ids.u16").open("rb") as f:
        f.seek(2 * offset)
        assert length == len(ids) and f.read(2 * length) == ids.tobytes()
    with (part / "cats.u8").open("rb") as f:
        f.seek(offset)
        assert f.read(length) == cats.tobytes()
    text = adapter.tok.decode(ids[1:-1].tolist())
    frames = list(NATIVE.finditer(text.encode()))
    rebuilt = []
    for frame in frames:
        if frame[1] != b"assistant":
            continue
        for m in data.CALL.finditer(frame[2]):
            c = json.loads(m[0][len(b"<tool_call>\n") : -len(b"\n</tool_call>")])
            rebuilt.append((c["name"], c["arguments"]))
    if values != rebuilt:
        raise ValueError((uid, "changed arguments", len(values), len(rebuilt)))
    assert len(frames) == text.count("[extra_id_254]") == text.count("[extra_id_255]")
    literal = data.archive_template.module.literal
    expected = [literal(m["content"]) for m in original["messages"] if m["role"] == "tool"]
    if changed:
        expected = [adapter.tok.normalize(t) for t in expected]
    observed = [
        block[1].decode()
        for frame in frames
        if frame[1] == b"user"
        for block in re.finditer(rb"<tool_response>\n(.*?)\n</tool_response>", frame[2], re.S)
    ]
    result = len(expected)
    if observed != expected:
        raise ValueError((uid, "responses", result, len(observed)))
    return Counter(
        docs=1,
        calls=len(values),
        results=result,
        partial=int(bool(partial)),
        normalized=int(changed),
        typed=sum(not isinstance(v, dict) for _, v in values),
        **{"source_" + source: 1},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--prior-census", type=Path)
    p.add_argument("--all-exceptions", action="store_true")
    a = p.parse_args()
    root = a.root
    adapter = Adapter(root / "hf_model" / TAGS["ailab"], "ailab")
    selected = {}
    counts = Counter()
    bad = set()
    for f in (root / "parts/rejected-ailab-before-escape").glob("*/rejects.json"):
        bad.update(u for u, e in json.loads(f.read_text())["errors"])
    rare = set()
    if a.prior_census:
        rare.update(v[1] for v in json.loads(a.prior_census.read_text())["repaired"])
    total = Counter()
    index = json.loads((root / "raw/ready.json").read_text())
    with ProcessPoolExecutor(16) as pool:
        pending = []
        for shard, f in enumerate(sorted((root / "raw/order").glob("*.jsonl"))):
            part = root / "parts/ailab" / f.stem
            rec = part / "receipt.json"
            while a.all_exceptions and not rec.is_file():
                if (part / "rejects.json").exists():
                    raise ValueError(part)
                time.sleep(3)
            if not rec.exists():
                continue
            info = json.loads(rec.read_text())
            extra = set(info["changed"])
            extra.update(
                v[0] for v in (info["fragments"] if a.all_exceptions else info["fragments"][:3])
            )
            with (part / "docs.jsonl").open() as docs:
                for line, packed in zip(f.read_bytes().splitlines(), docs, strict=True):
                    item = json.loads(line)
                    uid, repo, offset, length, n, source = json.loads(packed)
                    assert uid == item[0] and source == item[1]
                    if counts[source] < 50 or uid in rare or uid in bad or uid in extra:
                        selected[uid] = True
                        counts[source] += 1
                        pending.append(pool.submit(check, (*item, part, offset, length)))
            if len(pending) > 500 or shard == index["shards"] - 1:
                for job in pending:
                    total.update(job.result())
                pending.clear()
                print(shard, total["docs"], total["calls"], flush=True)
        for job in pending:
            total.update(job.result())
    assert len(counts) == 21 and bad.issubset(selected) and rare.issubset(selected)
    result = dict(
        total,
        typed_sessions_replayed=len(rare),
        previous_invalid_recovered=len(bad),
        id_and_mask_replay=True,
        all_exceptions=a.all_exceptions,
        mismatches=0,
    )
    a.output.write_text(json.dumps(result, indent=2))
    print(result)
