"""Diagnostics only. Group original Dev bits by the nearest earlier canonical bigram."""
import base64
import hashlib
import json
import math

import numpy as np

from matched_dev import PUBLISHED
from objective import surface_maps


BANDS = ("first", "1-256", "257-1024", "1025+", "outside_context")


def canonical_ids(tokenizer):
    raw = tokenizer.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PUBLISHED["tokenizer_sha256"]:
        raise ValueError("Expected published CopyTikTok vocabulary")
    d = json.loads(raw)
    pieces = {base64.b64decode(s): i for i, s in enumerate(d["tokens_b64"]) if s is not None}
    return surface_maps(pieces, d["vocab_size"])[1]


def distance_bands(ids, canon, windows):
    """Index by target position. Both tokens of an earlier pair must be in the scoring window."""
    x = canon[ids]
    pairs = (x[:-1] << 16) | x[1:]
    order = np.argsort(pairs, kind="stable")
    previous = np.full(len(ids), -1, dtype=np.int64)
    previous[order[1:] + 1] = np.where(np.diff(pairs[order]) == 0, order[:-1] + 1, -1)
    distance = np.arange(len(ids)) - previous
    group = np.where(previous < 0, 0, 1 + (distance > 256).astype(int) + (distance > 1024))
    for lo, hi, start, _ in windows:
        prev = previous[start:hi]
        group[start:hi] = np.where((prev >= 0) & (prev - 1 < lo), 4, group[start:hi])
    return group


def totals(counts, bits, expected_count, expected_bits):
    if sum(counts) != expected_count or not math.isclose(sum(bits), expected_bits, rel_tol=1e-10):
        raise ValueError("Distance groups changed the official scoring totals")
    return {name: dict(tokens=int(n), bits=float(b)) for name, n, b in zip(BANDS, counts, bits, strict=True)}


def aggregate(rows, nbytes):
    groups = totals(
        [sum(r["distance"][k]["tokens"] for r in rows) for k in BANDS],
        [sum(r["distance"][k]["bits"] for r in rows) for k in BANDS],
        sum(r["tokens"] for r in rows), sum(r["bits"] for r in rows),
    )
    for g in groups.values():
        g["bits_per_token"] = g["bits"] / g["tokens"] if g["tokens"] else None
        g["bpb_contribution"] = g["bits"] / nbytes
    return groups
