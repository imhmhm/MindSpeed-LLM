"""Read the real IndexedDatasets and compare the training inputs, shifted categories and DP resume."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import megatron.training  # Initialize the training package before its legacy sampler import.
from megatron.legacy.data.data_samplers import MegatronPretrainingSampler

from full_plan import check
from indexed_swe import make_datasets, ordered_plan
from objective import valid_categories, role_weights
from packed import Packed

SEQ = 32768


def compare(a, b, indices, collect=False):
    check(len(a) == len(b) and a.meta == b.meta, "Incompatible split")
    ids_sha = hashlib.sha256()
    mask_sha = hashlib.sha256()
    bos, eos = a.meta["bos"], a.meta["eos"]
    before = perf_counter()
    count = 0
    for j in indices:
        x, y = a[j], b[j]
        for k in ("ids", "targets", "cats"):
            check(torch.equal(x[k], y[k]), f"Divergent {k} row {j}")
        check(torch.equal(y["ids"][1:], y["targets"][:-1]), "Incorrect target shift")
        m = valid_categories(y["ids"], y["targets"], y["cats"], bos, eos)
        if collect:
            ids_sha.update(y["ids"].numpy().astype("<u2").tobytes())
            mask_sha.update(m.numpy().tobytes())
        if count == 0 or j % 5000 == 0:
            # Check the fractional target weights at the beginning, during decay and at the end.
            for progress in (0.0, 0.73, 1.0):
                table = torch.tensor(role_weights(progress), dtype=torch.float32)
                gold = valid_categories(x["ids"], x["targets"], x["cats"], bos, eos)
                check(torch.equal(table[m.long()], table[gold.long()]), "Weight mismatch")
        count += 1
    return dict(
        rows=count,
        positions=count * SEQ,
        seconds=round(perf_counter() - before, 3),
        mismatch_count=0,
        ids_sha256=ids_sha.hexdigest() if collect else None,
        masked_categories_sha256=mask_sha.hexdigest() if collect else None,
    )


def run(base, assets, output, expected, quick=False):
    folder = base / "swe_pretrain_21mix_indexed"
    tok = assets / "hf_model" / base.name.removeprefix("ml_data__")
    name = json.loads((folder / "indexed.json").read_text())["train"]["kind"]
    os.environ["SWE_TOKENIZER"] = name
    report = {}
    full, val = make_datasets(folder, tok, SEQ, 8)
    original = Packed(base / "swe_pretrain_21mix", SEQ, tok, batch=8)
    valid = Packed(base / "swe_dev_local", SEQ, tok)
    check(full.text.sample_index is full.categories.sample_index, "Sample index not shared")
    check(full.text.document_index is full.categories.document_index, "Document index not shared")
    check(full.text.shuffle_index is full.categories.shuffle_index, "Shuffle index not shared")
    report["valid"] = compare(valid, val, range(len(val)) if not quick else (0, len(val) - 1))
    transitions = {0, 1}
    for edge in original.ends[:-1]:
        loc = (edge - 1) // SEQ
        transitions.update([loc, loc + 1])
    report["shard_edges"] = compare(original, full, sorted(transitions))
    report["parts"] = len(original.parts)
    report["docs"] = full.meta["docs"]
    report["tokens"] = full.total
    report["tail"] = {}
    for world in (8, 16, 32, 64, 128):
        plan = ordered_plan(full.text.dataset.sequence_lengths, SEQ, world, True)
        for field in (full.text, full.categories):
            field.document_index, field.sample_index, field.shuffle_index = plan
        original.batch = world
        stats = compare(original, full, range(len(full) - world, len(full)))
        stats.update(steps=len(full) // world, padding=len(full) * SEQ - full.total)
        report["tail"][world] = stats
    if not quick:
        marker = "prefix_2b.json" if (folder / "indexed_prefix_2b.json").exists() else "ready.json"
        short, _ = make_datasets(folder, tok, SEQ, 8, marker)
        raw = Packed(base / "swe_pretrain_21mix", SEQ, tok, marker, 8)
        for rank in range(8):
            sampler = MegatronPretrainingSampler(len(short), 120 * 8, 1, rank, 8)
            batch = next(iter(sampler))
            check(batch == [120 * 8 + rank], "Incorrect resume position")
            compare(raw, short, batch)
        report["resume_ranks"] = 8
        report["prefix"] = compare(raw, short, range(7630 * 8), True)
        ref = json.loads(expected.read_text())[name]["prefixes"]["2b"]
        for k in ("ids_sha256", "masked_categories_sha256"):
            check(ref[k] == report["prefix"][k], f"R2 prefix hash differs: {k}")
    report.update(kind=name, shuffled_again=False, passed=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print("VERIFIED", name, report.get("prefix"), report["parts"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("assets", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--expected", type=Path)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    if not a.quick and not a.expected:
        p.error("--expected requires prefixes.json from verify_packed.py")
    run(a.base, a.assets, a.output, a.expected, a.quick)
