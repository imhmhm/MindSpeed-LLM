"""Compare session-aligned tail batches from both SWE readers, including DP padding."""
import argparse
import json
import os
from pathlib import Path

import torch

from full_plan import check
from indexed_swe import make_datasets
from objective import role_weights, valid_categories
from packed import Packed
from paired_budget import BATCH, SEQ, TAGS, PairedPrefix, budget


def audit(root):
    tiers = budget(root, root, short=True)["tiers"]
    report = {}
    for kind, tag in TAGS.items():
        os.environ["SWE_TOKENIZER"] = kind
        base = root / ("ml_data__" + tag)
        tok = root / "hf_model" / tag
        prefix = base / "swe_pretrain_21mix" / "prefix_2b.json"
        marker = prefix.name if prefix.is_file() else "ready.json"
        packed = Packed(base / "swe_pretrain_21mix", SEQ, tok, marker, BATCH)
        indexed, _ = make_datasets(base / "swe_pretrain_21mix_indexed", tok, SEQ, BATCH, marker)
        for tier, ref in tiers.items():
            target = ref[kind]
            limit = dict(kind=kind, tokens=target["tokens"], docs=ref["docs"],
                         session_order_sha256=ref["session_order_sha256"])
            left, right = (PairedPrefix(reader, limit, SEQ, BATCH, target["steps"])
                           for reader in (packed, indexed))
            check(len(left) == len(right) == target["steps"] * BATCH, "Step count")
            pad = empty = 0
            for i in range(len(left) - BATCH, len(left)):
                original = packed[i]
                row, other = left[i], right[i]
                n = max(0, min(SEQ, target["tokens"] - SEQ * i))
                pad += SEQ - n
                empty += int(n == 0)
                for key in ("ids", "targets", "cats"):
                    check(torch.equal(row[key], other[key]), f"Reader mismatch {i}: {key}")
                    keep = n if key == "ids" or target["tokens"] > SEQ*(i+1) else max(n-1, 0)
                    check(torch.equal(row[key][:keep], original[key][:keep]), f"Prefix mismatch {i}")
                    check((row[key][keep:] == (9 if key == "cats" else 0)).all(), f"Padding {i}")
                meta = packed.meta
                cats = valid_categories(row["ids"], row["targets"], row["cats"], meta["bos"], meta["eos"])
                start = max(n-1, 0)
                w = torch.tensor(role_weights(1.0))[cats.long()]
                check(not w[start:].any(), f"LM leakage {i}")
                for horizon in (2, 3):
                    valid = (cats != 9).unfold(0, horizon, 1).all(-1)
                    check(not valid[max(0, start-horizon+1):].any(), f"MTP leakage {i}")
            check(pad == target["padding"], "Incorrect number of padded tokens")
            try:
                left[len(left)]
            except IndexError:
                pass
            else:
                raise ValueError("Read past scheduled batch")
            report[kind + "_" + tier] = dict(**limit, steps=target["steps"], padding=pad,
                                              empty_ranks=empty, compared_last_rows=BATCH)
    return dict(passed=True, cases=report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = audit(args.root)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("verified", sorted(result["cases"]))
