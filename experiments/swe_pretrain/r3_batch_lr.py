"""Replay the tied AILab D2 LR experiment with the batch of the 32-card Job 2."""

import argparse
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

import local_matrix as matrix
from d2_layout import CSCF
from full_plan import check

SEQ = 32768
GBS = 32


def job(budgets, tier, peak, seed):
    row = budgets["tiers"][tier]
    check(budgets["seq_length"] == SEQ and budgets["unit"] == "complete_sessions", "Wrong ledger")
    limit = dict(
        kind="ailab",
        docs=row["docs"],
        tokens=row["ailab"]["tokens"],
        session_order_sha256=row["session_order_sha256"],
    )
    steps = -(-limit["tokens"] // (GBS * SEQ))
    label = f"muon{peak}_cscfx3_tied_nomtp_gbs{GBS}"
    trial = dict(
        name=f"ailab_d2_{tier}_s{seed}_{label}",
        stage=4,
        variant=label,
        optimizer="muon-legacy",
        lr=peak / 10000,
        mtp=False,
        tied=True,
        pattern=CSCF,
        probe120=True,
    )
    return dict(
        kind="ailab",
        arm="d2",
        tier=tier,
        seed=seed,
        steps=steps,
        index=190,
        trial=trial,
        limit=limit,
        global_batch=GBS,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--saves", type=Path, required=True)
    p.add_argument("--budgets", type=Path, required=True)
    p.add_argument("--tier", choices=["400m", "2b", "10b"], required=True)
    p.add_argument("--peak", type=int, required=True, help="Peak LR in units of 1e-4")
    p.add_argument("--seed", type=int, default=3668)
    p.add_argument("--packed", action="store_true")
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    check(args.peak > 0, "Expected a positive peak")
    matrix.root = args.results.resolve()
    matrix.cache = args.cache.resolve()
    matrix.results = args.results.resolve()
    matrix.saves = args.saves.resolve()
    matrix.a = SimpleNamespace(data_format="packed" if args.packed else "indexed")
    budgets = json.loads(args.budgets.read_text())
    run = job(budgets, args.tier, args.peak, args.seed)
    plan = matrix.run_arm(**run, preview=True)
    if plan["manifest_sha256"] != budgets["manifest_sha256"]["ailab"]:
        raise ValueError("Use the full audited AILab release and matching session ledger")
    print(json.dumps(plan, indent=2), flush=True)
    if args.preview:
        return
    matrix.results.mkdir(parents=True, exist_ok=True)
    with (matrix.results / "gbs32.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        matrix.run_arm(**run)


if __name__ == "__main__":
    main()
