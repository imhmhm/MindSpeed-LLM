"""Aggregate physical steps (20 warmup + 100 measurement), preserving failed/incomplete runs."""

import argparse
import csv
import json
from pathlib import Path
import re
import numpy as np

TIERS = {"0.4B": 400_000_000, "2B": 2_000_000_000, "20B": 20_000_000_000, "100B": 100_000_000_000}

STEP = re.compile(
    r"iteration\s+(\d+)/\s*(\d+)\s*\|.*?elapsed time per iteration \(ms\): ([\d.]+).*?global batch size:\s*(\d+).*?number of skipped iterations:\s*(\d+).*?number of nan iterations:\s*(\d+)"
)
RUNS = {
    "bench_d2_4k": False,
    "bench_d2_32k": False,
    "bench_inkling_swarm_32k": True,
    "bench_d2_swarm_32k": True,
    "screen_d2_flash": True,
    "screen_d2_21mix": True,
    "screen_inkling_21mix": True,
}


def summarize(path, require_probe, global_batch=8):
    log = path.read_text(errors="replace")
    seq = re.search(r"^  seq_length \.{2,} (\d+)", log, re.M)
    steps = {
        int(s): (float(ms), int(gbs), int(skip), int(nan))
        for s, _, ms, gbs, skip, nan in STEP.findall(log)
    }
    r = dict(completed_step=max(steps, default=0), steady_window=[21, 120])
    r["gradient_probe_ranks"] = sorted(set(map(int, re.findall(r"SWE gradient probe rank (\d+):", log))))
    r["training_peak_bytes_by_rank"] = {
        rank: {"allocated": int(a), "reserved": int(b)}
        for rank, a, b in re.findall(
            r"SWE training peak rank (\d+) allocated (\d+) reserved (\d+) bytes", log
        )
    }
    if seq and all(i in steps for i in range(1, 121)):
        measured = [steps[i] for i in range(21, 121)]
        if any(s[2] or s[3] for s in steps.values()) or (
            require_probe and len(r["gradient_probe_ranks"]) != 8
        ):
            return dict(**r, valid=False)
        ms = np.array([s[0] for s in measured])
        if global_batch < 8 or global_batch % 8 or {s[1] for s in steps.values()} != {global_batch}:
            raise ValueError("Unexpected eight-card SWE batch in training log")
        per_rank = global_batch // 8
        length = int(seq[1])
        v = per_rank * length * 1000 / float(ms.mean())
        last_step = max(steps)
        assert set(steps) == set(range(1, last_step + 1))
        reported_seconds = sum(s[0] / 1000 for s in steps.values())
        r.update(
            valid=True,
            seq=length,
            GBS=global_batch,
            npu=8,
            p50_ms=float(np.median(ms)),
            p95_ms=float(np.percentile(ms, 95)),
            mean_ms=float(ms.mean()),
            tokens_s_npu=v,
            physical_steps=last_step,
            reported_train_seconds=reported_seconds,
            all_steps_tokens_s_npu=last_step * per_rank * length / reported_seconds,
            warmup_seconds=sum(steps[i][0] for i in range(1, 21)) / 1000,
            rank0_first_step_peak_mib=[float(x) for x in re.findall(r"max allocated: ([\d.]+)", log)][
                :1
            ],
            estimated_train_hours={k: n / (8 * v * 3600) for k, n in TIERS.items()},
        )
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    res = {
        k: summarize(a.folder / (k + ".log"), probe)
        for k, probe in RUNS.items()
        if (a.folder / (k + ".log")).exists()
    }
    path = a.folder / "timings.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(res, indent=2))
    temp.replace(path)
    census = a.folder / "full_pass_exact.json"
    if not census.exists():
        census = a.folder.parent / "full_pass_exact.json"
    native = json.loads(census.read_text())["exact_full_native_tokens"] if census.is_file() else None
    write_matrix(a.folder / "cost_matrix.csv", res, native)


def write_matrix(csv_path, res, native):
    budgets = dict(TIERS)
    if native:
        budgets["ailab_one_pass"] = native
    with csv_path.with_suffix(".tmp").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "job",
                "data_budget",
                "target_tokens",
                "npu",
                "all_steps_tokens_s_npu_8npu",
                "efficiency",
                "train_hours",
                "npu_hours",
                "basis",
            )
        )
        for name, metrics in res.items():
            if not metrics.get("valid") or not name.endswith("_21mix"):
                continue
            speed = metrics["all_steps_tokens_s_npu"]
            for label, tokens in budgets.items():
                for npu, efficiency in ((8, 1.0), (16, 0.95), (32, 0.90), (64, 0.85), (128, 0.80)):
                    hours = tokens / (speed * npu * 3600 * efficiency)
                    writer.writerow(
                        (
                            name,
                            label,
                            tokens,
                            npu,
                            round(speed, 2),
                            efficiency,
                            round(hours, 4),
                            round(hours * npu, 3),
                            "8-NPU extrapolation" if npu == 8 else "unmeasured, recalibrate batch",
                        )
                    )
    csv_path.with_suffix(".tmp").replace(csv_path)


if __name__ == "__main__":
    main()
