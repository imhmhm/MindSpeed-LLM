"""Aggregate physical steps (20 warmup + 100 measurement), preserving failed/incomplete runs."""

import argparse
import csv
import json
from pathlib import Path
import re
import numpy as np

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


def summarize(path, require_probe):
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
        gbs = {s[1] for s in measured}
        assert gbs == {8}
        length = int(seq[1])
        v = length * 1000 / float(ms.mean())
        last_step = max(steps)
        assert set(steps) == set(range(1, last_step + 1))
        reported_seconds = sum(s[0] / 1000 for s in steps.values())
        r.update(
            valid=True,
            seq=length,
            GBS=8,
            npu=8,
            p50_ms=float(np.median(ms)),
            p95_ms=float(np.percentile(ms, 95)),
            mean_ms=float(ms.mean()),
            tokens_s_npu=v,
            physical_steps=last_step,
            reported_train_seconds=reported_seconds,
            all_steps_tokens_s_npu=last_step * length / reported_seconds,
            warmup_seconds=sum(steps[i][0] for i in range(1, 21)) / 1000,
            rank0_first_step_peak_mib=[float(x) for x in re.findall(r"max allocated: ([\d.]+)", log)][:1],
            estimated_train_hours={str(b): b * 1e9 / (8 * v * 3600) for b in (0.28, 2.6, 62.884675584)},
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
    csv_path = a.folder / "cost_matrix.csv"
    budgets = [("local_pair", 280231936), ("architecture_table_nominal", 2600000000), ("author_copytiktok_full", 62884675584)]
    native = a.folder / "full_pass_estimate.json"
    if native.is_file():
        budgets.append(("estimated_ailab_full", json.loads(native.read_text())["estimated_full_ailab_tokens"]))
    census = a.folder / "full_pass_exact.json"
    if census.is_file():
        exact_tokens = json.loads(census.read_text())["exact_full_native_tokens"]
        if exact_tokens is not None:
            budgets.append(("exact_ailab_full", exact_tokens))
    with csv_path.with_suffix(".tmp").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "job",
                "data_budget",
                "tokens",
                "npu",
                "tokens_s_npu_8npu_measured",
                "efficiency",
                "train_hours",
                "ideal_hours",
                "basis",
            )
        )
        for name, metrics in res.items():
            if not metrics.get("valid") or not (name.startswith("bench_") or name.endswith("_21mix")):
                continue
            speed = metrics["tokens_s_npu"]
            for budget, tokens in budgets:
                for npu, efficiency in ((8, 1.0), (16, 0.95), (32, 0.90), (64, 0.85), (128, 0.80)):
                    ideal = tokens / (speed * npu * 3600)
                    writer.writerow(
                        (
                            name,
                            budget,
                            tokens,
                            npu,
                            round(speed, 2),
                            efficiency,
                            round(ideal / efficiency, 4),
                            round(ideal, 4),
                            (
                                "8-NPU extrapolation"
                                if npu == 8
                                else "protocol planning efficiency; unmeasured"
                            ),
                        )
                    )
    csv_path.with_suffix(".tmp").replace(csv_path)


if __name__ == "__main__":
    main()
