"""Continue a local 8-card pair after both 32K throughput receipts are available."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from timings import summarize

HERE = Path(__file__).resolve().parent
FRAMEWORK = HERE.parents[1]


def run(argv, log, env):
    with log.open("a") as handle:
        subprocess.run(argv, cwd=FRAMEWORK, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)


def get_checkpoint(folder, iteration):
    marker = folder / "latest_checkpointed_iteration.txt"
    file = folder / f"iter_{iteration:07d}" / "mp_rank_00" / "model_optim_rng.pt"
    return (
        file
        if marker.exists() and int(marker.read_text().strip()) == iteration and file.is_file()
        else None
    )


def evaluate(arm, checkpoint, name, env, results, port):
    out = results / name
    if (out / "summary.json").exists():
        info = json.loads((out / "summary.json").read_text())
        if Path(info["checkpoint"]) == checkpoint and info["N"] == 495:
            return
        raise ValueError(f"Unexpected existing score in {out}")
    run(
        [
            "torchrun",
            "--nnodes=1",
            "--nproc-per-node=8",
            f"--master-port={port}",
            str(HERE / "score_dev.py"),
            arm,
            str(checkpoint),
            env["SWE_DEV"],
            str(out),
        ],
        results / (name + ".log"),
        env,
    )


def train(arm, label, data, steps, env, results, saves, port):
    folder = saves / label
    final = get_checkpoint(folder, steps)
    if not final:
        cfg = dict(env, SWE_ARM=arm, SWE_SAVE=str(folder), MASTER_PORT=str(port))
        argv = [
            "bash",
            "wisemlops/jobs/webstudio_pretrain_ailab_swe_22m.sh",
            arm,
            "seq-length=32768",
            f"dataset_name={data}",
            f"train-iters={steps}",
            "save-interval=250",
            f"eval-interval={steps}",
        ]
        # Actually reload the model/Adam/RNG state after the first checkpoint of the 21-source d2 arm.
        if (
            label == "screen_d2_21mix"
            and steps > 250
            and not (folder / "latest_checkpointed_iteration.txt").exists()
        ):
            run(argv + ["exit-interval=250"], results / (label + ".log"), cfg)
            if not get_checkpoint(folder, 250):
                raise RuntimeError("Scheduled resume check did not produce iteration 250")
        run(argv, results / (label + ".log"), cfg)
        final = get_checkpoint(folder, steps)
    if not final:
        raise RuntimeError(f"Missing final checkpoint for {label}")
    return final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, default=Path("/cache/swe22"))
    args = parser.parse_args()
    root = args.root.resolve()
    results = root / "results/swe_pretrain"
    saves = root / "checkpoints/swe22"
    lock = (results / "quality.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    env = dict(
        os.environ,
        SWE_UPSTREAM=str((root.parent / "hf_data/swe_pretrain_20261214/upstream").resolve()),
        SWE_ASSETS=str(results),
        SWE_DATA=str(args.data),
        SWE_DEV=str(args.data / "dev"),
        MA_NUM_GPUS="8",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="2",
        SWE_ATTENTION="split",
        SWE_LOSS="swarm",
        PYTORCH_NPU_ALLOC_CONF="expandable_segments:True",
        TASK_QUEUE_ENABLE="2",
        PYTHONPATH=os.pathsep.join([str(FRAMEWORK), str(HERE), os.environ.get("PYTHONPATH", "")]),
    )
    arms = ("d2", "inkling")
    probes = {}
    for arm in arms:
        label = f"bench_{arm}_swarm_32k"
        while not get_checkpoint(saves / label, 120):
            log = results / (label + ".log")
            if log.exists() and "ChildFailedError:" in log.read_text(errors="replace"):
                raise RuntimeError(f"Benchmark failed: {label}")
            time.sleep(10)
        probes[arm] = summarize(results / (label + ".log"), True)
        if not probes[arm].get("valid"):
            raise RuntimeError(f"Invalid throughput gate for {arm}")
    # Nominal ~0.28B vs full one-pass. Keep paired compute within the team's local window.
    tokens_per_step = 8 * 32768
    max_hours = 36
    pair_seconds_per_token = sum(1 / (8 * p["tokens_s_npu"]) for p in probes.values())
    steps = min(
        math.ceil(0.28e9 / tokens_per_step),
        int(0.85 * max_hours * 3600 / (pair_seconds_per_token * tokens_per_step)),
    )
    if steps < 120:
        raise ValueError("Measured speed does not support a useful local comparison")
    total = steps * tokens_per_step
    budget = dict(
        steps=steps,
        tokens_per_arm=total,
        target="21-source mix",
        measured=probes,
        train_hours_per_arm={k: total / (8 * p["tokens_s_npu"] * 3600) for k, p in probes.items()},
        full_nominal_hours_per_arm={
            k: 62884675584 / (8 * p["tokens_s_npu"] * 3600) for k, p in probes.items()
        },
    )
    (results / "budget.json").write_text(json.dumps(budget, indent=2))
    print("Budget", budget["train_hours_per_arm"], flush=True)
    # Both timed runs also give an equal-31.46M Flash-only quality comparison.
    for k, arm in enumerate(arms):
        checkpoint = get_checkpoint(saves / f"bench_{arm}_swarm_32k", 120)
        evaluate(arm, checkpoint, "score_flash31m_" + arm, env, results, 60400 + k)
    ready = args.data / "mix_screen/ready.json"
    if not ready.exists():
        # While the official CPU decontamination runs, obtain a 0.28B Flash control.
        ckpt = train("d2", "screen_d2_flash", "flash_screen", steps, env, results, saves, 60402)
        evaluate("d2", ckpt, "score_flash_d2", env, results, 60403)
    while not ready.exists():
        time.sleep(20)
    meta = json.loads(ready.read_text())
    if meta["rejected"] or meta["tokens"] <= total:
        raise RuntimeError(f"21-source data gate: {meta}")
    (results / "manifests" / "mix_screen.json").write_text(json.dumps(meta, indent=2))
    for k, arm in enumerate(arms):
        ckpt = train(
            arm, "screen_" + arm + "_21mix", "mix_screen", steps, env, results, saves, 60404 + 2 * k
        )
        evaluate(arm, ckpt, "score_" + arm, env, results, 60405 + 2 * k)
    run(
        [
            sys.executable,
            str(HERE / "compare_scores.py"),
            str(results / "score_d2"),
            str(results / "score_inkling"),
            str(results / "paired_dev.json"),
        ],
        results / "paired_dev.log",
        env,
    )
    run([sys.executable, str(HERE / "timings.py"), str(results)], results / "wave_timing.log", env)


if __name__ == "__main__":
    main()
