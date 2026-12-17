"""Continue a local 8-card pair after both 32K throughput receipts are available."""

import argparse
import fcntl
import json
import math
import hashlib
import os
from pathlib import Path
import subprocess
import sys

from prefix_receipt import account
from timings import summarize, write_matrix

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


def train(arm, label, data, steps, env, results, saves, port, seed):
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
            f"seed={seed}",
            "save-interval=250",
            f"eval-interval={steps}",
        ]
        run(argv, results / (label + ".log"), cfg)
        final = get_checkpoint(folder, steps)
    if not final:
        raise RuntimeError(f"Missing final checkpoint for {label}")
    return final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, default=Path("/cache/swe22"))
    parser.add_argument("--tier", choices=("400m", "2b"), default="400m")
    parser.add_argument("--seed", type=int, choices=(3668, 3669), default=3668)
    parser.add_argument("--dataset", default="mix_screen")
    parser.add_argument("--source-order", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    assets = root / "results/swe_pretrain"
    tag = f"ailab_{args.tier}_s{args.seed}"
    results = assets / tag
    saves = root / "checkpoints/swe22" / tag
    lock = (assets / "quality.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    args.data = args.data.resolve()
    env = dict(
        os.environ,
        SWE_UPSTREAM=str((root.parent / "hf_data/swe_pretrain_20261214/upstream").resolve()),
        SWE_ASSETS=str(assets),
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
    # Budget in training positions. The 22.8M backbone size never enters this calculation.
    target = {"400m": 400_000_000, "2b": 2_000_000_000}[args.tier]
    steps = math.ceil(target / (8 * 32768))
    total = steps * 8 * 32768
    packed = args.data / "ml_data__ailab_swe_v1" / args.dataset
    for folder in (packed, args.data / "dev"):
        manifest = json.loads((folder / "ready.json").read_text())
        if manifest["rejected"] or (folder == packed and manifest["tokens"] <= total):
            raise ValueError(f"Insufficient or rejected data for {tag} in {folder}")
        for name, digest in manifest["streams_sha256"].items():
            with (folder / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Changed stream: {folder / name}")
    prefix = account(packed, args.source_order, steps, 32768, 8)
    if len(prefix["unique_session_positions_by_source"]) != 21:
        raise ValueError("Expected a 21-source mix")
    probes = {}
    for arm in arms:
        probe = summarize(assets / f"screen_{arm}_21mix.log", True)
        if not probe.get("valid") or probe["seq"] != 32768 or probe["GBS"] != 8:
            raise RuntimeError(f"Invalid 21-source throughput gate for {arm}")
        probes[arm] = probe
    hours = {k: total / (8 * p["all_steps_tokens_s_npu"] * 3600) for k, p in probes.items()}
    if sum(hours.values()) > 0.85 * 36:
        raise ValueError("Pair exceeds the local time allowance. Do not truncate a tier.")
    native = json.loads((assets / "full_pass_exact.json").read_text())["exact_full_native_tokens"]
    budget = dict(
        tier=args.tier,
        target_tokens_per_arm=target,
        steps=steps,
        tokens_per_arm=total,
        tokenizer="ailab_v1",
        seed=args.seed,
        dataset=args.dataset,
        source_order_sha256=hashlib.sha256(args.source_order.read_bytes()).hexdigest(),
        train_hours_per_arm=hours,
        full_native_tokens=native,
        measured=probes,
    )
    results.mkdir(exist_ok=True)
    for name, info in (("prefix.json", prefix), ("budget.json", budget)):
        path = results / name
        if path.exists() and json.loads(path.read_text()) != info:
            raise ValueError(f"Conflicting {name} for {tag}")
        path.write_text(json.dumps(info, indent=2) + "\n")
    write_matrix(results / "forecast.csv", {f"screen_{k}_21mix": v for k, v in probes.items()}, native)
    print(tag, steps, total, hours, flush=True)
    if args.plan_only:
        return
    for k, arm in enumerate(arms):
        label = f"screen_{arm}_21mix"
        ckpt = train(arm, label, args.dataset, steps, env, results, saves, 60404 + 2 * k, args.seed)
        measured = summarize(results / (label + ".log"), True)
        if not measured.get("valid") or measured["completed_step"] != steps:
            raise RuntimeError(f"Check training and gradient probes for {arm}")
        run([sys.executable, str(HERE / "timings.py"), str(results)], results / "wave_timing.log", env)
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


if __name__ == "__main__":
    main()
