"""Exercise the real WiseMLOps argument renderer and both adaptive LR shortlist outcomes."""

import argparse
from pathlib import Path
import os
import subprocess
import sys
from types import SimpleNamespace
import json
from omegaconf import OmegaConf
import local_matrix as base
from local_wave import HERE, FRAMEWORK
from r3_plan import create, jobs, shortlists, ARMS, KINDS, OPTS, LRS, key
from r3_recipe import ablation
from r3_stage5 import comparison, select
from full_plan import check

sys.path.insert(0, str(FRAMEWORK / "wisemlops"))
import launch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("/cache/swe22_r2"))
    a = parser.parse_args()
    base.root = root = a.root.resolve()
    base.cache = cache = a.cache.resolve()
    base.results = out = root / "results/swe_pretrain/r3"
    base.saves = root / "checkpoints/swe22/r3"
    base.a = SimpleNamespace(data_format="packed")
    plan = create(cache, out.parent / "r2")
    launch_src = (FRAMEWORK / "wisemlops/jobs/webstudio_pretrain_ailab_swe_22m.sh").read_text()
    line = launch_src.split("python wisemlops/launch.py ", 1)[1]
    assert line.startswith("--config") and "torchrun" not in line
    entries = {}
    for arm in ARMS:
        entries[arm] = (
            "MA_NUM_GPUS=8; width="
            + str(680 if arm == "d2" else 576)
            + '; data_args=(); printf "%s\\0" '
            + line
        )
    variants = []
    for reverse in (False, True):
        scores = {
            (kind, arm, key(opt, lr)): (abs(i - (2 if reverse and arm == "d2" else 1)) + 0.02 * i)
            for kind in KINDS
            for arm in ARMS
            for opt in OPTS
            for i, lr in enumerate(LRS)
        }
        choice = shortlists(scores)
        long = jobs(plan["budgets"], "2b", choice)
        check(len(long) == (56 if reverse else 48), "LR selection")
        synthetic = {
            j["trial"]["name"]: {"bpb": 1 + j["trial"]["lr"] * (1 if j["arm"] == "d2" else -1)}
            for j in long
        }
        chosen = select(long, synthetic)
        check(len(chosen) == 2 and chosen[0]["trial"]["lr"] < chosen[1]["trial"]["lr"], "WSD control")
        variants.extend(long)
    fixed = {
        j["trial"]["name"]: comparison(j)
        for j in variants
        if j["seed"] == 3668 and j["kind"] == "ailab" and j["trial"]["stage"] in (0, 4)
    }
    os.chdir(FRAMEWORK)
    results = {}
    for job in plan["jobs"] + variants + list(fixed.values()):
        tr = job["trial"]
        sample = base.run_arm(**job, preview=True)
        cmd = sample["command"]
        test = subprocess.run(
            ["bash", "-c", entries[job["arm"]], "--", *cmd[3:]], check=True, capture_output=True
        )
        opts = test.stdout.decode().rstrip("\0").split("\0")
        check(opts[0] == "--config", str(opts[:2]))
        cfg = OmegaConf.merge(OmegaConf.load(opts[1]), OmegaConf.from_cli(opts[2:]))
        data = cache / ("ml_data__" + cfg.tokenizer_tag)
        launch.resolve_data_source(cfg, str(data))
        cfg.save = str(base.saves / tr["name"])
        cfg["tokenizer-name-or-path"] = str(cache / "hf_model" / cfg.model_name)
        launch.validate(cfg)
        argv = launch.render_args(cfg)

        def get(name):
            return argv[argv.index("--" + name) + 1]

        check(Path(get("data-path")).is_file(), "Input stream missing")
        check(int(get("global-batch-size")) == 8 and int(get("seq-length")) == 32768, "Shape")
        check(int(get("train-iters")) == job["steps"] and int(get("seed")) == job["seed"], "Horizon")
        check(
            (
                "--untie-embeddings-and-output-weights" in argv
                if not tr["tied"]
                else "--untie-embeddings-and-output-weights" not in argv
            ),
            "Tying",
        )
        wsd = tr.get("scheduler") == "sr49_fixed"
        floor = 0.015 if wsd else 0.1
        check(
            get("optimizer") == tr["optimizer"]
            and abs(float(get("lr")) - tr["lr"]) < 1e-10
            and abs(float(get("min-lr")) - tr["lr"] * floor) < 1e-10,
            "Peak LR",
        )
        if wsd:
            check(
                get("lr-decay-style") == "WSD"
                and get("lr-wsd-decay-style") == "linear"
                and int(get("lr-wsd-decay-iters")) == round(0.78 * job["steps"])
                and "--lr-warmup-fraction" not in argv
                and int(get("lr-warmup-iters")) == 30,
                "Fixed-step WSD launch",
            )
        else:
            check(
                get("lr-decay-style") == "cosine" and float(get("lr-warmup-fraction")) == 0.02, "Schedule"
            )
        check(sample["actual_tokens"] + sample["padding"] == sample["tokens"], "Trailing positions")
        os.environ.update(
            SWE_SR49_FIXED=str(int(wsd)),
            SWE_R3="1",
            SWE_ARM=job["arm"],
            SWE_TIE=str(int(tr["tied"])),
            SWE_MTP=str(int(tr["mtp"])),
            SWE_PAIRED_PREFIX=json.dumps(job["limit"]),
            SWE_LOSS="swarm",
        )
        settings = ablation(
            SimpleNamespace(
                optimizer=get("optimizer"),
                lr_decay_style=get("lr-decay-style"),
                untie_embeddings_and_output_weights="--untie-embeddings-and-output-weights" in argv,
                lr_warmup_fraction=None if wsd else float(get("lr-warmup-fraction")),
                muon_legacy_matched_adamw_rms=float(cfg.get("muon-legacy-matched-adamw-rms", 0.2)),
            )
        )
        results[tr["name"]] = dict(**settings, steps=job["steps"], lr=float(get("lr")))
    report = dict(
        passed=True,
        rendered=32 + len(variants),
        unique=len(results) - len(fixed),
        wsd_rendered=len(fixed),
        cases=results,
    )
    base.dump(out / "audit/wise_args.json", report)
    print("Verified launcher combinations", report["rendered"], report["unique"])


if __name__ == "__main__":
    main()
