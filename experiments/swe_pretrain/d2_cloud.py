"""Validate the WiseMLOps d2 tied/no-MTP recipe and its actual DP probe."""

import json
import math
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

from full_plan import check

TOKENS = 78_398_042_433
PARAMETERS = 55_827_200
LENGTH = 32768


def prefix():
    limit = json.loads(os.environ["SWE_PAIRED_PREFIX"])
    check(
        limit["kind"] == "ailab" and limit["docs"] == 1756559 and limit["tokens"] == TOKENS,
        "Expected the entire AILab release",
    )
    return limit


def render(argv):
    from omegaconf import OmegaConf
    from r3_recipe import ablation
    import launch

    check(argv[0] == "--config", "Missing config")
    world = int(os.environ["MA_NUM_GPUS"]) * int(os.getenv("MA_NUM_HOSTS", "1"))
    steps = math.ceil(TOKENS / (world * LENGTH))
    limit = prefix()
    for probe in (True, False):
        options = argv[2:] + (["exit-interval=120", "save-interval=120"] if probe else [])
        cfg = OmegaConf.merge(OmegaConf.load(argv[1]), OmegaConf.from_cli(options))
        data = Path(cfg.mount_dataset_ml_data) / ("ml_data__" + cfg.tokenizer_tag)
        launch.resolve_data_source(cfg, str(data))
        cfg.save = os.environ["SWE_SAVE"]
        cfg["tokenizer-name-or-path"] = str(Path(cfg.mount_dataset_mtp_task) / "hf_model" / cfg.model_name)
        launch.validate(cfg)
        flags = launch.render_args(cfg)

        def get(k):
            return flags[flags.index("--" + k) + 1]

        path = Path(get("data-path"))
        indexed = os.environ["SWE_DATA_FORMAT"] == "indexed"
        check((Path(str(path) + ".bin") if indexed else path).is_file(), "Incorrect training path")
        check(
            cfg.entry == "experiments/swe_pretrain/train.py"
            and cfg.model_name == cfg.tokenizer_tag == "ailab_swe_r2"
            and os.environ["SWE_ARM"] == "d2"
            and os.environ["SWE_MANIFEST"] == "ready.json",
            "Wrong model or data",
        )
        required = {
            "train-iters": steps,
            "global-batch-size": world,
            "seq-length": LENGTH,
            "micro-batch-size": 1,
            "tensor-model-parallel-size": 1,
            "pipeline-model-parallel-size": 1,
            "context-parallel-size": 1,
            "ffn-hidden-size": 680,
            "hidden-size": 512,
            "num-layers": 12,
            "save-interval": 120 if probe else math.ceil(2e9 / (world * LENGTH)),
            "lr": 0.0012,
            "min-lr": 0.00012,
            "lr-warmup-fraction": 0.02,
            "clip-grad": 1.0,
            "weight-decay": 0.1,
            "adam-beta1": 0.9,
            "adam-beta2": 0.95,
        }
        for key, value in required.items():
            check(float(get(key)) == value, "Incorrect flag " + key)
        check(
            (get("exit-interval") == "120" if probe else "--exit-interval" not in flags)
            and "--bf16" in flags,
            "Unexpected run length or dtype",
        )
        settings = ablation(
            SimpleNamespace(
                optimizer=get("optimizer"),
                lr_decay_style=get("lr-decay-style"),
                untie_embeddings_and_output_weights="--untie-embeddings-and-output-weights" in flags,
                lr_warmup_fraction=float(get("lr-warmup-fraction")),
            )
        )
        check(
            settings["tied"]
            and not settings["mtp"]
            and settings["optimizer"] == "adam"
            and settings["scheduler"] == "cosine"
            and settings["input_scale"] == 0.02 * math.sqrt(512),
            "Wrong R3 profile",
        )
        print(
            json.dumps(
                dict(
                    phase="probe" if probe else "full",
                    world=world,
                    settings=settings,
                    data=str(path),
                    seed=int(get("seed")),
                    limit=limit,
                    flags=required,
                    save=cfg.save,
                )
            ),
            flush=True,
        )


def gradients(log):
    rank = int(os.getenv("VC_TASK_INDEX", "0"))
    width = int(os.environ["MA_NUM_GPUS"])
    # The training hooks check non-zero finite gradients before printing.
    seen = set(map(int, re.findall(r"SWE gradient probe rank (\d+):", log)))
    check(
        seen == set(range(rank * width, (rank + 1) * width)),
        f"Missing gradient checks on node {rank}: {seen}",
    )


def probe_stats(log, world, horizon):
    from timings import STEP

    rows = {
        int(i): (int(n), float(ms), int(batch), int(skip), int(nan))
        for i, n, ms, batch, skip, nan in STEP.findall(log)
    }
    check(set(rows) == set(range(1, 121)), "Incomplete 120-step log")
    check("mtp2 loss:" not in log and "mtp3 loss:" not in log, "Unexpected MTP loss")
    check(
        all(
            n == horizon and batch == world and 0 < ms < math.inf and skip == nan == 0
            for n, ms, batch, skip, nan in rows.values()
        ),
        "Invalid probe steps, skipped steps or NaNs",
    )
    losses = re.findall(r"\blm loss:\s+(\S+)", log)
    check(len(losses) == 120 and all(math.isfinite(float(x)) for x in losses), "Invalid LM loss")
    seconds = sum(rows[i][1] for i in range(21, 121)) / 1000
    return dict(
        steady_window=[21, 120],
        tokens_s_npu=100 * LENGTH / seconds,
        estimated_remaining_train_hours=(horizon - 120) * seconds / 360000,
    )


def validate_state(obj, recipe, step, world, horizon, seed):
    import torch
    from r3_recipe import ablation

    a = obj["args"]
    check(
        horizon == math.ceil(TOKENS / (world * LENGTH))
        and a.train_iters == a.lr_decay_iters == horizon
        and a.seed == seed
        and a.global_batch_size == world
        and a.seq_length == LENGTH
        and a.micro_batch_size
        == a.tensor_model_parallel_size
        == a.pipeline_model_parallel_size
        == a.context_parallel_size
        == 1
        and a.bf16
        and a.optimizer == "adam"
        and a.lr == 0.0012
        and a.min_lr == 0.00012
        and a.lr_decay_style == "cosine"
        and a.lr_warmup_fraction == 0.02
        and a.weight_decay == 0.1
        and (a.adam_beta1, a.adam_beta2, a.clip_grad) == (0.9, 0.95, 1.0),
        "Unexpected checkpoint hyperparameters",
    )
    check(
        obj["iteration"] == step
        and a.consumed_train_samples == obj["opt_param_scheduler"]["num_steps"] == step * world
        and obj["rng_state"],
        "Missing RNG state or bad schedule/data cursor",
    )
    check(
        recipe["ablation"] == ablation(a)
        and recipe["ablation"]["tied"]
        and not recipe["ablation"]["mtp"]
        and recipe["arm"] == "d2"
        and recipe["train"]["paired_prefix"] == prefix()
        and recipe["train"]["tokens"] == TOKENS
        and recipe["objective"] == "swarm",
        "Wrong recipe or input stream",
    )
    model = obj["model"]
    check(
        "backbone.embed.weight" not in model
        and tuple(model["backbone.lm_head.weight"].shape) == (64509, 512)
        and not any(name.startswith("horizons.") for name in model),
        "Unshared vocabulary or MTP in checkpoint",
    )
    check(
        all(torch.isfinite(t).all() for t in model.values() if torch.is_tensor(t)), "Non-finite parameter"
    )
    states = obj["optimizer"]["optimizer"]["state"]
    for key in ("exp_avg", "exp_avg_sq"):
        check(
            sum(x[key].numel() for x in states.values()) == PARAMETERS
            and all(torch.isfinite(x[key]).all() for x in states.values()),
            "Unexpected Adam state " + key,
        )


def verify(step, world, horizon, seed):
    import torch

    save = Path(os.environ["SWE_SAVE"])
    check(int((save / "latest_checkpointed_iteration.txt").read_text()) == step, "Unexpected checkpoint")
    path = save / f"iter_{step:07d}" / "mp_rank_00/model_optim_rng.pt"
    obj = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    validate_state(obj, json.loads((save / "recipe.json").read_text()), step, world, horizon, seed)
    report = dict(step=step, world=world, horizon=horizon, seed=seed, parameters=PARAMETERS, verified=True)
    if step == 120:
        report.update(probe_stats((save / "probe.log").read_text(errors="replace"), world, horizon))
    out = save / ("probe.json" if step == 120 else "last_verified.json")
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("SWE verified", json.dumps(report), flush=True)


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    if command == "render":
        render(rest)
    elif command == "gradients":
        gradients(Path(rest[0]).read_text(errors="replace"))
    elif command == "verify":
        verify(*map(int, rest))
    else:
        raise ValueError(command)
