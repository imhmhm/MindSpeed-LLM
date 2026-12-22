"""Validate the WiseMLOps d2 tied/no-MTP recipe and its actual DP probe."""

import json
import math
import os
from pathlib import Path
import re
import sys
import time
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
    probe_end = int(os.environ.get("SWE_PROBE_END", "120"))
    for probe in (True, False):
        options = argv[2:] + ([f"exit-interval={probe_end}", f"save-interval={probe_end}"] if probe else [])
        cfg = OmegaConf.merge(OmegaConf.load(argv[1]), OmegaConf.from_cli(options))
        data = Path(cfg.mount_dataset_ml_data) / ("ml_data__" + cfg.tokenizer_tag)
        launch.resolve_data_source(cfg, str(data))
        cfg.save = os.environ["SWE_SAVE"]
        check(cfg.get("preloaded_tokenizer_dir") == os.environ["SWE_TOKENIZER_DIR"],
              "Expected the locally verified tokenizer")
        launch.prepare_tokenizer(cfg, cfg.mount_dataset_mtp_task)
        launch.validate(cfg)
        flags = launch.render_args(cfg)

        def get(k):
            return flags[flags.index("--" + k) + 1]

        path = Path(get("data-path"))
        indexed = os.environ["SWE_DATA_FORMAT"] == "indexed"
        task = Path(os.environ["SWE_ASSETS"])
        check(
            os.environ["USE_OBS"] == "0"
            and cfg.copy_data_to_cache is False
            and cfg.sync_ckpt.enable is False
            and cfg.enable_tensorboard is False
            and cfg.enable_swanlab is False
            and Path(cfg.mount_dataset_mtp_task) == task
            and Path(cfg.mount_dataset_ml_data) == Path(os.environ["SWE_DATA"])
            and get("tokenizer-name-or-path") == os.environ["SWE_TOKENIZER_DIR"]
            and "--preloaded_tokenizer_dir" not in flags
            and Path(get("data-cache-path")) == task / "megatron_data_cache"
            and Path(cfg.save).parent == task / "ckpt/mcore"
            and Path(os.environ["SWE_DEV"]) == data / "swe_dev_local"
            and Path(os.environ["SWE_UPSTREAM"]) == data / "swe_reference"
            and path.parent == data / ("swe_pretrain_21mix_indexed" if indexed else "swe_pretrain_21mix"),
            "Wrong warmup, cache, checkpoint or logging configuration",
        )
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
            "save-interval": probe_end if probe else math.ceil(2e9 / (world * LENGTH)),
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
            (get("exit-interval") == str(probe_end) if probe else "--exit-interval" not in flags)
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
                    tokenizer=get("tokenizer-name-or-path"),
                    data_cache=get("data-cache-path"),
                    copy_data_to_cache=cfg.copy_data_to_cache,
                    sync_ckpt=cfg.sync_ckpt.enable,
                    tensorboard=cfg.enable_tensorboard,
                    swanlab=cfg.enable_swanlab,
                    seed=int(get("seed")),
                    limit=limit,
                    flags=required,
                    save=cfg.save,
                )
            ),
            flush=True,
        )


def gradient_ranks(log):
    # The training hooks check non-zero finite gradients before printing.
    return set(map(int, re.findall(r"SWE gradient probe rank (\d+):", log)))


def gradients(log, rank=None):
    if rank is None:
        rank = int(os.getenv("VC_TASK_INDEX", "0"))
    width = int(os.environ["MA_NUM_GPUS"])
    seen = gradient_ranks(log)
    check(
        seen == set(range(rank * width, (rank + 1) * width)),
        f"Missing gradient checks on node {rank}: {seen}",
    )


def probe_stats(log, world, horizon, end=120):
    from timings import STEP

    matches = STEP.findall(log)
    rows = {
        int(i): (int(n), float(ms), int(batch), int(skip), int(nan))
        for i, n, ms, batch, skip, nan in matches
    }
    expected = set(range(end - 119, end + 1))
    check(
        len(matches) == 120 and set(rows) == expected,
        f"Expected steps {end-119}..{end} from rank {world-1}, parsed {len(matches)} rows, "
        f"first missing steps: {sorted(expected - set(rows))[:10]}",
    )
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
    seconds = sum(rows[i][1] for i in range(end - 99, end + 1)) / 1000
    return dict(
        steady_window=[end - 99, end],
        tokens_s_npu=100 * LENGTH / seconds,
        estimated_remaining_train_hours=(horizon - end) * seconds / 360000,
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


def probe_logs(save, step, world):
    """MindSpeed prints optimizer-step metrics on the last global rank only."""
    folder = save / "probe_logs" / f"step_{step:07d}"
    if step == 120 and not folder.exists():
        # A completed probe from the old single-host launcher.
        return (save / "probe.log").read_text(errors="replace")
    width = int(os.environ["MA_NUM_GPUS"])
    check(width > 0 and world > 0 and world % width == 0, "Invalid worker count")
    seen = set()
    last_log = None
    for node in range(world // width):
        log = (folder / f"worker-{node}.log").read_text(errors="replace")
        ranks = gradient_ranks(log)
        check(len(ranks) == width and not ranks.intersection(seen), f"Missing or repeated ranks on worker {node}")
        seen.update(ranks)
        # WiseMLOps can reorder node ranks during launch. Use the ranks actually logged.
        if world - 1 in ranks:
            last_log = log
    check(seen == set(range(world)) and last_log is not None, f"Incomplete gradient checks: {seen}")
    return last_log


def verify(step, world, horizon, seed, *, legacy=False):
    import torch

    save = Path(os.environ["SWE_SAVE"])
    check(int((save / "latest_checkpointed_iteration.txt").read_text()) == step, "Unexpected checkpoint")
    path = save / f"iter_{step:07d}" / "mp_rank_00/model_optim_rng.pt"
    obj = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    validate_state(obj, json.loads((save / "recipe.json").read_text()), step, world, horizon, seed)
    report = dict(step=step, world=world, horizon=horizon, seed=seed, parameters=PARAMETERS, verified=True)
    if legacy:
        log = (save / "probe.log").read_text(errors="replace")
        check(
            step == 120 and world > int(os.environ["MA_NUM_GPUS"])
            and re.search(r"successfully saved checkpoint from iteration\s+120\b", log)
            and "elapsed time per iteration" not in log
            and not (save / "probe.json").exists(),
            "Only a legacy worker-0-only log can schedule the 121..240 probe",
        )
        gradients(log, 0)
        check(all(g["step"] == 120 for g in obj["optimizer"]["optimizer"]["param_groups"]),
              "Incomplete Adam steps at recovery")
        print("SWE validated step 120 state. Missing worker metrics, measuring steps 121..240.", flush=True)
        return
    is_probe = step in (120, 240)
    if is_probe:
        report.update(probe_stats(probe_logs(save, step, world), world, horizon, step))
    out = save / ("probe.json" if is_probe else "last_verified.json")
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("SWE verified", json.dumps(report), flush=True)


def collect(step, world, horizon, seed):
    """Publish one log per worker and gate continuation on the verified global probe."""
    from ma_utils import BarrierContextManager

    rank = int(os.getenv("VC_TASK_INDEX", "0"))
    nodes = int(os.getenv("MA_NUM_HOSTS", "1"))
    check(nodes * int(os.environ["MA_NUM_GPUS"]) == world, "Wrong probe topology")
    folder = Path(os.environ["SWE_SAVE"]) / "probe_logs" / f"step_{step:07d}"
    job = re.sub(r"-vc\d+$", "", os.getenv("MA_VJ_NAME", "single"))
    check(re.fullmatch(r"[A-Za-z0-9_-]+", job), "Invalid job name")
    flags = folder / ("flags_" + job)
    flags.mkdir(parents=True, exist_ok=True)
    with BarrierContextManager(flag_path=str(flags), node_rank=rank, nnodes=nodes, sleep=2):
        (folder / f"worker-{rank}.log").write_bytes(Path("probe.log").read_bytes())
    # Do not start a second launch on workers while rank 0 is still checking the checkpoint.
    if rank == 0:
        try:
            verify(step, world, horizon, seed)
        except Exception:
            (flags / "failed").touch()
            raise
        (flags / "verified").touch()
    else:
        deadline = time.monotonic() + 600
        while not (flags / "verified").is_file():
            check(not (flags / "failed").is_file(), "Probe verification failed on worker 0")
            check(time.monotonic() < deadline, "Timed out waiting for probe verification on worker 0")
            time.sleep(2)


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    if command == "render":
        render(rest)
    elif command == "gradients":
        gradients(Path(rest[0]).read_text(errors="replace"))
    elif command == "verify":
        verify(*map(int, rest))
    elif command == "resume":
        step, world, horizon, seed, end = map(int, rest)
        verify(step, world, horizon, seed, legacy=step == 120 and end == 240)
    elif command == "collect":
        collect(*map(int, rest))
    else:
        raise ValueError(command)
