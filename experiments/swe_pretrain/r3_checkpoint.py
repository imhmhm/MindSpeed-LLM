"""Read a real 120-step native checkpoint before continuing each short trial."""

import json
import sys
from full_plan import check
from d2_layout import LFM12
from swe_arch import LEGACY_FFN, checkpoint_width
from local_wave import FRAMEWORK, get_checkpoint


def verify_probe(save, folder, trial, audit):
    # The scheduler often runs from the experiment ledger, outside the framework.
    # Native checkpoint metadata includes Megatron types during unpickling.
    if str(FRAMEWORK) not in sys.path:
        sys.path.insert(0, str(FRAMEWORK))
    import torch

    path = get_checkpoint(save, 120)
    out = folder / "probe_checkpoint.json"
    plan = json.loads((folder / "plan.json").read_text())
    batch = plan.get("global_batch", 8)
    samples = 120 * batch
    if not path:
        receipt = json.loads(out.read_text()) if out.is_file() else {}
        check(
            receipt.get("passed") and receipt["trial"] == trial and receipt["consumed_samples"] == samples,
            "Missing precision and optimizer probe receipt",
        )
        return
    obj = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    args = obj["args"]
    recipe = json.loads((save / "recipe.json").read_text())
    setting = recipe["ablation"]
    state = obj["model"]
    width = checkpoint_width(obj, recipe)
    if "pattern" in trial:
        check(setting["pattern"] == trial["pattern"], "Wrong checkpoint layout")
        for i, kind in enumerate(trial["pattern"]):
            check((f"backbone.layers.{i}.taps" in state) == (kind == "c"), "Wrong convolution placement")
    check(
        obj["iteration"] == 120
        and args.consumed_train_samples == samples
        and args.global_batch_size == recipe["global_batch"] == batch
        and args.micro_batch_size == 1 and args.world_size == 8
        and obj["rng_state"]
        and obj["opt_param_scheduler"]["num_steps"] == samples,
        "Probe cursor or RNG mismatch",
    )
    wsd = trial.get("scheduler") == "sr49_fixed"
    floor = 0.015 if wsd else 0.1
    if wsd:
        sched = obj["opt_param_scheduler"]
        check(
            sched["lr_decay_style"] == setting["scheduler"] == "sr49_fixed"
            and sched["sr49_batch"] == 8
            and sched["sr49_horizon"] == plan["steps"]
            and args.lr_warmup_iters == 30,
            "Not using fixed step sr-49",
        )
    check(
        args.optimizer == trial["optimizer"] == setting["optimizer"]
        and args.lr_decay_style == ("WSD" if wsd else "cosine")
        and args.lr_warmup_fraction == (None if wsd else 0.02)
        and abs(args.lr - trial["lr"]) < 1e-10
        and abs(args.min_lr - trial["lr"] * floor) < 1e-10
        and args.train_iters == plan["steps"] == args.lr_decay_iters,
        "Optimizer or LR changed",
    )
    check(recipe["train"]["paired_prefix"] == plan["paired_prefix"], "Wrong session prefix")
    check(
        ("backbone.embed.weight" not in state) == trial["tied"] == setting["tied"]
        and "backbone.lm_head.weight" in state,
        "Incorrect vocabulary sharing",
    )
    check(
        any(k.startswith("horizons.") for k in state) == trial["mtp"] == setting["mtp"],
        "MTP architecture mismatch",
    )
    ref = json.loads((audit / ("cpu_" + plan["tokenizer"] + ".json")).read_text())
    variant = ("tied" if trial["tied"] else "base") if trial["mtp"] else "nomtp"
    expected = dict(ref[plan["arm"]]["variants"][variant]["numel"])
    # The reference audit used the original width. All three SwiGLU matrices route to Muon.
    expected["muon"] += 12 * 3 * 512 * (width - LEGACY_FFN[plan["arm"]])
    if trial["tied"] and not trial["mtp"]:
        # The untied no-MTP audit has one extra vocabulary matrix in the AdamW group.
        expected["adamw"] -= state["backbone.lm_head.weight"].numel()
    if trial.get("pattern") == LFM12:
        # One S -> C. The mix output grows from 768 to 1536. Replace K/V taps and Q/K norms.
        expected["muon"] += 512 * (1536 - 768)
        expected["adamw"] += 7 * 512 - 2 * (4 * 128 + 64)
    if args.optimizer == "muon-legacy":
        check(setting["muon_rms"] == args.muon_legacy_matched_adamw_rms == trial.get("muon_rms", 0.2),
              "Wrong Muon step scale")
    opt = obj["optimizer"]["optimizer"]
    counts = dict(muon=0, adamw=0)
    seen = set()
    for group in opt["param_groups"]:
        is_matrix = group.get("use_muon", False)
        if is_matrix:
            check(group["matched_adamw_rms"] == setting["muon_rms"], "Wrong saved projection scale")
        key = "muon" if is_matrix else "adamw"
        moment = (
            "muon_buffer"
            if is_matrix
            else ("adamw_exp_avg" if args.optimizer == "muon-legacy" else "exp_avg")
        )
        for i in group["params"]:
            check(i not in seen, "Double parameter registration")
            seen.add(i)
            buf = opt["state"][i][moment]
            check(torch.isfinite(buf).all(), "Non-finite optimizer state")
            counts[key] += buf.numel()
    if args.optimizer == "adam":
        expected = dict(adamw=sum(expected.values()), muon=0)
    check(counts == expected, f"Unexpected optimizer split {counts}, expected {expected}")
    data = dict(trial=trial, counts=counts, consumed_samples=samples, iteration=120, passed=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(out)
