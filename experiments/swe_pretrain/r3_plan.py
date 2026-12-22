"""Plan equal-session contrasts with one LR shortlist shared across both backbones."""

from collections import defaultdict
import json

from d2_layout import DEFAULT, model_code
from full_plan import check
from paired_budget import budget
from matched_dev import training_view

ARMS = ("d2", "inkling")
KINDS = ("copy", "ailab")
LRS = (0.0003, 0.0006, 0.0012)
OPTS = ("adam", "muon-legacy")
SEEDS = (3668, 3669)


def read(p):
    return json.loads(p.read_text())


def key(opt, lr):
    return ("adam" if opt == "adam" else "muon") + str(round(lr * 1e4))


def shortlists(scores):
    """Union of arm winners plus best aggregate runner-up when they agree."""
    selected = {}
    for kind in KINDS:
        selected[kind] = {}
        for opt in OPTS:

            def value(arm, lr):
                return scores[(kind, arm, key(opt, lr))]

            winners = {min(LRS, key=lambda lr: value(arm, lr)) for arm in ARMS}
            if len(winners) == 1:
                winners.add(
                    min(
                        (x for x in LRS if x not in winners),
                        key=lambda lr: sum(value(arm, lr) for arm in ARMS),
                    )
                )
            selected[kind][opt] = sorted(winners)
    return selected


def variants(choices, kind):
    rows = [
        (0, "adam3", "adam", LRS[0], True, False),
        (2, "nomtp", "adam", LRS[0], False, False),
        (3, "tied", "adam", LRS[0], True, True),
    ]
    for opt in OPTS:
        for lr in choices[kind][opt] if choices else LRS:
            label = key(opt, lr)
            if label != "adam3":
                rows.append((4, label, opt, lr, True, False))
    return rows


def jobs(pairs, tier, choices=None):
    check(tier in ("400m", "2b") and ((tier == "400m") == (choices is None)), "Wrong stage")
    ref = pairs["tiers"][tier]
    rows = []
    for kind in KINDS:
        limit = dict(
            kind=kind,
            docs=ref["docs"],
            tokens=ref[kind]["tokens"],
            session_order_sha256=ref["session_order_sha256"],
        )
        for stage, variant, opt, lr, mtp, tied in variants(choices, kind):
            for arm in ARMS:
                for seed in (SEEDS[:1] if tier == "400m" else SEEDS):
                    name = f"{kind}_{arm}_{tier}_s{seed}_{variant}"
                    trial = dict(
                        name=name, stage=stage, variant=variant, optimizer=opt, lr=lr, mtp=mtp, tied=tied
                    )
                    rows.append(
                        dict(
                            kind=kind,
                            arm=arm,
                            tier=tier,
                            steps=ref[kind]["steps"],
                            seed=seed,
                            limit=limit,
                            trial=trial,
                        )
                    )
    rows.sort(
        key=lambda j: (
            j["trial"]["stage"],
            j["seed"],
            j["trial"]["optimizer"],
            j["trial"]["lr"],
            j["arm"],
            j["kind"],
        )
    )
    for i, j in enumerate(rows):
        j["index"] = i + (0 if tier == "400m" else 32)
    check(len({j["trial"]["name"] for j in rows}) == len(rows), "Duplicate run")
    return rows


def score(folder, job):
    name = job["trial"]["name"]
    run = folder / name
    view = training_view(job["kind"])
    if not (run / view / "summary.json").exists():
        return None
    p = read(run / "plan.json")
    m = read(run / "timings.json")
    check(
        p["trial"] == job["trial"]
        and p["paired_prefix"] == job["limit"]
        and p["steps"] == job["steps"] == m["completed_step"]
        and m["valid"]
        and p["arm"] == job["arm"]
        and p["seed"] == job["seed"],
        "Incomplete run " + name,
    )
    result = read(run / view / "summary.json")
    code = model_code(job["arm"], job["trial"].get("pattern", DEFAULT))
    check(p.get("model_code", code) == result.get("model_code", code) == code, "Wrong layout " + name)
    # Existing summaries predate the renderer hash. Only admit those from legacy plans.
    template = result.get("template_sha256")
    if "evaluation_view" not in p and "template_sha256" not in result:
        template = p["template_sha256"]
    check(
        result["evaluation_view"] == p.get("evaluation_view", view) == view
        and result["N"] == 495 and result["context"] == 32768
        and result["arm"] == job["arm"]
        and result["tokenizer_sha256"] == p["tokenizer_sha256"]
        and template == p["template_sha256"]
        and f'/{name}/iter_{job["steps"]:07d}/' in result["checkpoint"],
        "Wrong score " + name,
    )
    check(
        result["argument_bytes"] == 6968299 and 0 < result["agentic_bpb"] < float("inf"),
        "Invalid matched Dev",
    )
    return result["agentic_bpb"]


def estimates(r2, jobs_list):
    hours = defaultdict(float)
    for j in jobs_list:
        base = f'{j["kind"]}_{j["arm"]}'
        timing = r2 / (base + "_" + j["tier"] + "_s3668") / "timings.json"
        if not timing.exists():
            timing = r2 / (base + "_400m_s3668") / "timings.json"
        speed = read(timing)["all_steps_tokens_s_npu"]
        hours[base] += 32768 * j["steps"] / speed / 3600
    return dict(
        wall_hours=sum(hours.values()), card_hours=8 * sum(hours.values()), by_arm_hours=dict(hours)
    )


def create(cache, r2):
    pairs = budget(cache, cache, short=True)
    pinned = read(r2 / "copy_full_v1/budgets.json")
    for name, matched in pairs["tiers"].items():
        check(pinned["tiers"][name] == matched, "Budget not matched with full data")
    check(read(r2 / "copy_full_v1/paired_audit.json")["passed"], "Unverified padded targets")
    small = jobs(pairs, "400m")
    options = [{k: {o: list(window) for o in OPTS} for k in KINDS} for window in (LRS[:2], LRS[1:])]
    future = [jobs(pairs, "2b", s) for s in options]
    return dict(
        budgets=pairs,
        jobs=small,
        short_estimate=estimates(r2, small),
        long_estimates=[dict(runs=len(group), **estimates(r2, group)) for group in future],
        lr_candidates=LRS,
        long_seeds=SEEDS,
    )
