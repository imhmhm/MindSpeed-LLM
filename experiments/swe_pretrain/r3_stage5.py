"""One fixed-step WSD comparison per AILab backbone, only after completed cosine trials."""

import argparse
import fcntl
import os
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import local_matrix as base
from full_plan import check
from r3_matrix import idle
from matched_dev import training_view
from r3_plan import ARMS, read, score
from r3_results import interval, load


def comparison(row):
    check(
        row["tier"] == "2b"
        and row["trial"]["stage"] in (0, 4)
        and row["trial"]["mtp"]
        and not row["trial"]["tied"],
        "Expected a cosine LR control",
    )
    control = row["trial"]["name"]
    trial = dict(row["trial"], name=control + "_wsd", stage=5, scheduler="sr49_fixed", control=control)
    return dict(row, trial=trial, index=row["index"] + 100)


def select(rows, metrics, arms=ARMS):
    """Use the two-seed mean for selection and the same 3668 run for the paired contrast."""
    chosen = []
    for arm in arms:
        groups = {}
        for j in rows:
            if j["kind"] != "ailab" or j["arm"] != arm or j["trial"]["stage"] not in (0, 4):
                continue
            groups.setdefault(j["trial"]["variant"], {})[j["seed"]] = j
        check(
            len(groups) >= 4 and all(set(g) == {3668, 3669} for g in groups.values()),
            "Missing cosine control",
        )

        def metric(group):
            return mean(metrics[row["trial"]["name"]]["bpb"] for row in group.values())

        chosen.append(comparison(min(groups.values(), key=metric)[3668]))
    return chosen


def run_d2(dest, rows, execute):
    """Called with the R3 scheduler and quality locks held after the d2-only cosine sweep."""
    check(read(dest / "audit/sr49_schedule.json")["verified"], "Missing fixed-step LR audit")
    check(read(dest / "audit/wise_args.json")["wsd_rendered"] > 0, "Missing WSD launcher audit")
    expected = [j for j in read(dest / "shortlist.json")["jobs"] if j["arm"] == "d2"]
    metrics = read(dest / "analysis_2b_d2.json")["runs"]
    check(rows == expected and len(metrics) == len(rows), "Incomplete d2 cosine controls")
    for j in rows:
        check(score(dest, j) == metrics[j["trial"]["name"]]["bpb"], "Changed cosine control")
    jobs = select(rows, metrics, arms=("d2",))
    plan = dest / "stage5_d2.json"
    if plan.is_file():
        check(read(plan)["jobs"] == jobs, "Changed d2 WSD plan")
    else:
        base.dump(plan, dict(jobs=jobs))
    execute(jobs)
    j, = jobs
    name, control = j["trial"]["name"], j["trial"]["control"]
    view = training_view(j["kind"])
    bpb = score(dest, j)
    check(bpb is not None, "Missing WSD Dev score")
    base.dump(dest / "analysis_wsd_d2.json", {name: dict(
        control=control, wsd_bpb=bpb, cosine_bpb=metrics[control]["bpb"],
        evaluation_view=view, wsd_minus_cosine=interval(load(dest / name / view), load(dest / control / view)),
        timing=read(dest / name / "timings.json"),
    )})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cache", type=Path, default=Path("/cache/swe22_r2"))
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    dest = root / "results/swe_pretrain/r3"
    lock = (dest.parent / "quality.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check(read(dest / "status.json")["phase"] == "cosine_complete", "Finish the 0.4B and 2B queue first")
    check(read(dest / "audit/sr49_schedule.json")["verified"], "Missing fixed-step LR audit")
    check(read(dest / "audit/wise_args.json")["wsd_rendered"] > 0, "Missing WSD launcher audit")
    for tier, path in (("400m", "queue"), ("2b", "shortlist")):
        rows = read(dest / (path + ".json"))["jobs"]
        metrics = read(dest / ("analysis_" + tier + ".json"))["runs"]
        check(
            len(rows) == len(metrics) and (len(rows) == 32 if tier == "400m" else 48 <= len(rows) <= 56),
            "Incomplete stage",
        )
        for j in rows:
            check(score(dest, j) == metrics[j["trial"]["name"]]["bpb"], "Changed cosine control")
    jobs = select(rows, metrics)
    for j in jobs:
        print(j["trial"], flush=True)
    if not args.run:
        return
    base.root, base.cache, base.results = root, args.cache.resolve(), dest
    base.saves = root / "checkpoints/swe22/r3"
    base.a = SimpleNamespace(data_format="packed")
    os.environ.update(
        SWE_UPSTREAM=str(root.parent / "hf_data/swe_pretrain_20261214/upstream"),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    plan = dest / "stage5.json"
    if plan.is_file():
        check(read(plan)["jobs"] == jobs, "Changed WSD plan")
    else:
        base.dump(plan, dict(jobs=jobs))
    report = {}
    for j in jobs:
        trial = j["trial"]
        name, control = trial["name"], trial["control"]
        if score(dest, j) is None:
            idle()
            base.dump(dest / "stage5_state.json", dict(name=name, phase="running"))
            base.run_arm(**j)
        view = training_view(j["kind"])
        bpb = score(dest, j)
        check(bpb is not None, "Missing WSD Dev score")
        report[name] = dict(
            control=control,
            wsd_bpb=bpb,
            cosine_bpb=metrics[control]["bpb"],
            evaluation_view=view, wsd_minus_cosine=interval(load(dest / name / view), load(dest / control / view)),
            timing=read(dest / name / "timings.json"),
        )
        base.dump(dest / "analysis_wsd.json", report)
    base.dump(dest / "stage5_state.json", dict(phase="complete"))


if __name__ == "__main__":
    main()
