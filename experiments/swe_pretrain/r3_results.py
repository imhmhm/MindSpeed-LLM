"""Report trial-level results, paired repository intervals and cross-backbone LR checks."""

from collections import defaultdict
from itertools import combinations
import json
from statistics import mean

import numpy as np
from compare_scores import load
from d2_layout import DEFAULT, model_code
from full_plan import check
from matched_dev import training_view
from r3_plan import ARMS, KINDS, OPTS, read, score


def interval(left, right):
    check(len(left) == 495 and set(left) == set(right), "Inconsistent Dev documents")
    repos = defaultdict(lambda: [0.0, 0])
    for uid in sorted(left):
        a, b = left[uid], right[uid]
        check((a["repo"], a["argument_bytes"]) == (b["repo"], b["argument_bytes"]), "Dev changed")
        pair = repos[a["repo"]]
        pair[0] += a["bits"] - b["bits"]
        pair[1] += a["argument_bytes"]
    x = np.asarray(list(repos.values()))
    check(len(x) == 66 and x[:, 1].sum() == 6968299, "Wrong bootstrap population")
    rng = np.random.default_rng(3668)
    totals = x[rng.integers(0, len(x), size=(10000, len(x)))].sum(axis=1)
    return dict(
        delta=float(x[:, 0].sum() / x[:, 1].sum()),
        ci95=np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975]).tolist(),
    )


def analyze(folder, rows, tier, arms=ARMS):
    check(arms in (ARMS, ("d2",)) and {j["arm"] for j in rows} == set(arms), "Unexpected arms")
    records, dev, comparisons = {}, {}, {}
    for j in rows:
        tr = j["trial"]
        name = tr["name"]
        value = score(folder, j)
        check(value is not None and j["tier"] == tier, "Incomplete stage")
        timing = read(folder / name / "timings.json")
        seconds = timing["reported_train_seconds"]
        check(seconds > 0 and timing["npu"] == 8, "Unexpected timing receipt")
        records[name] = dict(
            **tr,
            arm=j["arm"],
            model_code=model_code(j["arm"], tr.get("pattern", DEFAULT)),
            kind=j["kind"],
            seed=j["seed"],
            steps=j["steps"],
            tokens=j["limit"]["tokens"],
            bpb=value,
            evaluation_view=training_view(j["kind"]),
            throughput=timing["all_steps_tokens_s_npu"],
            actual_tokens_per_second_per_npu=j["limit"]["tokens"] / (8 * seconds),
            sessions_per_second=j["limit"]["docs"] / seconds,
            training_hours=seconds / 3600,
            training_card_hours=seconds * 8 / 3600,
        )
        dev[name] = load(folder / name / training_view(j["kind"]))

    def compare(l, r):
        tag = l + "__minus__" + r
        if tag not in comparisons:
            comparisons[tag] = interval(dev[l], dev[r])
        return comparisons[tag]

    lr_review = {}
    seeds = sorted({j["seed"] for j in rows})
    for kind in KINDS:
        leaders = {}
        for arm in arms:
            for seed in seeds:
                base = f"{kind}_{arm}_{tier}_s{seed}_adam3"
                for label in ("tied", "nomtp"):
                    compare(base.removesuffix("adam3") + label, base)
            for opt in OPTS:
                trials = [
                    x
                    for x in records.values()
                    if x["kind"] == kind
                    and x["arm"] == arm
                    and x["optimizer"] == opt
                    and x["stage"] in (0, 4)
                ]
                table = defaultdict(dict)
                for x in trials:
                    table[x["lr"]][x["seed"]] = x["name"]
                check(all(sorted(v) == seeds for v in table.values()), "Missing seed")
                means = {lr: mean(records[n]["bpb"] for n in group.values()) for lr, group in table.items()}
                best = min(means, key=means.get)
                leaders[arm, opt] = best, table
                lr_review[f"{kind}_{arm}_{opt}"] = dict(best_tested=best, means=means)
                for a, b in combinations(sorted(table), 2):
                    for seed in seeds:
                        compare(table[a][seed], table[b][seed])
            for seed in seeds:

                def winner(opt):
                    rate, table = leaders[arm, opt]
                    return table[rate][seed]

                compare(winner("muon-legacy"), winner("adam"))
        if len(arms) == 1:
            continue
        for opt in OPTS:
            peaks = {a: leaders[a, opt][0] for a in ARMS}
            strong = len(seeds) == 2 and len(set(peaks.values())) > 1
            if len(set(peaks.values())) > 1:
                for a, other in (ARMS, ARMS[::-1]):
                    table = leaders[a, opt][1]
                    for seed in seeds:
                        c = compare(table[peaks[a]][seed], table[peaks[other]][seed])
                        strong = strong and c["ci95"][1] < 0
            lr_review[f"{kind}_{opt}_architecture"] = dict(peaks=peaks, consistent_crossover=bool(strong))
    report = dict(
        tier=tier,
        dev_sessions=495,
        repositories=66,
        bootstrap=10000,
        runs=records,
        lr_review=lr_review,
        comparisons=comparisons,
    )
    suffix = "_d2" if arms == ("d2",) else ""
    out = folder / f"analysis_{tier}{suffix}.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(out)
    return report
