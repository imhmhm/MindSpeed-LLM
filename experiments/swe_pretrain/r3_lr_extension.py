"""Matched AILab 0.4B sweep, serialized inside the existing D2 scheduler."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from d2_layout import CFCS, CSCF, DEFAULT, LFM12, model_code
from full_plan import check
import local_matrix as base
from local_wave import HERE
from r3_plan import read, score
from r3_results import interval, load


def extension(short):
    """Keep the historical 0.4B and 2B selections immutable."""
    rows, pairs = [], []
    prefix = "ailab_d2_400m_s3668_"
    refs = {k: next(j for j in short if j["trial"]["name"] == prefix + k + "12") for k in ("adam", "muon")}
    for src in refs.values():
        tr = src["trial"]
        check(src["steps"] == 1903 and src["limit"]["docs"] == 11368 and tr["mtp"]
              and not tr["tied"] and tr["lr"] == .0012, "Wrong 0.4B control")
    check(refs["adam"]["limit"] == refs["muon"]["limit"], "Different session prefixes")

    def add(opt, peak, pattern=CSCF, rms=None):
        src = refs[opt]
        variant = opt + str(peak)
        options = {}
        if pattern != DEFAULT:
            label = {CSCF: "cscfx3", CFCS: "cfcsx3", LFM12: "lfm3_12"}[pattern]
            variant += "_" + label + "_tied_nomtp"
            options.update(pattern=pattern, tied=True, mtp=False)
        if rms is not None:
            variant += "_rms" + str(round(100 * rms))
            options.update(muon_rms=rms)
        trial = dict(src["trial"], lr=peak / 10000, variant=variant, name=prefix + variant, **options)
        rows.append(dict(src, index=340 + len(rows), trial=trial))
        return rows[-1]

    mu = {k: add("muon", k) for k in (12, 18, 24, 36, 48)}
    pairs.extend((mu[k], mu[12]) for k in (18, 24, 36, 48))
    # Match the 2.4e-3 projection step while keeping the AdamW and WD schedules at 1.2e-3.
    split = add("muon", 12, rms=.4)
    pairs.extend([(split, mu[12]), (split, mu[24])])
    adam = {k: add("adam", k) for k in (12, 18, 24)}
    pairs.extend((adam[k], adam[12]) for k in (18, 24))
    pairs.extend((mu[k], adam[k]) for k in adam)
    for pattern in (LFM12, CFCS):
        pairs.append((add("muon", 12, pattern), mu[12]))
    for opt in ("muon", "adam"):
        pairs.append((add(opt, 18, DEFAULT), refs[opt]))
    return rows, pairs


def request(rows, pairs):
    return dict(jobs=rows, pairs=[[j["trial"]["name"] for j in pair] for pair in pairs])


def compare(dest, pairs):
    report = []
    for pair in pairs:
        runs = []
        for j in pair:
            tr = j["trial"]
            n = tr["name"]
            t = read(dest / n / "timings.json")
            runs.append(dict(name=n, lr=tr["lr"], bpb=score(dest, j),
                             model_code=model_code("d2", tr.get("pattern", DEFAULT)),
                             speed=t["all_steps_tokens_s_npu"], seconds=t["reported_train_seconds"]))
        delta = interval(*(load(dest / r["name"] / "local") for r in runs))
        report.append(dict(runs=runs, first_minus_second=delta))
    return report


def run_priority(dest, short, active, execute, status, gate, idle, now):
    folder = dest / "lr_extension"
    path = folder / "priority.json"
    if not path.exists():
        return
    rows, pairs = extension(short)
    check(read(folder / "plan.json") == request(rows, pairs), "Changed LR extension")
    [started] = [j for j in active if j["trial"]["name"] == read(path)["finish_first"]]
    execute([started])
    if (folder / "analysis.json").exists() and all(score(dest, j) is not None for j in rows):
        return

    def record(phase, **data):
        base.dump(folder / "status.json", dict(phase=phase, pid=os.getpid(), time=now(), **data))

    try:
        gate("tied")
        gate("muon")
        checked = set()
        for j in rows:
            if score(dest, j) is not None:
                continue
            tr = j["trial"]
            pattern = tr.get("pattern")
            if pattern and pattern not in checked:
                idle()
                code = model_code("d2", pattern)
                record("precision", model_code=code)
                status("precision", model_code=code, paused="inkling")
                env = dict(os.environ, SWE_TOKENIZER="ailab", SWE_REV="r2", SWE_ATTENTION="split",
                           SWE_D2_PATTERN=pattern, OMP_NUM_THREADS="2")
                out = folder / (code + "_parity.json")
                subprocess.run([sys.executable, str(HERE / "parity.py"), str(out), "--d2-only", "--tied"],
                               env=env, check=True)
                check(read(out)["d2"]["model_code"] == code, "Unexpected parity model")
                checked.add(pattern)
            record("running", name=tr["name"])
            execute([j])
        base.dump(folder / "analysis.json", compare(dest, pairs))
        record("complete")
    except Exception as error:
        record("failed", why=str(error)[-500:])
        raise


def main():
    import r3_matrix as matrix
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("/cache/swe22_r2"))
    parser.add_argument("--prioritize", action="store_true", help="Queue after current 2B job on next D2 handoff")
    args = parser.parse_args()
    matrix.root, matrix.cache = args.root.resolve(), args.cache.resolve()
    matrix.r2 = matrix.root / "results/swe_pretrain/r2"
    dest = matrix.dest = matrix.r2.parent / "r3"
    os.environ["SWE_UPSTREAM"] = str(matrix.root.parent / "hf_data/swe_pretrain_20261214/upstream")
    matrix.setup()
    rows, pairs = extension(read(dest / "queue.json")["jobs"])
    check(all(score(dest, old) is not None for _, old in pairs[-2:]), "Missing original LR controls")
    for j in rows:
        plan = base.run_arm(**j, preview=True)
        check(plan["evaluation_view"] == "local" and plan["actual_tokens"] == 498657125, "Wrong data")
        print(plan["model_code"], j["trial"]["name"], j["trial"]["lr"])
    if not args.prioritize:
        return
    folder = dest / "lr_extension"
    current = read(dest / "status.json")
    check(current["phase"] == "running" and current["tier"] == "2b"
          and current["name"] in {j["trial"]["name"] for j in read(dest / "d2_schedule/selected.json")["jobs"]},
          "Expected a running D2 2B trial")
    folder.mkdir(exist_ok=False)
    base.dump(folder / "plan.json", request(rows, pairs))
    base.dump(folder / "status.json", dict(phase="queued", time=matrix.now()))
    base.dump(folder / "priority.json", dict(finish_first=current["name"]))


if __name__ == "__main__":
    main()
