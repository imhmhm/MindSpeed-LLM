"""One higher cosine peak for the original AILab sweep and the Job 2 configuration."""

import argparse
import fcntl
import os
import subprocess
import sys
from pathlib import Path

from d2_layout import CFCS, DEFAULT, model_code
from full_plan import check
import r3_matrix as matrix
from r3_plan import read, score
from r3_results import interval, load


def extension(short):
    """Re-use the two completed R3 controls. All comparisons use the same session cutoff."""
    rows, pairs = [], []
    for label in ("adam", "muon"):
        [src] = [j for j in short if j["trial"]["name"] == "ailab_d2_400m_s3668_" + label + "12"]
        tr = src["trial"]
        check(src["steps"] == 1903 and src["limit"]["docs"] == 11368 and tr["mtp"]
              and not tr["tied"] and tr["lr"] == .0012, "Wrong 0.4B control")
        variant = label + "18"
        trial = dict(tr, lr=.0018, variant=variant, name=tr["name"][:-2] + "18")
        rows.append(dict(src, index=320 + len(rows), trial=trial))
        pairs.append((rows[-1], src))
    # The previous CFCS experiment used a separate output head. Run a fresh tied control.
    src = next(j for j in short if j["trial"]["name"] == "ailab_d2_400m_s3668_muon12")
    for peak in (12, 18):
        variant = f"muon{peak}_cfcsx3_tied_nomtp"
        trial = dict(src["trial"], lr=peak / 10000, variant=variant, name="ailab_d2_400m_s3668_" + variant,
                     pattern=CFCS, tied=True, mtp=False)
        rows.append(dict(src, index=320 + len(rows), trial=trial))
    pairs.append((rows[-1], rows[-2]))
    return rows, pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("/cache/swe22_r2"))
    parser.add_argument("--after-d2", action="store_true", help="Wait for the active D2 queue and WSD to finish")
    args = parser.parse_args()
    matrix.root, matrix.cache = args.root.resolve(), args.cache.resolve()
    matrix.r2 = matrix.root / "results/swe_pretrain/r2"
    dest = matrix.dest = matrix.r2.parent / "r3"
    os.environ["SWE_UPSTREAM"] = str(matrix.root.parent / "hf_data/swe_pretrain_20261214/upstream")
    matrix.setup()
    folder = dest / "lr_extension"
    folder.mkdir(exist_ok=True)
    rows, pairs = extension(read(dest / "queue.json")["jobs"])
    check(all(score(dest, old) is not None for _, old in pairs[:2]), "Missing original LR controls")
    for j in rows:
        plan = matrix.base.run_arm(**j, preview=True)
        check(plan["evaluation_view"] == "local" and plan["actual_tokens"] == 498657125, "Wrong data")
    request = dict(jobs=rows, pairs=[[j["trial"]["name"] for j in pair] for pair in pairs])
    path = folder / "plan.json"
    if path.exists():
        check(read(path) == request, "Changed LR extension")
    else:
        matrix.base.dump(path, request)
    if not args.after_d2:
        print("Preview only", request["pairs"])
        return

    def status(phase, **data):
        matrix.base.dump(folder / "status.json", dict(phase=phase, pid=os.getpid(), time=matrix.now(), **data))
        print(phase, data, flush=True)

    with (folder / "queue.lock").open("a") as own, (dest / "scheduler.lock").open("a") as scheduler, \
            (dest.parent / "quality.lock").open("a") as node:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status("waiting_for_d2")
        try:
            fcntl.flock(scheduler, fcntl.LOCK_EX)
            check(read(dest / "status.json")["phase"] == "d2_complete", "Original queue did not finish")
            check(read(dest / "active_scope.json")["active"] == ["d2"], "Scope changed")
            fcntl.flock(node, fcntl.LOCK_EX | fcntl.LOCK_NB)
            matrix.status = status
            matrix.gate("tied")
            matrix.gate("muon")
            matrix.execute(rows[:2])
            matrix.idle()
            status("precision", model_code=model_code("d2", CFCS))
            env = dict(os.environ, SWE_TOKENIZER="ailab", SWE_REV="r2", SWE_ATTENTION="split",
                       SWE_D2_PATTERN=CFCS, OMP_NUM_THREADS="2")
            subprocess.run([sys.executable, str(matrix.HERE / "parity.py"), str(folder / "cfcs_parity.json"),
                            "--d2-only", "--tied"], env=env, check=True)
            matrix.execute(rows[2:])
            report = []
            for high, low in pairs:
                runs = []
                for j in (high, low):
                    tr = j["trial"]
                    n = tr["name"]
                    t = read(dest / n / "timings.json")
                    runs.append(dict(name=n, lr=tr["lr"], bpb=score(dest, j),
                                     model_code=model_code("d2", tr.get("pattern", DEFAULT)),
                                     speed=t["all_steps_tokens_s_npu"], seconds=t["reported_train_seconds"]))
                delta = interval(*(load(dest / r["name"] / "local") for r in runs))
                report.append(dict(runs=runs, high_minus_low=delta))
            matrix.base.dump(folder / "analysis.json", report)
            status("complete")
        except Exception as error:
            status("failed", why=str(error)[-500:])
            raise


if __name__ == "__main__":
    main()
