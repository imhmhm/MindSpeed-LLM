"""Extra 0.4B pair. Keep the original sweep and shortlist immutable."""

from copy import deepcopy
from full_plan import check
from d2_layout import model_code
from matched_dev import training_view
from r3_plan import read, score
from r3_results import interval, load
import local_matrix as base


def pair(short):
    [src] = [j for j in short if j["trial"]["name"] == "ailab_d2_400m_s3668_muon12"]
    check(src["steps"] == 1903 and src["limit"]["docs"] == 11368 and
          src["trial"]["lr"] == 0.0012 and src["trial"]["optimizer"] == "muon-legacy"
          and not src["trial"]["tied"], "Order reference changed")
    jobs = []
    for index, (label, pattern) in enumerate((("control", "ccfscfcscfcs"), ("cfcs", "cfcs" * 3)), 260):
        j = deepcopy(src)
        variant = "muon12_nomtp_" + label
        j["trial"].update(name=src["trial"]["name"] + "_nomtp_" + label,
                          mtp=False, pattern=pattern, variant=variant)
        j["index"] = index
        jobs.append(j)
    return jobs


def compare(folder, jobs):
    results, dev = [], []
    for j in jobs:
        name = j["trial"]["name"]
        bpb = score(folder, j)
        check(bpb is not None, "Missing Dev")
        path = folder / name
        timer = read(path / "timings.json")
        results.append(dict(name=name, bpb=bpb, evaluation_view=training_view(j["kind"]),
                            pattern=j["trial"]["pattern"], model_code=model_code("d2", j["trial"]["pattern"]),
                            throughput=timer["all_steps_tokens_s_npu"],
                            train_seconds=timer["reported_train_seconds"]))
        dev.append(load(path / training_view(j["kind"])))
    return dict(results=results, cfcs_minus_control=interval(dev[1], dev[0]))


def run(root, folder, short, active, execute, status, idle):
    import subprocess
    import sys

    path = folder / "order_cfcs"
    if not (path / "request.json").exists():
        return
    req = read(path / "request.json")
    jobs = pair(short)
    check(jobs == req["jobs"] and read(path / "cpu.json")["passed"], "Check layer-order request")
    [started] = [j for j in active if j["trial"]["name"] == req["finish_first"]]
    execute([started])
    execute(jobs)
    base.dump(path / "comparison.json", compare(folder, jobs))
    script = root / "results/d2_residual_audit/run01/run.py"
    if req.get("residual") and script.is_file() and not (script.parent / "done.json").exists():
        idle()
        status("residual_probes", name="d2_056b", paused="inkling")
        with (script.parent / "driver.log").open("a") as log:
            rc = subprocess.call([sys.executable, "-u", str(script)], stdout=log, stderr=subprocess.STDOUT)
        status("residual_exit", code=rc)
        idle()
