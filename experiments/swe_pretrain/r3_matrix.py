"""Run session-aligned SWE controls, then the shortlisted 2B tests, on one 8-card node."""

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import local_matrix as base
from local_wave import HERE, FRAMEWORK, get_checkpoint
from full_plan import check
from r3_plan import create, jobs, read, score, shortlists, estimates

OLD = "copy_inkling_2b_s3668"


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def status(phase, **data):
    event = dict(time=now(), phase=phase, **data)
    base.dump(dest / "status.json", event)
    print(json.dumps(event, ensure_ascii=False), flush=True)


def setup(old=False):
    base.a = SimpleNamespace(data_format="packed")
    base.root, base.cache = root, cache
    base.results = r2 if old else dest
    base.saves = root / "checkpoints/swe22" / base.results.name


def idle():
    for _ in range(36):
        if subprocess.check_output(["npu-smi", "info"]).count(b"No running processes found in NPU") == 8:
            return
        time.sleep(5)
    raise RuntimeError("Cannot confirm eight idle NPUs")


def process_id(pid):
    """Linux start ticks distinguish a launcher from another process that reused its PID."""
    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] != "Z":
            return pid, fields[19]
    except (FileNotFoundError, ProcessLookupError):
        pass
    return None


def follow(controller, wrapper):
    # Only replace the waiting serial Python scheduler, never its WiseMLOps process group.
    def argv(pid):
        return (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")

    p = Path("/proc") / str(controller)
    w = Path("/proc") / str(wrapper)
    parent = process_id(controller)
    launcher = process_id(wrapper)
    check(parent and launcher and controller > 1 and wrapper > 1, "Expected live scheduler and launcher")
    check(
        int((r2 / "matrix.pid").read_text()) == controller
        and (p / "cwd").resolve() == root
        and str(HERE / "local_matrix.py").encode() in argv(controller),
        "Unexpected R2 scheduler",
    )
    check(
        (p / "task" / str(controller) / "children").read_text().split() == [str(wrapper)]
        and (w / "cwd").resolve() == FRAMEWORK
        and argv(wrapper)[1:3] == [b"wisemlops/jobs/webstudio_pretrain_ailab_swe_22m.sh", b"inkling"]
        and b"model_name=copytiktok_swe_r2" in argv(wrapper)
        and b"train-iters=7630" in argv(wrapper)
        and b"seed=3668" in argv(wrapper),
        "Expected only the active CopyTikTok WiseMLOps launcher",
    )
    check((w / "fd/1").resolve() == (r2 / OLD / "train.log").resolve(), "Unexpected log destination")
    check(not get_checkpoint(root / "checkpoints/swe22/r2" / OLD, 7630), "R2 endpoint already written")
    status("handover", controller=controller, launcher=wrapper)
    check(
        parent == process_id(controller)
        and launcher == process_id(wrapper)
        and (p / "task" / str(controller) / "children").read_text().split() == [str(wrapper)],
        "Cannot transfer a changing job",
    )
    os.kill(controller, signal.SIGTERM)
    for _ in range(100):
        if parent != process_id(controller):
            return launcher
        time.sleep(0.1)
    raise RuntimeError("Old serial controller is still active")


def take_over_d2(controller, wrapper):
    """Adopt only a verified in-progress WiseMLOps d2 launcher at a queue change."""
    selected = read(dest / "d2_schedule/selected.json")["jobs"]
    check(read(dest / "active_scope.json")["active"] == ["d2"], "Expected d2-only queue")
    p, w = (Path("/proc") / str(pid) for pid in (controller, wrapper))
    parent, launcher = process_id(controller), process_id(wrapper)
    children = p / "task" / str(controller) / "children"
    current = read(dest / "status.json")
    name = current["name"]
    [expected] = [j for j in selected if j["trial"]["name"] == name]
    check(current["phase"] == "running" and expected["arm"] == "d2", "Wrong active job")
    job = read(dest / name / "plan.json")
    check(job["trial"] == expected["trial"] and job["paired_prefix"] == expected["limit"],
          "Launcher is outside the active D2 plan")
    check(job["arm"] == "d2" and current["tier"] == "2b" and job["steps"] == current["steps"], "Not an active d2 job")
    cmd = (w / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
    check(controller > 1 and wrapper > 1 and launcher and parent and
          p.stat().st_uid == w.stat().st_uid == os.getuid() and
          int((dest / "matrix.pid").read_text()) == controller and
          (p / "cwd").resolve() == root and (w / "cwd").resolve() == FRAMEWORK and
          str(HERE / "r3_matrix.py").encode() in (p / "cmdline").read_bytes().split(b"\0") and
          (w / "fd/1").resolve() == (dest / name / "train.log").resolve() and cmd == job["command"],
          "Scheduler or launcher identity changed")
    check(not get_checkpoint(base.saves / name, job["steps"]), "Endpoint already written")
    handoff = dest / "d2_schedule/handoff.json"
    base.dump(handoff, dict(name=name, parent=parent, launcher=launcher, time=now()))
    check(parent == process_id(controller) and launcher == process_id(wrapper)
          and children.read_text().split() == [str(wrapper)], "Queue is changing")
    os.kill(controller, signal.SIGTERM)
    for _ in range(100):
        if parent != process_id(controller):
            return
        time.sleep(0.1)
    raise RuntimeError("Old scheduler still running")


def finish_previous(launcher):
    setup(True)
    run = r2 / OLD
    if launcher is not None:
        status("waiting_for_r2", name=OLD, launcher=launcher)
        while process_id(launcher[0]) == launcher:
            time.sleep(10)
    if not (run / "original/summary.json").is_file():
        idle()
        status("finish_r2", name=OLD)
        job = read(r2 / "matched_queue.json")["jobs"][OLD]
        check(job["limit"] is None and job["steps"] == 7630, "Frozen R2 plan changed")
        base.run_arm(**job)
    check(
        read(run / "original/summary.json")["N"] == 495 and read(run / "timings.json")["valid"],
        "Previous job did not finish cleanly",
    )
    ref = r2 / "copy_2b_s3668_paired.json"
    if not ref.exists():
        subprocess.run(
            [
                sys.executable,
                str(HERE / "compare_scores.py"),
                str(r2 / "copy_d2_2b_s3668/original"),
                str(run / "original"),
                str(ref),
            ],
            check=True,
        )
    setup()


def gate(stage):
    if stage not in ("tied", "muon"):
        return
    for kind in ("copy", "ailab"):
        out = dest / "audit" / f"npu_{kind}_{stage}.json"
        if out.exists():
            report = read(out)
            if stage == "muon":
                check(report["passed"] and report["optimizer"]["device"] == "npu:0", "Muon gate")
            else:
                check(
                    all(
                        report[a]["gradient_l2"] < 0.03
                        and report[a]["hidden_l2"] < 0.02
                        and abs(report[a]["weighted_ce_cpu"] - report[a]["weighted_ce_npu"]) < 0.02
                        for a in ("d2", "inkling")
                    ),
                    "Tied gate",
                )
            continue
        idle()
        status("precision", gate=stage, kind=kind)
        env = dict(os.environ, SWE_TOKENIZER=kind, SWE_ATTENTION="split", SWE_REV="r2", OMP_NUM_THREADS="2")
        cmd = (
            [str(HERE / "parity.py"), str(out), "--tied"]
            if stage == "tied"
            else [str(HERE / "r3_audit.py"), str(out), "--device", "npu:0"]
        )
        with (dest / "logs" / (out.stem + ".log")).open("a") as log:
            subprocess.run(
                [sys.executable, *cmd], stdout=log, stderr=subprocess.STDOUT, env=env, check=True
            )
        check(out.is_file(), "Missing precision receipt")


def execute(rows):
    scores = {}
    for j in rows:
        name = j["trial"]["name"]
        value = score(dest, j)
        if value is None:
            label = j["trial"]["variant"]
            if label == "tied" or label.startswith("muon"):
                gate("tied" if label == "tied" else "muon")
            idle()
            status("running", name=name, steps=j["steps"], tier=j["tier"])
            started = time.monotonic()
            try:
                base.run_arm(**j)
            finally:
                with (dest / "walltime.jsonl").open("a") as log:
                    log.write(
                        json.dumps(dict(name=name, end=now(), seconds=time.monotonic() - started)) + "\n"
                    )
            value = score(dest, j)
            check(value is not None, "Incomplete result " + name)
        scores[j["kind"], j["arm"], j["trial"]["variant"], j["seed"]] = value
    return scores


def launch(opts, plan):
    scope = dest / "active_scope.json"
    selection = read(scope) if scope.is_file() else None
    if selection is not None:
        check(
            selection["active"] == ["d2"] and selection["paused"] == ["inkling"]
            and selection["tier"] == "2b" and not opts.follow,
            "Invalid 2B queue selection",
        )
        # A restart of a paused matrix must never relaunch an earlier Inkling job.
        check((r2 / OLD / "original/summary.json").is_file(), "Missing archived R2 score")
        check(all(score(dest, j) is not None for j in plan["jobs"]), "Incomplete 0.4B archive")
        (dest / "d2_schedule").mkdir(exist_ok=True)
    check(read(dest / "audit/wise_args.json")["passed"], "WiseMLOps argument audit")
    for kind in ("copy", "ailab"):
        check(read(dest / "audit" / ("cpu_" + kind + ".json"))["passed"], "CPU checks")
    check(
        (r2 / "gates.ok").exists()
        and read(r2 / "role_audit.json")["category_mismatches"] == 0
        and read(r2 / "copy_full_v1/pfs_audit.json")["passed"],
        "R2 precision gate",
    )
    if opts.follow:
        launcher = follow(*opts.follow)
    else:
        record = dest / "owns_queue.json"
        old = read(record).get("launcher") if record.exists() else None
        launcher = tuple(old) if old else None
    lock = (dest.parent / "quality.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    base.dump(dest / "owns_queue.json", dict(pid=os.getpid(), start=now(), previous=OLD, launcher=launcher))
    handoff = dest / "d2_schedule/handoff.json"
    if not handoff.exists():
        handoff = dest / "order_cfcs/handoff.json"
    if handoff.exists():
        prev = read(handoff)
        running = tuple(prev["launcher"])
        while process_id(running[0]) == running:
            time.sleep(5)
    finish_previous(launcher)
    short = execute(plan["jobs"])
    from r3_results import analyze

    analyze(dest, plan["jobs"], "400m")
    choices = shortlists({(k, a, v): n for (k, a, v, seed), n in short.items()})
    long = jobs(plan["budgets"], "2b", choices)
    selected = dict(lrs=choices, jobs=long, estimated=estimates(r2, long))
    previous = dest / "shortlist.json"
    if previous.is_file():
        check(read(previous)["jobs"] == long, "2B shortlist changed")
    else:
        base.dump(previous, selected)
    check((read(scope) if scope.is_file() else None) == selection, "Active scope changed during startup")
    if selection is not None:
        active = [j for j in long if j["arm"] == "d2"]
        check(len(active) * 2 == len(long), "Incomplete d2 shortlist")
        base.dump(dest / "d2_schedule/selected.json", dict(jobs=active, estimated=estimates(r2, active)))
        status("shortlist", runs=len(active), paused="inkling", peaks=choices)
        from r3_order import run as run_order

        run_order(root, dest, plan["jobs"], active, execute, status, idle)
        from r3_lr_extension import run_priority

        run_priority(dest, plan["jobs"], active, execute, status, gate, idle, now)
        execute(active)
        analyze(dest, active, "2b", arms=("d2",))
        status("d2_cosine_complete", paused="inkling", next="d2_fixed_wsd")
        from r3_stage5 import run_d2

        run_d2(dest, active, execute)
        status("d2_complete", paused="inkling", cosine=len(active), wsd=1)
        return
    status("shortlist", runs=len(long), peaks=choices)
    execute(long)
    analyze(dest, long, "2b")
    status("cosine_complete", next="review_cloud_and_clock_wsd")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cache", type=Path, default=Path("/cache/swe22_r2"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--follow", nargs=2, type=int, metavar=("CONTROLLER_PID", "LAUNCHER_PID"))
    mode.add_argument("--take-over-d2", nargs=2, type=int, metavar=("CONTROLLER_PID", "LAUNCHER_PID"))
    opts = p.parse_args()
    root, cache = opts.root.resolve(), opts.cache.resolve()
    r2 = root / "results/swe_pretrain/r2"
    dest = r2.parent / "r3"
    for sub in ("audit", "logs"):
        (dest / sub).mkdir(exist_ok=True, parents=True)
    os.environ.update(
        SWE_UPSTREAM=str(root.parent / "hf_data/swe_pretrain_20261214/upstream"),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    setup()
    plan = create(cache, r2)
    queue = dest / "queue.json"
    if queue.exists():
        prev = read(queue)
        check(prev["jobs"] == plan["jobs"] and prev["budgets"] == plan["budgets"], "Plan changed")
    else:
        base.dump(queue, plan)
    if opts.plan_only:
        print("Matched trials", len(plan["jobs"]), plan["short_estimate"])
        raise SystemExit(0)
    if opts.take_over_d2:
        take_over_d2(*opts.take_over_d2)
    mutex = (dest / "scheduler.lock").open("a")
    fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (dest / "matrix.pid").write_text(str(os.getpid()) + "\n")
    try:
        launch(opts, plan)
    except Exception as exc:
        error = dict(why=str(exc)[-600:])
        if (dest / "status.json").is_file():
            last = read(dest / "status.json")
            error.update(last=last["phase"], name=last.get("name"))
        status("failed", **error)
        raise
