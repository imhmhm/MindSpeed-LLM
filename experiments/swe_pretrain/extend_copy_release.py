"""Expand the R2 CopyTikTok prefix without mutating any published training or Dev payload.

Prepare a separate --stage using pack_mix.py --kind copy. The packed and native
manifests are promoted only after full source alignment and read-back verification.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import time

import build_indexed as native
from full_plan import check, digest
from publish_mix import finalize, group, save

TAG = "ml_data__copytiktok_swe_r2"
PACK = "swe_pretrain_21mix"
INDEX = native.NAME


def read(path):
    return json.loads(path.read_bytes())


def install(src, dst, sha, previous=None):
    """Only an explicitly matched prefix manifest may be replaced."""
    if dst.is_file():
        old = digest(dst)
        if old == sha:
            return
        check(previous and old == previous, f"Refuse to change unexpected file {dst}")
    tmp = dst.with_name(dst.name + ".copy-full.tmp")
    for attempt in range(4):
        try:
            with src.open("rb") as f, tmp.open("wb") as g:
                shutil.copyfileobj(f, g, 8 << 20)
            check(tmp.stat().st_size == src.stat().st_size, f"Short write to {tmp}")
            if previous:
                check(digest(tmp) == sha, f"Manifest staging failed {tmp}")
            tmp.replace(dst)
            check(digest(dst) == sha, f"Checksum mismatch: {dst}")
            return
        except (OSError, ValueError):
            if attempt == 3:
                raise
            # A non-matching newly uploaded object is never covered by the old manifest.
            time.sleep(2**attempt)


def extend(stage, previous, target, receipts, workers, io_workers):
    receipts.mkdir(exist_ok=True, parents=True)
    raw = read(stage / "raw/ready.json")
    check(raw["duplicate_ids"] == raw["dev_overlap"] == 0, "Unclean training order")
    src = stage / TAG
    old = previous / TAG
    out = target / TAG
    ref = read(previous / "ml_data__ailab_swe_r2" / PACK / "ready.json")
    check(raw["sha256"] == ref["version"]["permutation"] and ref["docs"] == 1756559, "Bad source")
    for sub in (INDEX, PACK):
        (src / sub).mkdir(parents=True, exist_ok=True)
        (out / sub).mkdir(parents=True, exist_ok=True)
    for sub, prefix, default in ((PACK, "prefix_2b.json", "ready.json"),
                                 (INDEX, "indexed_prefix_2b.json", "indexed.json")):
        marker = old / sub / prefix
        if not marker.exists():
            marker = old / sub / default
        check(len(read(marker)["parts"]) == 4, f"Expected historical prefix {marker}")
        for root in (src, out):
            install(marker, root / sub / prefix, digest(marker))
    prefix = read(src / PACK / "prefix_2b.json")
    ix_prefix = read(src / INDEX / "indexed_prefix_2b.json")
    check(ix_prefix["train"] == prefix and ix_prefix["source_sha256"] == digest(src / PACK / "prefix_2b.json"),
          "Inconsistent historical releases")
    dev = read(src / "swe_dev_local/ready.json")
    check(dev == ix_prefix["validation"] and dev["docs"] == 495 and not dev["rejected"], "Invalid Dev")
    for sub in ("swe_dev_local", "swe_dev_original"):
        mark = src / sub / "ready.json"
        check(digest(mark) == digest(out / sub / "ready.json"), "Dev manifest changed")
        for name, sha in read(mark)["streams_sha256"].items():
            check(digest(out / sub / name) == sha, f"Bad Dev file {name}")
    valid = native.convert(src / "swe_dev_local", src / INDEX, "valid", dev, dev)
    check(valid == ix_prefix["valid"], "Native Dev differs")
    release = dict(dev, parts=[])
    total = (raw["shards"] + 15) // 16

    def transfer(folder, name, hashes):
        for filename, sha in hashes.items():
            install(src / folder / filename, out / folder / filename, sha)
        return len(hashes)

    def convert(i):
        paths = [stage / "parts/copy" / f"{n:05d}"
                 for n in range(i*16, min((i+1)*16, raw["shards"]))]
        started = time.monotonic()
        while not all((p / "receipt.json").is_file() for p in paths):
            for path in paths:
                if (path / "rejects.json").is_file() and not (path / "receipt.json").exists():
                    raise ValueError(f"Rejected rows in {path}")
            check(time.monotonic() - started < 7200, f"Missing shards for group {i}")
            time.sleep(3)
        g = group(i, paths, src / PACK)
        check(g["version"] == ref["version"], f"Unexpected converter or permutation in {i}")
        if i < 4:
            check(g["files"] == prefix["parts"][i]["files"], f"Historical bytes differ in {i}")
        part = native.convert(src / PACK, src / INDEX, g["name"], g, release)
        if i < 4:
            check(part == ix_prefix["parts"][i], f"Native prefix differs in {i}")
        return g, part

    with ThreadPoolExecutor(io_workers) as uploads, ThreadPoolExecutor(workers) as pool:
        tasks = [pool.submit(convert, i) for i in range(total)]
        groups, indexed, transfers = [], [], []
        valid_sync = uploads.submit(transfer, INDEX, "valid",
                                    {n: m["sha256"] for n, m in valid["files"].items()})
        for i, task in enumerate(tasks):
            g, part = task.result()
            groups.append(g)
            indexed.append(part)
            transfers.append((uploads.submit(transfer, PACK, g["name"], g["files"]),
                              uploads.submit(transfer, INDEX, g["name"],
                                             {n: m["sha256"] for n, m in part["files"].items()})))
            for pair in transfers:
                for job in pair:
                    if job.done():
                        job.result()
            print("converted", i+1, "/", total, "uploaded", sum(a.done() and b.done() for a,b in transfers), flush=True)
        finalize(groups, "copy", src / PACK, "ready.json")
        train = read(src / PACK / "ready.json")
        for field in ("docs", "session_order_sha256", "by_source", "version"):
            check(train[field] == ref[field], f"CopyTikTok vs AILab mismatch in {field}")
        check(train["docs"] == sum(p["docs"] for p in indexed), "Indexed document totals")
        check(train["tokens"] == sum(p["tokens"] for p in indexed), "Indexed token totals")
        check(train["kind"] == "copy" and train["rejected"] == 0 and total == 108, "Incomplete corpus")
        packed_sha = digest(src / PACK / "ready.json")
        native.save(src / INDEX / "indexed.json", dict(format="megatron-swe-v1", source_sha256=packed_sha,
                    train=train, validation=dev, parts=indexed, valid=valid))
        check(valid_sync.result() == 4, "Dev file count")
        for i, (p, q) in enumerate(transfers):
            check(p.result() == 3 and q.result() == 4, "Part count")
            print("readback", i+1, "/", total, flush=True)
    record = dict(kind="copy", docs=train["docs"], tokens=train["tokens"], sources=len(train["by_source"]),
                  rejected=train["rejected"], session_order_sha256=train["session_order_sha256"],
                  parts=total, packed_files_verified=3*total, native_files_verified=4*total+4,
                  prefix_files_unchanged=4*7, valid_docs=dev["docs"], pfs=str(out),
                  packed_sha256=packed_sha, indexed_sha256=digest(src / INDEX / "indexed.json"))
    save(receipts / "staged.json", record)
    for sub, short, main in ((PACK, "prefix_2b.json", "ready.json"),
                             (INDEX, "indexed_prefix_2b.json", "indexed.json")):
        install(src / sub / main, out / sub / main, digest(src / sub / main), digest(src / sub / short))
    save(receipts / "verified.json", record)
    print("PFS VERIFIED", record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("stage", "previous", "target", "receipts"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--io-workers", type=int, default=10)
    extend(**vars(parser.parse_args()))
