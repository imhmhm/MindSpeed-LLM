"""Deterministic one-pass sample from each of the author's 21 decontaminated sources."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import time
import zlib
import re

ID = re.compile(rb'^\s*\{\s*"id"\s*:\s*"([^"\\]+)"')


def select_source(spec, flash, extra, work):
    name = spec["source"]
    store = work / (name + ".sqlite")
    receipt = work / (name + ".json")
    if receipt.exists():
        return json.loads(receipt.read_text())
    src = flash / "train" if name == "train" else extra / name
    while not (src / "stats.json").is_file():
        time.sleep(15)
    counts = json.loads((src / "stats.json").read_text())
    if counts["sessions"] != spec["expected_sessions"] or counts["bytes"] != spec["expected_bytes"]:
        raise ValueError(f"{name} split differs from pinned source: {counts}")
    path = src / ("traces.jsonl.gz" if name == "train" else "sessions.jsonl.gz")
    db = sqlite3.connect(store)
    with db:
        db.execute("DROP TABLE IF EXISTS sample")
        db.execute("CREATE TABLE sample (key BLOB PRIMARY KEY, uid TEXT UNIQUE, payload BLOB)")
        read = selected = 0
        with gzip.open(path, "rb") as f:
            for row in f:
                match = ID.match(row)
                uid = match[1] if match else json.loads(row)["id"].encode()
                key = hashlib.blake2b(uid, digest_size=16, person=b"swe22-21mix-v1").digest()
                read += 1
                if int.from_bytes(key[:8], "big") % 192:
                    continue
                db.execute(
                    "INSERT INTO sample VALUES(?,?,?)", (key[8:], uid.decode(), zlib.compress(row, 1))
                )
                selected += 1
        assert read == spec["expected_sessions"] and selected > 0, (name, read, selected)
    db.close()
    result = dict(source=name, scanned=read, sampled=selected, source_bytes=counts["bytes"])
    receipt.write_text(json.dumps(result))
    print(result, flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    for key in ("spec", "flash", "extra", "work"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    a.work.mkdir(exist_ok=True, parents=True)
    specs = json.loads(a.spec.read_text())["sources"]
    select = partial(select_source, flash=a.flash, extra=a.extra, work=a.work)
    with ProcessPoolExecutor(min(16, len(specs))) as ex:
        results = list(ex.map(select, specs))
    db = sqlite3.connect(a.work / "merge.sqlite")
    with db:
        db.execute("DROP TABLE IF EXISTS mix")
        db.execute(
            "CREATE TABLE mix (key BLOB, uid TEXT, payload BLOB, source TEXT, PRIMARY KEY(key,source,uid))"
        )
        for s in specs:
            source = s["source"]
            with sqlite3.connect(a.work / (source + ".sqlite")) as src:
                db.executemany(
                    "INSERT INTO mix VALUES(?,?,?,?)",
                    ((k, i, b, source) for k, i, b in src.execute("SELECT * FROM sample")),
                )
    dev = set()
    with gzip.open(a.flash / "dev" / "traces.jsonl.gz", "rb") as f:
        for line in f:
            dev.add(json.loads(line)["repo_key"])
    selected = 0
    with gzip.open(a.work / "sample.jsonl.gz", "wb", compresslevel=1) as dst, (
        a.work / "source_order.jsonl"
    ).open("w") as index:
        for uid, payload, name in db.execute(
            "SELECT uid,payload,source FROM mix ORDER BY key,source,uid"
        ):
            raw = zlib.decompress(payload)
            row = json.loads(raw)
            assert row["repo_key"] not in dev and row["id"] == uid
            dst.write(raw.rstrip(b"\n") + b"\n")
            index.write(json.dumps([uid, name]) + "\n")
            selected += 1
    assert selected == sum(r["sampled"] for r in results)
    (a.work / "receipt.json").write_text(
        json.dumps(
            dict(mod=192, seed="swe22-21mix-v1", sources=results, sessions=selected, dev_repo_overlap=0),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
