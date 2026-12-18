"""Convert an audited R2 stream to standard paired Megatron IndexedDatasets without retokenization."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from megatron.core.datasets.indexed_dataset import IndexedDataset, IndexedDatasetBuilder

from full_plan import digest, check

NAME = "swe_pretrain_21mix_indexed"
FIELDS = (("text", "ids.u16", np.uint16), ("categories", "cats.u8", np.uint8))


def save(path, record):
    content = (json.dumps(record, sort_keys=True, indent=2) + "\n").encode()
    if path.exists():
        check(path.read_bytes() == content, "Cannot replace published manifest " + str(path))
        return
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)


def verify_native(folder, name, lengths):
    starts = np.cumsum(np.array([0] + lengths[:-1], dtype=np.int64))
    for field, _, dtype in FIELDS:
        ds = IndexedDataset(str(folder / f"{name}_{field}_document"))
        check(ds.index.dtype == dtype, "Bad dtype")
        check(np.array_equal(ds.sequence_lengths, lengths), "Sequence length mismatch")
        check(np.array_equal(ds.document_indices, np.arange(len(lengths) + 1)), "Document mismatch")
        check(
            np.array_equal(ds.index.sequence_pointers, starts * np.dtype(dtype).itemsize),
            "Pointer mismatch",
        )


def convert(src, dest, name, info, release):
    train = "parts" in release
    start = name + "." if train else ""
    hashes = info["files"] if train else info["streams_sha256"]
    docs_name = start + "docs.jsonl"
    check(digest(src / docs_name) == hashes[docs_name], "Document index changed")
    lengths = []
    cursor = 0
    with (src / docs_name).open() as f:
        for line in f:
            uid, repo, offset, length, *_ = json.loads(line)
            check(offset == cursor and 2 <= length < 2**31, "Noncontiguous document")
            lengths.append(length)
            cursor += length
    check(cursor == info["tokens"], "Unexpected token count")
    edges = np.cumsum(lengths, dtype=np.int64)
    files = {}
    for field, suffix, dtype in FIELDS:
        prefix = f"{name}_{field}_document"
        target = dest / (prefix + ".bin")
        index = dest / (prefix + ".idx")
        source = src / (start + suffix)
        expected = hashes[source.name]
        width = np.dtype(dtype).itemsize
        check(source.stat().st_size == cursor * width, "Truncated input")
        data = np.memmap(source, mode="r", dtype=dtype)
        if field == "text":
            check(np.all(data[edges - lengths] == release["bos"]), "Missing initial BOS")
            check(np.all(data[edges - 1] == release["eos"]), "Missing terminal EOS")
            # Count every occurrence to exclude boundary IDs inside payloads.
            for special in [release["bos"], release["eos"]]:
                count = sum(
                    np.count_nonzero(data[j : j + (1 << 22)] == special)
                    for j in range(0, cursor, 1 << 22)
                )
                check(count == len(lengths), f"Embedded control {special} in {name}")
        else:
            check(int(data.max()) <= 8, "On-disk category outside 0..8")
        if not (target.exists() and index.exists()):
            check(not (dest / "indexed.json").exists(), "Published data must not be modified")
            tmp = target.with_suffix(".bin.tmp")
            ix = index.with_suffix(".idx.tmp")
            builder = IndexedDatasetBuilder(str(tmp), dtype=dtype)
            pos = 0
            for length in lengths:
                builder.add_document_np_bytes(memoryview(data[pos : pos + length]).cast("B"), [length])
                pos += length
            builder.finalize(str(ix))
            check(digest(tmp) == expected, "Source and Megatron binary differ")
            tmp.replace(target)
            ix.replace(index)
        else:
            check(digest(target) == expected, "Existing binary differs from locked R2 data")
        files[target.name] = {"sha256": expected, "size": cursor * width}
        files[index.name] = {"sha256": digest(index), "size": index.stat().st_size}
    verify_native(dest, name, lengths)
    return dict(name=name, docs=len(lengths), tokens=cursor, files=files)


def upload(src, dest, files):
    for name, meta in files.items():
        source, target = src / name, dest / name
        if (
            target.is_file()
            and target.stat().st_size == meta["size"]
            and digest(target) == meta["sha256"]
        ):
            continue
        check(not (dest / "indexed.json").exists(), "Refusing to change a published dataset")
        for attempt in range(3):
            try:
                with source.open("rb") as f, target.open("wb") as out:
                    shutil.copyfileobj(f, out, 8 << 20)
                if target.stat().st_size == meta["size"] and digest(target) == meta["sha256"]:
                    break
            except OSError:
                if attempt == 2:
                    raise
        else:
            raise ValueError(f"PFS checksum mismatch: {target}")


def build(base, remote, workers):
    dest = base / NAME
    dest.mkdir(exist_ok=True)
    if remote:
        remote = remote / NAME
        remote.mkdir(parents=True, exist_ok=True)
    corpus = base / "swe_pretrain_21mix"
    dev = base / "swe_dev_local"
    train = json.loads((corpus / "ready.json").read_text())
    valid = json.loads((dev / "ready.json").read_text())
    check(
        train["kind"] == valid["kind"]
        and train["tokenizer_sha256"] == valid["tokenizer_sha256"]
        and train["template_sha256"] == valid["template_sha256"]
        and valid["view"] == "local"
        and not train["rejected"]
        and not valid["rejected"],
        "Inconsistent training and Dev",
    )
    check(sys.byteorder == "little", "R2 binaries are little-endian")
    with ThreadPoolExecutor(workers) as pool, ThreadPoolExecutor(workers) as sync:
        val = convert(dev, dest, "valid", valid, valid)
        jobs = [pool.submit(convert, corpus, dest, p["name"], p, train) for p in train["parts"]]
        uploads = []
        if remote:
            uploads.append(sync.submit(upload, dest, remote, val["files"]))
        parts = []
        for job in jobs:
            part = job.result()
            parts.append(part)
            if remote:
                uploads.append(sync.submit(upload, dest, remote, part["files"]))
            print(base.name, part["name"], part["docs"], part["tokens"], flush=True)
        check(
            sum(p["docs"] for p in parts) == train["docs"] and val["docs"] == valid["docs"], "Doc totals"
        )
        check(sum(p["tokens"] for p in parts) == train["tokens"], "Token totals")

        def marker(filename):
            meta = json.loads((corpus / filename).read_text())
            n = len(meta["parts"])
            check(
                meta["parts"] == train["parts"][:n]
                and meta["docs"] == sum(p["docs"] for p in parts[:n])
                and meta["tokens"] == sum(p["tokens"] for p in parts[:n]),
                "Invalid prefix",
            )
            return dict(
                format="megatron-swe-v1",
                source_sha256=digest(corpus / filename),
                train=meta,
                validation=valid,
                parts=parts[:n],
                valid=val,
            )

        markers = {"indexed.json": marker("ready.json")}
        if (corpus / "prefix_2b.json").exists():
            markers["indexed_prefix_2b.json"] = marker("prefix_2b.json")
        for file, info in markers.items():
            save(dest / file, info)
        print("LOCAL VERIFIED", base, flush=True)
        for job in uploads:
            job.result()
        if remote:
            for file, info in markers.items():
                save(remote / file, info)
                check((remote / file).read_bytes() == (dest / file).read_bytes(), "Manifest copy failed")
            print("PFS VERIFIED", remote, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path, help=".../ml_data__<tokenizer_tag>")
    p.add_argument("--remote", type=Path, help="PFS ml_data__<tokenizer_tag> directory")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.remote:
        check(
            args.base.resolve() != args.remote.resolve() and args.base.name == args.remote.name,
            "Invalid PFS target",
        )
    build(args.base, args.remote, args.workers)
