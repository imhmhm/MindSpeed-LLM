"""Count the complete native training mix, reusing the packer's renderer and the exact Flash receipt."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
import mmap
import multiprocessing as mp
from pathlib import Path

import data


def batches(path, max_bytes=32 << 20):
    # The fixed upstream writer emits deterministic ten-byte headers at whole-row boundaries.
    # gzip.decompress below verifies the CRC of every member, including members inside one batch.
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as raw:
        header = raw[:10]
        assert header.hex() == "1f8b0800000000000403"
        start = 0
        while start < len(raw):
            end = raw.find(header, start + max_bytes)
            if end < 0:
                end = len(raw)
            yield start, end
            start = end


def count_batch(task):
    name, path, start, end, dest = task
    receipt = dest / f"{name}-{start}-{end}.json"
    if receipt.exists():
        return json.loads(receipt.read_text())
    with path.open("rb") as f:
        f.seek(start)
        payload = gzip.decompress(f.read(end - start))
    assert not payload or payload.endswith(b"\n")
    seen = tokens = original_bytes = fragments = 0
    errors = []
    for line in payload.split(b"\n"):
        if not line:
            continue
        record = json.loads(line)
        seen += 1
        original_bytes += len(record["text"].encode())
        try:
            rendered, fragment = data.render_record(record)
        except ValueError as exc:
            errors.append([record["id"], str(exc)])
            continue
        tokens += len(data.tok.encode(rendered)) + 2
        fragments += fragment is not None
    result = dict(
        source=name,
        sessions=seen,
        original_bytes=original_bytes,
        tokens=tokens,
        missing_result_sessions=fragments,
        rejected=errors,
    )
    tmp = receipt.with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    tmp.replace(receipt)
    return result


def recount_rejections(args, signature):
    previous = json.loads(args.recover_from.read_text())
    original = previous["signature"]
    assert all(signature[k] == original[k] for k in ("tokenizer", "template", "corpus"))
    # The archive-only extension accepts additional JSON types; all previously accepted texts
    # render identically. Keep the original SHA and the exact session IDs replayed below.
    directory = args.work / hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()[:16]
    assert directory.is_dir()
    data.setup(args.tokenizer)
    expected = {(source, uid): reason for source, uid, reason in previous["rejection_ledger"]}
    assert len(expected) == previous["rejected"]
    repaired = []
    remaining = []
    for receipt in sorted(directory.glob("*.json")):
        batch = json.loads(receipt.read_text())
        if not batch["rejected"]:
            continue
        name, start, end = receipt.stem.rsplit("-", 2)
        selected = dict(batch["rejected"])
        with (args.extra / name / "sessions.jsonl.gz").open("rb") as stream:
            stream.seek(int(start))
            lines = gzip.decompress(stream.read(int(end) - int(start))).split(b"\n")
        for line in lines:
            if not line:
                continue
            row = json.loads(line)
            uid = row["id"]
            if uid not in selected:
                continue
            reason = selected.pop(uid)
            assert expected.pop((name, uid)) == reason
            try:
                rendered, fragment = data.render_record(row)
            except ValueError as error:
                remaining.append([name, uid, str(error)])
                continue
            tokens = len(data.tok.encode(rendered)) + 2
            totals = previous["by_source"][name]
            totals["tokens"] += tokens
            totals["rejected"] -= 1
            totals["missing_result_sessions"] += int(fragment is not None)
            repaired.append([name, uid, reason, tokens])
        assert not selected
    assert not expected
    accepted = sum(s["tokens"] for s in previous["by_source"].values())
    previous.update(
        recovered_with=signature,
        repaired=repaired,
        rejected=len(remaining),
        rejection_ledger=remaining,
        tokens_in_all_accepted_sessions=accepted,
        exact_full_native_tokens=None if remaining else accepted,
    )
    args.out.write_text(json.dumps(previous, indent=2))
    print("Recovered", len(repaired), "remaining", len(remaining), "tokens", accepted, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("extra", "manifest", "flash_receipt", "tokenizer", "work", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=48)
    p.add_argument(
        "--recover-from",
        type=Path,
        help="Replay a prior report's rejected rows after an acceptance-only renderer extension.",
    )
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text())
    flash = json.loads(args.flash_receipt.read_text())
    signature = dict(
        corpus=manifest["gz_sha256"],
        tokenizer=flash["tokenizer_sha256"],
        template=flash["template_sha256"],
        renderer=hashlib.sha256((Path(data.__file__)).read_bytes()).hexdigest(),
    )
    for file, key in (("tokenizer.model", "tokenizer"), ("chat_template.jinja", "template")):
        assert hashlib.sha256((args.tokenizer / file).read_bytes()).hexdigest() == signature[key]
    assert flash["rejected"] == 0
    if args.recover_from:
        recount_rejections(args, signature)
        return
    directory = (
        args.work / hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    )
    directory.mkdir(parents=True, exist_ok=True)
    jobs = []
    stats = {}
    errors = []
    for row in manifest["sources"]:
        name = row["source"]
        if name == "train":
            assert flash["docs"] == row["sessions"]
            stats[name] = Counter(
                sessions=flash["docs"],
                original_bytes=row["bytes"],
                tokens=flash["tokens"],
                missing_result_sessions=0,
                rejected=0,
            )
            continue
        path = args.extra / name / "sessions.jsonl.gz"
        assert path.stat().st_size == row["gz_bytes"]
        stats[name] = Counter()
        jobs.extend((name, path, lo, hi, directory) for lo, hi in batches(path))
    done = 0
    with mp.Pool(args.workers, initializer=data.setup, initargs=(args.tokenizer,)) as pool:
        for item in pool.imap_unordered(count_batch, jobs):
            name = item.pop("source")
            rejects = item.pop("rejected")
            stats[name].update(item)
            stats[name]["rejected"] += len(rejects)
            errors.extend([name, uid, why] for uid, why in rejects)
            done += 1
            if done % 50 == 0:
                print(f"Verified {done}/{len(jobs)} batches; rejected={len(errors)}", flush=True)
    for row in manifest["sources"]:
        item = stats[row["source"]]
        assert (item["sessions"], item["original_bytes"]) == (row["sessions"], row["bytes"]), row[
            "source"
        ]
    result = dict(
        signature=signature,
        exact_full_native_tokens=None if errors else sum(v["tokens"] for v in stats.values()),
        tokens_in_all_accepted_sessions=sum(v["tokens"] for v in stats.values()),
        sessions=manifest["sessions"],
        rejected=len(errors),
        by_source=stats,
        rejection_ledger=errors,
    )
    args.out.write_text(json.dumps(result, indent=2))
    print({k: result[k] for k in ("sessions", "rejected", "exact_full_native_tokens")}, flush=True)


if __name__ == "__main__":
    main()
