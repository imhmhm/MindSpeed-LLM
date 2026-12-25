"""Validate the completed release, compute one epoch with a loss-masked tail, optionally stage locally."""

import argparse
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import stat
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

from matched_dev import PUBLISHED, check_dev, training_view

TAGS = {"ailab": "ailab_swe_r2", "copy": "copytiktok_swe_r2"}
COPY_INDEXED_SHA256 = "4db412a474ec981d059884d3bc923d086c8aaa60555e2d18176cd673ef14dd6a"
COPY_SOURCE_SHA256 = "372fb8b28cb65e2166fa81ae859ed5bb812e331e419ee36ca58f7e978c302879"
COPY_DEV_SHA256 = "ccf4e798ef9c3676da07937bb8eb6e1049fc288809e66b369b593964336574f6"
COPY_TOKENS = 62_884_999_458

TRANSIENT_ERRORS = (errno.ENOENT, errno.ESTALE, errno.EAGAIN, errno.ETIMEDOUT)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def stage_file(source, path, size, sha):
    """Publish a verified local file atomically and return the number of bytes copied."""
    if path.is_file() and path.stat().st_size == size and digest(path) == sha:
        return 0
    out = tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False)
    temp = Path(out.name)
    try:
        with out, source.open("rb") as src:
            shutil.copyfileobj(src, out, 8 << 20)
        check(temp.stat().st_size == size and digest(temp) == sha, "Staging checksum failed " + str(source))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return size


def source_diagnostic(home, release):
    """Identify the first inaccessible component without creating anything on PFS."""
    detail = ""
    for directory in reversed(release.parents):
        if not directory.is_relative_to(home):
            continue
        try:
            if not stat.S_ISDIR(directory.stat().st_mode):
                return f"not a directory: {directory}"
        except OSError as exc:
            detail = f"first inaccessible directory: {exc}"
            break
    if not detail:
        detail = f"source directory visible: {release.parent}"
    mounts = Path("/opt/huawei/dataset")
    if home.is_relative_to(mounts):
        try:
            detail += f"; entries under {mounts}: {sorted(p.name for p in mounts.iterdir())[:30]}"
        except OSError as exc:
            detail += f"; cannot list mounts: {exc}"
    return detail


def read_mounted(home, path, deadline, mount_name, hint):
    """Retry temporary visibility errors only. A bad digest is never retried."""
    node = os.environ.get("VC_TASK_INDEX", "0")
    prefix = f"SWE source node={node} host={socket.gethostname()} {mount_name}={home}"
    waiting = False
    while True:
        try:
            return path.read_bytes()
        except OSError as exc:
            left = deadline - time.monotonic()
            if left <= 0 or exc.errno not in TRANSIENT_ERRORS:
                raise RuntimeError(
                    f"{prefix} cannot read {path}: {exc}. {source_diagnostic(home, path)}. {hint}"
                ) from exc
            if not waiting:
                print(f"{prefix} waiting up to {left:.1f}s for {path}: {exc}", file=sys.stderr, flush=True)
                waiting = True
            time.sleep(min(3, left))


def read_release(home, release, wait_seconds, mount_name="MTP_DATASET_HOME"):
    """Never use a local manifest as the authority."""
    check(wait_seconds >= 0, "SWE_MOUNT_WAIT_SECONDS must be nonnegative")
    node = os.environ.get("VC_TASK_INDEX", "0")
    prefix = f"SWE source node={node} host={socket.gethostname()} {mount_name}={home}"
    start = time.monotonic()
    data = read_mounted(home, release, start + wait_seconds, mount_name,
                        f"Set {mount_name} to the mounted root containing ml_data on every node.")
    sha = hashlib.sha256(data).hexdigest()
    print(f"{prefix} manifest={release.name} sha256={sha} elapsed={time.monotonic()-start:.1f}s",
          file=sys.stderr, flush=True)
    return data, sha


def read_tokenizer_files(home, hashes, wait_seconds, mirror_home, tag):
    """Read one complete release. Never merge partial directories or bypass a bad digest."""
    roots = [home]
    if mirror_home is not None and mirror_home != home:
        roots.append(mirror_home)
    node = os.environ.get("VC_TASK_INDEX", "0")
    prefix = f"SWE tokenizer node={node} host={socket.gethostname()} MTP_DATASET_HOME={home}"
    deadline = time.monotonic() + wait_seconds
    warned = set()
    while True:
        for root in roots:
            source = root / "hf_model" / tag
            files = {}
            try:
                for name, expected in hashes.items():
                    path = source / name
                    data = path.read_bytes()
                    check(hashlib.sha256(data).hexdigest() == expected, f"Tokenizer checksum mismatch: {path}")
                    files[name] = data
                return source, files
            except OSError as exc:
                detail = f"{prefix} cannot read {path}: {exc}. {source_diagnostic(root, path)}"
                if exc.errno not in TRANSIENT_ERRORS:
                    raise RuntimeError(detail) from exc
                if root not in warned:
                    print(detail, file=sys.stderr, flush=True)
                    warned.add(root)
                error = exc
        left = deadline - time.monotonic()
        if left <= 0:
            raise RuntimeError(
                f"{detail}. No complete hf_model/{tag} release under {list(map(str, roots))}. "
                "Check the task and Turbo mounts on this worker."
            ) from error
        time.sleep(min(3, left))


def prepare_tokenizer(home, manifest, wait_seconds, destination=None, mirror_home=None):
    """Pin the complete HF release, including the Python modules loaded by AutoTokenizer."""
    kind = manifest.get("kind", "ailab")
    if kind == "copy":
        hashes = json.loads(Path(__file__).with_name("copy_tokenizer_sha256.json").read_text())
        check(all(manifest[k] == v for k, v in PUBLISHED.items())
              and hashes["tokenizer.json"] == manifest["tokenizer_sha256"], "Wrong CopyTikTok release")
    else:
        hashes = json.loads(Path(__file__).with_name("tokenizer_sha256.json").read_text())
        check(hashes["tokenizer.model"] == manifest["tokenizer_sha256"], "Tokenizer mismatch")
        check(hashes["chat_template.jinja"] == manifest["template_sha256"], "Template mismatch")
    start = time.monotonic()
    source, files = read_tokenizer_files(home, hashes, wait_seconds, mirror_home, TAGS[kind])
    if destination is not None:
        # The caller owns a fresh, private directory. Never merge with an old HF cache.
        destination.mkdir()
        for name, data in files.items():
            path = destination / name
            path.write_bytes(data)
            check(digest(path) == hashes[name], f"Cached tokenizer checksum mismatch: {path}")
    print(f"SWE tokenizer node={os.environ.get('VC_TASK_INDEX', '0')} source={source} "
          f"verified={len(files)} path={destination or source} elapsed={time.monotonic()-start:.1f}s",
          file=sys.stderr, flush=True)


def _probe_directory(directory, payload):
    # Do not create a dummy task root on an unmounted worker-local directory.
    f = tempfile.NamedTemporaryFile(dir=directory, prefix=".swe-check-", delete=False)
    path = Path(f.name)
    try:
        with f:
            f.write(payload)
        check(path.read_bytes() == payload, f"Task storage readback failed: {path}")
    finally:
        path.unlink(missing_ok=True)


def check_task_storage(home, wait_seconds=0):
    """Test actual write/read/delete on the selected task mount, never on warmup data."""
    node = os.environ.get("VC_TASK_INDEX", "0")
    prefix = f"SWE storage node={node} host={socket.gethostname()} MTP_DATASET_HOME={home}"
    deadline = time.monotonic() + wait_seconds
    for subdir in ("ckpt/mcore", "outputs/flags", "megatron_data_cache"):
        directory = home / subdir
        while True:
            try:
                _probe_directory(directory, prefix.encode())
                break
            except OSError as exc:
                left = deadline - time.monotonic()
                if left <= 0 or exc.errno not in TRANSIENT_ERRORS:
                    raise RuntimeError(
                        f"{prefix} cannot use shared {directory}: {exc}. {source_diagnostic(home, directory / 'probe')}. "
                        "Check the writable task mount on every node. Never switch checkpoint roots per worker."
                    ) from exc
                print(f"{prefix} waiting for {directory}: {exc}", file=sys.stderr, flush=True)
                time.sleep(min(3, left))
    print(f"{prefix} read_write_ok=ckpt/mcore,outputs/flags,megatron_data_cache", file=sys.stderr, flush=True)


def prepare(home, world, cache=None, indexed=False, emit_prefix=False, mount_wait=0, warmup_home=None,
            tokenizer_cache=None, tokenizer_mirror_home=None, kind="ailab"):
    check(warmup_home is None or cache is None, "Warmup data must be read in place")
    check(kind in TAGS and (kind != "copy" or indexed), "CopyTikTok cloud jobs require IndexedDataset")
    tag = TAGS[kind]
    index_hash = COPY_INDEXED_SHA256 if kind == "copy" else INDEXED_SHA256
    data_home = warmup_home if warmup_home is not None else home
    source = data_home / "ml_data" / ("ml_data__" + tag)
    train = source / ("swe_pretrain_21mix_indexed" if indexed else "swe_pretrain_21mix")
    release = train / ("indexed.json" if indexed else "ready.json")
    mount_name = "WARMUP_MTP_DATASET_HOME" if warmup_home is not None else "MTP_DATASET_HOME"
    raw, release_sha = read_release(data_home, release, mount_wait, mount_name)
    info = json.loads(raw)
    if indexed:
        check(
            info["format"] == "megatron-swe-v1" and release_sha == index_hash,
            "Wrong indexed release",
        )
        m = info["train"]
        manifest_hash = info["source_sha256"]
    else:
        m = info
        manifest_hash = release_sha
    check(
        manifest_hash == (COPY_SOURCE_SHA256 if kind == "copy" else
                          "998d4f0b69d79b9001d81c97fd448fb22138c562eefbf7f22533335cc1699043"),
        "The release differs from the audited 21-source R2 epoch",
    )
    check(m["kind"] == kind and m["docs"] == 1756559 and not m["rejected"], "Incomplete or wrong corpus")
    check(
        len(m["parts"]) == 108 and sum(m["body_categories"]) + m["docs"] == m["tokens"],
        "Unaccounted training positions",
    )
    check(len(m["by_source"]) == 21 and sum(m["by_source"].values()) == m["docs"], "Source totals")
    check(sum(p["tokens"] for p in m["parts"]) == m["tokens"], "Token totals")
    check(
        m["version"]["permutation"] == "b7cab861d476a95e69a8d5ff201e4bd446cbe21b2b570ac87cd04a4168fefcb2",
        "Bad session order",
    )
    prepare_tokenizer(home, m, mount_wait, tokenizer_cache, tokenizer_mirror_home)
    reference = json.loads(Path(__file__).with_name("reference_sha256.json").read_text())
    reference_root = (home if kind == "copy" else source) / "swe_reference"
    for name, expected in reference.items():
        check(digest(reference_root / name) == expected, "Wrong reference file " + name)
    files = []
    sub = source / ("swe_dev_" + training_view(m["kind"]))
    dev_raw = (sub / "ready.json").read_bytes()
    if kind == "copy":
        check(m["tokens"] == COPY_TOKENS and hashlib.sha256(dev_raw).hexdigest() == COPY_DEV_SHA256,
              "Wrong CopyTikTok epoch or original Dev")
    d = json.loads(dev_raw)
    check_dev(m, d)
    check(set(d["streams_sha256"]) == {"ids.u16", "cats.u8", "docs.jsonl"}, "Incomplete Dev split")
    for name, sha in d["streams_sha256"].items():
        check(digest(sub / name) == sha, "Invalid Dev file " + name)
    if indexed:
        # The indexed validation loss uses all training roles and EOS. AgenticBPB
        # separately consumes the original scoring stream (tool arguments only).
        valid = info["validation"]
        if kind == "copy":
            check(valid["view"] == "local" and valid["tokens"] == d["tokens"] + d["docs"]
                  and all(valid[k] == d[k] for k in (*PUBLISHED, "docs", "args_bytes", "calls", "source_sha256")),
                  "Wrong CopyTikTok validation split")
        else:
            check(valid == d, "Indexed validation does not match local Dev")
        check(len(info["parts"]) == len(m["parts"]), "Missing indexed shards")
        for item in [*info["parts"], info["valid"]]:
            for file, meta in item["files"].items():
                files.append((train / file, meta["size"], meta["sha256"]))
    for i, part in enumerate(m["parts"]):
        check(part["name"] == f"part-{i:03d}", "Out-of-order parts")
        if indexed:
            continue
        for name, width in (("ids.u16", 2), ("cats.u8", 1)):
            file = part["name"] + "." + name
            files.append((train / file, part["tokens"] * width, part["files"][file]))

    if cache:
        dest = cache / ("ml_data__" + tag) / train.name
        dest.mkdir(exist_ok=True, parents=True)
        started = time.monotonic()
        total = sum(size for _, size, _ in files)
        print(
            f"SWE cache: checking {len(files)} files ({total / 1e9:.2f} GB) in {dest}",
            file=sys.stderr,
            flush=True,
        )

    def stage(task):
        f, size, sha = task
        check(f.stat().st_size == size, "Wrong size " + str(f))
        if indexed and f.suffix == ".idx":
            check(digest(f) == sha, "Wrong native index " + str(f))
        return stage_file(f, dest / f.name, size, sha) if cache else 0

    with ThreadPoolExecutor(max_workers=6) as pool:
        copied = 0
        for i, amount in enumerate(pool.map(stage, files), 1):
            copied += amount
            if cache and (i % 20 == 0 or i == len(files)):
                print(
                    f"SWE cache: verified {i}/{len(files)}, copied {copied / 1e9:.2f} GB, "
                    f"elapsed {time.monotonic() - started:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
    if cache:
        stage_file(
            release,
            dest / release.name,
            release.stat().st_size,
            index_hash if indexed else manifest_hash,
        )
    check(world > 0 and world <= 128, "Unsupported DP size")
    batch = world * 32768
    steps = math.ceil(m["tokens"] / batch)
    plan = dict(
        world=world,
        actual_tokens=m["tokens"],
        steps=steps,
        tail_masked=steps * batch - m["tokens"],
        save_interval=math.ceil(2e9 / batch),
        manifest_sha256=manifest_hash,
    )
    if emit_prefix:
        plan["prefix"] = {k: m[k] for k in ("kind", "tokens", "docs", "session_order_sha256")}
    return plan


INDEXED_SHA256 = "7a6f7ca2643edab65b9bf2590301e2ac61336cb8617be56fc96f338a11d93e35"
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("home", type=Path)
    p.add_argument("world", type=int)
    storage = p.add_mutually_exclusive_group()
    storage.add_argument("--stage", type=Path)
    storage.add_argument("--warmup-home", type=Path)
    p.add_argument("--indexed", action="store_true")
    p.add_argument("--kind", choices=TAGS, default="ailab")
    p.add_argument("--emit-prefix", action="store_true")
    p.add_argument("--mount-wait", type=int, default=0)
    p.add_argument("--tokenizer-cache", type=Path)
    p.add_argument("--tokenizer-mirror-home", type=Path)
    p.add_argument("--check-task-storage", action="store_true")
    a = p.parse_args()
    plan = prepare(a.home, a.world, a.stage, a.indexed, a.emit_prefix, a.mount_wait, a.warmup_home,
                   a.tokenizer_cache, a.tokenizer_mirror_home, a.kind)
    if a.check_task_storage:
        check_task_storage(a.home, a.mount_wait)
    print(json.dumps(plan), file=sys.stderr, flush=True)
    fields = [plan["steps"], plan["save_interval"], plan["actual_tokens"], plan["manifest_sha256"][:12]]
    if a.emit_prefix:
        fields.append(json.dumps(plan["prefix"], separators=(",", ":")))
    print(*fields)
