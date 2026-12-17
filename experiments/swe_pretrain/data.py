"""Render from structured records, assign supervision on target token bytes, then pack documents."""

import argparse
import gzip
import hashlib
from itertools import groupby
import json
import multiprocessing as mp
import re
from pathlib import Path

import numpy as np
import sentencepiece as spm
from jinja2.sandbox import ImmutableSandboxedEnvironment

TURN = re.compile(rb"\[extra_id_254\](system|user|assistant)\n?(.*?)\[extra_id_255\]", re.S)
THINK = re.compile(rb"<think>.*?</think>", re.S)
CALL = re.compile(rb'<tool_call>\n\{"name": "(?:[^"\\]|\\.)*", "arguments": (.*?)\}\n</tool_call>', re.S)
RESULT = re.compile(rb"<tool_response>.*?</tool_response>", re.S)
GUTTER = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")


def fail(message):
    raise ValueError(message)


def setup(directory):
    global tok, template, archive_template, lengths, canon
    tok = spm.SentencePieceProcessor(model_file=str(directory / "tokenizer.model"))
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = fail
    env.filters["tojson"] = lambda obj, **opts: json.dumps(obj, **{"ensure_ascii": False, **opts})
    source = (directory / "chat_template.jinja").read_text()
    template = env.from_string(source)
    # Historic SWE calls sometimes used JSON null, e.g. a zero-argument finish.
    # Only the archive path retains those typed values. The deployed HF protocol is unchanged.
    check = "fn.arguments is not mapping"
    assert source.count(check) == 1
    # Preserve every archived declaration, including duplicate names, without
    # weakening the tokenizer's online tool validation.
    archive = source.replace(check, "fn.arguments is undefined")
    archive = archive.replace(" or fn.name in ns.names %}", " %}")
    archive_template = env.from_string(archive)
    pieces = [
        (bytes([int(tok.id_to_piece(i)[3:5], 16)]) if tok.is_byte(i) else tok.id_to_piece(i).encode())
        for i in range(tok.vocab_size())
    ]
    lengths = np.array([len(b) for b in pieces], dtype=np.int64)
    # Prefer regular pieces to duplicate byte-fallback surfaces.
    by_surface = {b: i for i, b in enumerate(pieces) if not tok.is_byte(i)}
    for i, b in enumerate(pieces):
        by_surface.setdefault(b, i)
    canon = np.arange(len(pieces), dtype=np.int64)
    for i, b in enumerate(pieces):
        for _ in range(2):
            try:
                raw = json.loads(b'"' + b + b'"').encode()
            except (ValueError, UnicodeError):
                break
            if raw == b or raw not in by_surface:
                break
            canon[i] = by_surface[raw]
            b = raw
        if GUTTER.fullmatch(b):
            canon[i] = by_surface[b"\n"]


def canonical_args(raw):
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def chat_inputs(r, *, from_archive=False):
    messages = []
    # Only declarations actually included by the public data renderer enter training.
    # Flash has separate side metadata that the paper does not put in its transcript.
    system = r.get("system") or ""
    tools = None
    prefix = (
        "### Tools\n\nYou may call one or more functions to assist with the user query.\n"
        "You are provided with function signatures within <tools> </tools> tags:\n\n<tools>\n"
    )
    marker = system.rfind(prefix)
    if (
        marker >= 0
        and (marker == 0 or system[:marker].endswith("\n\n"))
        and system.endswith("\n</tools>")
    ):
        declarations = [
            json.loads(line) for line in system[marker + len(prefix) : -len("\n</tools>")].split("\n")
        ]
        supplied = [t.get("function", t) for t in declarations]
        if all(isinstance(fn.get("name"), str) and fn["name"] for fn in supplied):
            tools = [{"type": "function", "function": fn} for fn in supplied]
            system = system[:marker].removesuffix("\n\n")
    if system or tools:
        messages.append(dict(role="system", content=system))
    for m in r["messages"]:
        out = dict(m)
        out["reasoning_content"] = m.get("thinking", "")
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                a = canonical_args(c["arguments"])
                if not from_archive and not isinstance(a, dict):
                    raise ValueError("non-object call argument")
                call = dict(function=dict(name=c["name"], arguments=a))
                if c.get("id") is not None:
                    call["id"] = c["id"]
                calls.append(call)
            out["tool_calls"] = calls
        messages.append(out)
    return messages, tools


def render(r, *, from_archive=False):
    messages, tools = chat_inputs(r, from_archive=from_archive)
    renderer = archive_template if from_archive else template
    return renderer.render(
        messages=messages,
        tools=tools,
        archived_declarations=True,
        allow_positional=True,
        add_generation_prompt=False,
    )


def render_unpaired_archive(r):
    """Keep every observed message in order when an ID-less archived tool batch is truncated."""
    messages, tools = chat_inputs(r, from_archive=True)
    system = messages[:1] if messages and messages[0]["role"] == "system" else []
    body = messages[len(system) :]
    if any(
        m.get("tool_call_id") is not None or any(c.get("id") is not None for c in m.get("tool_calls", []))
        for m in body
    ):
        raise ValueError("Ambiguous keyed results in archived transcript")
    options = dict(archived_declarations=True, allow_positional=True, add_generation_prompt=False)
    rendered = [archive_template.render(messages=system, tools=tools, **options)]
    dummy_system = {"role": "system", "content": ""}
    prefix = archive_template.render(messages=[dummy_system], tools=None, **options)
    literal = archive_template.module.literal
    for is_result, group in groupby(body, key=lambda m: m["role"] == "tool"):
        if is_result:
            outputs = ["<tool_response>\n" + literal(m["content"]) + "\n</tool_response>" for m in group]
            rendered.append("[extra_id_254]user\n" + "\n".join(outputs) + "[extra_id_255]\n")
        else:
            for m in group:
                one = archive_template.render(messages=[dummy_system, m], tools=None, **options)
                assert one.startswith(prefix)
                rendered.append(one[len(prefix) :])
    return "".join(rendered)


def tag(text):
    raw = text.encode()
    ids = np.array(tok.encode(text), dtype=np.uint16)
    end = np.cumsum(lengths[ids])
    if not len(end) or end[-1] != len(raw):
        raise ValueError("Tokenizer byte ledger mismatch")
    cats = np.zeros(len(ids), dtype=np.uint8)

    def fill(a, b, cat):
        cats[np.searchsorted(end, a, side="right") : np.searchsorted(end, b, side="right")] = cat

    argbytes = 0
    for m in TURN.finditer(raw):
        role, body = m.groups()
        a = m.start(2)
        fill(a, m.end(), {b"system": 1, b"user": 2, b"assistant": 4}[role])
        if role == b"assistant":
            th = THINK.match(body)
            if th:
                fill(a, a + th.end(), 3)
            for call in CALL.finditer(body):
                fill(a + call.start(), a + call.end(), 5)
                fill(a + call.start(1), a + call.end(1), 6)
                argbytes += len(call[1])
        elif role == b"user":
            for output in RESULT.finditer(body):
                fill(a + output.start(), a + output.end(), 0)
    arg = np.flatnonzero(cats[1:] == 6)
    if len(arg):
        ci = canon[ids]
        pairs = (ci[:-1] << 16) | ci[1:]
        keys, inv = np.unique(pairs[arg], return_inverse=True)
        u = np.searchsorted(keys, pairs)
        matches = np.flatnonzero((u < len(keys)) & (keys[np.minimum(u, len(keys) - 1)] == pairs))
        first = np.full(len(keys), len(ids))
        np.minimum.at(first, u[matches], matches)
        last = np.full(len(keys), -1)
        np.maximum.at(last, inv, arg)
        cats[1 + arg[first[inv] < arg]] = 7
        count = np.bincount(u[matches], minlength=len(keys))
        source = matches[(matches < last[u[matches]]) & (count[u[matches]] <= 24)]
        source = np.union1d(source, source + 1)
        cats[source[np.isin(cats[source], [0, 3])]] = 8
    return ids, cats, argbytes


def render_record(record):
    if "messages" in record:
        return render(record), None
    from restore import restore

    structured = restore(record)
    try:
        return render(structured, from_archive=True), None
    except ValueError as exc:
        if str(exc) not in (
            "Incomplete tool batch",
            "Missing, duplicate or unexpected tool result ID",
            "Unsupported role or orphan tool result",
        ):
            raise
        return render_unpaired_archive(structured), str(exc)


def convert(line):
    r = json.loads(line)
    try:
        text, fragment = render_record(r)
    except ValueError as e:
        return r["id"], r["repo_key"], str(e), None
    ids, cats, n = tag(text)
    return r["id"], r["repo_key"], None, (ids, cats, n, fragment)


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=False)
    hist = np.zeros(9, dtype=np.int64)
    docs = tokens = argbytes = partials = 0
    digest = hashlib.sha256()
    with gzip.open(args.source, "rb") as src, mp.Pool(
        args.workers, initializer=setup, initargs=(args.tokenizer,)
    ) as pool, (args.out / "ids.u16").open("wb") as fi, (args.out / "cats.u8").open("wb") as fc, (
        args.out / "docs.jsonl"
    ).open(
        "w"
    ) as fd, (
        args.out / "rejects.jsonl"
    ).open(
        "w"
    ) as rejects, (
        args.out / "unpaired_archive.jsonl"
    ).open(
        "w"
    ) as fragments:
        selected = (
            line
            for line in src
            if args.sample_mod == 1
            or int.from_bytes(
                hashlib.blake2b(json.loads(line)["id"].encode(), digest_size=8).digest(), "big"
            )
            % args.sample_mod
            == 0
        )
        for uid, repo, error, payload in pool.imap(convert, selected, chunksize=4):
            if error:
                rejects.write(json.dumps([uid, error]) + "\n")
                continue
            ids, cats, n, fragment = payload
            if fragment:
                fragments.write(json.dumps([uid, fragment]) + "\n")
                partials += 1
            np.array([1], dtype="<u2").tofile(fi)
            ids.astype("<u2", copy=False).tofile(fi)
            np.array([2], dtype="<u2").tofile(fi)
            fc.write(bytes([9]))
            cats.tofile(fc)
            fc.write(bytes([0]))
            fd.write(json.dumps([uid, repo, tokens, len(ids) + 2, n]) + "\n")
            digest.update(uid.encode() + b"\0")
            hist += np.bincount(cats, minlength=9)
            docs += 1
            tokens += len(ids) + 2
            argbytes += n
            if args.tokens and tokens >= args.tokens:
                break
    receipt = dict(
        docs=docs,
        tokens=tokens,
        args_bytes=argbytes,
        body_categories=hist.tolist(),
        source=str(args.source),
        session_order_sha256=digest.hexdigest(),
        tokenizer_sha256=hashlib.sha256((args.tokenizer / "tokenizer.model").read_bytes()).hexdigest(),
        rejected=sum(1 for _ in (args.out / "rejects.jsonl").open()),
        unpaired_archived_sessions=partials,
    )
    receipt["template_sha256"] = hashlib.sha256(
        (args.tokenizer / "chat_template.jinja").read_bytes()
    ).hexdigest()
    receipt["streams_sha256"] = {}
    for filename in ("ids.u16", "cats.u8", "docs.jsonl"):
        with (args.out / filename).open("rb") as f:
            receipt["streams_sha256"][filename] = hashlib.file_digest(f, "sha256").hexdigest()
    (args.out / "ready.json").write_text(json.dumps(receipt, indent=2))
    print(receipt, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--sample-mod", type=int, default=1)
    p.add_argument("--tokens", type=int)
    p.add_argument("--workers", type=int, default=8)
    prepare(p.parse_args())
