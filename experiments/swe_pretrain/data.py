"""Render from structured records, assign supervision on target token bytes, then pack documents."""

import argparse
import gzip
import hashlib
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
    global tok, template, lengths, canon
    tok = spm.SentencePieceProcessor(model_file=str(directory / "tokenizer.model"))
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = fail
    env.filters["tojson"] = lambda obj, **opts: json.dumps(obj, **{"ensure_ascii": False, **opts})
    template = env.from_string((directory / "chat_template.jinja").read_text())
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


def chat_inputs(r):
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
                if not isinstance(a, dict):
                    raise ValueError("non-object call argument")
                call = dict(function=dict(name=c["name"], arguments=a))
                if c.get("id") is not None:
                    call["id"] = c["id"]
                calls.append(call)
            out["tool_calls"] = calls
        messages.append(out)
    return messages, tools


def render(r):
    messages, tools = chat_inputs(r)
    return template.render(
        messages=messages,
        tools=tools,
        archived_declarations=True,
        allow_positional=True,
        add_generation_prompt=False,
    )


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


def convert(line):
    r = json.loads(line)
    try:
        if "messages" not in r:
            from restore import restore

            r = restore(r)
        text = render(r)
    except ValueError as e:
        return r["id"], r["repo_key"], str(e), None
    ids, cats, n = tag(text)
    return r["id"], r["repo_key"], None, (ids, cats, n)


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=False)
    hist = np.zeros(9, dtype=np.int64)
    docs = tokens = argbytes = 0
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
    ) as rejects:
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
            ids, cats, n = payload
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
