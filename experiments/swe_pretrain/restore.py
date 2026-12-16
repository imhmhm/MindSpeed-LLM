"""Invert the public SWE wrapper and verify byte-for-byte rerendering before conversion."""

import json
import os
from pathlib import Path
import re
import sys
from functools import lru_cache

HEADER = re.compile(
    r"<\|start_header_id\|>(system|user|assistant|tool)<\|end_header_id\|>\n(.*?)<\|eot_id\|>", re.S
)
CALL = re.compile(r"<tool_call>\n(.*?)\n</tool_call>", re.S)
THOUGHT = re.compile(r"^<think>\n(.*?)\n</think>(?:\n|$)", re.S)
BOS = "<|begin_of_text|>"


@lru_cache
def upstream_render():
    sys.path.insert(0, str(Path(os.environ["SWE_UPSTREAM"]) / "data"))
    from build_splits import render

    return render


def restore(r):
    original = r["text"]
    offset = len(BOS)
    if not original.startswith(BOS):
        raise ValueError("Unknown SWE document start")
    out = dict(id=r["id"], repo_key=r.get("repo_key"), system="", messages=[])
    for m in HEADER.finditer(original, offset):
        if m.start() != offset:
            raise ValueError("Unexpected content between role frames")
        role, body = m.groups()
        offset = m.end()
        if role == "system" and not out["messages"] and not out["system"]:
            out["system"] = body
            continue
        item = dict(role=role, content=body)
        if role == "tool":
            if not (body.startswith("<tool_response>") and body.endswith("</tool_response>")):
                raise ValueError("Unframed tool response")
            item["content"] = body[len("<tool_response>") : -len("</tool_response>")]
        elif role == "assistant":
            thought = THOUGHT.match(body)
            if thought:
                item["thinking"] = thought[1]
                body = body[thought.end() :]
            first = body.find("<tool_call>")
            item["content"] = body[:first].removesuffix("\n") if first >= 0 else body
            if first >= 0:
                calls = []
                for block in CALL.finditer(body, first):
                    fn = json.loads(block[1])
                    args = fn["arguments"]
                    calls.append(dict(name=fn["name"], arguments=json.dumps(args, ensure_ascii=False)))
                item["tool_calls"] = calls
        out["messages"].append(item)
    if offset != len(original) or upstream_render()(out) != original:
        raise ValueError("Official rendering did not round-trip")
    return out
