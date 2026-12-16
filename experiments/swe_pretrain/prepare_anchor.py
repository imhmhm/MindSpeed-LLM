"""Prepare the original, unmodified CopyTikTok Dev texts and official argument masks."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from models import reference


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("sessions", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    sys.path.insert(0, os.environ["SWE_UPSTREAM"])
    from swe_pretrain import score

    tok = reference().CopyTikTok.load(str(a.model / "tokenizer.json"))
    a.out.mkdir(exist_ok=False)
    offset = total_bytes = targets = 0
    sessions = score.read_sessions(str(a.sessions))
    with (a.out / "ids.u16").open("wb") as fi, (a.out / "cats.u8").open("wb") as fc, (
        a.out / "docs.jsonl"
    ).open("w") as fd:
        for row in sessions:
            text = row["text"]
            ids = np.array(tok.encode(text), dtype="<u2")
            assert tok.decode(ids.tolist()) == text
            spans = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
            mask = score.model_output_mask(text, np.array(tok.token_offsets(text)), spans)
            assert len(ids) == len(mask)
            n = score.span_bytes(text, spans)
            fd.write(json.dumps([row["id"], row.get("repo_key"), offset, len(ids), n]) + "\n")
            ids.tofile(fi)
            (mask.astype("u1") * 6).tofile(fc)
            offset += len(ids)
            total_bytes += n
            targets += int(mask.sum())
    assert len(sessions) == 495 and total_bytes == 6968299
    receipt = dict(
        docs=len(sessions),
        tokens=offset,
        args_bytes=total_bytes,
        body_categories=[0] * 6 + [targets, 0, 0],
        tokenizer_sha256=hashlib.sha256((a.model / "tokenizer.json").read_bytes()).hexdigest(),
    )
    (a.out / "ready.json").write_text(json.dumps(receipt, indent=2))
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
