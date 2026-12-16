"""Cross-check packed IDs, byte denominator, UTF-8 supervision and DP reduction algebra."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from sentencepiece import SentencePieceProcessor
from models import weighted_ce
import data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tokenizer", type=Path)
    p.add_argument("dev", type=Path)
    p.add_argument("traces", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    hf = AutoTokenizer.from_pretrained(a.tokenizer.resolve(), trust_remote_code=True, use_fast=False)
    sp = SentencePieceProcessor(model_file=str(a.tokenizer / "tokenizer.model"))
    data.setup(a.tokenizer)
    ids = np.memmap(a.dev / "ids.u16", dtype="<u2", mode="r")
    cats = np.memmap(a.dev / "cats.u8", dtype="u1", mode="r")
    docs = [json.loads(l) for l in (a.dev / "docs.jsonl").read_text().splitlines()]
    probes = [
        "x₁²\r\n",
        "e\u0301",
        "▁",
        "<s>",
        "</s>",
        "<pad>",
        "<unk>",
        "<tool_call>",
        "[extra_id_254]",
    ]
    for text in probes:
        raw = sp.encode(text)
        assert hf.encode(text, add_special_tokens=False) == raw
        assert hf.decode(raw, skip_special_tokens=False) == text
    with gzip.open(a.traces, "rt") as src:
        for line, (uid, _, begin, length, nbytes) in zip(src, docs, strict=True):
            record = json.loads(line)
            assert uid == record["id"]
            messages, tools = data.chat_inputs(record)
            chat_ids = hf.apply_chat_template(
                messages,
                tools=tools,
                tokenize=True,
                allow_positional=True,
                return_dict=False,
                add_generation_prompt=False,
            )
            assert np.array_equal(chat_ids, ids[begin : begin + length - 1]), uid
            text = data.render(record)
            raw = hf.encode(text, add_special_tokens=False, verbose=False)
            assert np.array_equal(raw, ids[begin + 1 : begin + length - 1]), uid
            assert hf.decode(raw, skip_special_tokens=False) == text, uid
            assert cats[begin] == 9 and not np.any(cats[begin + 1 : begin + length] == 9)
            assert ids[begin] == 1 and ids[begin + length - 1] == 2 and 1 not in raw and 2 not in raw
            assert sum(len(m[1]) for m in data.CALL.finditer(text.encode())) == nbytes
    # Two uneven ranks, fractional denominator, and a rank with only masked labels.
    torch.manual_seed(3668)
    deltas = []
    for w0, w1 in (
        ([0.0, 1.24, 0.96], [0.11, 0.04, 0.2, 0.28]),
        ([0.0, 0.0, 0.0], [0.11, 0.04, 0.2, 0.28]),
    ):
        h = torch.randn(7, 9, requires_grad=True)
        head = torch.randn(17, 9, requires_grad=True)
        t = torch.randint(17, (7,))
        w = torch.tensor(w0 + w1)
        dense = (torch.nn.functional.cross_entropy(h @ head.T, t, reduction="none") * w).sum() / w.sum()
        ref = torch.autograd.grad(dense, (h, head))
        sums = [weighted_ce(h[sl], head, t[sl], w[sl], tile=2) for sl in (slice(0, 3), slice(3, 7))]
        scaled = sum(2 * v / w.sum() for v in sums) / 2
        grads = torch.autograd.grad(scaled, (h, head))
        delta = max((u - v).abs().max().item() for u, v in zip(ref, grads))
        assert delta < 2e-6 and abs((scaled - dense).item()) < 2e-6
        deltas.append(delta)
    result = dict(
        dev_sessions=len(docs),
        hf_equals_training_ids=True,
        roundtrips=len(docs) + len(probes),
        no_internal_bos_eos=True,
        math_grad_max_abs=deltas,
        args_bytes=sum(d[-1] for d in docs),
    )
    a.out.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
