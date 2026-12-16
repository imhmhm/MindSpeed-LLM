"""Locate the last argument byte and closing protocol marker in the native Dev token stream."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

import data


def audit(tokenizer, dev, traces):
    data.setup(tokenizer)
    ids = np.memmap(dev / "ids.u16", dtype="<u2", mode="r")
    labels = np.memmap(dev / "cats.u8", dtype="u1", mode="r")
    roles = Counter()
    pieces = Counter()
    sessions = calls = argument_bytes = 0
    with gzip.open(traces, "rb") as source, (dev / "docs.jsonl").open() as index:
        for raw, packed in zip(source, index, strict=True):
            record = json.loads(raw)
            uid, _, offset, size, _ = json.loads(packed)
            assert record["id"] == uid
            text = data.render(record).encode()
            body = slice(offset + 1, offset + size - 1)
            sequence = ids[body]
            categories = labels[body]
            ends = np.cumsum(data.lengths[sequence])
            assert int(ends[-1]) == len(text)
            for turn in data.TURN.finditer(text):
                if turn[1] != b"assistant":
                    continue
                for call in data.CALL.finditer(turn[2]):
                    arg_end = turn.start(2) + call.end(1)
                    position = np.searchsorted(ends, arg_end)
                    role = int(categories[position])
                    token = int(sequence[position])
                    roles[role] += 1
                    pieces[(token, data.tok.id_to_piece(token), role)] += 1
                    assert (ends[position] == arg_end and role in (6, 7)) or (
                        ends[position] > arg_end and role == 5
                    )
                    close = np.searchsorted(ends, turn.start(2) + call.end())
                    assert sequence[close] == 336 and categories[close] == 5
                    calls += 1
                    argument_bytes += len(call[1])
            sessions += 1
    assert argument_bytes == 6968299 and sessions == 495 and calls == sum(roles.values())
    return dict(
        sessions=sessions,
        calls=calls,
        argument_bytes=argument_bytes,
        labels_at_final_argument_byte={str(k): v for k, v in roles.items()},
        fraction_labeled_wrapper=roles[5] / calls,
        protocol_close_id=336,
        protocol_close_labeled_wrapper=calls,
        most_common_last_pieces=[
            dict(token=token, piece=piece, role=role, count=count)
            for (token, piece, role), count in pieces.most_common(20)
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "dev", "flash_dev_gz", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = audit(args.tokenizer, args.dev, args.flash_dev_gz)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
