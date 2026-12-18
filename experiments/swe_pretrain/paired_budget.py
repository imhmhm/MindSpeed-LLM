"""Match SWE runs by complete original sessions, independently of tokenizer length."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from full_plan import check, digest

SEQ = 32768
BATCH = 8
TAGS = {"copy": "copytiktok_swe_r2", "ailab": "ailab_swe_r2"}
STEPS = {"400m": 1526, "2b": 7630, "20b": -(-20_000_000_000 // (SEQ * BATCH))}


def read_docs(root, meta):
    for part in meta["parts"]:
        path = root / (part["name"] + ".docs.jsonl")
        check(digest(path) == part["files"][path.name], f"Corrupt ledger {path}")
        cursor = 0
        with path.open() as handle:
            for line in handle:
                uid, repo, offset, length, _, source = json.loads(line)
                check(offset == cursor and length >= 2, f"Bad document at {path} {uid}")
                cursor += length
                yield uid, repo, source, length
        check(cursor == part["tokens"], f"Incomplete ledger {path}")


def budget(copy_root, ailab_root, short=False):
    roots = {"copy": copy_root, "ailab": ailab_root}
    streams, manifests, hashes = {}, {}, {}
    for kind, parent in roots.items():
        folder = parent / ("ml_data__" + TAGS[kind]) / "swe_pretrain_21mix"
        path = folder / ("prefix_2b.json" if short else "ready.json")
        if short and kind == "copy" and not path.is_file():
            path = folder / "ready.json"
        meta = json.loads(path.read_text())
        check(meta["kind"] == kind and not meta["rejected"], f"Bad release {path}")
        check(meta["docs"] == (65536 if short else 1756559), "Wrong training release")
        streams[kind] = read_docs(folder, meta)
        manifests[kind] = meta
        hashes[kind] = digest(path)

    totals = dict(copy=0, ailab=0)
    count = Counter()
    ids = sha256()
    tiers = {}
    limits = {name: steps * SEQ * BATCH for name, steps in STEPS.items()}

    def snapshot():
        out = dict(docs=sum(count.values()), by_source=dict(count), session_order_sha256=ids.hexdigest())
        for name, n in totals.items():
            check(n > 0, "Empty prefix")
            steps = -(-n // (SEQ * BATCH))
            out[name] = dict(tokens=n, steps=steps, padding=steps*SEQ*BATCH-n)
        out["ailab_per_copy"] = totals["ailab"] / totals["copy"]
        return out

    for c, a in zip(streams["copy"], streams["ailab"], strict=True):
        check(c[:3] == a[:3], f"Session mismatch: {c[0]}, {a[0]}")
        for name, limit in limits.items():
            if totals["copy"] <= limit < totals["copy"] + c[3]:
                tiers[name] = dict(snapshot(), copy_position_anchor=limit,
                                   historical_extra_copy_positions=limit-totals["copy"])
        totals["copy"] += c[3]
        totals["ailab"] += a[3]
        ids.update(c[0].encode()+b"\0")
        count[c[2]] += 1

    for kind, m in manifests.items():
        check(m["tokens"] == totals[kind] and m["session_order_sha256"] == ids.hexdigest(),
              "Order or token count mismatch")
        check(count == m["by_source"] and len(count) == 21 and sum(count.values()) == m["docs"],
              "Source count mismatch")
    check(set(tiers) == ({"400m", "2b"} if short else set(STEPS)), "Missing tier")
    if not short:
        tiers["full"] = snapshot()
    return dict(unit="complete_sessions", anchor="copy", seq_length=SEQ, global_batch=BATCH,
                manifest_sha256=hashes, tiers=tiers)


class PairedPrefix:
    """Take exactly the same document prefix from either existing R2 reader.

    A row at the cutoff must mask the extra shifted target as well as all pad inputs.
    The last DP batch always has the original number of ranks, with zero-loss pad rows.
    """
    def __init__(self, dataset, limit, length, batch, steps):
        self.dataset = dataset
        self.length = length
        self.total = n = limit["tokens"]
        self.rows = steps * batch
        check(dataset.meta["kind"] == limit["kind"], "Wrong tokenizer budget")
        check(n <= dataset.total and 0 < limit["docs"] <= dataset.meta["docs"], "Invalid cutoff")
        check((steps-1)*length*batch < n <= steps*length*batch, "Incorrect training horizon")
        check(self.rows <= len(dataset), "Missing final padded batch")
        last = dataset[(n-1)//length]
        check(int(last["ids"][(n-1)%length]) == dataset.meta["eos"], "Budget must end at a document EOS")
        self.meta = dict(dataset.meta, paired_prefix=limit)

    def __len__(self):
        return self.rows

    def __getitem__(self, index):
        i = int(index)
        if not 0 <= i < self.rows:
            raise IndexError(i)
        remaining = self.total - i*self.length
        if remaining > self.length:
            return self.dataset[i]
        if remaining <= 0:
            import torch
            return dict(ids=torch.zeros(self.length, dtype=torch.long),
                        targets=torch.zeros(self.length, dtype=torch.long),
                        cats=torch.full((self.length,), 9, dtype=torch.uint8))
        row = {k: v.clone() for k, v in self.dataset[i].items()}
        row["ids"][remaining:] = 0
        row["targets"][remaining-1:] = 0
        row["cats"][remaining-1:] = 9
        return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("copy_root", type=Path)
    p.add_argument("ailab_root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--short", action="store_true")
    a = p.parse_args()
    report = budget(a.copy_root, a.ailab_root, a.short)
    tmp = a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2)+"\n")
    tmp.replace(a.out)
    for t, record in report["tiers"].items():
        print(t, record["docs"], record["copy"], record["ailab"])
