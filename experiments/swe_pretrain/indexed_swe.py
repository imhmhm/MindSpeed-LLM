"""SWE paired Megatron GPTDataset. One ordered sample plan serves both native fields."""

from bisect import bisect_right
from collections import OrderedDict
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig
from megatron.core.datasets.indexed_dataset import IndexedDataset
from megatron.core.datasets.utils import Split

from full_plan import digest, check


class ShardedField:
    """Expose one logical document space over stock, independently usable Megatron shards."""

    def __init__(self, folder, parts, field, pad):
        self.folder, self.parts, self.field, self.pad = folder, parts, field, pad
        self.dtype = np.uint16 if field == "text" else np.uint8
        self.opened = OrderedDict()
        lengths = []
        for n, part in enumerate(parts):
            prefix = self.prefix(n)
            for suffix in (".bin", ".idx"):
                path = Path(str(prefix) + suffix)
                info = part["files"][path.name]
                check(path.stat().st_size == info["size"], f"Wrong size: {path}")
                if suffix == ".idx":
                    check(digest(path) == info["sha256"], f"Index checksum mismatch: {path}")
            ds = self.shard(n)
            sizes = ds.sequence_lengths.copy()
            check(ds.index.dtype == self.dtype and len(ds) == part["docs"], f"Bad field: {prefix}")
            check(np.array_equal(ds.document_indices, np.arange(len(ds) + 1)), str(prefix))
            check(np.all(sizes > 0) and int(sizes.sum()) == part["tokens"], str(prefix))
            check(
                Path(str(prefix) + ".bin").stat().st_size
                == part["tokens"] * np.dtype(self.dtype).itemsize,
                "Truncated payload " + str(prefix),
            )
            expected = (np.cumsum(sizes, dtype=np.int64) - sizes) * np.dtype(self.dtype).itemsize
            check(np.array_equal(ds.index.sequence_pointers, expected), "Bad document pointers")
            lengths.append(sizes)
        self.ends = np.cumsum([len(x) for x in lengths]).tolist()
        self.sequence_lengths = np.concatenate(lengths)

    def prefix(self, n):
        return self.folder / f"{self.parts[n]['name']}_{self.field}_document"

    def shard(self, n):
        if n not in self.opened:
            self.opened[n] = IndexedDataset(str(self.prefix(n)), mmap=True)
            if len(self.opened) > 4:
                self.opened.popitem(last=False)
        return self.opened[n]

    def get(self, idx, offset=0, length=None):
        # GPTDataset requests slices by document ID, in token units for both dtypes.
        idx = int(idx)
        if idx == self.ends[-1]:
            check(length is not None, "Unbounded virtual padding")
            return np.full(length, self.pad, dtype=self.dtype)
        k = bisect_right(self.ends, idx)
        local = idx - (self.ends[k - 1] if k else 0)
        return self.shard(k).get(local, int(offset), None if length is None else int(length))


class OrderedGPTField(GPTDataset):
    """Reuse Megatron's document-slice query, without reshuffling an already mixed stream."""

    def __init__(self, field, split, config, plan):
        self.plan = plan
        super().__init__(field, str(field.folder), plan[0], len(plan[2]), split, config)
        self._pad_token_id = field.pad

    def _build_document_sample_shuffle_indices(self):
        return self.plan

    def __getitem__(self, idx):
        return self._query_document_sample_shuffle_indices(idx)[0]


def ordered_plan(lengths, length, batch, train):
    # Both arrays are indexed by a *single* (document, offset) for each sample boundary.
    # The extra synthetic document supplies zero-loss positions for the very last DP batch.
    end = np.cumsum(lengths, dtype=np.int64)
    total = int(end[-1])
    rows = ((total + length * batch - 1) // (length * batch)) * batch if train else (total - 1) // length
    starts = np.arange(rows + 1, dtype=np.int64) * length
    docs = np.searchsorted(end, starts, side="right")
    offsets = starts - np.concatenate(([0], end))[docs]
    return (
        np.arange(len(lengths) + 1, dtype=np.int64),
        np.column_stack([docs, offsets]),
        np.arange(rows, dtype=np.int64),
    )


class SWEGPTDataset(torch.utils.data.Dataset):
    """Read two aligned GPT fields and use the same token shift as the audited R2 reader."""

    def __init__(self, folder, record, split, length, batch, data_cache_path=None):
        train = split == Split.train
        self.meta = record["train" if train else "validation"]
        self.total = self.meta["tokens"]
        self.length = length
        parts = record["parts"] if train else [record["valid"]]
        ids = ShardedField(folder, parts, "text", 0)
        cats = ShardedField(folder, parts, "categories", 9)
        check(
            np.array_equal(ids.sequence_lengths, cats.sequence_lengths), "Paired document sizes differ"
        )
        check(
            len(ids.sequence_lengths) == self.meta["docs"]
            and int(ids.sequence_lengths.sum()) == self.total,
            "Unaccounted documents",
        )
        plan = ordered_plan(ids.sequence_lengths, length, batch, train)
        # Data is already tokenized. This identifier participates in the Megatron dataset description.
        token_meta = SimpleNamespace(unique_identifiers={"sha256": self.meta["tokenizer_sha256"]}, pad=0)
        cfg = GPTDatasetConfig(
            random_seed=0,
            sequence_length=length,
            path_to_cache=data_cache_path,
            tokenizer=token_meta,
            blend=([str(ids.prefix(0))], None),
            split="1,0,0" if train else "0,1,0",
            reset_position_ids=True,
            reset_attention_mask=True,
            eod_mask_loss=True,
            create_attention_mask=False,
            add_extra_token_to_sequence=True,
        )
        self.text = OrderedGPTField(ids, split, cfg, plan)
        self.categories = OrderedGPTField(cats, split, cfg, plan)

    def __len__(self):
        return len(self.text)

    def __getitem__(self, i):
        if not 0 <= int(i) < len(self):
            raise IndexError(i)
        ids = self.text[i]
        cats = self.categories[i]
        check(len(ids) == len(cats) == self.length + 1, "Misaligned sample")
        return dict(
            ids=torch.from_numpy(ids[:-1]),
            targets=torch.from_numpy(ids[1:]),
            cats=torch.from_numpy(cats[1:].astype(np.uint8)),
        )


def make_datasets(folder, tokenizer, length, batch, marker="ready.json", data_cache_path=None):
    check(marker in ("ready.json", "prefix_2b.json"), "Unsupported split")
    file = "indexed_prefix_2b.json" if marker == "prefix_2b.json" else "indexed.json"
    record = json.loads((folder / file).read_text())
    kind = os.getenv("SWE_TOKENIZER", "ailab")
    check(record["format"] == "megatron-swe-v1" and kind in ("ailab", "copy"), "Wrong dataset format")
    check(record["validation"]["view"] == "local", "Original scoring data cannot be used for training")
    model = tokenizer / ("tokenizer.model" if kind == "ailab" else "tokenizer.json")
    template = (
        tokenizer / "chat_template.jinja"
        if kind == "ailab"
        else Path(os.environ["SWE_UPSTREAM"]) / "data/build_splits.py"
    )
    for meta in (record["train"], record["validation"]):
        check(meta["kind"] == kind and not meta["rejected"], "Rejected samples or wrong tokenizer")
        check(
            meta["tokenizer_sha256"] == digest(model) and meta["template_sha256"] == digest(template),
            "Wrong tokenizer or template",
        )
    for part, source in zip(record["parts"], record["train"]["parts"], strict=True):
        name = part["name"]
        check(name == source["name"] and part["tokens"] == source["tokens"], "Reordered shard")
        for field, suffix in [("text", "ids.u16"), ("categories", "cats.u8")]:
            check(
                part["files"][name + "_" + field + "_document.bin"]["sha256"]
                == source["files"][name + "." + suffix],
                "Payload differs from source",
            )
    return tuple(
        SWEGPTDataset(folder, record, split, length, batch, data_cache_path)
        for split in (Split.train, Split.valid)
    )
