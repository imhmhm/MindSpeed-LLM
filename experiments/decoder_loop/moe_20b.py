"""Continue the paired 2B trajectory on the same native source and blend indices."""
import hashlib
import json
import os
from pathlib import Path

import torch
import pretrain_gpt as native
from megatron.core.datasets.blended_dataset import BlendedDataset
from megatron.training import get_tokenizer

PIN = json.loads(Path(__file__).with_name("moe_20b_inputs.json").read_text())


def index_hash(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(array.dtype.str.encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def validate_corpus(args):
    tokenizer = get_tokenizer()
    vocab = Path(args.tokenizer_name_or_path) / "tokenizer.model"
    if (hashlib.sha256(vocab.read_bytes()).hexdigest() != PIN["tokenizer_sha256"]
            or (tokenizer.pad, tokenizer.eod) != (3, 2)):
        raise ValueError("The tokenizer differs from the 2B checkpoint")
    sources = PIN["sources"]
    if len(args.data_path) != 2 * len(sources):
        raise ValueError("Expected the eight 2B training prefixes")
    for row, weight, prefix in zip(sources, args.data_path[::2], args.data_path[1::2]):
        if float(weight) != row["weight"] or not prefix.endswith("/" + row["prefix"]):
            raise ValueError(f"Unexpected source or weight: {prefix}")
        path = Path(prefix + ".bin")
        size = path.stat().st_size
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for offset in (0, size//3, 2*size//3, size-65536):
                stream.seek(offset)
                digest.update(stream.read(65536))
        if size != 2*row["tokens"] or digest.hexdigest() != row["sampled_sha256"]:
            raise ValueError(f"Corpus fingerprint mismatch: {path}")


def datasets(requested):
    args = native.get_args()
    rank = torch.distributed.get_rank()
    if args.seed != 3668 or args.iteration < 1716 or args.consumed_train_samples != args.iteration*256:
        raise ValueError("Expected the seed-3668 checkpoint and its original training cursor")
    if int(os.environ["LOCAL_RANK"]) == 0:
        validate_corpus(args)
    # The per-source shuffle depends on the original 0.4B dataset construction sizes.
    # Asking the standard builder directly for 20B changes that shuffle.
    short = native.train_valid_test_datasets_provider((97664, 6656, 512))
    remaining_evals = args.train_iters//args.eval_interval - args.iteration//args.eval_interval + 1
    remaining_valid = args.consumed_valid_samples + remaining_evals*args.eval_iters*args.global_batch_size
    if remaining_valid > PIN["splits"]["valid"]["samples"]:
        raise ValueError(f"The resumed validation cursor would exhaust the frozen stream: {remaining_valid}")
    expanded = []
    for parent, name, need in zip(short, ("train", "valid"), requested):
        record = PIN["splits"][name]
        if need > record["samples"]:
            raise ValueError(f"Requested {need} sequences from {name}")
        if rank == 0:
            for child, source in zip(parent.datasets, PIN["sources"]):
                if index_hash(child.document_index, child.sample_index, child.shuffle_index) != source[name+"_index_sha256"]:
                    raise ValueError(f"Changed {name} sample order in {source['prefix']}")
            data = BlendedDataset(parent.datasets, parent.weights, record["samples"], parent.config)
            if index_hash(data.dataset_index, data.dataset_sample_index) != record["index_sha256"]:
                raise ValueError(f"Changed {name} blend order")
        torch.distributed.barrier()
        if rank != 0:
            data = BlendedDataset(parent.datasets, parent.weights, record["samples"], parent.config)
        if name == "valid" and args.skip_train:
            # Megatron starts the standalone validation loader at zero.
            data = torch.utils.data.Subset(data, range(args.consumed_valid_samples, len(data)))
        expanded.append(data)
    if rank == 0:
        print(f"Verified frozen 2B input order at step {args.iteration}, "
              f"train cursor {args.consumed_train_samples}, valid cursor {args.consumed_valid_samples}, "
              f"planned final valid cursor {remaining_valid}", flush=True)
    return *expanded, short[2]


if __name__ == "__main__":
    datasets.is_distributed = True
    native.pretrain(datasets, native.model_provider, native.ModelType.encoder_or_decoder, native.forward_step)
