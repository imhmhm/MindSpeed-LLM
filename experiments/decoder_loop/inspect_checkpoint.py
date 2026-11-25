"""EP8 fixed-prompt prefill, router overlap and teacher-forced static KV checks."""
import json
import math
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from pretrain_gpt import model_provider
from megatron.training import get_args
from megatron.training.checkpointing import get_checkpoint_name
from megatron.training.initialize import initialize_megatron
from megatron.core.inference.contexts.static_context import StaticInferenceContext


@torch.no_grad()
def main():
    initialize_megatron()
    args = get_args()
    rank = torch.distributed.get_rank()
    size = torch.distributed.get_world_size()
    model = model_provider().bfloat16().npu().eval()
    folder = Path(os.environ["PROBE_CHECKPOINT"])
    iteration = int((folder/"latest_checkpointed_iteration.txt").read_text())
    state = torch.load(get_checkpoint_name(str(folder), iteration), map_location="cpu", mmap=True, weights_only=False)
    assert state["args"].decoder_loop == args.decoder_loop
    model.load_state_dict(state["model"], strict=True)
    del state
    # Distinct real prompts on every EP rank, identical offsets across architectures.
    data = np.memmap(os.environ["PROBE_BIN"], dtype="<u2", mode="r")
    starts = np.random.default_rng(3668).choice((len(data)-8)//4096, size, replace=False)*4096
    tokens = torch.tensor(data[starts[rank]:starts[rank]+4104].astype("int64"), device="npu")[None]
    positions = torch.arange(4104, device="npu")[None]
    def forward(lo, hi, ctx=None):
        args.use_kv_cache = ctx is not None
        return model(tokens[:, lo:hi].contiguous(), positions[:, lo:hi].contiguous(), None, inference_context=ctx)
    routes = [[] for _ in model.decoder.layers]
    def capture(store):
        def hook(module, inputs, output):
            mask = output[1].detach()
            if mask.dtype != torch.bool or mask.shape[-1] != args.num_experts:
                raise ValueError("Expected the router token-by-expert boolean map")
            store.append(mask)
        return hook
    hooks = [l.mlp.router.register_forward_hook(capture(r)) for l,r in zip(model.decoder.layers,routes)]
    forward(0, 4096)
    for h in hooks:
        h.remove()
    details = []
    for reads in routes:
        counts = torch.stack([r.int().sum(0) for r in reads])
        torch.distributed.all_reduce(counts)
        info = dict(visits=len(reads), counts=counts.cpu().tolist())
        if len(reads) == 2:
            overlap = (reads[0] & reads[1]).float().sum()
            torch.distributed.all_reduce(overlap)
            info["overlap_per_token"] = float(overlap)/(size*4096)
        details.append(info)
    del routes
    # Compare incremental predictions with the same model recomputing every prefix.
    # A short prefix avoids using a BF16 4K reference at every decode iteration.
    short = StaticInferenceContext(1, 128)
    forward(0, 64, short)
    cache_checks = []
    for j in range(64, 68):
        short.sequence_len_offset = j
        cached = forward(j, j+1, short)[:, -1].float()
        exact = forward(0, j+1)[:, -1].float()
        cache_checks.append(float((cached-exact).norm()/exact.norm().clamp_min(1e-10)))
    nvisits = sum(v["visits"] for v in details)
    if len(short.key_value_memory_dict) != nvisits:
        raise ValueError(f"Expected {nvisits} cache slots, found {len(short.key_value_memory_dict)}")
    stats = dict(cache_rel_l2=cache_checks, visits=nvisits, slots=len(short.key_value_memory_dict))
    # All ranks must pass before measuring latency.
    worst = torch.tensor(max(cache_checks), device="npu")
    torch.distributed.all_reduce(worst, op=torch.distributed.ReduceOp.MAX)
    stats['max_cache_rel_l2'] = float(worst)
    if math.isfinite(float(worst)) and float(worst) <= 0.02:
        times = {"prefill_ms": [], "decode_ms": []}
        def timed(key, lo, hi, context):
            torch.npu.synchronize()
            torch.distributed.barrier()
            start = time.perf_counter()
            forward(lo, hi, context)
            torch.npu.synchronize()
            ms = torch.tensor((time.perf_counter()-start)*1000, device="npu")
            torch.distributed.all_reduce(ms, op=torch.distributed.ReduceOp.MAX)
            times[key].append(float(ms))
        for _ in range(4):
            context = StaticInferenceContext(1, 4104)
            timed("prefill_ms", 0, 4096, context)
            for j in range(4096, 4104):
                context.sequence_len_offset = j
                timed("decode_ms", j, j+1, context)
        stats.update(times)
        stats.update(prefill_median_ms=statistics.median(times["prefill_ms"][1:]),
                     decode_median_ms=statistics.median(times["decode_ms"][8:]))
    if rank == 0:
        dest = Path(os.environ["PROBE_OUTPUT"])
        dest.write_text(json.dumps(dict(checkpoint=str(folder), starts=starts.tolist(), router=details, **stats), indent=2)+"\n")
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
