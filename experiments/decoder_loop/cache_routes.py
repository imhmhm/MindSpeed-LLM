"""Isolate numerical error from changes of top-2 reads during cached decoding."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from pretrain_gpt import model_provider
from megatron.training import get_args
from megatron.training.initialize import initialize_megatron
from megatron.training.checkpointing import get_checkpoint_name
from megatron.core.inference.contexts.static_context import StaticInferenceContext


@torch.no_grad()
def main():
    initialize_megatron()
    args = get_args()
    rank, world = torch.distributed.get_rank(), torch.distributed.get_world_size()
    model = model_provider().bfloat16().npu().eval()
    folder = Path(os.environ["PROBE_CHECKPOINT"])
    step = int((folder/"latest_checkpointed_iteration.txt").read_text())
    ckpt = torch.load(get_checkpoint_name(str(folder), step), weights_only=False, mmap=True, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=True)
    assert ckpt["args"].decoder_loop == args.decoder_loop == "layer"
    data = np.memmap(os.environ["PROBE_BIN"], dtype="<u2", mode="r")
    start = np.random.default_rng(3668).choice((len(data)-8)//4096, world, replace=False)[rank]*4096
    tokens = torch.tensor(data[start:start+68].astype("int64"), device="npu")[None]
    pos = torch.arange(68, device="npu")[None]
    def measure(lo, hi, ctx=None, force=None):
        seen = []
        def hook(mod, inp, out):
            seen.append(tuple(o.detach() for o in out))
            if force is not None:
                return tuple(o[-(hi-lo):] for o in force[len(seen)-1])
        handles = [layer.mlp.router.register_forward_hook(hook) for layer in model.decoder.layers]
        args.use_kv_cache = ctx is not None
        try:
            y = model(tokens[:,lo:hi].contiguous(), pos[:,lo:hi], None, inference_context=ctx)
            return y[:,-1].float(), seen
        finally:
            for h in handles:
                h.remove()
    rows = []
    for dtype in (None, "fp32"):
        for layer in model.decoder.layers:
            layer.mlp.router.config.moe_router_dtype = dtype
        ctx, replay = StaticInferenceContext(1,128), StaticInferenceContext(1,128)
        _, prefix_routes = measure(0,64)
        measure(0,64,ctx)
        measure(0,64,replay,prefix_routes)
        for j in range(64,68):
            ctx.sequence_len_offset = replay.sequence_len_offset = j
            exact, routes = measure(0,j+1)
            original, picks = measure(j,j+1,ctx)
            forced, _ = measure(j,j+1,replay,routes)
            changed = sum(int((want[1][-1] != got[1][-1]).any()) for want,got in zip(routes,picks))
            row = torch.tensor([float((x-exact).norm()/exact.norm()) for x in (original,forced)]
                               + [changed],device="npu")
            ranks = [torch.empty_like(row) for _ in range(world)]
            torch.distributed.all_gather(ranks,row)
            rows.append(dict(dtype=dtype or "bf16",step=j,columns=["natural_l2","replay_l2","visits_with_changed_top2"],
                             ranks=torch.stack(ranks).cpu().tolist()))
    if rank == 0:
        Path(os.environ["PROBE_OUTPUT"]).write_text(json.dumps(rows,indent=2)+"\n")
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
