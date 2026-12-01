"""Evaluate an EP8 checkpoint on the fixed per-source next-token windows."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import pretrain_gpt
from pretrain_gpt import model_provider
from megatron.core import parallel_state
from megatron.training import get_args
from megatron.training.checkpointing import get_checkpoint_name
from megatron.training.initialize import initialize_megatron


@torch.no_grad()
def main():
    initialize_megatron()
    args = get_args()
    rank = torch.distributed.get_rank()
    size = torch.distributed.get_world_size()
    if size not in (8, 16, 32) or parallel_state.get_expert_model_parallel_world_size() != 8:
        raise ValueError("The 32-window panel supports 8, 16 or 32 ranks with EP8")
    folder = Path(os.environ["PROBE_CHECKPOINT"])
    step = int((folder/"latest_checkpointed_iteration.txt").read_text())
    if step != int(os.environ.get("PROBE_STEP", "6104")):
        raise ValueError(f"Unexpected checkpoint step {step}")
    state = torch.load(get_checkpoint_name(str(folder), step), mmap=True, map_location="cpu", weights_only=False)
    if state["iteration"] != step or getattr(state["args"], "decoder_loop", None) != getattr(args, "decoder_loop", None):
        raise ValueError("Checkpoint iteration or decoder loop differs from scoring configuration")
    if getattr(state["args"], "hybrid_layer_pattern", None) != getattr(args, "hybrid_layer_pattern", None):
        raise ValueError("Checkpoint and scoring model have different mixer patterns")
    model = model_provider().bfloat16().npu().eval()
    model.load_state_dict(state["model"], strict=True)
    del state
    records = json.loads(Path(os.environ["PROBE_WINDOWS"]).read_text())
    results = {}
    position = torch.arange(4096, device="npu")[None]
    # Accumulate independently per logical visit. The first mask is only retained
    # until the second call or end of this forward.
    layers = len(model.decoder.layers)
    load = torch.zeros((layers, 2, args.num_experts), device="npu", dtype=torch.long)
    overlap = torch.zeros(layers, device="npu", dtype=torch.long)
    visits = [0] * layers
    first = [None] * layers
    def capture(index):
        def callback(_router, _inputs, output):
            mapping = output[1]
            visit = visits[index]
            if mapping.dtype != torch.bool or visit >= 2:
                raise ValueError("Unexpected router output or visit count")
            load[index, visit] += mapping.sum(dim=0)
            if visit:
                overlap[index] += (mapping & first[index]).sum()
                first[index] = None
            else:
                first[index] = mapping
            visits[index] += 1
        return callback
    hooks = [layer.mlp.router.register_forward_hook(capture(i)) for i,layer in enumerate(model.decoder.layers)]
    for record in records:
        data = np.memmap(Path(os.environ.get("PROBE_DATA_ROOT", "/cache/inputs/data"))/(record["prefix"]+".bin"), dtype="<u2", mode="r")
        offsets = record["offsets"]
        if len(offsets) != 32:
            raise ValueError("Expected 32 frozen windows per domain")
        if rank == 0:
            digest = hashlib.sha256()
            for offset in offsets:
                digest.update(data[offset:offset+4097].tobytes())
            if digest.hexdigest() != record["sha256"]:
                raise ValueError(f"Frozen scoring windows changed for {record['prefix']}")
        ce = []
        for base in range(0, len(offsets), size):
            offset = offsets[base + rank]
            xy = torch.tensor(data[offset:offset+4097].astype("int64"), device="npu")[None]
            visits[:] = [0] * layers
            first[:] = [None] * layers
            logits = model(xy[:, :-1].contiguous(), position, None)
            loss = torch.nn.functional.cross_entropy(logits[0].float(), xy[0,1:])
            losses = [torch.empty_like(loss) for _ in range(size)]
            torch.distributed.all_gather(losses, loss)
            ce.extend(torch.stack(losses).cpu().tolist())
        if not np.isfinite(ce).all():
            raise ValueError("Non-finite held-out CE")
        results[record["prefix"]] = dict(ce=ce, mean_ce=float(np.mean(ce)), sha256=record["sha256"])
    for hook in hooks:
        hook.remove()
    torch.distributed.all_reduce(load)
    torch.distributed.all_reduce(overlap)
    transfer = None
    if manifest := os.environ.get("AILAB_TRANSFER_MANIFEST"):
        from experiments.decoder_loop.transfer_probes import evaluate
        transfer = evaluate(model, manifest, rank, size)
    if rank == 0:
        total = sum(len(record["offsets"])*4096 for record in records)
        counts = load.cpu().numpy()
        overlap = overlap.cpu().numpy()
        experts = []
        for i,n in enumerate(visits):
            per_visit = counts[i,:n]
            if not (per_visit.sum(axis=1) == total*args.moe_router_topk).all():
                raise ValueError("Router counts do not account for all evaluation tokens")
            record = dict(layer=i, counts=per_visit.tolist())
            if n == 2:
                record.update(overlap=float(overlap[i]/total),
                              independent_expectation=float(np.dot(per_visit[0]/total,per_visit[1]/total)))
            experts.append(record)
        payload = dict(step=step, checkpoint=str(folder), domains=results, router=experts, router_tokens=total)
        payload.update(framework_entry=str(Path(pretrain_gpt.__file__).resolve()),
                       scorer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       hybrid_pattern=getattr(args,"hybrid_layer_pattern",None))
        if transfer is not None:
            payload["transfer"] = transfer
        out = Path(os.environ["PROBE_OUTPUT"])
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2)+"\n")
        tmp.replace(out)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
