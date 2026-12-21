"""Score Flash Dev from a local Megatron checkpoint, once per eligible target."""

import argparse
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu

from models import backbone, BOS, EOS, COPY


@torch.inference_mode()
def score_document(model, ids, categories, context, plan, device, bos=1, eos=2, closing_logodds=None):
    bits = 0.0
    count = 0
    if closing_logodds is not None:
        # The native Dev audit found exactly one 2011 ("}}") + LF + closing-control
        # triplet per call. Its last byte belongs to the wrapper, spanning the arg boundary.
        closers = np.flatnonzero(
            (ids[:-2] == 2011) & (ids[1:-1] == 7) & (ids[2:] == 336) & (categories[:-2] == 5)
        )
    # The AILab model reads BOS at each window, as in its training stream.
    for lo, hi, start, prepend in plan(len(ids), context - int(bos is not None), bos, int(ids[0])):
        start = max(start, lo + 1 - int(prepend))
        if closing_logodds is None:
            targets = np.flatnonzero(np.isin(categories[start:hi], (6, 7))) + start
        else:
            targets = closers[(start <= closers) & (closers < hi)]
        if not len(targets):
            continue
        segment = ids[lo:hi].astype(np.int64)
        if prepend:
            segment = np.concatenate(([bos], segment))
        inputs = torch.from_numpy(segment).to(device)
        boundaries = [0, *(np.flatnonzero(segment[:-1] == eos) + 1), len(segment)]
        cu = torch.tensor(boundaries, dtype=torch.int32, device=device)
        h = model.hidden(inputs, cu)
        head = model.lm_head.weight.to(h.dtype)
        for offset in range(0, len(targets), 512):
            ix = targets[offset : offset + 512] - lo + int(prepend)
            ix = torch.from_numpy(ix).to(device)
            logits = F.linear(h[ix - 1], head).float()
            # Use the upstream per-position FP32 expression, sum in FP64 on host.
            bits += ((torch.logsumexp(logits, dim=-1) - logits.gather(1,inputs[ix,None])[:,0]) /
                     math.log(2.0)).cpu().double().sum().item()
            if closing_logodds is not None:
                chosen = logits[:, 2011].clone()
                logits[:, 2011] = -torch.inf
                closing_logodds.extend((chosen - torch.logsumexp(logits, dim=1)).cpu().tolist())
        count += len(targets)
    return bits, count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["inkling", "d2", "published"])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("dev", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--context", type=int, default=32768)
    p.add_argument(
        "--closing", action="store_true", help="Score the native v1 JSON closing piece on Flash Dev."
    )
    a = p.parse_args()
    if a.closing and a.arm == "published":
        p.error("The closing-piece signature belongs to the local AILab tokenizer")
    sys.path.insert(0, os.environ["SWE_UPSTREAM"])
    from swe_pretrain.bpb import plan

    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    device = torch.device("npu", rank)
    if a.arm == "published":
        from safetensors.torch import load_file

        config = json.loads((a.checkpoint / "config.json").read_text())
        model = backbone("inkling", published_config=config)
        state = load_file(str(a.checkpoint / "model.safetensors"))
        model.load_state_dict(state)
        bos, eos = None, config["eos_id"]
        # The original keeps norm and bias parameters float32, BF16 for matmuls.
        model.to(device=device).eval()
    else:
        state = torch.load(a.checkpoint, weights_only=False, map_location="cpu")
        settings = json.loads((a.checkpoint.parents[2] / "recipe.json").read_text()).get("ablation", {})
        if a.arm == "d2":
            os.environ["SWE_D2_PATTERN"] = settings.get("pattern", "ccfscfcscfcs")
        model = backbone(a.arm)
        if settings.get("tied"):
            from r3_recipe import share
            share(model, settings["input_scale"])
        model.load_state_dict(
            {
                k.removeprefix("backbone."): v
                for k, v in state["model"].items()
                if k.startswith("backbone.")
            }
        )
        bos, eos = (None if COPY else BOS), EOS
        model.to(device=device, dtype=torch.bfloat16).eval()
    del state
    meta = json.loads((a.dev / "ready.json").read_text())
    if a.arm != "published":
        if meta.get("kind","ailab") != ("copy" if COPY else "ailab"):
            raise ValueError("Wrong Dev tokenizer")
        recipe = json.loads((a.checkpoint.parents[2] / "recipe.json").read_text())
        if recipe["arm"] != a.arm or recipe["train"]["tokenizer_sha256"] != meta["tokenizer_sha256"]:
            raise ValueError("Wrong model or tokenizer for this checkpoint")
    docs = [json.loads(s) for s in (a.dev / "docs.jsonl").read_text().splitlines()]
    ids = np.memmap(a.dev / "ids.u16", dtype="<u2", mode="r")
    cats = np.memmap(a.dev / "cats.u8", dtype="u1", mode="r")
    # Balance by token count so a few 100K+ trajectories do not delay the final rank.
    queues = [[] for _ in range(dist.get_world_size())]
    loads = [0] * dist.get_world_size()
    for row in sorted(docs, key=lambda v: -v[3]):
        j = loads.index(min(loads))
        queues[j].append(row)
        loads[j] += row[3]
    rows = []
    for uid, repo, lo, n, nbytes in queues[dist.get_rank()]:
        closing = [] if a.closing else None
        bits, count = score_document(
            model, ids[lo : lo + n], cats[lo : lo + n], a.context, plan, device, bos, eos, closing
        )
        rows.append(dict(id=uid, repo=repo, bits=bits, tokens=count, argument_bytes=nbytes))
        if a.closing:
            rows[-1]["closing_logodds"] = closing
        if rank == 0 and len(rows) % 10 == 0:
            print(f"Scored {len(rows)}/{len(queues[0])} sessions on rank 0", flush=True)
    a.out.mkdir(exist_ok=True, parents=True)
    shard = a.out / f"rank_{rank}.json"
    shard.write_text(json.dumps(rows))
    dist.barrier()
    if rank == 0:
        rows = [
            r
            for i in range(dist.get_world_size())
            for r in json.loads((a.out / f"rank_{i}.json").read_text())
        ]
        nbytes = sum(r["argument_bytes"] for r in rows)
        ntok = sum(r["tokens"] for r in rows)
        assert len({r["id"] for r in rows}) == len(docs) == meta["docs"] == 495
        assert nbytes == meta["args_bytes"] == 6968299
        result = dict(
            arm=a.arm,
            checkpoint=str(a.checkpoint),
            N=len(rows),
            argument_bytes=nbytes,
            context=a.context,
            evaluation_view=meta.get("view","legacy"),
            tokenizer_sha256=meta["tokenizer_sha256"],
        )
        if a.closing:
            odds = np.array([v for r in rows for v in r["closing_logodds"]])
            assert len(odds) == ntok == 16386 and np.isfinite(odds).all()
            result.update(
                closing_id=2011,
                calls=ntok,
                median_log_odds_nats=float(np.median(odds)),
                mean_log_odds_nats=float(odds.mean()),
                mean_target_nll_nats=sum(r["bits"] for r in rows) * math.log(2.0) / ntok,
            )
        else:
            # BOS/EOS have zero argument weight.
            assert ntok == sum(meta["body_categories"][6:8])
            result.update(argument_tokens=ntok, agentic_bpb=sum(r["bits"] for r in rows) / nbytes)
            assert math.isfinite(result["agentic_bpb"])
        (a.out / "summary.json").write_text(json.dumps(result, indent=2))
        print(result, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
