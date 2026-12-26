"""Probe causal masking, packed-document isolation and stateless logits with trained weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models import checkpoint_backbone


@torch.inference_mode()
def check(arm, checkpoint, dev, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    recipe = json.loads((Path(checkpoint).parents[2] / "recipe.json").read_text())
    if recipe["arm"] != arm:
        raise ValueError("Incorrect checkpoint arm")
    model = checkpoint_backbone(state, recipe)
    del state
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    model.to(device=device, dtype=dtype).eval()
    raw = np.memmap(dev / "ids.u16", mode="r", dtype="<u2")
    ids = torch.tensor(raw[20:1320].astype("int64"), device=device)
    boundary, cut = 90, 1160
    ids[0] = ids[boundary] = 1
    ids[boundary - 1] = ids[-1] = 2
    cu = torch.tensor([0, boundary, len(ids)], device=device, dtype=torch.int32)
    probe = torch.tensor([64, 89, 90, 91, 346, 1114, cut - 1, cut + 5, len(ids) - 1], device=device)

    def logits(x):
        h = model.hidden(x, cu)
        return F.linear(h[probe], model.lm_head.weight.to(h.dtype)).float()

    baseline = logits(ids)
    replacement = ids.clone()
    replacement[cut:-1] = 45
    future = (logits(replacement) - baseline).abs()
    replacement = ids.clone()
    replacement[1 : boundary - 1] = 45
    previous = (logits(replacement) - baseline).abs()
    metrics = dict(
        arm=arm,
        device=str(device),
        checkpoint=str(checkpoint),
        tokens=len(ids),
        first_doc_tokens=boundary,
        affected_future_max=future[probe >= cut].max().item(),
        affected_previous_max=previous[probe < boundary - 1].max().item(),
        causal_max_abs=future[probe < cut].max().item(),
        cross_document_max_abs=previous[probe >= boundary].max().item(),
        repeat_max_abs=(logits(ids) - baseline).abs().max().item(),
    )
    assert min(metrics["affected_future_max"], metrics["affected_previous_max"]) > 0.01, metrics
    assert (
        max(metrics[k] for k in ("causal_max_abs", "cross_document_max_abs", "repeat_max_abs")) <= 1e-3
    ), metrics
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("d2", "inkling"))
    p.add_argument("checkpoint", type=Path)
    p.add_argument("dev", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if args.device != "cpu":
        import torch_npu
    result = check(args.arm, args.checkpoint, args.dev, torch.device(args.device))
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
