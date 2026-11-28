"""Score a frozen multiple-choice and counterfactual recall panel on an EP group."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def choice_metrics(scores, gold):
    scores = np.asarray(scores, dtype=np.float64).reshape(-1, 4)
    gold = np.asarray(gold).flatten()
    if len(scores) != len(gold) or not np.isfinite(scores).all():
        raise ValueError("Invalid choice score")
    positive = scores[np.arange(len(gold)), gold]
    negative = np.where(np.eye(4, dtype=bool)[gold], -np.inf, scores).max(-1)
    # Give tied maxima fractional credit and publish every score for paired analysis.
    wins = (scores == scores.max(axis=-1, keepdims=True))
    credit = wins[np.arange(len(gold)), gold] / wins.sum(axis=1)
    return dict(n=len(gold), accuracy=float(credit.mean()), mean_margin=float((positive-negative).mean()),
                credit=credit.tolist(), gold=gold.tolist(), scores=scores.tolist())


def evaluate(model, manifest_file, rank, size):
    device = next(model.parameters()).device
    path = Path(manifest_file)
    manifest = json.loads(path.read_text())
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        arrays = {name:data[name] for name in manifest["sha256"]}
    for name, array in arrays.items():
        if hashlib.sha256(array.tobytes()).hexdigest() != manifest["sha256"][name]:
            raise ValueError(f"Changed frozen inputs for {name}")
    if arrays["natural"].shape != (4,32,4,145) or arrays["recall"].shape != (32,4,2,4096) or 32 % size:
        raise ValueError("Unexpected evaluation panel dimensions")

    def gather(value):
        value = value.contiguous()
        received = [torch.empty_like(value) for _ in range(size)]
        torch.distributed.all_gather(received, value)
        return torch.stack(received).cpu().numpy()

    natural, recall = {}, {}
    pos = torch.arange(144, device=device).expand(4, -1).contiguous()
    for d, domain in enumerate(manifest["domains"]):
        scores = []
        for start in range(0,32,size):
            item = torch.tensor(arrays["natural"][d,start+rank].astype("int64"), device=device)
            logits = model(item[:,:-1].contiguous(), pos, None)
            tail = logits[:,-16:,:].float().log_softmax(dim=-1)
            values = tail.gather(2, item[:,-16:,None]).mean(dim=1).squeeze(-1)
            scores.extend(gather(values))
            del logits, tail
        natural[domain] = choice_metrics(scores, arrays["natural_gold"][d])

    pos = torch.arange(4096, device=device)[None]
    candidates = torch.tensor(arrays["candidate"].astype("int64"), device=device)
    for j, distance in enumerate(manifest["distances"]):
        scores = np.empty((32,2,4), dtype="float32")
        for start in range(0,32,size):
            for version in (0,1):
                item = torch.tensor(arrays["recall"][start+rank,j,version].astype("int64"), device=device)[None]
                logits = model(item, pos, None)
                values = logits[0,-1].index_select(0,candidates).float()
                scores[start:start+size,version] = gather(values)
                del logits
        gold = arrays["recall_gold"]
        item = choice_metrics(scores, gold)
        a,b = gold.T
        ix = np.arange(32)
        preference_a = scores[ix,0,a] - scores[ix,0,b]
        preference_b = scores[ix,1,a] - scores[ix,1,b]
        item["both_versions_prefer_assigned_over_swapped"] = float(((preference_a>0)&(preference_b<0)).mean())
        item["mean_corrected_logit_change"] = float((preference_a-preference_b).mean())
        recall[str(distance)] = item
    return dict(manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                scorer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                continuation=natural, recall=recall)
