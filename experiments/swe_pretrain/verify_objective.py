"""Reference checks on the actual conjugate, MTP and boundary masks."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from auxiliary import Horizon
from models import weighted_ce
from objective import conjugate_map, valid_categories


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tokenizer", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.device != "cpu":
        import torch_npu
    torch.manual_seed(11)
    d = a.device
    dtype = torch.float32 if d == "cpu" else torch.bfloat16
    ids = torch.tensor([1, 8, 11, 2, 1, 4, 9, 10], device=d)
    tgt = torch.tensor([8, 11, 2, 1, 4, 9, 10, 15], device=d)
    cat = valid_categories(ids, tgt, torch.tensor([0, 7, 6, 6, 2, 6, 5, 7], device=d))
    assert cat.tolist() == [0, 7, 9, 9, 2, 6, 5, 9]
    phi = conjugate_map(a.tokenizer / "tokenizer.model")
    n = sum(i >= 0 for i in phi)
    assert n > 0 and all(phi[i] < 0 for i in (1, 2, 3, 335, 336, 337, 338, 339, 340))
    h = torch.randn(8, 16, device=d, dtype=dtype, requires_grad=True)
    head = torch.randn(31, 16, device=d, dtype=dtype, requires_grad=True)
    emb = torch.randn(31, 16, device=d, dtype=dtype, requires_grad=True)
    w = torch.tensor([0.04, 0.9, 0, 0, 0.2, 1.0, 0.5, 0], device=d)
    alt = torch.tensor([7, -1, -1, -1, 9, -1, 3, -1], device=d)
    num = weighted_ce(h, head, tgt, w, 3, alt, 0.10)
    logits = F.linear(h, head).float()
    logp = logits.log_softmax(-1)
    gold = -logp.gather(1, tgt[:, None]).flatten()
    second = -logp.gather(1, alt.clamp_min(0)[:, None]).flatten()
    independent = (torch.where(alt >= 0, 0.90 * gold + 0.10 * second, gold) * w).sum()
    g1 = torch.autograd.grad(num, (h, head), retain_graph=True)
    g2 = torch.autograd.grad(independent, (h, head))
    rel = lambda x, y: float(
        ((x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-12)).detach()
    )
    diff = max(rel(x, y) for x, y in zip(g1, g2))
    tol = 1e-5 if d == "cpu" else 0.015
    assert diff < tol and abs(float((num - independent).detach())) < 0.001
    delta = {}
    for offset in (2, 3):
        module = Horizon(16, offset, torch.Generator().manual_seed(5)).to(device=d, dtype=dtype)
        value, den = module(h, tgt, cat, emb, head)
        manual_weight = 0.0
        for start in range(len(h) - offset + 1):
            labels = cat[start : start + offset].tolist()
            if 9 not in labels:
                manual_weight += 1.0 if labels[-1] in (6, 7) else 0.5 if labels[-1] == 5 else 0.0
        assert float(den) == manual_weight
        value.backward()
        assert head.grad is None and emb.grad is None and torch.isfinite(h.grad).all()
        assert h.grad[2:4].abs().sum().item() == 0 and all(
            g.grad is not None for g in module.parameters()
        )
        h.grad = None
        delta[offset] = float(den)
    result = dict(
        device=d,
        conjugate_ids=n,
        loss_error=abs(float(num.detach() - independent.detach())),
        gradient_relative_l2=diff,
        mtp_weights=delta,
        detached_head_embedding=True,
    )
    a.out.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
