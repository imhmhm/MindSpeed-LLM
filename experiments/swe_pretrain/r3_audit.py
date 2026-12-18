"""Test the actual Megatron routing, tied gradients and native optimizer state."""

import argparse
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
import megatron.training
from megatron.core.optimizer import _get_param_groups
from megatron.core.optimizer.muon import Muon

from models import backbone, initialize, VOCAB
from r3_recipe import share, scale_for, matrix_names, muon_route
from auxiliary import Horizon


class Model(nn.Module):
    def __init__(self, arm, tied, mtp):
        super().__init__()
        self.backbone = backbone(arm, optimized=False)
        initialize(self.backbone, 3668)
        if tied:
            share(self.backbone, scale_for(arm))
        if mtp:
            gen = torch.Generator().manual_seed(6698)
            self.horizons = nn.ModuleList(Horizon(512, k, gen) for k in (2, 3))
        self.allowed = matrix_names(self.backbone)

    def use_muon_for_parameter(self, name, p):
        return muon_route(self.allowed, name, p)


def groups(model):
    wrapped = nn.Module()
    wrapped.module = model
    wrapped.ddp_config = SimpleNamespace(use_custom_fsdp=False)
    result = _get_param_groups([wrapped], None, None, 1.0, 3e-4, 3e-5, None, None, 0.2, use_muon=True)
    names = {id(p): name for name, p in model.named_parameters()}
    mapped = {"muon": [], "adamw": []}
    numel = {"muon": 0, "adamw": 0}
    seen = set()
    for group in result:
        route = "muon" if group.get("use_muon", False) else "adamw"
        for p in group["params"]:
            name = names[id(p)]
            assert id(p) not in seen
            seen.add(id(p))
            mapped[route].append(name)
            numel[route] += p.numel()
    assert seen == set(names) and set(mapped["muon"]) == model.allowed
    assert all(n.startswith("backbone.layers.") and n.endswith(".weight") for n in mapped["muon"])
    assert "backbone.lm_head.weight" in mapped["adamw"]
    return dict(names=mapped, numel=numel)


def tied_grad(arm):
    g = scale_for(arm)
    x = nn.Module()
    x.embed = nn.Embedding(17, 512)
    x.lm_head = nn.Linear(512, 17, bias=False)
    share(x, g)
    x = x.to(dtype=torch.float64)
    assert x.embed.weight is x.lm_head.weight and len(list(x.parameters())) == 1
    ids = torch.tensor([9, 11, 9, 5])
    act = torch.randn(4, 512, dtype=torch.float64)
    pred = torch.randn(4, 17, dtype=torch.float64)
    loss = (x.embed(ids) * act).sum() + (x.lm_head(act) * pred).sum()
    loss.backward()
    expected = (pred.T @ act) + torch.zeros_like(x.embed.weight).index_add_(0, ids, g * act)
    torch.testing.assert_close(x.embed.weight.grad, expected)
    return (x.embed.weight.grad - expected).abs().max().item()


def optimizer_check(device):
    # Compare an actual native BF16 NS step on both matrix orientations,
    # the Adam fallback against its implementation formula, and state round-trip.
    gen = torch.Generator().manual_seed(1412)
    weights = [
        torch.randn(shape, generator=gen) * 0.02 for shape in ((128, 512), (512, 680), (31, 512), (512,))
    ]

    def create(dest):
        ps = [nn.Parameter(w.clone().to(dest)) for w in weights]
        opt = Muon(
            [{"params": ps[:2], "use_muon": True}, {"params": ps[2:]}],
            lr=0.0006,
            weight_decay=0.1,
            matched_adamw_rms=0.2,
            nesterov=True,
            ns_steps=5,
        )
        return ps, opt

    ps, opt = create(device)
    ref, ropt = create("cpu")
    fp32 = [w.clone() for w in weights[:2]]
    momenta = [torch.zeros_like(w) for w in weights[:2]]
    means = [torch.zeros_like(w) for w in weights[2:]]
    seconds = [torch.zeros_like(w) for w in weights[2:]]
    adam = [w.clone() for w in weights[2:]]
    for step in range(1, 5):
        for i, (p, q) in enumerate(zip(ps, ref)):
            grad = torch.randn(q.shape, generator=gen)
            p.grad = grad.to(device)
            q.grad = grad
            if i < 2:
                momenta[i].mul_(0.95).add_(grad)
                direction = grad + 0.95 * momenta[i]
                transpose = direction.shape[0] > direction.shape[1]
                x = direction.T if transpose else direction
                x = x / (torch.linalg.vector_norm(x) + 1e-7)
                for _ in range(5):
                    a = x @ x.T
                    x = 3.4445 * x + (-4.775 * a + 2.0315 * (a @ a)) @ x
                fp32[i].mul_(1 - 0.0006 * 0.1).add_(
                    x.T if transpose else x, alpha=-0.0006 * 0.2 * max(grad.shape) ** 0.5
                )
            else:
                j = i - 2
                means[j] = 0.9 * means[j] + 0.1 * grad
                seconds[j] = 0.95 * seconds[j] + 0.05 * grad.square()
                adam[j].mul_(1 - 0.0006 * 0.1).addcdiv_(
                    means[j],
                    seconds[j].sqrt() + 1e-8,
                    value=-0.0006 * (1 - 0.95**step) ** 0.5 / (1 - 0.9**step),
                )
        opt.step()
        ropt.step()
        if step == 2:
            saved = copy.deepcopy(opt.state_dict())
            old = ps
            ps, opt = create(device)
            for p, q in zip(ps, old):
                p.data.copy_(q.data)
            opt.load_state_dict(saved)
    for p, expected in zip(ps[2:], adam):
        torch.testing.assert_close(p.detach().cpu(), expected, atol=1e-6, rtol=1e-5)
    errors = [
        float((p.detach().cpu() - q.detach()).norm() / (q.detach() - w).norm())
        for p, q, w in zip(ps, ref, weights)
    ]
    assert max(errors[:2]) < 0.03 and max(errors[2:]) < 0.001, errors
    error32 = [float((p.detach().cpu() - q).norm() / (q - w).norm()) for p, q, w in zip(ps, fp32, weights)]
    assert max(error32) < 0.03, error32
    assert opt.param_groups[1]["step"] == 4
    return dict(device=device, steps=4, resumed_at=2, relative_update_error=errors, versus_fp32=error32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if args.device != "cpu":
        import torch_npu
    torch.manual_seed(3668)
    report = dict(tokenizer=os.environ["SWE_TOKENIZER"], optimizer=optimizer_check(args.device))
    for arm in ("d2", "inkling"):
        rows = {}
        for name, tied, mtp in (("base", False, True), ("tied", True, True), ("nomtp", False, False)):
            m = Model(arm, tied, mtp)
            rows[name] = groups(m)
            if tied:
                assert "backbone.embed.weight" not in rows[name]["names"]["adamw"]
                assert len([p for p in m.parameters() if p.shape == (VOCAB, 512)]) == 1
                m.load_state_dict(m.state_dict(), strict=True)
                if args.device != "cpu":
                    m.to(device=args.device, dtype=torch.bfloat16)
                    assert m.backbone.embed.weight is m.backbone.lm_head.weight
            else:
                assert "backbone.embed.weight" in rows[name]["names"]["adamw"]
            del m
        n = lambda name: sum(rows[name]["numel"].values())
        assert n("base") - n("tied") == VOCAB * 512 and n("base") - n("nomtp") == 3147776
        report[arm] = dict(variants=rows, input_gain=scale_for(arm), grad_max_error=tied_grad(arm))
        print(arm, {k: v["numel"] for k, v in rows.items()}, flush=True)
    report["passed"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
