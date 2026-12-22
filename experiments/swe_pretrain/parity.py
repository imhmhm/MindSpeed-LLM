import argparse
import json
from pathlib import Path
import torch
import torch_npu
from models import backbone, initialize, weighted_ce, gqa, VOCAB
from objective import role_weights


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-9))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--tied", action="store_true")
    p.add_argument("--d2-only", action="store_true")
    args = p.parse_args()
    torch.manual_seed(3668)
    ids = torch.randint(VOCAB, (319,))
    targets = torch.randint(VOCAB, (319,))
    cu = torch.tensor([0, 43, 319], dtype=torch.int32)
    w = torch.tensor(role_weights(0.84))[torch.arange(len(ids)) % 10]
    rows = {}
    for name in (("d2",) if args.d2_only else ("inkling", "d2")):
        cpu = backbone(name, optimized=False)
        initialize(cpu, 3668)
        model = backbone(name)
        if args.tied:
            from r3_recipe import share, scale_for
            for obj in (cpu, model):
                share(obj, scale_for(name))
        model.load_state_dict(cpu.state_dict())
        model = model.npu().bfloat16()
        with torch.enable_grad():
            h = cpu.hidden(ids, cu, use_fast_kernels=False)
            a = (
                torch.nn.functional.cross_entropy(cpu.lm_head(h), targets, reduction="none") * w
            ).sum() / w.sum()
            a.backward()
            hn = model.hidden(ids.npu(), cu.npu())
            b = (
                weighted_ce(
                    hn.to(model.lm_head.weight.dtype),
                    model.lm_head.weight,
                    targets.npu(),
                    w.npu(),
                    tile=113,
                )
                / w.sum().npu()
            )
            b.backward()
        grad = {
            k: rel(v.grad.cpu(), dict(cpu.named_parameters())[k].grad)
            for k, v in model.named_parameters()
            if v.grad is not None
        }
        sqerr = sum(
            (v.grad.cpu().float() - dict(cpu.named_parameters())[k].grad).square().sum().item()
            for k, v in model.named_parameters()
            if v.grad is not None
        )
        norm = sum(v.grad.square().sum().item() for v in cpu.parameters() if v.grad is not None)
        drift = rel(hn.detach().cpu(), h.detach())
        gradient = (sqerr / norm) ** 0.5
        rows[name] = dict(
            model_code=getattr(cpu, "model_code", name),
            non_embedding=sum(p.numel() for p in model.parameters()) - (1 if args.tied else 2) * VOCAB * 512,
            hidden_l2=drift,
            weighted_ce_cpu=float(a),
            weighted_ce_npu=float(b),
            gradient_l2=gradient,
            gradient_by_parameter=grad,
        )
        print(name, drift, gradient, float(a), float(b), flush=True)
        assert drift < 0.02 and gradient < 0.03 and abs(float(a) - float(b)) < 0.02, (
            name,
            drift,
            gradient,
        )
        del model, cpu
    args.out.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
