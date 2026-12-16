"""Forward and six input gradients of local/far/sink merge across two documents and lag 1024."""

import argparse
import json
from pathlib import Path
import torch
from models import reference
from split_attention import split_attention


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--tokens", type=int, default=1221)
    a = p.parse_args()
    if a.device != "cpu":
        import torch_npu
    torch.manual_seed(714)
    n = a.tokens
    cu = torch.tensor([0, 71, n], dtype=torch.int32)
    ix = torch.arange(n)
    si = (ix >= 71).long()
    starts, ends = cu[si], cu[si + 1]
    base = [
        torch.randn(*s) for s in ((n, 8, 64), (n, 2, 64), (n, 2, 64), (n, 8, 16), (1024, 16), (n, 8))
    ]
    base[-2] *= 0.13
    weight = torch.randn(n, 8, 64)
    out = {}
    for sliding in (True, False):
        cpu = [x.detach().clone().requires_grad_() for x in base]
        ref = reference().inkling_attn_chunked_ref(*cpu, starts, sliding, 1024, 1024)
        ((ref * weight).sum()).backward()
        dtype = torch.float32 if a.device == "cpu" else torch.bfloat16
        tensors = [x.detach().to(a.device, dtype).requires_grad_() for x in base]
        y = split_attention(*tensors, starts.to(a.device), ends.to(a.device), sliding, 1024, 1024)
        (y.float() * weight.to(a.device)).sum().backward()

        def rel(x, y):
            return (
                (x.detach().float().cpu() - y.detach().float()).norm() / y.detach().float().norm()
            ).item()

        errs = [rel(v.grad, w.grad) for v, w in zip(tensors, cpu)]
        out[str(sliding)] = dict(output=rel(y, ref), grad_l2=errs)
        assert max([out[str(sliding)]["output"]] + errs) < (0.00005 if a.device == "cpu" else 0.025), out
    a.out.write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    main()
