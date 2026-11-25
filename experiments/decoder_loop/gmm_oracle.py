"""Check the BF16 expert matmuls and both derivatives against per-expert FP32."""
import json
import os
from pathlib import Path

import torch
import torch_npu
from mindspeed.ops.gmm import npu_gmm


def run(counts, input_dim, output_dim):
    def sample(shape):
        return torch.randn(shape, device="cpu").bfloat16()
    x = sample((sum(counts), input_dim))
    w = sample((len(counts), input_dim, output_dim))
    dy = sample((sum(counts), output_dim))
    a = x.float().requires_grad_()
    b = w.float().requires_grad_()
    expected = torch.cat([t @ v for t, v in zip(a.split(counts), b)])
    reference = [expected, *torch.autograd.grad(expected, (a, b), dy.float())]
    a = x.npu().requires_grad_()
    b = w.npu().requires_grad_()
    out = npu_gmm(a, b, group_list=torch.tensor(counts, dtype=torch.long, device="npu").cumsum(0))
    measured = [out, *torch.autograd.grad(out, (a, b), dy.npu())]
    metrics = {}
    for key, actual, ref in zip(("output", "dx", "dw"), measured, reference):
        diff = actual.detach().cpu().float() - ref.detach()
        rel = float(diff.norm()/ref.norm())
        peak = float(diff.abs().max()/ref.square().mean().sqrt())
        if not (rel <= 0.01 and peak <= 0.1):
            raise ValueError(f"{key} errors {rel}, {peak}")
        metrics[key] = [rel, peak]
    return dict(counts=counts, dims=[input_dim, output_dim], rel_l2_and_peak_over_rms=metrics)


torch.manual_seed(3668)
rows = [run([65, 0, 127, 64], k, n) for k,n in [(1024,4096),(2048,1024),(1024,3584),(1792,1024)]]
Path(os.environ["GMM_RESULT"]).write_text(json.dumps(rows, indent=2)+"\n")
