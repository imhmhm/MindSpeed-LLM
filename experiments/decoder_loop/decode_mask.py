"""Check one cached query against unmasked FP32 attention over its full prefix."""
import json
import os
from pathlib import Path

import torch
import torch_npu

torch.manual_seed(3668)
q, k, v = [torch.randn(n, 1, 16, 128).bfloat16().npu() for n in (1,65,65)]
score = torch.einsum('qbhd,kbhd->bhqk', q.float(), k.float())/128**0.5
ref = torch.einsum('bhqk,kbhd->qbhd', score.softmax(-1), v.float()).flatten(-2)
mask = torch.ones(2048, 2048, device="npu", dtype=torch.bool).triu(1)
rows = {}
for name,m,nt in [('compressed_left_up',mask,0),('none',None,0),('full_prefix',None,65536)]:
    y = torch_npu.npu_fusion_attention(q.flatten(-2), k.flatten(-2), v.flatten(-2),16, "SBH",
        atten_mask=m,scale=128**-0.5,pre_tockens=1048576,next_tockens=nt,sparse_mode=(2 if m is not None else 0))[0]
    rows[name] = float((y.float()-ref).norm()/ref.norm())
Path(os.environ["MASK_RESULT"]).write_text(json.dumps(rows, indent=2)+"\n")
