"""Independent published transformers logits vs. scoring implementation, crossing lag 1024."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from models import backbone


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("dev", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.device != "cpu":
        import torch_npu
    sys.path.insert(0, str(a.model.resolve()))
    import modeling_swe_pretrain as hf

    ref, _ = hf.load(str(a.model), "cpu")
    config = json.loads((a.model / "config.json").read_text())
    ours = backbone("inkling", published_config=config)
    ours.load_state_dict(load_file(str(a.model / "model.safetensors")))
    ours.to(a.device).eval()
    raw = np.memmap(a.dev / "ids.u16", mode="r", dtype="<u2")
    ids = torch.from_numpy(raw[:1111].astype("int64"))
    ids[33] = config["eos_id"]
    ref_logits = ref(input_ids=ids[None]).logits[0]
    test = ids.to(a.device)
    ends = np.flatnonzero(ids[:-1].numpy() == config["eos_id"]) + 1
    cu = torch.tensor([0, *ends, len(ids)], dtype=torch.int32, device=a.device)
    h = ours.hidden(test, cu)
    logits = F.linear(h, ours.lm_head.weight.to(h.dtype)).float().cpu()
    wide = ref_logits - logits
    l2 = (wide.norm() / ref_logits.norm()).item()
    rce = F.cross_entropy(ref_logits[:-1], ids[1:]).item()
    tce = F.cross_entropy(logits[:-1], ids[1:]).item()
    result = dict(
        device=a.device,
        tokens=len(ids),
        logits_l2=l2,
        max_abs=wide.abs().max().item(),
        ce_fp32_reference=rce,
        ce_port=tce,
    )
    assert l2 < (0.0001 if a.device == "cpu" else 0.035) and abs(tce - rce) < 0.035, result
    a.out.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
