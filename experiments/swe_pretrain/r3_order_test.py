"""CPU preflight before scheduling the two permutations."""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from models import backbone, initialize
from r3_order import pair, base, read, check
from r3_recipe import ablation


def main(root):
    base.root = root
    base.a = SimpleNamespace(data_format="packed")
    base.cache = Path("/cache/swe22_r2")
    base.results = folder = root / "results/swe_pretrain/r3"
    base.saves = root / "checkpoints/swe22/r3"
    jobs = pair(read(folder / "queue.json")["jobs"])
    dest = folder / "order_cfcs"
    dest.mkdir(exist_ok=True)
    os.environ.update(SWE_R3="1", SWE_TIE="0", SWE_MTP="0", SWE_ARM="d2", SWE_LOSS="swarm")
    models, reports = [], []
    for j in jobs:
        tr = j["trial"]
        plan = base.run_arm(**j, preview=True)
        os.environ.update(SWE_D2_PATTERN=tr["pattern"], SWE_PAIRED_PREFIX=json.dumps(j["limit"]))
        settings = ablation(SimpleNamespace(optimizer=tr["optimizer"], lr_decay_style="cosine",
                             untie_embeddings_and_output_weights=True, lr_warmup_fraction=.02,
                             muon_legacy_matched_adamw_rms=.2))
        torch.manual_seed(j["seed"])
        m = backbone("d2")
        initialize(m, j["seed"])
        models.append(m)
        assert "".join(layer.kind for layer in m.layers) == settings["pattern"] == tr["pattern"]
        assert not settings["mtp"] and not settings["tied"]
        assert plan["paired_prefix"] == j["limit"]
        reports.append(dict(pattern=tr["pattern"], numel=sum(p.numel() for p in m.layers.parameters()),
                            recipe=settings, command=plan["command"]))
    a, b = models
    for name, w in a.state_dict().items():
        parts = name.split(".")
        if parts[0] == "layers":
            parts[1] = str(b.init_order[int(parts[1])])
        assert torch.equal(w, b.state_dict()[".".join(parts)]), name
    ids = torch.arange(23)
    cu = torch.tensor([0, 7, 23], dtype=torch.int32)
    outputs = []
    for m in models:
        y = m.hidden(ids, cu, False)
        outputs.append(y.detach())
        assert torch.isfinite(y).all()
        y[:, :7].mean().backward()
        assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in m.layers.parameters())
    delta = (outputs[1] - outputs[0]).norm() / outputs[0].norm()
    check(delta > 0 and reports[0]["command"] == reports[1]["command"], "Order probe mismatch")
    report = dict(passed=True, arms=reports, weights_matched=True, hidden_rel_l2=float(delta))
    base.dump(dest / "cpu.json", report)
    print(report)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
