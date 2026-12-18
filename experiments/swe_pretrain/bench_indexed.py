from pathlib import Path
import os, json, time, argparse
import numpy as np
from indexed_swe import make_datasets, ordered_plan
from packed import Packed
import torch

parser = argparse.ArgumentParser(
    description="Benchmark CPU row fetches on warm cache, without NPU training."
)
parser.add_argument("cache", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
os.environ["SWE_TOKENIZER"] = "ailab"
c = args.cache
d = c / "ml_data__ailab_swe_r2"
f = d / "swe_pretrain_21mix_indexed"
t = c / "hf_model/ailab_swe_r2"
a = Packed(d / "swe_pretrain_21mix", 32768, t, "prefix_2b.json", 8)
b, _ = make_datasets(f, t, 32768, 8, "prefix_2b.json")
times = {"packed": [], "indexed": []}
for j in range(1020):
    idx = 8 * j
    pair = [("packed", a), ("indexed", b)]
    if j % 2:
        pair.reverse()
    inputs = []
    for name, reader in pair:
        tick = time.perf_counter_ns()
        out = reader[idx]
        if j >= 20:
            times[name].append((time.perf_counter_ns() - tick) / 1e6)
        inputs.append(out)
    assert all(torch.equal(inputs[0][key], inputs[1][key]) for key in ("ids", "targets", "cats"))
result = {
    name: dict(mean_ms=float(np.mean(v)), p50_ms=float(np.median(v)), p95_ms=float(np.percentile(v, 95)))
    for name, v in times.items()
}
result.update(
    rows=1000,
    warmup=20,
    seq=32768,
    rank=0,
    DP=8,
    measurement="CPU Dataset.__getitem__ only, warm /cache, alternating order; no accelerator training",
)
args.output.write_text(json.dumps(result, indent=2))
print(result, flush=True)
