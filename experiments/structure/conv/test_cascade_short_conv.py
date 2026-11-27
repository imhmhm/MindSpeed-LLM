# CascadeShortConv (k4∘k4) 精度测试套件 —— 级联结构变体臂的准入判据。
#
# 对照物有两层：
#   1) 合成等价：把 w1,w2 多项式合成单核 wf（compose_k4k4），喂给
#      GatedShortConv(k=7) —— 级联必须与其一致（fp32 ~1e-5；两级 k4 与
#      一级 k7 的求和次序不同，允许舍入级差异，不是逐位）。
#   2) HF `Lfm2ShortConv`(k=7, conv.weight=wf)：同上单核路径的官方语义。
# decode 语义（两级 state）用不变量验证：chunk-invariance / stateful-chunk
# / causality，与单核套件同口径。
#
# 用法：
#   python experiments/structure/conv/test_cascade_short_conv.py              # CPU
#   python experiments/structure/conv/test_cascade_short_conv.py --device npu:0
# 退出码 0 = 全部通过。
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.structure.conv.cascade_short_conv import (  # noqa: E402
    CascadeShortConv, compose_k4k4,
)
from experiments.structure.conv.gated_short_conv import GatedShortConv  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def make_triple(H, seed, device, dtype):
    """(cascade, single-k7 with composed kernel, HF k7 with same kernel)."""
    from transformers import Lfm2Config
    from transformers.models.lfm2.modeling_lfm2 import Lfm2ShortConv

    torch.manual_seed(seed)
    cas = CascadeShortConv(H, bias=False).to(device=device, dtype=dtype)
    single = GatedShortConv(H, kernel_size=7, bias=False).to(device=device, dtype=dtype)
    cfg = Lfm2Config(hidden_size=H, conv_L_cache=7, conv_bias=False)
    ref = Lfm2ShortConv(cfg, layer_idx=0).to(device=device, dtype=dtype)
    with torch.no_grad():
        wf = compose_k4k4(cas.conv1.weight, cas.conv2.weight)
        single.conv.weight.copy_(wf)
        ref.conv.weight.copy_(wf)
        single.in_proj.weight.copy_(cas.in_proj.weight)
        single.out_proj.weight.copy_(cas.out_proj.weight)
        ref.in_proj.weight.copy_(cas.in_proj.weight)
        ref.out_proj.weight.copy_(cas.out_proj.weight)
    cas.eval(), single.eval(), ref.eval()
    return cas, single, ref


def t1_compose_parity(device, dtype, tol, tag, vs_hf=False):
    """cascade vs composed single k7 (ours, and optionally HF), shape grid."""
    label = "vs HF k7(composed)" if vs_hf else "vs single k7 (composed wf)"
    print(f"[T1] {label} — {tag}")
    worst_s = worst_r = 0.0
    for H in (64, 1024):
        for B, T in ((1, 1), (2, 2), (1, 7), (2, 256), (1, 4096)):
            cas, single, ref = make_triple(H, seed=1000 + H + T, device=device, dtype=dtype)
            x = torch.randn(B, T, H, device=device, dtype=dtype)
            with torch.no_grad():
                y_cas, _ = cas.prefill(x)
                y_sin, _ = single.prefill(x)
                y_ref = ref(x, past_key_values=None, attention_mask=None)
            worst_s = max(worst_s, (y_cas - y_sin).abs().max().item())
            worst_r = max(worst_r, (y_cas - y_ref).abs().max().item())
    ok = torch.allclose(
        torch.tensor(worst_s, device=device), torch.tensor(0.0, device=device),
        atol=tol, rtol=tol)
    ok2 = torch.allclose(
        torch.tensor(worst_r, device=device), torch.tensor(0.0, device=device),
        atol=tol, rtol=tol)
    check(f"cascade == single-k7(composed), H64/1024 x 5(B,T) [{tag}]",
          ok, f"worst {worst_s:.2e} (tol {tol:.0e})")
    if vs_hf:
        check(f"cascade == HF k7(composed), H64/1024 x 5(B,T) [{tag}]",
              ok2, f"worst {worst_r:.2e} (tol {tol:.0e})")


def t3_chunk_invariance(device, dtype, tol, tag):
    """prefill(T) + s decode steps (two-level state) == one-shot prefill(T+s)."""
    print(f"[T3] prefill+decode chunk-invariance — {tag}")
    B, H, T, steps = 2, 256, 200, 5
    cas, _, _ = make_triple(H, seed=7, device=device, dtype=dtype)
    x = torch.randn(B, T + steps, H, device=device, dtype=dtype)
    with torch.no_grad():
        y_full, _ = cas.prefill(x)
        y_pre, state = cas.prefill(x[:, :T])
        ys = [y_pre]
        for i in range(steps):
            y_i, state = cas.step(x[:, T + i:T + i + 1], state)
            ys.append(y_i)
        y_inc = torch.cat(ys, dim=1)
    d = (y_full - y_inc).abs().max().item()
    ok = torch.allclose(y_full, y_inc, atol=tol, rtol=tol)
    check(f"prefill+{steps}steps == one-shot, two-level state [{tag}]", ok,
          f"max diff {d:.2e} (tol {tol:.0e})")


def t4_stateful_chunk(device, dtype, tol, tag):
    """prefill(x1) then prefill(x2, state) == prefill(cat(x1,x2)); T2 < 3 edge."""
    print(f"[T4] stateful chunked prefill — {tag}")
    B, H, T1, T2 = 2, 256, 129, 2  # T2 < stage_k-1 边界：state 注入跨两级
    cas, _, _ = make_triple(H, seed=70, device=device, dtype=dtype)
    x = torch.randn(B, T1 + T2, H, device=device, dtype=dtype)
    with torch.no_grad():
        y_full, _ = cas.prefill(x)
        _, state = cas.prefill(x[:, :T1])
        y_rest, _ = cas.prefill(x[:, T1:], conv_state=state)
    d = (y_full[:, T1:] - y_rest).abs().max().item()
    ok = torch.allclose(y_full[:, T1:], y_rest, atol=tol, rtol=tol)
    check(f"chunked-with-state == one-shot, T2={T2} [{tag}]", ok, f"max diff {d:.2e}")


def t5_causality(device, tag):
    print(f"[T5] causality — {tag}")
    B, H, T, cut = 2, 256, 512, 300
    cas, _, _ = make_triple(H, seed=700, device=device, dtype=torch.float32)
    x = torch.randn(B, T, H, device=device)
    x2 = x.clone()
    x2[:, cut:] += 10.0
    with torch.no_grad():
        y1, _ = cas.prefill(x)
        y2, _ = cas.prefill(x2)
    d = (y1[:, :cut] - y2[:, :cut]).abs().max().item()
    ok = torch.allclose(y1[:, :cut], y2[:, :cut], atol=1e-5, rtol=0)
    check("future perturbation leaves prefix unchanged", ok, f"prefix max diff {d:.2e}")


def t6_gradcheck():
    """Numeric vs analytic grads for x and BOTH stage weights (fp64, CPU).

    Functional path (in_proj/out_proj held fixed): .data assignment would
    detach w1/w2 from the graph, so the cascade conv core is exercised via
    F.conv1d directly — the module methods are pure compositions of these.
    """
    print("[T6] gradient check (fp64)")
    torch.manual_seed(0)
    m = CascadeShortConv(32, bias=False).double()
    H, T = 32, 9
    x = torch.randn(2, T, H, dtype=torch.float64, requires_grad=True)
    w1 = torch.randn(H, 1, 4, dtype=torch.float64, requires_grad=True) * 0.2
    w2 = torch.randn(H, 1, 4, dtype=torch.float64, requires_grad=True) * 0.2

    def f(x, w1, w2):
        b, c, xg = m._split_gate(x)
        bx = b * xg
        u = torch.nn.functional.conv1d(bx, w1, padding=3, groups=H)[..., :T]
        c2 = torch.nn.functional.conv1d(u, w2, padding=3, groups=H)[..., :T]
        return m.out_proj((c * c2).transpose(-1, -2)).sum()

    ok = torch.autograd.gradcheck(f, (x, w1, w2), eps=1e-6, atol=1e-5)
    check("gradcheck wrt (x, w1, w2) (fp64)", ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    device = args.device
    tag = device
    print(f"CascadeShortConv (k4k4) test suite on device={device}, torch={torch.__version__}\n")

    if device.startswith("npu"):
        import torch_npu  # noqa: F401
        torch.npu.set_device(device)

    fp32_tol = 2e-4 if device.startswith("npu") else 5e-5
    t1_compose_parity(device, torch.float32, fp32_tol, tag + "/fp32", vs_hf=True)
    t1_compose_parity(device, torch.bfloat16, 5e-2, tag + "/bf16")
    t3_chunk_invariance(device, torch.float32, 5e-4, tag + "/fp32")
    t3_chunk_invariance(device, torch.bfloat16, 5e-2, tag + "/bf16")
    t4_stateful_chunk(device, torch.float32, 5e-4, tag + "/fp32")
    t4_stateful_chunk(device, torch.bfloat16, 5e-2, tag + "/bf16")
    t5_causality(device, tag)
    if device == "cpu":
        t6_gradcheck()

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n===== {len(RESULTS) - n_fail}/{len(RESULTS)} passed, {n_fail} failed =====")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
