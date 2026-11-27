# GatedShortConv 精度测试套件（精度永远优先保证 —— 本套件是 AscendC/triton-ascend
# 快速内核的准入判据，任何快速实现必须复用本套件并通过）。
#
# 对照物：HF transformers `Lfm2ShortConv`（models/lfm2/modeling_lfm2.py，slow_forward
# torch 路径）——共享同一组权重做逐位对拍。HF decode 需要 Cache 对象，故 decode 语义
# 用不变量验证（chunk-invariance / stateful-chunk / causality），prefill 语义直接对拍。
#
# 用法：
#   python experiments/structure/conv/test_gated_short_conv.py              # CPU
#   python experiments/structure/conv/test_gated_short_conv.py --device npu:0
# 退出码 0 = 全部通过；任何一项失败即非 0。
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.structure.conv.gated_short_conv import GatedShortConv  # noqa: E402


def make_pair(H, k, seed, device, dtype):
    """(ours, HF reference) with identical weights."""
    from transformers import Lfm2Config
    from transformers.models.lfm2.modeling_lfm2 import Lfm2ShortConv

    torch.manual_seed(seed)
    ours = GatedShortConv(H, kernel_size=k, bias=False).to(device=device, dtype=dtype)
    cfg = Lfm2Config(hidden_size=H, conv_L_cache=k, conv_bias=False)
    ref = Lfm2ShortConv(cfg, layer_idx=0).to(device=device, dtype=dtype)
    with torch.no_grad():
        ref.conv.weight.copy_(ours.conv.weight)
        ref.in_proj.weight.copy_(ours.in_proj.weight)
        ref.out_proj.weight.copy_(ours.out_proj.weight)
    ours.eval(), ref.eval()
    return ours, ref


RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def t1_vs_hf_prefill(device, dtype, tol, tag):
    """One-shot prefill vs HF slow_forward, same weights, shape x kernel grid."""
    print(f"[T1] vs HF prefill parity — {tag}")
    worst = 0.0
    for k in (3, 4, 7):
        for H in (64, 1024):
            for B, T in ((1, 1), (2, 2), (1, 7), (2, 256), (1, 4096)):
                ours, ref = make_pair(H, k, seed=1000 + k * 100 + H + T, device=device, dtype=dtype)
                x = torch.randn(B, T, H, device=device, dtype=dtype)
                with torch.no_grad():
                    y_ours, _ = ours.prefill(x)
                    y_ref = ref(x, past_key_values=None, attention_mask=None)
                d = (y_ours - y_ref).abs().max().item()
                worst = max(worst, d)
                ok = torch.allclose(y_ours, y_ref, atol=tol, rtol=tol)
                if not ok:
                    check(f"k={k} H={H} B={B} T={T}", False, f"maxdiff={d:.3e}")
                    return
    check(f"grid k3/4/7 x H64/1024 x 5(B,T) [{tag}]", True, f"worst abs diff {worst:.2e} (tol {tol:.0e})")


def t3_chunk_invariance(device, dtype, tol, tag):
    """prefill(T) + s decode steps == one-shot prefill(T+s)."""
    print(f"[T3] prefill+decode chunk-invariance — {tag}")
    for k in (3, 4, 7):
        B, H, T, steps = 2, 256, 200, 5
        ours, _ = make_pair(H, k, seed=7 + k, device=device, dtype=dtype)
        x = torch.randn(B, T + steps, H, device=device, dtype=dtype)
        with torch.no_grad():
            y_full, _ = ours.prefill(x)
            y_pre, state = ours.prefill(x[:, :T])
            ys = [y_pre]
            for i in range(steps):
                y_i, state = ours.step(x[:, T + i:T + i + 1], state)
                ys.append(y_i)
            y_inc = torch.cat(ys, dim=1)
        d = (y_full - y_inc).abs().max().item()
        if not torch.allclose(y_full, y_inc, atol=tol, rtol=tol):
            check(f"decode consistency k={k} [{tag}]", False, f"maxdiff={d:.3e}")
            return
    check(f"prefill+{steps}steps == one-shot, k3/4/7 [{tag}]", True, f"max diff {d:.2e}")


def t4_stateful_chunk(device, dtype, tol, tag):
    """prefill(x1) then prefill(x2, state) == prefill(cat(x1,x2))."""
    print(f"[T4] stateful chunked prefill — {tag}")
    for k in (3, 4, 7):
        B, H, T1, T2 = 2, 256, 129, 67  # T1 > k and T2 < k 边界都覆盖
        ours, _ = make_pair(H, k, seed=70 + k, device=device, dtype=dtype)
        x = torch.randn(B, T1 + T2, H, device=device, dtype=dtype)
        with torch.no_grad():
            y_full, _ = ours.prefill(x)
            _, state = ours.prefill(x[:, :T1])
            y_rest, _ = ours.prefill(x[:, T1:], conv_state=state)
        d = (y_full[:, T1:] - y_rest).abs().max().item()
        if not torch.allclose(y_full[:, T1:], y_rest, atol=tol, rtol=tol):
            check(f"stateful chunk k={k} [{tag}]", False, f"maxdiff={d:.3e}")
            return
    check(f"chunked-with-state == one-shot, k3/4/7 [{tag}]", True, f"max diff {d:.2e}")


def t5_causality(device, tag):
    """Perturbing future inputs must not change past outputs."""
    print(f"[T5] causality — {tag}")
    for k in (3, 4, 7):
        B, H, T, cut = 2, 256, 512, 300
        ours, _ = make_pair(H, k, seed=700 + k, device=device, dtype=torch.float32)
        x = torch.randn(B, T, H, device=device)
        x2 = x.clone()
        x2[:, cut:] += 10.0
        with torch.no_grad():
            y1, _ = ours.prefill(x)
            y2, _ = ours.prefill(x2)
        d = (y1[:, :cut] - y2[:, :cut]).abs().max().item()
        if not torch.allclose(y1[:, :cut], y2[:, :cut], atol=1e-5, rtol=0):
            check(f"causality k={k}", False, f"prefix maxdiff={d:.3e}")
            return
    check(f"future perturbation leaves prefix unchanged, k3/4/7 [{tag}]", True, f"prefix max diff {d:.2e}")


def t6_gradcheck():
    """Analytic vs numeric gradients (fp64, CPU)."""
    print("[T6] gradient check (fp64)")
    torch.manual_seed(0)
    m = GatedShortConv(32, kernel_size=4, bias=False).double()
    x = torch.randn(2, 9, 32, dtype=torch.float64, requires_grad=True)
    ok = torch.autograd.gradcheck(lambda x: m.prefill(x)[0].sum(), (x,), eps=1e-6, atol=1e-5)
    check("gradcheck wrt input (fp64)", ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    device = args.device
    tag = device
    print(f"GatedShortConv test suite on device={device}, torch={torch.__version__}\n")

    if device.startswith("npu"):
        import torch_npu  # noqa: F401
        torch.npu.set_device(device)

    # fp32: 对拍 HF（同权重同内核族，应当几乎逐位一致）
    fp32_tol = 2e-4 if device.startswith("npu") else 5e-5
    t1_vs_hf_prefill(device, torch.float32, fp32_tol, tag + "/fp32")
    # bf16: 训练精度档，容差对应 bf16 有效位（~2-3 位十进制）
    t1_vs_hf_prefill(device, torch.bfloat16, 5e-2, tag + "/bf16")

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
