"""Host-only test of the actual SWEModel code. Replace the Megatron launcher and driver, not the loss."""

import sys, json, os, types, argparse
from pathlib import Path
from types import SimpleNamespace
from swe_arch import LEGACY_FFN
import torch
from torch import nn
from unittest.mock import patch
import importlib.util

parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
parser.add_argument("--cache", type=Path, default=Path("/cache/swe22_r2"))
parser.add_argument("--ffn-hidden-size", type=int)
args = parser.parse_args()
root = Path(__file__).resolve().parent
stubs = {}
for n in (
    "mindspeed_llm",
    "megatron.training",
    "megatron.core",
    "megatron.core.enums",
    "megatron.core.transformer.module",
    "megatron.training.arguments",
    "mindspeed_llm.training.training",
):
    stubs[n] = types.ModuleType(n)
stubs["mindspeed_llm"].megatron_adaptor = None
params = SimpleNamespace(seed=3668, optimizer="adam", lr_decay_style="cosine", lr_warmup_fraction=0.02)
kind = os.environ["SWE_TOKENIZER"]
params.tokenizer_name_or_path = (
    args.cache / "hf_model" / (("copytiktok" if kind == "copy" else "ailab") + "_swe_r2")
)
stubs["megatron.training"].get_args = lambda: params
stubs["megatron.training"].get_tokenizer = None
stubs["megatron.core"].parallel_state = None
stubs["megatron.core.enums"].ModelType = None


class Base(nn.Module):
    def __init__(self, config):
        super().__init__()


stubs["megatron.core.transformer.module"].MegatronModule = Base
stubs["megatron.training.arguments"].core_transformer_config_from_args = None
stubs["mindspeed_llm.training.training"].pretrain = None
with patch.dict(sys.modules, stubs):
    spec = importlib.util.spec_from_file_location("swe_train", root / "train.py")
    t = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t)
os.environ.update(SWE_R3="1", SWE_REV="r2", SWE_LOSS="swarm", SWE_PAIRED_PREFIX="{}")
bk = t.backbone


def model_fn(name, **kwargs):
    return bk(name, optimized=False, **kwargs)


t.backbone = model_fn
ids = torch.tensor([[t.BOS, 71, 15, 99, 524, 285, 39, 31, 5, 62, 872, 944]])
labels = torch.tensor([[71, 15, 99, 524, 285, 39, 31, 5, 62, 872, 944, t.EOS]])
cats = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 6, 7, 8, 9]])
report = {}
for arm in ("d2", "inkling"):
    params.ffn_hidden_size = LEGACY_FFN[arm] if args.ffn_hidden_size is None else args.ffn_hidden_size
    cases = [("base", False, True), ("nomtp", False, False), ("tied", True, True)]
    if arm == "d2" and kind == "ailab":
        cases.append(("tied_nomtp", True, False))
    for label, tied, mtp in cases:
        os.environ.update(SWE_ARM=arm, SWE_TIE=str(int(tied)), SWE_MTP=str(int(mtp)))
        params.untie_embeddings_and_output_weights = not tied
        torch.manual_seed(7)
        m = t.SWEModel(None)
        assert len(m.horizons) == 2 * int(mtp)
        assert (m.backbone.embed.weight is m.backbone.lm_head.weight) == tied
        torch.manual_seed(3668)
        pair = m(ids, labels, cats, 0.05)
        assert pair.numel() == (6 if mtp else 2)
        assert (pair[1::2] > 0).all()
        (pair[0::2] / pair[1::2]).sum().backward()
        assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in m.parameters())
        assert m.backbone.lm_head.weight.grad.norm() > 0
        if label == "nomtp":
            torch.testing.assert_close(base, pair[:2], rtol=0, atol=0)
        if label == "base":
            base = pair[:2].detach()
        if label == "tied":
            tied_main = pair[:2].detach()
        if label == "tied_nomtp":
            torch.testing.assert_close(tied_main, pair, rtol=0, atol=0)
            assert sum(p.numel() for p in m.parameters()) == 55_827_200 + 12 * 3 * 512 * (params.ffn_hidden_size - LEGACY_FFN[arm])
            assert set(m.state_dict()) == {"backbone." + key for key in m.backbone.state_dict()}
            assert "backbone.embed.weight" not in m.state_dict()
            assert tuple(m.backbone.lm_head.weight.shape) == (64509, 512)
            assert abs(m.input_scale - 0.02 * 512**0.5) < 1e-12
            opt = torch.optim.AdamW(m.parameters(), lr=0.0012, betas=(0.9, 0.95), weight_decay=0.1)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            assert len(opt.state) == len(list(m.parameters()))
            restored = t.SWEModel(None)
            restored.load_state_dict(m.state_dict(), strict=True)
            other = torch.optim.AdamW(restored.parameters(), lr=0.0012)
            other.load_state_dict(opt.state_dict())
            assert restored.backbone.embed.weight is restored.backbone.lm_head.weight
            with torch.no_grad():
                m.eval()
                restored.eval()
                torch.testing.assert_close(
                    m(ids, labels, cats, 0.05), restored(ids, labels, cats, 0.05), rtol=0, atol=0
                )
                m.train()
            del restored, other, opt
        record = dict(loss_terms=pair.detach().tolist(), parameters=sum(p.numel() for p in m.parameters()))
        # A matching prefix can end early in a DP batch. Empty ranks must still
        # participate in reduction/backprop and contribute zero to numerator and weight.
        for handle in m.probe_handles:
            handle.remove()
        m.probe_handles.clear()
        m.zero_grad(set_to_none=True)
        pad = m(torch.zeros_like(ids), torch.zeros_like(labels), torch.full_like(cats, 9), 0.05)
        assert torch.equal(pad, torch.zeros_like(pad))
        pad[0::2].sum().backward()
        assert all(x.grad is not None and torch.count_nonzero(x.grad) == 0 for x in m.parameters())
        record["pad_gradients_all_zero"] = True
        print(arm, label, record, flush=True)
        report[arm + "_" + label] = record
        del m, pair, pad
report["passed"] = True
report["device"] = "cpu"
report["tokenizer"] = kind
tmp = args.out.with_suffix(".tmp")
tmp.write_text(json.dumps(report, indent=2) + "\n")
tmp.replace(args.out)
