"""SWE 22M matched-data ablations. R2 checkpoints have no ablation record."""

import math
import os

from torch import nn
from torch.nn import functional as F

from d2_layout import model_code, rope_bases


def scale_for(arm):
    input_std = {"d2": 0.02, "inkling": 1 / 512}[arm]
    return input_std * math.sqrt(512)


def skip_decay_with_input_embedding(name, param):
    """Keep Megatron's default exclusions and also exempt the untied input table."""
    while name.startswith("module."):
        name = name[7:]
    return name == "backbone.embed.weight" or name.endswith(".bias") or param.ndim == 1


def ablation(args):
    if os.environ.get("SWE_R3") != "1":
        return None
    tied = {"0": False, "1": True}[os.environ["SWE_TIE"]]
    mtp = {"0": False, "1": True}[os.environ["SWE_MTP"]]
    wsd = os.environ.get("SWE_SR49_FIXED") == "1"
    if args.optimizer not in {"adam", "muon-legacy"} or args.lr_decay_style != ("WSD" if wsd else "cosine"):
        raise ValueError("Unexpected R3 optimizer or schedule")
    if os.environ["SWE_LOSS"] != "swarm" or not os.environ.get("SWE_PAIRED_PREFIX"):
        raise ValueError("This comparison requires swarm loss and a matched session cutoff")
    if bool(args.untie_embeddings_and_output_weights) == tied:
        raise ValueError("Inconsistent WiseMLOps and model embedding settings")
    layout = {}
    if "SWE_D2_ROPE" in os.environ:
        if os.environ["SWE_ARM"] != "d2":
            raise ValueError("D2 RoPE override requires D2")
        layout["rope_bases"] = rope_bases()
    if os.environ.get("SWE_EMBED_NO_WD") == "1":
        if tied or mtp or os.environ["SWE_ARM"] != "d2" or args.optimizer != "muon-legacy" or args.weight_decay != 0.1:
            raise ValueError("Expected untied D2, no MTP, Muon + AdamW and head WD 0.1")
        layout.update(embedding_wd=0.0, lm_head_wd=args.weight_decay)
    if "SWE_D2_PATTERN" in os.environ:
        if os.environ["SWE_ARM"] != "d2" or mtp:
            raise ValueError("Layer-order trial requires D2 without MTP")
        layout["pattern"] = os.environ["SWE_D2_PATTERN"]
        model_code("d2", layout["pattern"])
    return dict(
        **layout,
        tied=tied,
        mtp=mtp,
        input_scale=scale_for(os.environ["SWE_ARM"]) if tied else 1.0,
        optimizer=args.optimizer,
        scheduler="sr49_fixed" if wsd else args.lr_decay_style,
        warmup=30 if wsd else args.lr_warmup_fraction,
        muon_rms=args.muon_legacy_matched_adamw_rms if args.optimizer == "muon-legacy" else None,
    )


class ScaledLookup(nn.Module):
    """Keep a single registered weight even across dtype/device conversion and DDP wrapping."""

    def __init__(self, head, gain):
        super().__init__()
        # The head is already owned by the backbone. Never register a second copy.
        object.__setattr__(self, "_head", head)
        self.gain = gain

    @property
    def weight(self):
        return self._head.weight

    def forward(self, ids):
        return F.embedding(ids, self.weight) * self.gain


def share(model, gain):
    if model.embed.weight.shape != model.lm_head.weight.shape or not 0 < gain <= 1:
        raise ValueError("Invalid shared embedding")
    model.embed = ScaledLookup(model.lm_head, gain)
    if model.embed.weight is not model.lm_head.weight or "embed.weight" in model.state_dict():
        raise RuntimeError("Tied vocabulary has more than one state entry")


def matrix_names(model):
    """Only learned block projections. Exclude vocabulary, short filters and MTP heads."""
    return frozenset(
        "backbone." + name + ".weight"
        for name, layer in model.named_modules()
        if name.startswith("layers.") and isinstance(layer, nn.Linear)
    )


def muon_route(allowed, name, p):
    while name.startswith("module."):
        name = name[7:]
    if not name.startswith(("backbone.", "horizons.")):
        raise ValueError("Unexpected SWE optimizer parameter " + name)
    return p.ndim == 2 and name in allowed
