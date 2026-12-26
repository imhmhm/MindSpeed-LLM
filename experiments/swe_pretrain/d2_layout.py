"""Stable display codes for the 12-layer SWE D2 family. Keep 'd2' as the dispatch key."""

import os

# Full-head rotation for both variants. An absent setting identifies pre-Job-5 checkpoints.
DEFAULT_ROPE = {"s": 100_000, "f": 100_000}
ROPE_C = {"s": 10_000, "f": 1_000_000}


def rope_bases():
    mode = os.environ.get("SWE_D2_ROPE")
    if mode is None:
        return DEFAULT_ROPE
    if mode != "C":
        raise ValueError(f"Unknown SWE_D2_ROPE={mode!r}")
    return ROPE_C


def restore_layout(settings):
    """Choose the checkpoint's layer order and RoPE even in a different scoring shell."""
    # An absent pattern is part of the original Job 1 recipe.
    if "pattern" in settings:
        os.environ["SWE_D2_PATTERN"] = settings["pattern"]
    else:
        os.environ.pop("SWE_D2_PATTERN", None)
    bases = settings.get("rope_bases", DEFAULT_ROPE)
    if bases == DEFAULT_ROPE:
        os.environ.pop("SWE_D2_ROPE", None)
    elif bases == ROPE_C:
        os.environ["SWE_D2_ROPE"] = "C"
    else:
        raise ValueError(f"Unknown D2 checkpoint RoPE bases: {bases}")


DEFAULT = "ccfscfcscfcs"
CFCS = "cfcs" * 3
CSCF = "cscf" * 3
LFM12 = "ccf" + "cscf" * 2 + "c"
CODES = {LFM12: "D2-LFM3-12", DEFAULT: "D2-CCFS-CFCSx2", CFCS: "D2-CFCSx3", CSCF: "D2-CSCFx3"}


def model_code(arm, pattern=DEFAULT):
    if arm != "d2":
        return arm
    if pattern not in CODES:
        raise ValueError(f"Unsupported SWE D2 pattern {pattern!r}")
    return CODES[pattern]


def init_source(pattern):
    # The boundary control replaces the last sliding block with one additional convolution.
    model_code("d2", pattern)
    return DEFAULT[:-1] + "c" if pattern == LFM12 else DEFAULT


def init_order(pattern):
    """Keep the same draws for the nth C, F, S block across permutations."""
    model_code("d2", pattern)
    src = {kind: iter([i for i, k in enumerate(init_source(pattern)) if k == kind]) for kind in "cfs"}
    return [next(src[k]) for k in pattern]
