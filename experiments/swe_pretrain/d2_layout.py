"""Stable display codes for the 12-layer SWE D2 family. Keep 'd2' as the dispatch key."""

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
