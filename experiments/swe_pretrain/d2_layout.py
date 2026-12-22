"""Stable display codes for the 12-layer SWE D2 family. Keep 'd2' as the dispatch key."""

DEFAULT = "ccfscfcscfcs"
CFCS = "cfcs" * 3
CSCF = "cscf" * 3
CODES = {DEFAULT: "D2-CCFS-CFCSx2", CFCS: "D2-CFCSx3", CSCF: "D2-CSCFx3"}


def model_code(arm, pattern=DEFAULT):
    if arm != "d2":
        return arm
    if pattern not in CODES:
        raise ValueError(f"Unsupported SWE D2 pattern {pattern!r}")
    return CODES[pattern]


def init_order(pattern):
    """Keep the same draws for the nth C, F, S block across permutations."""
    model_code("d2", pattern)
    src = {kind: iter([i for i, k in enumerate(DEFAULT) if k == kind]) for kind in "cfs"}
    return [next(src[k]) for k in pattern]
