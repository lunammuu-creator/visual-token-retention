"""The 36-layer Qwen3-VL-8B schedules. Layer numbers in the paper start at one."""

# (exclusive end in Python, visual population)
SCHEDULES = {
    "native": ((36, "full"),),
    "U": ((3, "full"), (36, "wide")),
    "B": ((3, "full"), (24, "wide"), (36, "anchors")),
    "C": ((3, "full"), (30, "wide"), (36, "none")),
    "D": ((3, "full"), (24, "wide"), (36, "none")),
    "E": ((3, "full"), (24, "wide"), (30, "anchors"), (36, "none")),
}


def widths(arm: str, full: int, wide: int = 3136, anchors: int = 1568) -> list[int]:
    """Number of visual KV positions per layer before text/control slots."""
    if arm not in SCHEDULES:
        raise ValueError(f"unknown schedule {arm!r}")
    counts = dict(full=full, wide=wide, anchors=anchors, none=0)
    result = []
    for stop, kind in SCHEDULES[arm]:
        n = counts[kind]
        if not 0 <= n <= (result[-1] if result else full):
            raise ValueError("visual populations must be nested in decreasing order")
        result.extend([n] * (stop - len(result)))
    return result
