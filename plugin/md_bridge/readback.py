"""Host readback helpers independent of the dispatcher."""

from __future__ import annotations

import math
from typing import Any


def _probe_line_lengths(p_api: Any, pattern_index: int, max_lines: int = 1024) -> list[float]:
    """Probe valid line indices for a pattern via GetLineLength when explicit line count is absent."""
    get_len = getattr(p_api, "GetLineLength", None)
    if not callable(get_len):
        return []
    lengths: list[float] = []
    for line_idx in range(max_lines):
        try:
            val = get_len(pattern_index, line_idx)
        except Exception:
            break
        if val is None:
            break
        if not isinstance(val, (float, int)) or not math.isfinite(val):
            break
        fval = float(val)
        # MD C++ returns negative or 0.0 when line_idx is out of range
        if fval <= 0.0:
            break
        lengths.append(round(fval, 4))
    return lengths
