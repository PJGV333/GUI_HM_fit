"""Initial X axis of titration plots: an informative concentration, never a constant one.

Criterion (documented in docs/RESULTS_WORKSPACE.md):

1. A column *varies* when its range exceeds a relative tolerance of its magnitude
   (``REL_TOL``, far above floating-point representation noise and far below any real
   titration step). Constant columns are never chosen when another one varies.
2. The axis proposed by the calculation (the titrant named in its own x label) is kept when it
   varies.
3. Otherwise the titrant is recognised by its shape: it starts near zero (or at its minimum)
   and reaches a much larger value, so its relative range (max - min) / max|x| is close to 1;
   a component that is only diluted keeps a relative range well below 1. The column with the
   largest relative range is chosen (ties: the first column).
4. If nothing varies, the point index is used.

Only the initial choice: a selection made by the user is kept by the plot controller, and the
data and objective function are not touched.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

REL_TOL = 1e-6
POINT_AXIS_ID = "point_index"
POINT_AXIS_LABEL = "Point"


def _finite(values: Sequence[Any]) -> list[float]:
    out = []
    for v in values or []:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out.append(f)
    return out


def relative_range(values: Sequence[Any]) -> float:
    x = _finite(values)
    if len(x) < 2:
        return 0.0
    scale = max(abs(v) for v in x)
    if scale == 0.0:
        return 0.0
    return (max(x) - min(x)) / scale


def varies(values: Sequence[Any]) -> bool:
    return relative_range(values) > REL_TOL


def choose_x_axis(axis_vectors: Mapping[str, Sequence[Any]], preferred: str = "") -> str:
    """Id of the initial axis, or "" when no column varies (use the point index)."""
    if preferred and preferred in axis_vectors and varies(axis_vectors[preferred]):
        return preferred
    best, best_score = "", 0.0
    for key, values in axis_vectors.items():
        score = relative_range(values)
        if score > REL_TOL and score > best_score + 1e-12:
            best, best_score = key, score
    return best


def point_axis(n: int) -> list[int]:
    return list(range(1, int(n) + 1))


__all__ = ["choose_x_axis", "relative_range", "varies", "point_axis", "POINT_AXIS_ID", "POINT_AXIS_LABEL",
           "REL_TOL"]
