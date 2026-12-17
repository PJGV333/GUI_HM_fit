# SPDX-License-Identifier: GPL-3.0-or-later
"""Display formatting of scientific results (shared by the GUI, the full report and XLSX).

Only the *display* is rounded: values keep their full float64 precision in the run record,
in copies to the clipboard (``repr``) and in the exported workbooks.
"""
from __future__ import annotations

import math
from typing import Any

NOT_AVAILABLE = "N/A"

# Kinds of numbers and their default number of decimals (or significant digits).
DEFAULT_PRECISION = {"log": 4, "se_log": 4, "percent": 2, "linear": 5, "generic": 6, "count": 0}


def as_float(value: Any) -> float | None:
    """A finite float, or None (None, NaN, inf, text and booleans are not numbers here)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _sci(x: float, digits: int) -> str:
    text = f"{x:.{max(digits - 1, 0)}e}"
    mantissa, exponent = text.split("e")
    return f"{mantissa}e{int(exponent)}"


def format_number(value: Any, kind: str = "generic", precision: int | None = None) -> str:
    """Text of a number for display.

    log / se_log: ``precision`` decimals (default 4): 2.3781, 0.1179;
    percent:      ``precision`` decimals (default 2): 27.14;
    linear:       ``precision`` significant digits (default 5): 238.86, 1.3220e6;
    generic:      ``precision`` significant digits (default 6).
    A value that would be shown as zero (or as a very long number) switches to
    scientific notation, so small numbers never look like 0.0000.
    """
    if isinstance(value, bool):
        return "yes" if value else "no"
    x = as_float(value)
    if x is None:
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, (int, float)) and value is not None and not isinstance(value, bool):
            v = float(value)
            if math.isnan(v):
                return NOT_AVAILABLE
            return "inf" if v > 0 else "-inf"
        return NOT_AVAILABLE
    p = DEFAULT_PRECISION.get(kind, 6) if precision is None else int(precision)
    if kind == "count":
        return f"{int(round(x))}"
    if x == 0.0:
        return f"{0.0:.{p}f}" if kind in ("log", "se_log", "percent") else "0"
    ax = abs(x)
    if kind in ("log", "se_log", "percent"):
        if ax < 0.5 * 10.0 ** (-p) or ax >= 1e7:
            return _sci(x, max(p, 3))
        return f"{x:.{p}f}"
    # significant-digit kinds
    if 1e-3 <= ax < 1e5:
        decimals = max(p - 1 - int(math.floor(math.log10(ax))), 0)
        return f"{x:.{decimals}f}"
    return _sci(x, p)


def copy_text(value: Any) -> str:
    """Text for copying (clipboard, TXT): full precision, round-trip exact for floats."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, float):
        return repr(value) if math.isfinite(value) else ("NaN" if math.isnan(value) else repr(value))
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return copy_text(value.item())
    except Exception:
        pass
    return str(value)


__all__ = ["NOT_AVAILABLE", "DEFAULT_PRECISION", "as_float", "format_number", "copy_text"]
