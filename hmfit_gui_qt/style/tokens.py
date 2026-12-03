"""Design tokens of HM fit: semantic colours, spacing and sizes for the light and dark themes.

Every widget asks for a *meaning* (``warning``, ``fixed parameter``, ``console background``)
instead of a hard-coded colour, so that both themes stay consistent and a later change of
palette happens here only.

Colour choices
--------------
* Identity: the slate of the HM fit icon (``#1f2937``) is the light-theme text colour and
  the base of the dark theme; the accent is a calm slate blue.
* No green for "finished": a finished fit is shown with neutral colours, because an
  optimizer that stops has not demonstrated scientific validity. Warnings are amber,
  errors red, running/progress blue, technical diagnostics violet-grey.
* Every state also carries a text tag or an icon: colour is never the only signal.
* Text/background pairs keep a contrast ratio of at least 4.5:1 (checked in the tests).
"""
from __future__ import annotations

from dataclasses import dataclass, fields

LIGHT = "light"
DARK = "dark"


@dataclass(frozen=True)
class Tokens:
    name: str
    # surfaces
    window: str
    panel: str
    base: str
    alt_base: str
    button: str
    border: str
    border_strong: str
    # text
    text: str
    text_muted: str
    text_disabled: str
    heading: str
    # accent / selection
    accent: str
    accent_hover: str
    accent_text: str
    selection: str
    selection_text: str
    # semantic foregrounds (labels, console tags) and soft backgrounds (chips, rows)
    info: str
    info_bg: str
    progress: str
    warning: str
    warning_bg: str
    error: str
    error_bg: str
    danger: str          # Cancel while a calculation runs (filled button)
    danger_border: str
    result: str
    diagnostic: str
    diagnostic_bg: str
    neutral_bg: str
    # parameter tables
    param_fixed_bg: str
    param_fixed_text: str
    param_bound_bg: str
    # console
    console_bg: str
    console_text: str
    console_muted: str
    console_rule: str
    # plots (screen; publication export always uses the light "paper" style)
    plot_bg: str
    plot_axes_bg: str
    plot_text: str
    plot_grid: str
    plot_spine: str

    def as_dict(self) -> dict[str, str]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


LIGHT_TOKENS = Tokens(
    name=LIGHT,
    window="#f2f3f5",
    panel="#f7f8fa",
    base="#ffffff",
    alt_base="#f5f7fa",
    button="#fbfbfc",
    border="#cdd2da",
    border_strong="#a9b0bb",
    text="#1f2937",
    text_muted="#5a6371",
    text_disabled="#9aa1ab",
    heading="#1f2937",
    accent="#2a62a8",
    accent_hover="#23558f",
    accent_text="#ffffff",
    selection="#cfe0f5",
    selection_text="#10243f",
    info="#25609f",
    info_bg="#e6eff9",
    progress="#5a6371",
    warning="#8a5300",
    warning_bg="#fdf1dc",
    error="#b3261e",
    error_bg="#fbe9e7",
    danger="#b3261e",
    danger_border="#8f1e18",
    result="#1f2937",
    diagnostic="#5d4f8f",
    diagnostic_bg="#efecf7",
    neutral_bg="#e7eaef",
    param_fixed_bg="#eceef2",
    param_fixed_text="#4b5360",
    param_bound_bg="#fdf1dc",
    console_bg="#fbfbfc",
    console_text="#1f2937",
    console_muted="#6b7380",
    console_rule="#d5d9e0",
    plot_bg="#ffffff",
    plot_axes_bg="#ffffff",
    plot_text="#1f2937",
    plot_grid="#dde1e7",
    plot_spine="#7b8492",
)

DARK_TOKENS = Tokens(
    name=DARK,
    window="#1f232a",
    panel="#23282f",
    base="#181b20",
    alt_base="#1d2127",
    button="#2b3038",
    border="#3a414b",
    border_strong="#535b67",
    text="#e2e5ea",
    text_muted="#a2aab5",
    text_disabled="#6c737d",
    heading="#f1f3f6",
    accent="#3570b8",
    accent_hover="#3f7cc6",
    accent_text="#ffffff",
    selection="#2d4a6e",
    selection_text="#f1f5fb",
    info="#7fb2ea",
    info_bg="#1f3048",
    progress="#a2aab5",
    warning="#e8b04b",
    warning_bg="#3a2f1b",
    error="#ff8a80",
    error_bg="#43211f",
    danger="#a8322a",
    danger_border="#c4473e",
    result="#f1f3f6",
    diagnostic="#b9aef0",
    diagnostic_bg="#2c2840",
    neutral_bg="#2c323b",
    param_fixed_bg="#262b33",
    param_fixed_text="#b4bbc5",
    param_bound_bg="#3a2f1b",
    console_bg="#15181d",
    console_text="#dde1e6",
    console_muted="#8b939e",
    console_rule="#343a44",
    plot_bg="#1f232a",
    plot_axes_bg="#181b20",
    plot_text="#dde1e6",
    plot_grid="#343a44",
    plot_spine="#8b939e",
)


def tokens_for(name: str) -> Tokens:
    return DARK_TOKENS if name == DARK else LIGHT_TOKENS


# ---- spacing and sizes (pixels; the font follows the desktop and is never shrunk) ----
SPACE_XS = 2
SPACE_S = 4
SPACE_M = 6
SPACE_L = 10
SPACE_XL = 14
PANEL_MARGIN = 8          # inside module panels and group boxes
RADIUS = 4
ACTION_MIN_HEIGHT = 30    # main action buttons (Process Data, Cancel, ...)
ICON_SIZE = 16


def contrast_ratio(fg: str, bg: str) -> float:
    """WCAG 2.x contrast ratio between two ``#rrggbb`` colours."""
    def lum(hex_color: str) -> float:
        h = hex_color.lstrip("#")
        rgb = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
        lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    a, b = lum(fg), lum(bg)
    hi, lo = max(a, b), min(a, b)
    return (hi + 0.05) / (lo + 0.05)


# Pairs that must stay readable (foreground, background): checked by the tests.
CONTRAST_PAIRS = (
    ("text", "window"), ("text", "base"), ("text_muted", "window"), ("text_muted", "base"),
    ("accent_text", "accent"), ("accent_text", "danger"), ("selection_text", "selection"),
    ("info", "info_bg"), ("warning", "warning_bg"), ("error", "error_bg"),
    ("diagnostic", "diagnostic_bg"), ("text", "neutral_bg"), ("param_fixed_text", "param_fixed_bg"),
    ("text", "param_bound_bg"),
    ("console_text", "console_bg"), ("console_muted", "console_bg"), ("info", "console_bg"),
    ("warning", "console_bg"), ("error", "console_bg"), ("diagnostic", "console_bg"),
    ("progress", "console_bg"), ("result", "console_bg"),
    ("plot_text", "plot_axes_bg"),
)

__all__ = [
    "Tokens", "LIGHT", "DARK", "LIGHT_TOKENS", "DARK_TOKENS", "tokens_for", "contrast_ratio",
    "CONTRAST_PAIRS", "SPACE_XS", "SPACE_S", "SPACE_M", "SPACE_L", "SPACE_XL", "PANEL_MARGIN",
    "RADIUS", "ACTION_MIN_HEIGHT", "ICON_SIZE",
]
