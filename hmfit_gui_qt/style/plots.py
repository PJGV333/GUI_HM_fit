"""Presentation of the Matplotlib plots (display only: the data drawn is never changed).

* On screen the figure follows the theme (background, text, spines, grid, legend).
* Exported PNGs are drawn with the light tokens: a clean, publication-style figure on a
  white background whatever the screen theme.
* Series colours come from the Okabe-Ito palette (distinguishable with the common forms of
  colour blindness). The observed and fitted series of one signal share a colour; observed
  data are markers and fitted curves are lines, so they differ by shape too.
"""
from __future__ import annotations

import re

# Okabe & Ito (2008), without yellow (too pale on white) and black (invisible on dark).
SERIES_COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#8C8C8C")
FIT_ACCENT = "#D55E00"          # vermillion: fitted curves drawn over many grey spectra

_PAIR_SUFFIX = re.compile(r"\s*(obs|observed|exp|data|fit|fitted|calc)\s*$", re.IGNORECASE)
_FOREGROUND_NAMES = {"black", "k", "#000", "#000000"}


def pair_key(label: str) -> str:
    """'K1 obs' and 'K1 fit' -> 'K1' (series that should share a colour)."""
    text = str(label or "").lstrip("_")
    return _PAIR_SUFFIX.sub("", text).strip() or text


class SeriesColors:
    """Assigns one palette colour per signal; obs / fit of the same signal share it."""

    def __init__(self) -> None:
        self._keys: dict[str, str] = {}

    def color_for(self, label: str) -> str:
        key = pair_key(label)
        if key not in self._keys:
            self._keys[key] = SERIES_COLORS[len(self._keys) % len(SERIES_COLORS)]
        return self._keys[key]


def resolve_color(color, tokens) -> str | None:
    """Registry colours that mean 'foreground' (black) follow the theme's plot text."""
    if color is None:
        return None
    if str(color).strip().lower() in _FOREGROUND_NAMES:
        return tokens.plot_text
    if str(color).strip().lower() == "#ef4444":
        return FIT_ACCENT
    return color


def style_figure(figure, tokens) -> None:
    figure.set_facecolor(tokens.plot_bg)


def style_axes(ax, tokens) -> None:
    """Theme colours for one axes (after ``ax.clear()``, which resets them)."""
    ax.set_facecolor(tokens.plot_axes_bg)
    for spine in ax.spines.values():
        spine.set_color(tokens.plot_spine)
        spine.set_linewidth(0.8)
    ax.tick_params(colors=tokens.plot_text, which="both", labelsize=9, width=0.8)
    ax.xaxis.label.set_color(tokens.plot_text)
    ax.yaxis.label.set_color(tokens.plot_text)
    ax.title.set_color(tokens.plot_text)
    ax.title.set_fontweight("semibold")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def style_grid(ax, tokens) -> None:
    ax.grid(True, color=tokens.plot_grid, linewidth=0.6, alpha=1.0)
    ax.set_axisbelow(True)


def style_legend(legend, tokens) -> None:
    if legend is None:
        return
    frame = legend.get_frame()
    frame.set_facecolor(tokens.plot_axes_bg)
    frame.set_edgecolor(tokens.plot_grid)
    frame.set_alpha(0.92)
    for text in legend.get_texts():
        text.set_color(tokens.plot_text)


def publication_tokens():
    from hmfit_gui_qt.style.tokens import LIGHT_TOKENS

    return LIGHT_TOKENS


__all__ = [
    "FIT_ACCENT", "SERIES_COLORS", "SeriesColors", "pair_key", "publication_tokens", "resolve_color",
    "style_axes", "style_figure", "style_grid", "style_legend",
]
