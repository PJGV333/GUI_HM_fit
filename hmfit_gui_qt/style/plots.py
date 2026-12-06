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


# ---- Observed vs fitted --------------------------------------------------------------
# What the instrument measured is drawn as discrete markers (never joined); what the model
# predicts is an independent dashed line without markers, in a shade of the same hue moved
# towards the text colour (darker on light backgrounds, lighter on dark ones) and drawn
# above the markers, so it can be followed even through their centres.
ROLE_OBSERVED = "observed"
ROLE_FIT = "fit"
FIT_LINEWIDTH = 1.3
FIT_DASHES = (5.0, 2.2)          # in units of the line width: readable dashes
FIT_SHADE = 0.38                 # share of the text colour mixed into the fit line
OBSERVED_TINT = 0.55             # share of the background mixed into the marker fill
OBSERVED_MARKERSIZE = 5.5
# Several runs on one plot: one marker fill per run (the colour names the channel).
RUN_FILLS = ("tint", "none", "solid")
_FIT_SUFFIX = re.compile(r"\s*(fit|fitted|calc|model)\s*$", re.IGNORECASE)
_OBS_SUFFIX = re.compile(r"\s*(obs|observed|exp|data)\s*$", re.IGNORECASE)
STYLE_KEYS = ("role", "legend_label", "run", "run_index")


def _rgb(color) -> tuple[float, float, float]:
    from matplotlib.colors import to_rgb

    return to_rgb(color)


def mix(color, other, weight: float) -> str:
    """``color`` moved towards ``other`` by ``weight`` (0 keeps ``color``)."""
    from matplotlib.colors import to_hex

    a, b = _rgb(color), _rgb(other)
    w = max(0.0, min(1.0, float(weight)))
    return to_hex(tuple((1.0 - w) * x + w * y for x, y in zip(a, b)))


def series_role(mode: str, label: str, style: dict | None = None) -> str | None:
    """'observed', 'fit' or None for one series (an explicit ``style['role']`` wins)."""
    role = (style or {}).get("role")
    if role in (ROLE_OBSERVED, ROLE_FIT):
        return role
    text = str(label or "").lstrip("_")
    if mode == "markers":
        return ROLE_OBSERVED
    if mode == "lines" and _FIT_SUFFIX.search(text):
        return ROLE_FIT
    return None


def observed_style(color: str, tokens, *, run_index: int = 0) -> dict:
    fill = RUN_FILLS[int(run_index) % len(RUN_FILLS)]
    face = {"tint": mix(color, tokens.plot_axes_bg, OBSERVED_TINT), "none": "none", "solid": color}[fill]
    return {
        "linestyle": "None",
        "markersize": OBSERVED_MARKERSIZE,
        "markeredgewidth": 1.0,
        "markeredgecolor": color,
        "markerfacecolor": face,
        "zorder": 2.0,
    }


def fit_color(color: str, tokens) -> str:
    return mix(color, tokens.plot_text, FIT_SHADE)


def fit_style(color: str, tokens) -> dict:
    return {
        "color": fit_color(color, tokens),
        "linewidth": FIT_LINEWIDTH,
        "linestyle": (0, FIT_DASHES),
        "marker": "None",
        "dash_capstyle": "butt",
        "zorder": 3.0,
    }


def legend_label_for(label: str) -> str:
    """'410 obs' -> '410': the legend names the signal; the key says observed / fit."""
    text = str(label or "").lstrip("_")
    return _OBS_SUFFIX.sub("", text).strip() or text


def key_handles(tokens, *, runs: list[tuple[str, int]] | None = None):
    """Legend entries explaining the visual code: run fills, then Observed and Fit."""
    from matplotlib.lines import Line2D

    neutral = tokens.plot_spine
    handles, labels = [], []
    for name, index in runs or []:
        handles.append(Line2D([], [], marker="o", **observed_style(neutral, tokens, run_index=index)))
        labels.append(str(name))
    handles.append(Line2D([], [], marker="o", **observed_style(neutral, tokens)))
    labels.append("Observed")
    handles.append(Line2D([], [], **fit_style(neutral, tokens)))
    labels.append("Fit")
    return handles, labels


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
    "FIT_DASHES", "FIT_LINEWIDTH", "ROLE_FIT", "ROLE_OBSERVED", "RUN_FILLS", "STYLE_KEYS", "fit_color",
    "fit_style", "key_handles", "legend_label_for", "mix", "observed_style", "series_role",
    "FIT_ACCENT", "SERIES_COLORS", "SeriesColors", "pair_key", "publication_tokens", "resolve_color",
    "style_axes", "style_figure", "style_grid", "style_legend",
]
