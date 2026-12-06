"""Acid-base workspace plots, drawn with the shared Phase 4 style.

Observations are markers only; model predictions are thin dashed lines (``fit_style``) whose
coordinates come from the core. Species distributions are model curves (solid), labelled
with where their constants come from.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from matplotlib.lines import Line2D

from hmfit_gui_qt.style.plots import (
    SERIES_COLORS,
    fit_style,
    key_handles,
    mix,
    observed_style,
    style_axes,
    style_figure,
    style_grid,
    style_legend,
)


@dataclass
class TitrationView:
    volumes: np.ndarray
    observed: np.ndarray
    unit: str                                    # "pH", "pH*" or "mV"
    included: np.ndarray | None = None
    model_x: np.ndarray | None = None            # fine grid (or the measured volumes)
    model_y: np.ndarray | None = None
    residuals: np.ndarray | None = None          # observed − model at the measured volumes
    model_label: str = "Fit"
    name: str = ""


@dataclass
class DistributionView:
    pH: np.ndarray
    fractions: np.ndarray
    labels: list[str]
    pka_steps: list[float]
    source: str                                  # "Fitted to ..." / "Entered (not fitted)"
    measured_range: tuple[float, float] | None = None
    x_label: str = "pH"
    extra: dict[str, Any] = field(default_factory=dict)


def _finish(ax, tokens, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    style_grid(ax, tokens)


def _y_label(unit: str) -> str:
    return {"mV": "E (mV)", "pH*": "pH* (measured)"}.get(unit, "pH")


def draw_titration(figure, tokens, view: TitrationView, *, show_model: bool = True) -> None:
    figure.clear()
    style_figure(figure, tokens)
    ax = figure.add_subplot(111)
    style_axes(ax, tokens)
    color = SERIES_COLORS[0]
    inc = np.ones(view.volumes.shape, bool) if view.included is None else np.asarray(view.included, bool)
    ax.plot(view.volumes[inc], view.observed[inc], marker="o", **observed_style(color, tokens))
    if (~inc).any():
        ax.plot(view.volumes[~inc], view.observed[~inc], marker="x", linestyle="None",
                color=tokens.plot_spine, markersize=5, zorder=2)
    handles, labels = [], []
    if show_model and view.model_x is not None and view.model_y is not None:
        ax.plot(view.model_x, view.model_y, **fit_style(color, tokens))
        h, l = key_handles(tokens)
        handles, labels = h, l
        labels[-1] = view.model_label
    else:
        handles = [Line2D([], [], marker="o", **observed_style(tokens.plot_spine, tokens))]
        labels = ["Observed"]
    if (~inc).any():
        handles.append(Line2D([], [], marker="x", linestyle="None", color=tokens.plot_spine))
        labels.append("Excluded")
    style_legend(ax.legend(handles, labels, loc="best", fontsize=9, handlelength=2.6), tokens)
    title = "Titration" + (f" · {view.name}" if view.name else "")
    _finish(ax, tokens, title, "Titrant volume added (mL)", _y_label(view.unit))
    figure.tight_layout(pad=1.2)


def draw_residuals(figure, tokens, view: TitrationView) -> None:
    figure.clear()
    style_figure(figure, tokens)
    ax = figure.add_subplot(111)
    style_axes(ax, tokens)
    ax.axhline(0.0, color=tokens.plot_spine, linewidth=0.9, zorder=1)
    if view.residuals is not None:
        inc = np.ones(view.volumes.shape, bool) if view.included is None else np.asarray(view.included, bool)
        ax.plot(view.volumes[inc], np.asarray(view.residuals)[inc] if view.residuals.size == inc.size
                else view.residuals, marker="o", **observed_style(SERIES_COLORS[0], tokens))
    unit = "mV" if view.unit == "mV" else "pH"
    _finish(ax, tokens, "Residuals (observed − model)", "Titrant volume added (mL)", f"Residual ({unit})")
    figure.tight_layout(pad=1.2)


def draw_distribution(figure, tokens, view: DistributionView) -> None:
    figure.clear()
    style_figure(figure, tokens)
    ax = figure.add_subplot(111)
    style_axes(ax, tokens)
    x = np.asarray(view.pH, float)
    if view.measured_range is not None:
        lo, hi = view.measured_range
        ax.axvspan(lo, hi, color=mix(tokens.accent, tokens.plot_axes_bg, 0.86), zorder=0, linewidth=0,
                   label="pH measured")
    for i, label in enumerate(view.labels):
        ax.plot(x, view.fractions[:, i], color=SERIES_COLORS[i % len(SERIES_COLORS)], linewidth=1.9,
                label=label, zorder=3)
    names = list(view.extra.get("pka_labels") or [])
    for i, value in enumerate(view.pka_steps):
        if np.isfinite(value) and x.min() <= value <= x.max():
            ax.axvline(value, color=tokens.plot_spine, linewidth=0.8, linestyle=(0, (1.5, 2.5)), zorder=2)
            tag = f"{names[i]} {value:.2f}" if i < len(names) else f"{value:.2f}"
            ax.text(value, 1.015, tag, ha="center", va="bottom", fontsize=8,
                    color=tokens.plot_text, transform=ax.get_xaxis_transform(), clip_on=False)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(float(x.min()), float(x.max()))
    style_legend(ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9, frameon=True), tokens)
    ax.set_title(f"Species distribution · {view.source}", fontsize=11, pad=16)
    ax.set_xlabel(view.x_label)
    ax.set_ylabel("Fraction of the analyte")
    style_grid(ax, tokens)
    figure.tight_layout(pad=1.2)


def draw_distribution_vs_volume(figure, tokens, volumes, fractions, labels, source: str) -> None:
    figure.clear()
    style_figure(figure, tokens)
    ax = figure.add_subplot(111)
    style_axes(ax, tokens)
    for i, label in enumerate(labels):
        ax.plot(volumes, fractions[:, i], color=SERIES_COLORS[i % len(SERIES_COLORS)], linewidth=1.9, label=label)
    ax.set_ylim(-0.02, 1.02)
    style_legend(ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9), tokens)
    _finish(ax, tokens, f"Species during the titration · {source}", "Titrant volume added (mL)",
            "Fraction of the analyte")
    figure.tight_layout(pad=1.2)


def model_curve(project, index: int, record, *, points: int = 400, check_x=None, check_y=None):
    """Model titration curve on a fine volume grid, from the core with the given constants.

    The grid contains the measured volumes; the curve is accepted only if it reproduces the
    core's own calculated values there (``check_y``, in pH) within 1e-6 pH. Returns
    (volumes_mL, pH) or None.
    """
    from hmfit_core.potentiometry import PotentiometryExperiment, simulate_pH_titration

    from hmfit_gui_qt.acid_base.chemistry import make_system

    t = project.titrations[index]
    vols = np.asarray(t.volumes_mL, float)
    if vols.size < 2:
        return None
    other = dict(getattr(record, "other_parameters", {}) or {})
    conc = float(other.get("analyte_concentration", t.analyte_concentration_M))
    titrant = float(other.get("titrant_concentration", t.titrant_concentration_M))
    offset = float(other.get("volume_offset", t.volume_offset_mL))
    pkw = float(other.get("pKw", project.medium.pkw))
    steps = list(record.pka_steps)
    if not steps or not all(np.isfinite(steps)):
        return None
    system = make_system(project.chemistry.name, project.chemistry.base_charge, steps,
                         concentration=conc, pkw=pkw, temperature_k=project.medium.temperature_k)
    grid = np.union1d(vols, np.linspace(float(vols.min()), float(vols.max()), int(points)))
    opts: dict[str, Any] = {"volume_offset": offset}
    if t.strong_acid_added_M:
        opts["initial_strong_charge"] = -float(t.strong_acid_added_M)
    exp = PotentiometryExperiment(initial_volume=float(t.initial_volume_mL), titrant_volumes=grid,
                                  analyte_concentration=conc, titrant_concentration=titrant,
                                  titrant_type=t.titrant_type, temperature=project.medium.temperature_k)
    try:
        pH = simulate_pH_titration(exp, system, opts)
    except Exception:
        return None
    if check_x is not None and check_y is not None:
        at = pH[np.searchsorted(grid, np.asarray(check_x, float))]
        if at.shape != np.asarray(check_y).shape or np.nanmax(np.abs(at - np.asarray(check_y, float))) > 1e-6:
            return None
    return grid, pH


def to_response(pH: np.ndarray, unit: str, e0: float | None, slope: float | None) -> np.ndarray:
    """Model pH in the measured unit (the core's E = E0 + s·pH for potentials)."""
    if unit != "mV":
        return np.asarray(pH, float)
    from hmfit_core.potentiometry import electrode_emf_from_pH

    return electrode_emf_from_pH(np.asarray(pH, float), electrode_e0=e0, electrode_slope=slope)


__all__ = [
    "TitrationView", "DistributionView", "draw_titration", "draw_residuals", "draw_distribution",
    "draw_distribution_vs_volume", "model_curve", "to_response",
]
