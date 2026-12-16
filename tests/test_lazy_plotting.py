"""Lazy plotting (docs/LAZY_PLOTTING.md): fits run from the GUI do not render PNG copies; every
page is still listed and drawn on first display; deferred acid-base figures are the same
drawing as the eager ones and are cached in the result once drawn."""
from __future__ import annotations

import base64

import numpy as np
import pytest

from hmfit_core.run_acid_base import graph_png, render_graph_spec, run_acid_base


def _ab_cfg(**extra):
    pH = np.linspace(2, 12, 21)
    wl = np.linspace(250, 450, 30)
    beta = 10.0 ** np.cumsum([9.0, 5.0])
    h = 10.0 ** -pH
    frac = np.vstack([np.ones_like(h), beta[0] * h, beta[1] * h * h]).T
    frac /= frac.sum(axis=1, keepdims=True)
    eps = np.vstack([np.exp(-((wl - c) / 30.0) ** 2) for c in (300, 350, 400)])
    Y = frac @ eps + np.random.default_rng(5).normal(scale=1e-3, size=(pH.size, wl.size))
    return dict({"data_type": "spectroscopy", "known_pH": pH.tolist(), "signal_matrix": Y.tolist(),
                 "channel_values": wl.tolist(), "pka_initial": "8.5,5.5", "analyte_concentration": 1e-3,
                 "base_charge": -2, "baseline": False}, **extra)


def test_acid_base_deferred_pages_match_eager():
    eager = run_acid_base(_ab_cfg(), progress_cb=lambda m: None)
    lazy = run_acid_base(_ab_cfg(defer_graphs=True), progress_cb=lambda m: None)
    assert [p["id"] for p in lazy["availablePlots"]] == [p["id"] for p in eager["availablePlots"]]
    assert all(v == "" for v in lazy["graphs"].values())
    assert set(lazy["graph_specs"]) == {k for k, v in eager["graphs"].items() if v}
    np.testing.assert_allclose([c["value"] if "value" in c else c.get("pKa", 0) for c in lazy["constants"]],
                               [c["value"] if "value" in c else c.get("pKa", 0) for c in eager["constants"]])
    png = graph_png(lazy, "fit")
    assert base64.b64decode(png)[:8] == b"\x89PNG\r\n\x1a\n"
    assert lazy["graphs"]["fit"] == png                     # cached in the result
    assert graph_png(lazy, "fit") is png or graph_png(lazy, "fit") == png
    # the deferred drawing is the eager drawing
    assert render_graph_spec(lazy["graph_specs"]["residuals"]) == eager["graphs"]["residuals"]


def test_acid_base_tab_draws_deferred_page_on_display():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from hmfit_gui_qt.tabs.acid_base_tab import AcidBaseTab
    app = QApplication.instance() or QApplication([])  # noqa: F841
    tab = AcidBaseTab()
    result = run_acid_base(_ab_cfg(defer_graphs=True), progress_cb=lambda m: None)
    tab._last_result = result
    tab._build_plot_pages(result)
    assert [k for k, _ in tab._plot_pages] == ["fit", "residuals", "species_pH"]
    tab._plot_index = 1
    tab._render_current_plot()
    assert result["graphs"]["residuals"] and not result["graphs"]["species_pH"]   # only the opened page


def test_spectroscopy_pages_listed_without_pngs(tmp_path):
    from test_runtime_optimizations import _base_spectro_config, _build_spectro_dataset

    from hmfit_core import run_spectroscopy
    book = tmp_path / "s.xlsx"
    _build_spectro_dataset(book)
    cfg = _base_spectro_config(book)
    a = run_spectroscopy(dict(cfg, render_graphs=True, render_quality="preview"))
    b = run_spectroscopy(dict(cfg, render_graphs=False, render_quality="preview"))
    assert [p["id"] for p in a["availablePlots"]] == [p["id"] for p in b["availablePlots"]]
    assert "spec_fit_overlay" in [p["id"] for p in b["availablePlots"]]
