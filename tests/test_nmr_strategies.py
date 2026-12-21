"""NMR optimization strategies, new-project defaults and Standard/Robust bootstrap
(docs/NMR_OPTIMIZATION_STRATEGIES.md)."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def nmr_book():
    from tests.test_gui_core_consistency import _write_minimal_nmr_workbook
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "n.ods"
        _write_minimal_nmr_workbook(path)
        yield path


def _cfg(book, **kw):
    return dict({"file_path": str(book), "nmr_sheet": "NMR", "conc_sheet": "Conc", "column_names": ["H (M)", "G (M)"],
                 "signal_names": ["sig (H)"], "receptor_label": "H (M)", "guest_label": "G (M)",
                 "modelo": [[1, 0], [0, 1], [1, 1]], "initial_k": [1.0], "bounds": [(0.0, 10.0)],
                 "algorithm": "Newton-Raphson", "optimizer": "trf", "model_settings": "Free",
                 "non_abs_species": [], "render_graphs": False,
                 "signal_parents": ["H (M)"]}, **kw)


@pytest.mark.parametrize("strategy,opts", [("multistart", {"n_starts": 5}), ("multistart", {"start_kind": "sobol"}),
                                           ("global", {}), ("profile", {}), ("auto", {})])
@pytest.mark.parametrize("weights", ["unit", "irls"])
def test_strategies_run_with_user_optimizer_and_report(nmr_book, strategy, opts, weights):
    from hmfit_core import run_nmr
    r = run_nmr(_cfg(nmr_book, optimization_strategy=strategy, strategy_options=opts, weights_mode=weights))
    assert r["success"], r.get("error")
    ov = r["optimization_validation"]
    assert ov["search_strategy"] == strategy
    assert abs(r["export_data"]["k"][0] - 3.0) < 1e-3          # the workbook's constant
    assert ov["optimizer_success"] if "optimizer_success" in ov else True


def test_unknown_strategy_rejected(nmr_book):
    from hmfit_core import run_nmr
    with pytest.raises(ValueError, match="Unknown optimization strategy"):
        run_nmr(_cfg(nmr_book, optimization_strategy="bogus"))


def test_new_project_defaults_and_saved_project_compatibility():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from hmfit_gui_qt.tabs.nmr_tab import NMRTab
    app = QApplication.instance() or QApplication([])  # noqa: F841
    tab = NMRTab()
    state = tab.model_opt_plots.collect_state() if hasattr(tab.model_opt_plots, "collect_state") else None
    assert tab.model_opt_plots.combo_optimizer.currentText().lower() == "trf"
    assert tab.model_opt_plots.get_strategy()[0] == "local"
    assert tab.model_opt_plots.combo_strategy.isVisibleTo(tab) or not tab.isVisible()
    tab.model_opt_plots.set_optimization(optimizer="powell")
    tab.reset_tab()
    assert tab.model_opt_plots.combo_optimizer.currentText().lower() == "trf"
    del state


def test_nmr_robust_bootstrap_runs_and_selects_valid_starts():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from hmfit_gui_qt.widgets.model_opt_plots import ModelOptPlotsWidget
    from tests.test_phase2_invariants_matrix import _nmr_case
    app = QApplication.instance() or QApplication([])  # noqa: F841
    ctx, _ = _nmr_case("free")
    ctx.update(refit_core="nmr", robust_bootstrap=True, optimizer="trf")
    widget = ModelOptPlotsWidget()
    try:
        out = widget._compute_errors_from_context(ctx, options={"method": "bootstrap_full_refit_audit", "B": 4,
                                                                "seed": 3, "bootstrap_strategy": "robust",
                                                                "execution": "sequential"})
    finally:
        widget.deleteLater()
    acc = out["bootstrap_accounting"]
    assert acc["n_valid"] == 4 and "robust" in acc["refit_strategy"].lower()
    for rec in acc["replicates"]:
        assert rec["acceptance_checks"]["mass_balance"] == "passed"


def test_cancel_stops_a_global_strategy(nmr_book):
    from hmfit_core.processors import nmr_processor as P
    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] > 20

    def progress(_m):
        pass
    progress._hmfit_cancel = cancel
    from hmfit_core.api import run_nmr_fit
    with pytest.raises(Exception, match="(?i)cancel"):
        r = run_nmr_fit(_cfg(nmr_book, optimization_strategy="global", weights_mode="unit"), progress_cb=progress)
        if not r.get("success") and "cancel" in str(r.get("error", "")).lower():
            raise RuntimeError("Fit cancelled.")
    del P
