"""Phase 5: 'Suggest initial values', new-project defaults, multi-start defaults."""
from __future__ import annotations

import io
import contextlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hmfit_core.optimization.search import guided_parameters, suggest_initial_values  # noqa: E402

# components x species (H, G, HG, HG2, H2G)
M4 = np.array([[1, 0, 1, 1, 2], [0, 1, 1, 2, 1]], float)
T = np.column_stack([np.full(12, 1e-3), np.linspace(0, 3e-3, 12)])


def test_suggestion_is_the_guided_start_and_respects_fixed_and_bounds():
    g = guided_parameters(M4, T)
    out = suggest_initial_values(M4, T, n_params=3, bounds=[(0, 9), (0, 18), (0, 18)], fixed_mask=[False] * 3)
    np.testing.assert_allclose(out["values"], g)
    assert out["seed"] is None and "Deterministic" in out["procedure"]
    out = suggest_initial_values(M4, T, n_params=3, bounds=[(0, 9), (0, 1.0), (0, 18)],
                                 fixed_mask=[False, False, True], current=[1.0, 2.0, 7.25])
    assert out["values"][2] == 7.25 and out["kept_fixed"] == [2]          # fixed constant kept
    assert out["values"][1] == 1.0 and out["clipped_to_bounds"] == [1]    # clipped to its upper bound
    out = suggest_initial_values(M4, T, n_params=3, bounds=[(0, 9), (5.0, 5.0), (0, 18)], current=[1, 2, 3])
    assert out["values"][1] == 2.0 and 1 in out["kept_fixed"]           # lo == hi is fixed


def test_suggestion_respects_the_parameterization():
    M2 = np.array([[1, 0, 1, 1], [0, 1, 1, 2]], float)
    lb = guided_parameters(M2, T)
    step = suggest_initial_values(M2, T, model_settings="Step by step", n_params=2)["values"]
    np.testing.assert_allclose(np.cumsum(step), lb)                     # stepwise log K
    nc = suggest_initial_values(M2, T, model_settings="Non-cooperative", n_params=1)["values"]
    assert len(nc) == 1
    Tr = np.array([[1.0, 0.0], [1.0, 1.0]])                              # log beta = Tr theta
    tr = suggest_initial_values(M2, T, transform=Tr, n_params=2)["values"]
    np.testing.assert_allclose(Tr @ np.asarray(tr), lb, atol=1e-12)
    assert suggest_initial_values(M2, T, transform=Tr, n_params=2)["reaction_transform"] is True


@pytest.fixture(scope="module")
def golden(tmp_path_factory):
    from test_spectro_golden_regression import _base_config, _build_dataset
    path = tmp_path_factory.mktemp("sug") / "golden.xlsx"
    _build_dataset(path, seed=1)
    cfg = _base_config(path)
    cfg.update(render_graphs=False, mu=0.0)
    return cfg


def test_api_suggestion_equals_the_fit_guided_start_and_default_multistart(golden):
    from hmfit_core import run_spectroscopy
    from hmfit_core.api import suggest_spectroscopy_initial_values
    cfg = dict(golden, optimizer="trf", optimization_strategy="multistart")
    sug = suggest_spectroscopy_initial_values(cfg)
    with contextlib.redirect_stdout(io.StringIO()):
        out = run_spectroscopy(cfg)
    v = out["optimization_validation"]
    np.testing.assert_allclose(sug["values"], v["diagnostics"]["guided_start"])
    assert any("5 guided starts" in line for line in v["search_log"])     # validated default
    with contextlib.redirect_stdout(io.StringIO()):
        sob = run_spectroscopy(dict(cfg, strategy_options={"start_kind": "sobol", "n_starts": 4}))
    assert any("Sobol" in line for line in sob["optimization_validation"]["search_log"])
    with pytest.raises(ValueError, match="start kind"):
        run_spectroscopy(dict(cfg, strategy_options={"start_kind": "magic"}))


@pytest.mark.gui
def test_gui_suggestion_runs_off_the_main_thread_and_applies_only_after_review(golden, monkeypatch):
    from PySide6.QtCore import QCoreApplication, QThread
    from PySide6.QtWidgets import QApplication
    from hmfit_gui_qt.tabs.spectroscopy_tab import SpectroscopyTab
    import hmfit_core.api as api
    app = QApplication.instance() or QApplication([])
    tab = SpectroscopyTab()
    try:
        assert tab.model_opt_plots.combo_optimizer.currentText() == "trf"      # new-project default
        assert tab.model_opt_plots.get_strategy()[0] == "local"
        assert tab.model_opt_plots.combo_algorithm.currentText() == "Newton-Raphson"
        assert not tab.model_opt_plots.btn_suggest.isHidden()
        threads = []
        real = api.suggest_spectroscopy_initial_values

        def spy(config, progress_cb=None, cancel=None):
            threads.append(QThread.currentThread())
            return real(config, progress_cb=progress_cb, cancel=cancel)
        monkeypatch.setattr("hmfit_gui_qt.tabs.spectroscopy_tab.suggest_spectroscopy_initial_values", spy)
        monkeypatch.setattr(tab, "_collect_config", lambda: dict(golden, initial_k=[1.0], bounds=[(0.0, 6.0)],
                                                                  fixed_mask=[False]))
        tab.model_opt_plots.set_model_dimensions(2, 1)
        tab.model_opt_plots.set_optimization(initial_k=[1.0], bounds=[(0.0, 6.0)], fixed_mask=[False])
        before_result = tab._last_result
        decisions = [False, True]
        monkeypatch.setattr(tab, "_confirm_suggestion", lambda result: decisions.pop(0))
        for expect in (1.0, None):
            tab._on_suggest_initial_values()
            assert tab._suggest_worker is not None                           # returned at once
            for _ in range(400):
                app.processEvents()
                if tab._suggest_worker is None:
                    break
                QThread.msleep(10)
            assert tab._suggest_worker is None
            k = tab.model_opt_plots.get_optimization()[0][0]
            if expect is not None:
                assert k == expect                                           # declined: table unchanged
            else:
                assert k == pytest.approx(3.016797346900068)                 # applied after review
        assert threads and all(t is not QCoreApplication.instance().thread() for t in threads)
        assert tab._last_result is before_result and tab._worker is None    # no fit started, no result touched
    finally:
        tab.close()
        tab.deleteLater()
        app.processEvents()


@pytest.mark.gui
def test_saved_projects_keep_their_explicit_settings():
    from PySide6.QtWidgets import QApplication
    from hmfit_gui_qt.tabs.spectroscopy_tab import SpectroscopyTab
    app = QApplication.instance() or QApplication([])
    tab = SpectroscopyTab()
    try:
        opts = tab._legacy_strategy_options({"optimization_strategy": "multistart", "initial_k": [1, 2],
                                             "fixed_mask": [False, True]})
        assert opts == {"start_kind": "sobol", "n_starts": 4}                # old meaning kept (2p + 2)
        assert tab._legacy_strategy_options({"optimization_strategy": "multistart",
                                             "strategy_options": {"start_kind": "guided", "n_starts": 5}}) \
            == {"start_kind": "guided", "n_starts": 5}
        tab.reset_tab()
        assert tab.model_opt_plots.combo_optimizer.currentText() == "trf"
    finally:
        tab.close()
        tab.deleteLater()
        app.processEvents()
