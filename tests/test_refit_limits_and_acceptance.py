"""Full-refit bootstrap: the refit limits reach the optimizer with a defined meaning, the
validated defaults are kept when no custom limit is requested, and a replicate is accepted
only when its final checks pass (docs/BOOTSTRAP_STRATEGIES.md, "Refit limits").
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "validation"))

from hmfit_core.optimization import local as L


def test_trf_refit_options_semantics():
    opts, src = L.trf_refit_options()
    assert src == "validated TRF defaults"
    assert (opts["ftol"], opts["xtol"], opts["gtol"], opts["max_nfev"]) == (1e-12, 1e-12, 1e-10, None)
    opts, src = L.trf_refit_options(40, 1e-6)
    assert (opts["ftol"], opts["xtol"], opts["gtol"], opts["max_nfev"]) == (1e-6, 1e-6, 1e-6, 40)
    assert src.startswith("custom")
    opts, src = L.trf_refit_options(defaults={"ftol": 1e-10, "xtol": 1e-10, "gtol": 1e-10})
    assert opts["gtol"] == 1e-10 and src == "main-fit settings"
    assert L.minimize_refit_options() == (30, 1e-8, "historical bootstrap defaults")
    with pytest.raises(ValueError):
        L.trf_refit_options(0, None)


@pytest.fixture(scope="module")
def spectro_ctx():
    from bootstrap_benchmark import build_context
    with tempfile.TemporaryDirectory() as tmp:
        return build_context("trf", tmp)


def _capture_trf(monkeypatch):
    seen = []
    real = L.trf_fit

    def spy(model, x0, bounds=None, **kw):
        seen.append(dict(kw))
        return real(model, x0, bounds, **kw)
    monkeypatch.setattr(L, "trf_fit", spy)
    return seen


def test_spectroscopy_trf_refit_receives_the_limits(spectro_ctx, monkeypatch):
    from hmfit_core.processors.spectroscopy_refit import SpectroscopyRefit
    seen = _capture_trf(monkeypatch)
    refit = SpectroscopyRefit(spectro_ctx)
    Y, k = np.asarray(spectro_ctx["Y"]), np.asarray(spectro_ctx["k_hat"], float)
    theta, ok, info = refit(Y, k)
    assert ok and seen[-1]["max_nfev"] is None and seen[-1]["ftol"] == 1e-12 and seen[-1]["gtol"] == 1e-10
    assert info["refit_settings"]["source"] == "validated TRF defaults"
    checks = info["acceptance_checks"]
    assert checks["optimizer"] == checks["speciation"] == checks["mass_balance"] == "passed"
    assert checks["inner_solver"] in ("passed", "not_assessed")
    theta2, ok2, info2 = refit(Y, k + 0.3, max_iter=1, tol=1e-6)
    assert seen[-1]["max_nfev"] == 1 and seen[-1]["ftol"] == seen[-1]["xtol"] == seen[-1]["gtol"] == 1e-6
    assert info2["refit_settings"]["max_nfev"] == 1
    assert not ok2 and info2["failure_reason"] == "optimization_failed"   # 1 evaluation: not converged


def test_spectroscopy_final_objective_is_the_optimized_estimator(spectro_ctx):
    """final_rms (acceptance and Robust ranking) equals the norm of the residual TRF minimized."""
    from hmfit_core.processors.spectroscopy_processor import spectro_residual_model
    from hmfit_core.processors.spectroscopy_refit import SpectroscopyRefit
    from hmfit_core.solvers import NewtonRaphson

    Y, k = np.asarray(spectro_ctx["Y"]), np.asarray(spectro_ctx["k_hat"], float)
    for mode, extra in (("unconstrained", {}), ("soft_penalty", {"weight_regularization_mode": "absolute"})):
        ctx = dict(spectro_ctx, eps_solver_mode=mode, mu=1e-2 if mode != "unconstrained" else 0.0,
                   regularization=None, **extra)
        theta, ok, info = SpectroscopyRefit(ctx)(Y, k)
        assert ok, info
        solver = NewtonRaphson(np.asarray(ctx["C_T"]), np.asarray(ctx["modelo_solver"]), [], "Free")
        model = spectro_residual_model(solver=solver, y_transposed=Y.T, weights_row=np.ones((1, Y.shape[0])),
                                       eps_solver_mode=mode, eps_mu=float(ctx["mu"]), delta_mode="off",
                                       delta_rel=0.01, alpha_smooth=0.0, smooth_matrix=None, abs_group_map=None,
                                       weight_regularization_mode=ctx.get("weight_regularization_mode", "legacy"))
        assert info["final_rms"] == pytest.approx(float(np.linalg.norm(model.residual(theta))), rel=1e-10)


@pytest.mark.parametrize("status,ok_expected,reason", [("not_converged", False, "inner_solver_not_converged"),
                                                       ("not_verified", True, None)])
def test_inner_solver_failure_discards_but_unassessed_does_not(spectro_ctx, monkeypatch, status, ok_expected,
                                                               reason):
    import hmfit_core.processors.spectroscopy_processor as SP
    from hmfit_core.processors.spectroscopy_refit import SpectroscopyRefit
    monkeypatch.setattr(SP, "spectral_inner_optimality",
                        lambda *a, **k: {"status": status, "reason": "test: " + status})
    theta, ok, info = SpectroscopyRefit(spectro_ctx)(np.asarray(spectro_ctx["Y"]),
                                                     np.asarray(spectro_ctx["k_hat"], float))
    assert ok is ok_expected
    assert info["acceptance_checks"]["inner_solver"] == ("failed" if status == "not_converged" else "not_assessed")
    assert info.get("failure_reason") == reason


def test_robust_selects_only_valid_starts(spectro_ctx, monkeypatch):
    """A start whose inner solution fails is never selected, even with the lowest objective."""
    from hmfit_core.processors.spectroscopy_refit import SpectroscopyRefit
    from hmfit_core.utils.errors import _ReplicateTask

    refit = SpectroscopyRefit(spectro_ctx)

    def flaky(data, theta0, max_iter=None, tol=None):
        th, ok, info = refit(data, theta0, max_iter, tol)
        if not np.allclose(theta0, task.theta_hat):          # every non-theta_hat start "fails inside"
            info = dict(info, objective=0.0, final_rms=0.0, failure_reason="inner_solver_not_converged")
            ok = False
        return th, ok, info
    k = np.asarray(spectro_ctx["k_hat"], float)
    task = _ReplicateTask(k, lambda rng, wild=None: np.asarray(spectro_ctx["Y"]), flaky, 3, "rademacher", None, None,
                          "robust", bounds=[(0, 8), (0, 12)])
    rec = task(0)
    assert rec["ok"] and rec["selected_start"] == "theta_hat"


def test_acid_base_refit_limits(monkeypatch):
    import hmfit_core.acid_base_errors as ABE
    seen = []
    real = ABE.least_squares

    def spy(*a, **kw):
        seen.append({k: kw.get(k) for k in ("xtol", "ftol", "gtol", "max_nfev")})
        return real(*a, **kw)
    monkeypatch.setattr(ABE, "least_squares", spy)
    ctx = _acid_base_ctx()
    theta = np.asarray(ctx["theta_hat"], float)
    data = np.asarray(ctx["dataset"]["signal_observed"], float)
    _, ok, info = ABE._AcidBaseRefit(ctx)(data, theta)
    assert ok and seen[-1] == {"xtol": 1e-10, "ftol": 1e-10, "gtol": 1e-10, "max_nfev": None}
    assert info["refit_settings"]["source"] == "main-fit settings"
    ABE._AcidBaseRefit(ctx)(data, theta, max_iter=25, tol=1e-7)
    assert seen[-1] == {"xtol": 1e-7, "ftol": 1e-7, "gtol": 1e-7, "max_nfev": 25}


def _acid_base_ctx():
    from hmfit_core.run_acid_base import run_acid_base
    pH = np.linspace(2, 12, 21)
    wl = np.linspace(250, 450, 40)
    beta = 10.0 ** np.cumsum([9.0, 5.0])
    h = 10.0 ** -pH
    frac = np.vstack([np.ones_like(h), beta[0] * h, beta[1] * h * h]).T
    frac /= frac.sum(axis=1, keepdims=True)
    eps = np.vstack([np.exp(-((wl - c) / 30.0) ** 2) for c in (300, 350, 400)])
    Y = frac @ eps + np.random.default_rng(5).normal(scale=1e-3, size=(pH.size, wl.size))
    run = run_acid_base({"data_type": "spectroscopy", "known_pH": pH.tolist(), "signal_matrix": Y.tolist(),
                         "channel_values": wl.tolist(), "pka_initial": "8.5,5.5", "analyte_concentration": 1e-3,
                         "base_charge": -2, "baseline": False}, progress_cb=lambda m: None)
    return run["errors_context"]


def test_error_panel_sends_limits_only_when_custom():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from hmfit_gui_qt.widgets.error_analysis_widget import ErrorAnalysisWidget
    app = QApplication.instance() or QApplication([])  # noqa: F841
    w = ErrorAnalysisWidget(lambda payload, **k: {})
    w.set_errors_context({"analysis_kind": "spectroscopy", "parameter_names": ["pKa1"]})
    w.combo_error_method.setCurrentIndex(w.combo_error_method.findData("bootstrap_full_refit_audit"))
    opts = w._collect_errors_options()
    assert opts["max_iter"] is None and opts["tol"] is None and not w.spin_error_max_iter.isEnabled()
    w.chk_error_custom_limits.setChecked(True)
    w.spin_error_max_iter.setValue(400)
    w.spin_error_tol.setValue(1e-7)
    opts = w._collect_errors_options()
    assert opts["max_iter"] == 400 and opts["tol"] == pytest.approx(1e-7) and w.spin_error_max_iter.isEnabled()
