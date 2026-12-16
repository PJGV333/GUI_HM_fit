"""Unconstrained (OLS / WLS) absorptivities, the default of new Spectroscopy projects, the
negative-absorptivity diagnostic and the exact QR row reduction of the residual model."""
from __future__ import annotations

import numpy as np
import pytest

from hmfit_core.processors import spectroscopy_processor as sp


def _design(seed=3, m=14, s=3, nw=40):
    rng = np.random.default_rng(seed)
    C = np.abs(rng.normal(size=(m, s))) * 1e-3
    E = rng.normal(size=(s, nw)) * 1e3          # absorptivities of either sign
    Y = C @ E + rng.normal(0.0, 1e-3, size=(m, nw))
    return C, E, Y


def test_unconstrained_is_ordinary_least_squares_with_negative_values():
    C, E, Y = _design()
    A, lb = sp._solve_absorptivities(C, Y, eps_solver_mode="unconstrained", mu=1e-2, delta_mode="relative")
    assert lb is None
    np.testing.assert_allclose(A, np.linalg.lstsq(C, Y, rcond=None)[0], rtol=0, atol=1e-9)
    assert np.any(A < 0)


def test_unconstrained_per_point_weights_grouped_equals_column_loop():
    C, E, Y = _design(nw=30)
    rng = np.random.default_rng(4)
    W = np.empty_like(Y)
    W[:, :10] = 1.0 + rng.random(Y.shape[0])[:, None]            # one shared profile
    W[:, 10:20] = 2.5 * W[:, :10]                                # proportional profile
    W[:, 20:] = 1.0 + rng.random((Y.shape[0], 10))               # all different
    W[3, 25] = 0.0                                               # one excluded observation
    A, _ = sp._solve_absorptivities(C, Y, eps_solver_mode="unconstrained", weights_row=W)
    ref = np.zeros_like(A)
    for j in range(Y.shape[1]):
        idx = W[:, j] > 0
        ref[:, j] = np.linalg.lstsq(C[idx] * W[idx, j, None], Y[idx, j] * W[idx, j], rcond=None)[0]
    np.testing.assert_allclose(A, ref, rtol=1e-10, atol=1e-8)


def test_unknown_estimator_is_an_error_not_a_substitution():
    with pytest.raises(ValueError):
        sp.normalize_eps_solver_mode("softpenalty")
    assert sp.normalize_eps_solver_mode(None) == "unconstrained"
    assert sp.normalize_eps_solver_mode(None, missing="soft_penalty") == "soft_penalty"
    assert sp.normalize_eps_solver_mode("OLS") == "unconstrained"


def test_negative_absorptivity_report_ignores_rounding_and_reports_regions():
    wl = np.linspace(400, 500, 11)
    A = np.vstack([np.linspace(1.0, 2.0, 11), np.ones(11)])
    A[0, 0] = -1e-17                  # rounding of a coefficient that is zero
    A[1, 3:6] = [-0.2, -0.5, -0.1]    # a real negative region
    A[1, 9] = -0.05
    rep = sp.negative_absorptivity_report(A, ["HG", "H2G"], wl)
    first, second = rep["species"]
    assert first["n_negative"] == 0
    assert second["n_negative"] == 4 and second["min_absorptivity"] == -0.5 and second["min_at"] == 440.0
    assert second["ranges"] == [[430.0, 450.0], [490.0, 490.0]]
    assert rep["any_negative"] and "H2G" in rep["note"] and "do not invalidate" in rep["note"]


# ----------------------------------------------------------------- residual model, QR reduction
def _model(row_reduction, est=None, weights=None, nw=301):
    from validation.numerical_performance import spectro_dataset
    from validation import analytical_varpro as AV
    data = spectro_dataset(n_wl=nw)
    kw = dict(eps_solver_mode="unconstrained", eps_mu=0.0)
    kw.update(est or {})
    if weights is not None:
        kw["weights_row"] = weights
    model = AV.prod_model(data, **kw)
    if row_reduction == "auto":
        model._setup_row_reduction()
    return data, model


def test_unconstrained_analytic_jacobian_matches_finite_differences():
    data, model = _model("off")
    x = np.asarray(data["log_beta"], float) + np.array([0.2, -0.3, 0.1])
    r, J, info = model.residual_jacobian(x)
    assert info["jacobian_source"] == "analytic" and info["path"] == "ols"
    _, Jfd = model._fd_jacobian(x)
    assert np.max(np.abs(J - Jfd)) <= 1e-6 * np.max(np.abs(Jfd))


def test_qr_row_reduction_preserves_objective_normal_equations_and_fit():
    from hmfit_core.optimization.local import trf_fit
    from validation import solver_optimizer_audit as A
    rng = np.random.default_rng(0)
    w = 0.5 + rng.random(301)                                    # per-wavelength weights
    data, full = _model("off", weights=w[None, :])
    _, red = _model("auto", weights=w[None, :])
    assert red.row_reduction["active"] and red.row_reduction["rows_reduced"] == 28 * 28
    x = np.asarray(data["log_beta"], float) + np.array([0.3, -0.2, 0.2])
    r_f, J_f, _ = full.residual_jacobian(x)
    r_r, J_r, info = red.residual_jacobian(x)
    assert info["path"] == "ols-qr-reduced" and r_r.size == 28 * 28 < r_f.size
    assert np.linalg.norm(r_r) == pytest.approx(np.linalg.norm(r_f), rel=1e-12)
    assert np.linalg.norm(red.residual(x)) == pytest.approx(np.linalg.norm(full.residual(x)), rel=1e-12)
    # tolerances relative to the matrix norm (small entries can come from cancellation)
    JtJ = J_f.T @ J_f
    np.testing.assert_allclose(J_r.T @ J_r, JtJ, rtol=1e-9, atol=1e-10 * np.max(np.abs(JtJ)))
    np.testing.assert_allclose(J_r.T @ r_r, J_f.T @ r_f, rtol=1e-8, atol=1e-10 * np.linalg.norm(J_f.T @ r_f))
    box = A._box(data["model"])
    fit_f, fit_r = trf_fit(full, x, box), trf_fit(red, x, box)
    assert np.max(np.abs(fit_f.x - fit_r.x)) < 1e-8
    assert fit_r.rms == pytest.approx(fit_f.rms, rel=1e-10)


@pytest.mark.parametrize("est,weights,reason", [
    (dict(eps_solver_mode="soft_penalty", eps_mu=1e-2), None, "constrained"),
    (dict(eps_solver_mode="nnls_hard"), None, "constrained"),
    (dict(alpha_smooth=1e-3, smooth_matrix=sp._build_smoothness_laplacian(301)), None, "smoothing"),
    ({}, "per_point", "per-point"),
])
def test_qr_row_reduction_is_disabled_where_it_would_change_the_estimator(est, weights, reason):
    W = None
    if weights == "per_point":
        W = 1.0 + np.random.default_rng(1).random((28, 301))
    _, red = _model("auto", est=est, weights=W)
    assert red.row_reduction["active"] is False and reason in red.row_reduction["reason"]


def test_new_spectroscopy_project_defaults_to_unconstrained(qtbot=None):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from hmfit_gui_qt.tabs.spectroscopy_tab import SpectroscopyTab
    tab = SpectroscopyTab()
    assert tab.combo_eps_solver_mode.currentData() == "unconstrained"
    assert not tab.edit_eps_mu.isEnabled() and not tab.edit_delta_rel.isEnabled()
    assert tab.edit_alpha_smooth.text() == "0.0"
    tab.combo_eps_solver_mode.setCurrentIndex(tab.combo_eps_solver_mode.findData("soft_bound"))
    assert tab.edit_eps_mu.isEnabled() and tab.edit_delta_rel.isEnabled()
    tab.reset_tab()
    assert tab.combo_eps_solver_mode.currentData() == "unconstrained"
    tab.deleteLater()
    app.processEvents()
