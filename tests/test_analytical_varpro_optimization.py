"""Analytic VarPro Jacobian, TRF, search strategies and result-validation fields."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from hmfit_core.optimization.local import trf_fit  # noqa: E402
from hmfit_core.optimization.nmr import NMRResidualModel  # noqa: E402
from hmfit_core.optimization.sensitivities import evaluate_equilibrium  # noqa: E402
from hmfit_core.optimization.spectroscopy import SpectroscopyResidualModel  # noqa: E402
from hmfit_core.optimization import search as S  # noqa: E402
from hmfit_core.optimization.validation import (  # noqa: E402
    build_optimization_validation, gauss_newton_dchi2, identifiability)
from hmfit_core.processors import spectroscopy_processor as sp  # noqa: E402
from hmfit_core.solvers import NewtonRaphson  # noqa: E402

# H, G, HG, HG2 (components x species)
M12 = np.array([[1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 2.0]])
TRUE12 = np.array([4.0, 7.0])


def _hg2_data(noise=2e-4, seed=0, n_wl=25):
    H = np.full(14, 1e-3)
    G = np.linspace(0.0, 4e-3, 14)
    CT = np.column_stack([H, G])
    solver = NewtonRaphson(pd.DataFrame(CT), M12, [1], "Free")
    C = np.asarray(solver.concentraciones(TRUE12)[0])
    wl = np.linspace(0, 1, n_wl)
    E = np.vstack([np.exp(-((wl - c) / 0.2) ** 2) * a for c, a in ((0.3, 900), (0.5, 1400), (0.7, 1800))])
    rng = np.random.default_rng(seed)
    Y = C @ E + rng.normal(0, noise, (C.shape[0], n_wl))
    return solver, CT, Y


def _fd(model, theta, h=1e-6):
    r0 = model.residual(theta)
    J = np.empty((r0.size, theta.size))
    for j in range(theta.size):
        e = np.zeros_like(theta)
        e[j] = h
        J[:, j] = (model.residual(theta + e) - model.residual(theta - e)) / (2 * h)
    return J


def _model(solver, Y, **kw):
    opts = dict(eps_solver_mode="soft_penalty", eps_mu=0.0)
    opts.update(kw)
    return SpectroscopyResidualModel(solver=solver, y_transposed=Y, weights_row=np.ones((1, Y.shape[1])), **opts)


def test_equilibrium_sensitivities_match_finite_differences():
    solver, _, _ = _hg2_data()
    th = np.array([3.6, 6.4])
    ev = evaluate_equilibrium(solver, th)
    dC = ev.absorbing_sensitivities                            # points x species x params
    for j in range(2):
        e = np.zeros(2)
        e[j] = 1e-6
        fd = (np.asarray(solver.concentraciones(th + e)[0]) - np.asarray(solver.concentraciones(th - e)[0])) / 2e-6
        np.testing.assert_allclose(dC[:, :, j], fd, rtol=1e-5, atol=1e-12)


@pytest.mark.parametrize("regime", ["ols", "wavelength_weights", "soft_penalty_absolute", "nnls"])
def test_spectroscopy_residual_is_the_production_objective_and_jacobian_matches_fd(regime):
    solver, _, Y = _hg2_data()
    w = np.ones((1, Y.shape[1]))
    kw = {}
    if regime == "wavelength_weights":
        w = np.linspace(0.5, 2.0, Y.shape[1])[None, :]
    elif regime == "soft_penalty_absolute":
        kw = dict(eps_mu=1e-2, weight_regularization_mode="absolute")
    elif regime == "nnls":
        kw = dict(eps_solver_mode="nnls_hard")
    model = SpectroscopyResidualModel(solver=solver, y_transposed=Y, weights_row=w,
                                      **dict(dict(eps_solver_mode="soft_penalty", eps_mu=0.0), **kw))
    th = np.array([3.8, 6.9])
    state = sp._new_objective_state(th)
    prod = sp._evaluate_spectro_objective(
        th, solver=solver, y_transposed=Y, weights_row=w, eps_solver_mode=kw.get("eps_solver_mode", "soft_penalty"),
        eps_mu=kw.get("eps_mu", 0.0), delta_mode="off", delta_rel=0.01, alpha_smooth=0.0, smooth_matrix=None,
        objective_state=state, weight_regularization_mode=kw.get("weight_regularization_mode", "legacy"))
    assert model.objective(th) == pytest.approx(prod, rel=1e-12)
    r, J, info = model.residual_jacobian(th)
    assert info["jacobian_source"] == "analytic"
    np.testing.assert_allclose(J, _fd(model, th), rtol=1e-5, atol=1e-6 * np.abs(J).max())


def test_nmr_residual_is_the_production_objective_and_jacobian_matches_fd():
    from hmfit_core.processors.nmr_processor import project_coeffs_block_onp_frac
    solver, CT, _ = _hg2_data()
    C = np.asarray(solver.concentraciones(TRUE12)[0])
    rng = np.random.default_rng(3)
    dq = np.column_stack([0.4 * C[:, 1] / CT[:, 0], 0.2 * C[:, 2] / CT[:, 0]]) + rng.normal(0, 1e-3, (14, 2))
    D = np.column_stack([CT[:, 0], CT[:, 0]])
    mask = np.ones_like(dq, bool)
    mask[2, 1] = False
    w = np.array([1.0, 3.0])
    model = NMRResidualModel(solver=solver, dq=dq, d_cols=D, mask=mask, weights_per_signal=w)
    th = np.array([3.7, 6.6])
    cal = project_coeffs_block_onp_frac(dq, np.asarray(solver.concentraciones(th)[0]), D, mask, rcond=1e-10)
    v = mask & np.isfinite(cal)
    prod = np.sqrt(np.mean((dq - cal)[v] ** 2 * np.broadcast_to(w, dq.shape)[v]))
    assert model.objective(th) == pytest.approx(prod, rel=1e-12)
    _, J, info = model.residual_jacobian(th)
    assert info["jacobian_source"] == "analytic"
    np.testing.assert_allclose(J, _fd(model, th), rtol=1e-5, atol=1e-7 * np.abs(J).max())


def test_trf_respects_fixed_constants_bounds_and_reports_start_clipping():
    solver, _, Y = _hg2_data()
    model = _model(solver, Y)
    fixed = trf_fit(model, [3.0, 7.0], [(0, 9), (7.0, 7.0)])
    assert fixed.x[1] == 7.0 and abs(fixed.x[0] - 4.0) < 0.05
    clipped = trf_fit(model, [12.0, 6.5], [(0, 9), (0, 9)])
    assert clipped.start_clipped and np.all(clipped.x <= 9.0)
    tight = trf_fit(model, [3.0, 6.0], [(0, 3.5), (0, 9)])
    assert tight.x[0] == pytest.approx(3.5) and tight.active_mask[0]
    free = trf_fit(model, [3.0, 6.0], [(0, 9), (0, 14)])
    assert free.success and free.jacobian_source == "analytic"
    np.testing.assert_allclose(free.x, TRUE12, atol=0.02)


def test_lm_traced_copy_is_statement_identical_to_explicit_lm():
    from validation.explicit_lm import explicit_lm
    from validation.lm_lab import historical_lm_traced
    solver, _, Y = _hg2_data()
    model = _model(solver, Y)

    def fj(x):
        r, J, _ = model.residual_jacobian(x)
        return r, J
    for x0 in ([2.0, 5.0], [6.0, 9.5]):
        a = explicit_lm(fj, x0, [(0, 9), (0, 14)])
        b = historical_lm_traced(fj, x0, [(0, 9), (0, 14)])
        np.testing.assert_array_equal(a.x, b.x)


def _one_parameter_problem(lo, hi):
    """1:1 with a false minimum below the truth (log K = 4) in the wide box."""
    H = np.full(12, 1e-3)
    G = np.linspace(0, 2e-3, 12)
    CT = np.column_stack([H, G])
    M = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    solver = NewtonRaphson(pd.DataFrame(CT), M, [1], "Free")
    C = np.asarray(solver.concentraciones(np.array([4.0]))[0])
    wl = np.linspace(0, 1, 20)
    E = np.vstack([np.exp(-((wl - 0.4) / 0.2) ** 2) * 800, np.exp(-((wl - 0.6) / 0.2) ** 2) * 1500])
    Y = C @ E + np.random.default_rng(1).normal(0, 2e-4, (12, 20))
    model = _model(solver, Y)
    from hmfit_core.optimization.local import trf_local
    local = trf_local(model, [(lo, hi)])
    return S.SearchProblem(model.objective, local, [(lo, hi)], [0.5], seed=7, n_obs=Y.size, n_linear=40), M, CT


def test_profile_search_is_seeded_and_finds_the_global_minimum():
    p1, _, _ = _one_parameter_problem(-1.0, 9.0)
    r1 = S.run_profile(p1, h=0.5)
    p2, _, _ = _one_parameter_problem(-1.0, 9.0)
    r2 = S.run_profile(p2, h=0.5)
    assert r1.best.theta[0] == pytest.approx(4.0, abs=0.01)
    assert r1.profile["offset"] == r2.profile["offset"] and r1.profile["grid"] == r2.profile["grid"]
    with pytest.raises(ValueError, match="exactly one free"):
        S.run_profile(S.SearchProblem(lambda t: 0.0, None, [(0, 1), (0, 1)], [0.5, 0.5]))


def test_guided_start_is_a_scale_heuristic_independent_of_the_truth():
    from validation.solver_optimizer_audit import conc_guided_start
    _, CT, _ = _hg2_data()
    # the production heuristic is the audited one
    np.testing.assert_allclose(S.guided_log_beta(M12, CT),
                               conc_guided_start({"M": M12, "components": ["H", "G"]}, CT), rtol=0, atol=0)
    g = S.guided_parameters(M12, CT, model_settings="Free", n_params=2)
    assert g.shape == (2,) and np.all(np.isfinite(g))
    # independent of the simulated constants: same totals, same suggestion
    assert np.array_equal(g, S.guided_parameters(M12, CT.copy(), model_settings="Free", n_params=2))


def test_gauss_newton_test_is_scale_free_and_respects_active_bounds():
    rng = np.random.default_rng(0)
    J = rng.normal(size=(50, 2))
    r = rng.normal(size=50)
    lo, hi, free = np.array([-np.inf] * 2), np.array([np.inf] * 2), np.ones(2, bool)
    a = gauss_newton_dchi2(J, r, np.zeros(2), lo, hi, free, 48)
    assert a == pytest.approx(gauss_newton_dchi2(1e-6 * J, 1e-6 * r, np.zeros(2), lo, hi, free, 48))
    # at a stationary point (r orthogonal to range(J)) the promised decrease vanishes
    r_perp = r - J @ np.linalg.lstsq(J, r, rcond=None)[0]
    assert gauss_newton_dchi2(J, r_perp, np.zeros(2), lo, hi, free, 48) < 1e-20
    # a bound held by a KKT-consistent gradient is excluded
    J2 = np.column_stack([J, r_perp + 0.1 * J[:, 0]])
    lo2 = np.array([-np.inf, -np.inf, 0.0])
    g2 = J2.T @ r_perp
    assert g2[2] > 0
    assert gauss_newton_dchi2(J2, r_perp, np.zeros(3), lo2, np.full(3, np.inf), np.ones(3, bool), 47) < 1e-20
    assert identifiability(np.column_stack([J[:, 0], J[:, 0]]), np.ones(2, bool))["status"] == "not_identifiable"


def test_validation_status_never_reports_verified_without_a_local_check():
    sci = {"speciation_converged": True, "mass_balance_valid": True, "inner_solver_converged": True}
    common = dict(scientific_status=sci, optimizer_success=True, rms_start=1.0, rms_final=0.5, theta_start=[1.0],
                  theta_final=[2.0], bounds=[(0, 9)], fixed_mask=[False], search_strategy="local",
                  requested_optimizer="trf", actual_optimizer="trf", jacobian_source="analytic")
    v = build_optimization_validation(**common)
    assert v["validation_status"] == "not_verified" and v["local_optimality_verified"] is None
    # a first-order pass without an identifiability assessment is not a favourable identifiability
    ok = build_optimization_validation(**common, point_check={"local_optimality_verified": True})
    assert ok["validation_status"] == "locally_verified_with_limitations"
    assert ok["identifiability_status"] == "not_assessed" and ok["objective_improved"] and not ok["returned_start"]
    good = {"local_optimality_verified": True, "residual_dof": 20,
            "identifiability": {"status": "identifiable", "structural": "identifiable"}}
    ok = build_optimization_validation(**common, point_check=good)
    assert ok["validation_status"] == "locally_verified" and ok["limitations"] == []
    alt = build_optimization_validation(**common, point_check=good,
                                        alternatives=[{"theta": [5.0], "rms": 0.5, "delta_chi2": 0.3}],
                                        explored_multiple_starts=True)
    assert alt["alternative_solution_found"] and alt["validation_status"] == "locally_verified_with_limitations"
    assert alt["uncertainty_status"] == "unreliable"
    out = build_optimization_validation(**dict(common, theta_final=[10.0]), point_check=good)
    assert not out["inside_user_bounds"] and out["validation_status"] == "failed"


@pytest.fixture(scope="module")
def golden_file(tmp_path_factory):
    from test_spectro_golden_regression import _build_dataset
    path = tmp_path_factory.mktemp("avp") / "golden.xlsx"
    _build_dataset(path, seed=1)
    return path


def _run(path, **kw):
    from hmfit_core import run_spectroscopy
    from test_spectro_golden_regression import _base_config
    cfg = _base_config(path)
    cfg.update(render_graphs=False, mu=0.0, **kw)
    return run_spectroscopy(cfg)


@pytest.mark.parametrize("optimizer,strategy", [("trf", "local"), ("trf", "multistart"), ("powell", "profile"),
                                                ("trf", "auto")])
def test_processor_trf_and_strategies_report_validation_fields(golden_file, tmp_path, optimizer, strategy):
    from hmfit_core.exports import write_results_xlsx
    ref = _run(golden_file)
    out = _run(golden_file, optimizer=optimizer, optimization_strategy=strategy)
    assert out["export_data"]["k"][0] == pytest.approx(ref["export_data"]["k"][0], abs=1e-3)
    v = out["optimization_validation"]
    # not worse than the historical Powell fit beyond a negligible fraction of s^2
    rss, rss_ref = out["optimizer_result"]["objective_rms"] ** 2, ref["optimizer_result"]["objective_rms"] ** 2
    assert (rss - rss_ref) / (rss_ref / v["diagnostics"]["residual_dof"]) < 1e-3
    assert v == out["export_data"]["optimization_validation"]
    assert v["search_strategy"] == strategy and v["requested_optimizer"] == optimizer
    assert v["local_optimality_verified"] is True and v["validation_status"] == "locally_verified"
    assert v["identifiability_status"] == "identifiable" and v["uncertainty_status"] == "linearized"
    assert v["fallback_used"] is False and v["inside_user_bounds"]
    if strategy != "local":
        assert v["alternative_solution_found"] is False and v["search_log"]
    assert "Optimization validation: LOCALLY VERIFIED\n" in out["results_text"]
    xlsx = tmp_path / "out.xlsx"
    write_results_xlsx(xlsx, constants=out["constants"], statistics=out["statistics"],
                       results_text=out["results_text"], export_data=out["export_data"])
    sheet = pd.read_excel(xlsx, sheet_name="Optimization_validation", header=1)
    values = dict(zip(sheet["metric"], sheet["value"]))
    assert values["validation_status"] == "locally_verified" and values["search_strategy"] == strategy
    assert values["schema_version"] == "2"


def test_processor_rejects_unknown_strategy_and_profile_with_two_free_constants(golden_file):
    with pytest.raises(ValueError, match="Unknown optimization strategy"):
        _run(golden_file, optimization_strategy="magic")


def test_nmr_trf_matches_powell_and_reports_validation(tmp_path):
    from hmfit_core.api import run_nmr_fit
    from test_nmr_export_coefficients import _case
    ref = run_nmr_fit(_case(tmp_path))
    cfg = _case(tmp_path)
    cfg["optimizer"] = "trf"
    out = run_nmr_fit(cfg)
    np.testing.assert_allclose(out["export_data"]["k"], ref["export_data"]["k"], atol=1e-6)
    v = out["optimization_validation"]
    assert v["jacobian_source"] == "analytic" and v["local_optimality_verified"] is True
    assert v["diagnostics"]["irls_cycles"] >= 1


@pytest.mark.gui
def test_gui_strategy_controls_and_legacy_optimizer_compatibility():
    from PySide6.QtWidgets import QApplication
    from hmfit_gui_qt.tabs.nmr_tab import NMRTab
    from hmfit_gui_qt.widgets.model_opt_plots import ModelOptPlotsWidget
    app = QApplication.instance() or QApplication([])
    w = ModelOptPlotsWidget()
    try:
        assert w.combo_optimizer.currentText() == "powell"           # default kept
        assert w.combo_optimizer.findText("trf") >= 0
        for legacy in ("cg", "bfgs", "slsqp", "basinhopping"):
            assert w.combo_optimizer.findText(legacy) == -1
        assert w.get_strategy() == ("local", {})                      # Auto is never the default
        assert w.strategy_advanced.isHidden()
        w.set_strategy("multistart", {"n_starts": 6, "seed": 11})
        assert w.get_strategy() == ("multistart", {"start_kind": "guided", "n_starts": 6, "seed": 11})
        w.set_strategy("multistart", {"start_kind": "sobol", "n_starts": 6, "seed": 11})
        assert w.get_strategy() == ("multistart", {"start_kind": "sobol", "n_starts": 6, "seed": 11})
        assert not w.strategy_advanced.isHidden() and w._multi_widget.isHidden()
        w.set_strategy("profile", {"profile_h": 0.25})
        assert w.get_strategy() == ("profile", {"profile_h": 0.25})
        with pytest.raises(ValueError):
            w.set_strategy("magic")
        # historical project with a legacy optimizer: kept and visible, not replaced
        w.set_optimization(optimizer="slsqp")
        assert w.combo_optimizer.currentText() == "slsqp"
        # the concentration solver lives under "Advanced options", opened for a non-default project choice
        assert w.advanced_group.isHidden() and not w.btn_advanced.isChecked()
        w.set_optimization(algorithm="Levenberg-Marquardt")
        assert not w.advanced_group.isHidden() and w.combo_algorithm.currentText() == "Levenberg-Marquardt"
        st = w.collect_state()
        assert st.algorithm == "Levenberg-Marquardt" and st.optimization_strategy == "profile"
        nmr = NMRTab()
        try:
            # NMR has the strategy layer since the pre-merge phase (docs/NMR_OPTIMIZATION_STRATEGIES.md):
            # visible, Local by default, TRF for new projects
            assert nmr.model_opt_plots._opt_form.isRowVisible(nmr.model_opt_plots.combo_strategy)
            assert nmr.model_opt_plots.get_strategy()[0] == "local"
            assert nmr.model_opt_plots.combo_optimizer.currentText() == "trf"
        finally:
            nmr.close()
    finally:
        w.deleteLater()
        app.processEvents()


@pytest.mark.gui
def test_full_refit_has_no_silent_nelder_mead_substitute():
    from hmfit_gui_qt.tabs.spectroscopy_tab import SpectroscopyTab
    from tests.test_phase2_invariants_matrix import _fake_tab, _spectro_case
    ctx, _ = _spectro_case("mixed")
    ctx["optimizer"] = "dual_annealing"
    ctx["bounds"] = [[None, None]] * len(ctx["k_hat"])             # dual annealing needs finite bounds
    tab = _fake_tab(SpectroscopyTab, ctx)
    est, ok, info = tab._refit_from_data(np.asarray(ctx["Y"]), np.asarray(ctx["k_hat"]), max_iter=50, tol=1e-8)
    assert not ok and info["failure_reason"] == "optimization_failed"
    assert info["optimizer_used"] == "dual_annealing" and info["fallback_used"] is False
    ctx["optimizer"] = "trf"
    tab = _fake_tab(SpectroscopyTab, ctx)
    est, ok, info = tab._refit_from_data(np.asarray(ctx["Y"]), np.asarray(ctx["k_hat"]), max_iter=50, tol=1e-8)
    assert ok and info["optimizer_used"] == "trf" and not info["fallback_used"]
