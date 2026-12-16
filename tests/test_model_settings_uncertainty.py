"""Analytic SE must follow the solver's model-setting transformation (Step by step, Non-cooperative).

Before the correction the NMR and UV-Vis covariances were computed with respect to the
cumulative log10 beta and reported under the labels of the solver parameters: for a 1:2
'Step by step' NMR fit, SE(log K2) equalled SE(log beta2) (0.2236 instead of 0.0357).
"""
import numpy as np
import pytest

from hmfit_core.processors.nmr_processor import build_D_cols, project_coeffs_block_onp_frac
from hmfit_core.solvers import NewtonRaphson
from hmfit_core.utils.errors import (compute_errors_nmr_varpro, compute_errors_spectro_varpro,
                                     model_settings_log_beta_jacobian)

MODEL = [[1, 0], [0, 1], [1, 1], [1, 2]]  # species x components
TOTALS = np.column_stack([np.full(12, 1e-3), np.linspace(2e-4, 5e-3, 12)])
LOG_BETA = np.array([3.5, 6.5])
STEP = np.array([3.5, 3.0])


def _solver(setting):
    return NewtonRaphson(TOTALS, np.asarray(MODEL, float).T, nas=[1], model_sett=setting)


def _nmr_data(seed=5):
    _, species = _solver("Free").concentraciones(LOG_BETA)
    frac = species[:, [0, 2, 3]] / TOTALS[:, :1]
    clean = np.column_stack([frac @ np.array([7.0, 7.3, 7.6]), frac @ np.array([8.0, 7.75, 7.5])])
    return clean + np.random.default_rng(seed).normal(0, 0.002, clean.shape)


def _nmr_errors(setting, theta, data):
    import pandas as pd
    d_cols, _ = build_D_cols(pd.DataFrame(TOTALS, columns=["H", "G"]), ["H", "G"], ["s1", "s2"], default_idx=0)
    return compute_errors_nmr_varpro(np.asarray(theta, float), _solver(setting), data, d_cols,
                                     np.asarray(MODEL, float).T, [1], mask=np.isfinite(data)), d_cols


def _independent_nmr_se(setting, theta, data, d_cols, n_linear):
    """Centred differences of the projected residual with a tightly converged solver."""
    solver = NewtonRaphson(TOTALS, np.asarray(MODEL, float).T, nas=[1], model_sett=setting, tol=1e-14)
    mask = np.isfinite(data)

    def resid(t):
        c = solver.concentraciones(np.asarray(t, float))[0]
        return (data - project_coeffs_block_onp_frac(data, c, d_cols, mask, rcond=1e-10, ridge=1e-8))[mask]

    theta = np.asarray(theta, float)
    r = resid(theta)
    h = 1e-5
    J = np.column_stack([(resid(theta + h * e) - resid(theta - h * e)) / (2 * h) for e in np.eye(theta.size)])
    s2 = r @ r / (r.size - theta.size - n_linear)
    return np.sqrt(np.diag(s2 * np.linalg.inv(J.T @ J)))


def test_settings_jacobian_conventions():
    assert model_settings_log_beta_jacobian(_solver("Free"), 2, 2) is None
    np.testing.assert_array_equal(model_settings_log_beta_jacobian(_solver("Step by step"), 2, 2), [[1, 0], [1, 1]])
    np.testing.assert_array_equal(model_settings_log_beta_jacobian(_solver("Non-cooperative"), 2, 1), [[1], [2]])
    # legacy Non-cooperative with one constant per complex is solved as step-by-step
    np.testing.assert_array_equal(model_settings_log_beta_jacobian(_solver("Non-cooperative"), 2, 2), [[1, 0], [1, 1]])


@pytest.mark.parametrize("setting,theta", [("Free", LOG_BETA), ("Step by step", STEP), ("Non-cooperative", [3.5])])
def test_nmr_se_matches_independent_reference_in_each_parameterization(setting, theta):
    data = _nmr_data()
    out, d_cols = _nmr_errors(setting, theta, data)
    ref = _independent_nmr_se(setting, theta, data, d_cols, out["n_linear"])
    np.testing.assert_allclose(out["SE_log10K"], ref, rtol=2e-3)


def test_nmr_step_covariance_is_delta_method_of_cumulative():
    data = _nmr_data()
    free, _ = _nmr_errors("Free", LOG_BETA, data)
    step, _ = _nmr_errors("Step by step", STEP, data)
    T_inv = np.array([[1.0, 0.0], [-1.0, 1.0]])  # log K = T^-1 log beta
    np.testing.assert_allclose(step["Cov_log10K_free"], T_inv @ free["Cov_log10K_free"] @ T_inv.T, rtol=1e-6)
    assert step["SE_log10K"][1] < 0.5 * free["SE_log10K"][1]  # stepwise K2 is far better determined here


def test_spectroscopy_step_covariance_is_delta_method_of_cumulative():
    _, species = _solver("Free").concentraciones(LOG_BETA)
    rng = np.random.default_rng(2)
    eps = rng.random((3, 25)) * 1e3  # H, HG, HG2 absorptivities over 25 wavelengths
    Y = (species[:, [0, 2, 3]] @ eps + rng.normal(0, 2e-3, (12, 25))).T
    model = np.asarray(MODEL, float).T
    free = compute_errors_spectro_varpro(LOG_BETA, _solver("Free"), Y, model, [1])
    step = compute_errors_spectro_varpro(STEP, _solver("Step by step"), Y, model, [1])
    T_inv = np.array([[1.0, 0.0], [-1.0, 1.0]])
    np.testing.assert_allclose(step["Cov_log10K"], T_inv @ free["Cov_log10K"] @ T_inv.T, rtol=1e-6)
    # a user solver transform composes with the setting (identity transform: same result)
    same = compute_errors_spectro_varpro(STEP, _solver("Step by step"), Y, model, [1], param_transform=np.eye(2))
    np.testing.assert_allclose(same["Cov_log10K"], step["Cov_log10K"], rtol=1e-12)
