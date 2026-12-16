"""Analytic Jacobian of the imposed-pH acid-base observable model (UV-Vis and NMR), checked
against central finite differences at a few representative points, and the fits that use it."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

from hmfit_core.acid_base import (
    AcidBaseLinearModel,
    NMRAcidBaseDataset,
    SpectroscopicAcidBaseDataset,
    distribution_fractions_from_pH,
    fit_nmr_acid_base,
    fit_spectroscopy_acid_base,
    make_simple_acid_base_system,
    nmr_acid_base_residuals,
    pka_to_log_beta,
    spectroscopy_acid_base_residuals,
)

PKA = [9.5, 6.4, 3.2]


def _spectro(seed=1, n_ph=31, n_wl=24, sigma=None, nan=False, baseline=False):
    rng = np.random.default_rng(seed)
    pH = np.linspace(1.5, 12.5, n_ph)
    F = distribution_fractions_from_pH(pH, pka_to_log_beta(PKA))
    E = np.abs(rng.normal(size=(F.shape[1], n_wl)))
    Y = F @ E + (0.05 if baseline else 0.0) + rng.normal(0, 2e-3, (n_ph, n_wl))
    if nan:
        Y[3, 2] = np.nan
        Y[:, 5] = np.nan
        Y[10:14, 7] = np.nan
    return SpectroscopicAcidBaseDataset(pH=pH, signal=Y), sigma


def _fd(fun, x):
    return approx_derivative(fun, np.asarray(x, float), method="3-point", rel_step=1e-6)


def _check(model, fun, x, rtol=2e-6):
    J = model.jacobian_full(x)
    Jfd = _fd(fun, x)
    assert J.shape == Jfd.shape
    assert np.max(np.abs(J - Jfd)) <= rtol * np.max(np.abs(Jfd))


def test_fraction_derivative_formula():
    pH = np.linspace(2, 12, 9)
    lb = np.asarray(pka_to_log_beta(PKA))
    F = distribution_fractions_from_pH(pH, lb.tolist())
    ds = SpectroscopicAcidBaseDataset(pH=pH, signal=np.zeros((pH.size, 1)))
    model = AcidBaseLinearModel(ds, make_simple_acid_base_system(pka=PKA, base_charge=-3), {}, kind="spectroscopy")
    dX = model._dX(F, np.eye(3))                       # d alpha / d log beta
    for j in range(3):
        h = 1e-6
        e = np.zeros(3)
        e[j] = h
        num = (distribution_fractions_from_pH(pH, (lb + e).tolist())
               - distribution_fractions_from_pH(pH, (lb - e).tolist())) / (2 * h)
        np.testing.assert_allclose(dX[j], num, atol=1e-8)


@pytest.mark.parametrize("case", ["plain", "baseline", "sigma_obs_nan", "sigma_per_sample", "log_beta_names",
                                  "pka_subset_names"])
def test_spectroscopy_jacobian_matches_central_differences(case):
    rng = np.random.default_rng(7)
    ds, _ = _spectro(nan=case == "sigma_obs_nan", baseline=case == "baseline")
    system = make_simple_acid_base_system(pka=PKA, base_charge=-3)
    opts = {"baseline": case == "baseline"}
    x = np.asarray(PKA) + np.array([0.3, -0.2, 0.25])
    if case == "sigma_obs_nan":
        opts["sigma"] = 1e-3 * (1 + rng.random(ds.signal.shape))
    if case == "sigma_per_sample":
        opts["sigma"] = 1e-3 * (1 + rng.random(ds.signal.shape[0]))
    if case == "log_beta_names":
        opts["parameter_names"] = ["log_beta1", "log_beta2", "log_beta3"]
        x = np.asarray(pka_to_log_beta(list(x)))
    if case == "pka_subset_names":
        opts["parameter_names"] = ["pKa3", "pKa1"]
        x = np.array([3.4, 9.2])
    model = AcidBaseLinearModel(ds, system, opts, kind="spectroscopy")
    fun = lambda t: spectroscopy_acid_base_residuals(t, ds, system, opts)   # noqa: E731
    np.testing.assert_array_equal(model.residual_full(x), fun(x))
    _check(model, fun, x)


def test_nmr_jacobian_with_and_without_known_shifts():
    pH = np.linspace(2, 12, 21)
    F = distribution_fractions_from_pH(pH, pka_to_log_beta(PKA))
    shifts_pure = np.array([[7.1, 3.2], [7.4, 3.5], [7.9, 3.6], [8.3, 3.9]])
    Y = F @ shifts_pure + np.random.default_rng(2).normal(0, 1e-3, (pH.size, 2))
    ds = NMRAcidBaseDataset(pH=pH, shifts=Y, nuclei_labels=["a", "b"])
    system = make_simple_acid_base_system(pka=PKA, base_charge=-3)
    x = np.asarray(PKA) + 0.2
    for opts in ({}, {"species_shifts": shifts_pure}):
        model = AcidBaseLinearModel(ds, system, opts, kind="nmr")
        _check(model, lambda t: nmr_acid_base_residuals(t, ds, system, opts), x)


def test_rank_deficient_design_falls_back_to_finite_differences():
    pH = np.full(12, 7.0)                       # a single pH: fractions identical in every row
    ds = SpectroscopicAcidBaseDataset(pH=pH, signal=np.random.default_rng(0).normal(size=(12, 5)))
    model = AcidBaseLinearModel(ds, make_simple_acid_base_system(pka=PKA, base_charge=-3), {}, kind="spectroscopy")
    model.jacobian_full(np.asarray(PKA))
    assert model.stats["fd_jacobians"] == 1 and "rank-deficient design" in model.stats["fallback_reasons"]


def test_analytic_fit_equals_finite_difference_fit_and_reuses_speciation():
    ds, _ = _spectro(n_wl=40)
    system = make_simple_acid_base_system(pka=PKA, base_charge=-3)
    x0 = np.asarray(PKA) + np.array([0.4, -0.3, 0.3])
    a = fit_spectroscopy_acid_base(ds, system, initial_pka=x0, fit_options={})
    f = fit_spectroscopy_acid_base(ds, system, initial_pka=x0, fit_options={"analytic_jacobian": False})
    assert a.jacobian_source == "analytic"
    assert np.max(np.abs(np.asarray(a.fitted_pka) - f.fitted_pka)) < 1e-7
    se_a = a.parameter_table["stderr"].to_numpy()
    se_f = f.parameter_table["stderr"].to_numpy()
    np.testing.assert_allclose(se_a, se_f, rtol=1e-4)
    assert a.residuals.size == f.residuals.size and a.jacobian.shape == f.jacobian.shape
    assert a.optimizer_stats["speciations_reused"] > 0


def test_fixed_pka_keeps_value_and_zero_jacobian_column():
    ds, _ = _spectro()
    system = make_simple_acid_base_system(pka=PKA, base_charge=-3)
    x0 = np.asarray(PKA) + np.array([0.3, 0.0, -0.2])
    res = fit_spectroscopy_acid_base(ds, system, initial_pka=x0, fit_options={"fixed_mask": [False, True, False]})
    assert res.fitted_pka[1] == x0[1]
    assert np.all(res.jacobian[:, 1] == 0.0)


def test_nmr_fit_analytic_equals_finite_difference():
    pH = np.linspace(2, 12, 21)
    F = distribution_fractions_from_pH(pH, pka_to_log_beta(PKA))
    Y = F @ np.array([[7.1, 3.2], [7.4, 3.5], [7.9, 3.6], [8.3, 3.9]])
    Y = Y + np.random.default_rng(3).normal(0, 2e-3, Y.shape)
    ds = NMRAcidBaseDataset(pH=pH, shifts=Y, nuclei_labels=["a", "b"])
    system = make_simple_acid_base_system(pka=PKA, base_charge=-3)
    x0 = np.asarray(PKA) + 0.3
    a = fit_nmr_acid_base(ds, system, initial_pka=x0)
    f = fit_nmr_acid_base(ds, system, initial_pka=x0, fit_options={"analytic_jacobian": False})
    assert np.max(np.abs(np.asarray(a.fitted_pka) - f.fitted_pka)) < 1e-6


# ------------------------------------------------------------------ exact QR row reduction
def test_qr_reduction_preserves_objective_and_normal_equations():
    ds, _ = _spectro(n_wl=90)
    system = make_simple_acid_base_system(pka=PKA, base_charge=-3)
    sigma = 1e-3 * (1 + np.random.default_rng(5).random(ds.signal.shape[0]))   # per sample
    opts = {"sigma": sigma, "baseline": True}
    full = AcidBaseLinearModel(ds, system, opts, kind="spectroscopy")
    red = AcidBaseLinearModel(ds, system, opts, kind="spectroscopy", row_reduction="auto")
    assert red.row_reduction["active"] and red.row_reduction["rows_reduced"] == 31 * 31
    x = np.asarray(PKA) + np.array([0.3, -0.2, 0.25])
    r, rr = full.residual(x), red.residual(x)
    assert rr.size == 31 * 31 < r.size
    assert np.linalg.norm(rr) == pytest.approx(np.linalg.norm(r), rel=1e-12)
    J, Jr = full.jacobian(x), red.jacobian(x)
    # Elementwise relative tolerance is meaningless for small entries produced by cancellation
    # (off-diagonal terms ~1e-3 of the largest): rounding is bounded relative to the matrix
    # norm, so the absolute tolerance scales with max|J^T J| (seen on Windows/py3.11 BLAS).
    JtJ = J.T @ J
    np.testing.assert_allclose(Jr.T @ Jr, JtJ, rtol=1e-9, atol=1e-10 * np.max(np.abs(JtJ)))
    np.testing.assert_allclose(Jr.T @ rr, J.T @ r, rtol=1e-7, atol=1e-10 * np.linalg.norm(J.T @ r))
    np.testing.assert_array_equal(red.residual_full(x), r)          # reporting uses the original data


@pytest.mark.parametrize("case,reason", [("nan", "different valid rows"), ("sigma_obs", "different valid rows"),
                                         ("known", "known pure"), ("narrow", "no more channels")])
def test_qr_reduction_disabled_where_not_exact(case, reason):
    ds, _ = _spectro(n_wl=8 if case == "narrow" else 40, nan=case == "nan")
    system = make_simple_acid_base_system(pka=PKA, base_charge=-3)
    opts = {}
    if case == "sigma_obs":
        opts["sigma"] = 1e-3 * (1 + np.random.default_rng(1).random(ds.signal.shape))
    if case == "known":
        opts["species_signals"] = np.ones((4, ds.signal.shape[1]))
    red = AcidBaseLinearModel(ds, system, opts, kind="spectroscopy", row_reduction="auto")
    assert red.row_reduction["active"] is False and reason in red.row_reduction["reason"]


def test_fit_with_qr_reduction_equals_unreduced_fit():
    ds, _ = _spectro(n_wl=120)
    system = make_simple_acid_base_system(pka=PKA, base_charge=-3)
    x0 = np.asarray(PKA) + np.array([0.4, -0.3, 0.3])
    a = fit_spectroscopy_acid_base(ds, system, initial_pka=x0, fit_options={"row_reduction": "auto"})
    b = fit_spectroscopy_acid_base(ds, system, initial_pka=x0, fit_options={"row_reduction": "off"})
    assert a.optimizer_stats["row_reduction"]["active"]
    assert np.max(np.abs(np.asarray(a.fitted_pka) - b.fitted_pka)) < 1e-8
    assert a.chi_square == pytest.approx(b.chi_square, rel=1e-10)
    assert a.residuals.size == b.residuals.size == ds.signal.size
    assert a.reduced_chi_square == pytest.approx(b.reduced_chi_square, rel=1e-10)
    np.testing.assert_allclose(a.parameter_table["stderr"], b.parameter_table["stderr"], rtol=1e-6)
