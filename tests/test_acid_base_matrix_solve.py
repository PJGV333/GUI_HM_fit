"""Acid-base observable model: the grouped multi right-hand-side solve equals the
historical per-channel weighted least-squares loop (coefficients, reconstruction, residuals,
objective, fitted constants)."""
from __future__ import annotations

import numpy as np
import pytest

from hmfit_core.acid_base import (
    _count_linear_coefficients,
    _linear_observable_prediction,
    _sigma_array,
    distribution_fractions_from_pH,
    pka_to_log_beta,
)


def _reference(F, Y, *, baseline=False, sigma=None):
    """The per-channel loop of the code before 2026-12 (copied verbatim in substance)."""
    X = np.column_stack([F, np.ones(F.shape[0])]) if baseline else F
    coeff = np.full((X.shape[1], Y.shape[1]), np.nan)
    calc = np.full_like(Y, np.nan)
    weights = _sigma_array(sigma, Y.shape)
    for j in range(Y.shape[1]):
        mask = np.isfinite(Y[:, j]) & np.isfinite(X).all(axis=1) & np.isfinite(weights[:, j])
        if int(mask.sum()) < X.shape[1]:
            mask = np.isfinite(Y[:, j]) & np.isfinite(X).all(axis=1)
        if not np.any(mask):
            continue
        wj = 1.0 / np.maximum(weights[mask, j], 1e-300)
        coeff[:, j], *_ = np.linalg.lstsq(X[mask] * wj[:, None], Y[mask, j] * wj, rcond=1e-12)
        calc[:, j] = X @ coeff[:, j]
    return calc, coeff, (Y - calc) / weights


def _data(n_ph=25, n_wl=40, pka=(9.0, 6.0, 3.5), seed=0, ph=(1.0, 13.0)):
    rng = np.random.default_rng(seed)
    pH = np.linspace(*ph, n_ph)
    F = distribution_fractions_from_pH(pH, pka_to_log_beta(list(pka)))
    E = rng.normal(size=(F.shape[1], n_wl))
    return F, F @ E + rng.normal(0, 1e-3, (n_ph, n_wl)), rng


def _cases():
    F, Y, rng = _data()
    yield "plain", F, Y, {}
    yield "baseline", F, Y, {"baseline": True}
    yield "sigma_scalar", F, Y, {"sigma": 2e-3}
    yield "sigma_per_sample", F, Y, {"sigma": 1e-3 * (1 + rng.random(F.shape[0]))}
    yield "sigma_per_channel", F, Y, {"sigma": 1e-3 * (1 + rng.random(Y.shape[1]))}
    yield "sigma_per_observation", F, Y, {"sigma": 1e-3 * (1 + rng.random(Y.shape))}
    Yn = Y.copy()
    Yn[2, 3] = np.nan
    Yn[5:9, 7] = np.nan
    Yn[:, 11] = np.nan                     # completely invalid channel
    Yn[:-2, 12] = np.nan                   # fewer rows than coefficients
    yield "missing_values", F, Yn, {"sigma": 1e-3 * (1 + rng.random(Y.shape))}
    yield "one_dimensional", F, Y[:, :1], {}
    Fz, Yz, _ = _data(pka=(11.0, 6.0, 3.5), ph=(1.0, 5.0))  # a species practically absent
    yield "near_zero_species", Fz, Yz, {}
    Fr = np.column_stack([F, F[:, 0]])     # rank deficient design
    yield "rank_deficient", Fr, Y, {}


@pytest.mark.parametrize("name,F,Y,kw", list(_cases()), ids=[c[0] for c in _cases()])
def test_grouped_solve_equals_per_channel_loop(name, F, Y, kw):
    calc, coeff, res = _linear_observable_prediction(F, Y, **kw)
    calc0, coeff0, res0 = _reference(F, Y, **kw)
    scale = np.nanmax(np.abs(Y))
    assert np.array_equal(np.isnan(coeff), np.isnan(coeff0)) and np.array_equal(np.isnan(res), np.isnan(res0))
    np.testing.assert_allclose(calc, calc0, rtol=0, atol=1e-11 * scale, equal_nan=True)
    np.testing.assert_allclose(res, res0, rtol=1e-9, atol=1e-11 * np.nanmax(np.abs(res0)), equal_nan=True)
    if name != "rank_deficient":       # minimum-norm coefficients of a deficient design: same fit
        np.testing.assert_allclose(coeff, coeff0, rtol=1e-8, atol=1e-10 * np.nanmax(np.abs(coeff0)),
                                   equal_nan=True)
    assert np.nansum(res ** 2) == pytest.approx(np.nansum(res0 ** 2), rel=1e-10)


def test_linear_coefficient_count_unchanged_with_missing_channels():
    F, Y, _ = _data()
    Y[:, 4] = np.nan
    Y[:3, 6] = np.nan
    _, _, res = _linear_observable_prediction(F, Y)
    n = _count_linear_coefficients({"fractions": F, "residuals": res}, {}, "species_signals")
    ref = sum(int(np.linalg.matrix_rank(F[np.isfinite(res[:, j])])) for j in range(Y.shape[1])
              if np.isfinite(res[:, j]).any())
    assert n == ref


def test_fitted_constants_equal_reference_path():
    from hmfit_core.acid_base import (SpectroscopicAcidBaseDataset, fit_spectroscopy_acid_base,
                                      make_simple_acid_base_system)
    import hmfit_core.acid_base as ab
    F, Y, _ = _data(n_wl=30)
    pH = np.linspace(1.0, 13.0, F.shape[0])
    system = make_simple_acid_base_system(pka=[9.0, 6.0, 3.5], base_charge=-3)
    ds = SpectroscopicAcidBaseDataset(pH=pH, signal=Y)
    x0 = [9.3, 5.8, 3.7]
    opts = {"analytic_jacobian": False}
    new = fit_spectroscopy_acid_base(ds, system, initial_pka=x0, fit_options=opts)
    orig = ab._linear_observable_prediction
    try:
        ab._linear_observable_prediction = lambda F_, Y_, **kw: _reference(
            F_, Y_, baseline=kw.get("baseline", False), sigma=kw.get("sigma"))
        ref = fit_spectroscopy_acid_base(ds, system, initial_pka=x0, fit_options=opts)
    finally:
        ab._linear_observable_prediction = orig
    assert np.max(np.abs(np.asarray(new.fitted_pka) - ref.fitted_pka)) < 1e-8
    assert new.chi_square == pytest.approx(ref.chi_square, rel=1e-9)
