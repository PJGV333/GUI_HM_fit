"""P1.1 / P1.2: dimensionless_v1 regularization and the continuous smoothness operator."""
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from hmfit_core import run_spectroscopy
from hmfit_core.solvers import NewtonRaphson
from hmfit_core.utils import nnls_utils
from hmfit_core.utils import regularization as R
from validation.pre_thermo_spectro_ablation import base_config, generate, write_xlsx

M11 = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])


# ------------------------------------------------------------------ operator
def test_second_derivative_is_exact_for_quadratics_on_irregular_meshes():
    x = np.sort(np.random.default_rng(0).uniform(0.0, 1.0, 40))
    x[0], x[-1] = 0.0, 1.0
    q = 3.0 * x ** 2 - x + 2.0
    L = R.continuous_second_derivative(x)
    # u^T L u = sum_i q_i (u'')^2 = 36 * (sum of interior quadrature weights)
    h = np.diff(x)
    weights = 0.5 * (h[:-1] + h[1:])
    # entries of L grow as h^-3: cancellation limits the agreement to ~1e-7 here
    assert q @ L @ q == pytest.approx(36.0 * weights.sum(), rel=1e-6)
    assert np.allclose(L @ np.ones_like(x), 0.0, atol=1e-6 * np.abs(L).max())
    assert np.allclose(L @ x, 0.0, atol=1e-6 * np.abs(L).max())  # linear functions are not penalized


@pytest.mark.parametrize("n", [31, 61, 121, 241, 481])
def test_penalty_converges_to_the_integral_for_regular_and_irregular_meshes(n):
    exact = (3 * np.pi) ** 4 / 2  # int_0^1 (d^2/dx^2 sin(3 pi x))^2 dx
    reg = np.linspace(400.0, 700.0, n)
    irr = np.sort(np.random.default_rng(n).uniform(400.0, 700.0, n))
    # second order on regular meshes; first order on random irregular ones
    for grid, tol in ((reg, 20.0 / n ** 2), (irr, 2.0 / n)):
        t = (grid - grid.min()) / (grid.max() - grid.min())
        a = np.sin(3 * np.pi * t)
        assert abs(a @ R.continuous_second_derivative(grid) @ a / exact - 1.0) < tol


def test_channel_order_does_not_matter():
    asc = np.linspace(400.0, 700.0, 51)
    a = np.cos(2 * np.pi * (asc - 400.0) / 300.0)
    perm = np.random.default_rng(3).permutation(asc.size)
    L1 = R.continuous_second_derivative(asc)
    L2 = R.continuous_second_derivative(asc[perm])
    assert a @ L1 @ a == pytest.approx(a[perm] @ L2 @ a[perm], rel=1e-12)
    assert a @ L1 @ a == pytest.approx(a[::-1] @ R.continuous_second_derivative(asc[::-1]) @ a[::-1], rel=1e-12)


@pytest.mark.parametrize("bad", [[400.0, 410.0, 410.0, 420.0], [400.0, np.nan, 420.0], [400.0, 410.0]])
def test_repeated_invalid_or_too_few_channels_are_rejected(bad):
    with pytest.raises(ValueError):
        R.continuous_second_derivative(bad)


# ------------------------------------------------------------------ conventions
def test_legacy_and_absolute_are_unchanged():
    for conv in ("legacy", "absolute"):
        r = R.resolve(conv, mu=0.01, alpha=0.02, n_lambda=31)
        assert r["mu_effective"] == 0.01 and r["alpha_effective"] == 0.02
        assert r["operator"] == R.OPERATOR_INDEX
        np.testing.assert_array_equal(r["smooth_matrix"], R.index_second_difference(31))


def test_reference_curvature_scales_with_unit_and_weights_and_ignores_constants():
    T = np.column_stack([np.full(10, 1e-3), np.linspace(0, 2e-3, 10)])
    d = R.reference_curvature(T, None, 31)
    assert R.reference_curvature(T * 1e3, None, 31) == pytest.approx(d * 1e6, rel=1e-12)
    assert R.reference_curvature(T, np.full((1, 31), 7.0), 31) == pytest.approx(49.0 * d, rel=1e-12)
    W = np.random.default_rng(1).uniform(0.5, 2.0, (10, 31))
    assert R.reference_curvature(T, 3.0 * W, 31) == pytest.approx(9.0 * R.reference_curvature(T, W, 31), rel=1e-12)
    with pytest.raises(ValueError):
        R.reference_curvature(np.zeros((10, 2)), None, 31)


def _fit(tmp_path, *, unit_power=0, n_lambda=31, mu=0.01, alpha=1e-10, extra=None):
    data = generate(1, 0.0, unit_power=unit_power, n_lambda=n_lambda)
    path = tmp_path / f"d{unit_power}_{n_lambda}.xlsx"
    write_xlsx(data, path)
    cfg = base_config(path, unit_power=unit_power)
    cfg.update(render_graphs=False, weight_regularization_mode="dimensionless_v1", mu=mu, alpha_smooth=alpha)
    cfg.update(extra or {})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_spectroscopy(cfg)


def test_dimensionless_fit_is_invariant_to_the_concentration_unit(tmp_path):
    k = []
    for p in (0, 3, 6):
        out = _fit(tmp_path, unit_power=p)
        reg = out["export_data"]["regularization"]
        assert reg["convention"] == "dimensionless_v1" and reg["mu_user"] == 0.01 and reg["alpha_user"] == 1e-10
        k.append(out["export_data"]["k"][0] + p)
    assert max(k) - min(k) < 1e-6, k


def test_dimensionless_fit_is_invariant_to_a_global_weight_scale(tmp_path):
    a = _fit(tmp_path, extra={"weights_matrix": np.ones((10, 31))})
    b = _fit(tmp_path, extra={"weights_matrix": np.full((10, 31), 25.0)})
    assert abs(a["export_data"]["k"][0] - b["export_data"]["k"][0]) < 1e-6


def test_full_refit_bootstrap_uses_the_effective_estimator(tmp_path):
    from hmfit_gui_qt.tabs.spectroscopy_tab import SpectroscopyTab

    out = _fit(tmp_path, alpha=1e-9)["export_data"]
    reg = out["regularization"]
    assert reg["solver_mode"] == "absolute" and reg["alpha_effective"] != reg["alpha_user"]
    context = {
        "C_T": out["C_T"], "modelo_solver": out["modelo"], "weights": out["weights"],
        "non_abs_species": [], "algorithm": "Newton-Raphson", "model_settings": "Free",
        "optimizer": "powell", "bounds": [(0.0, 6.0)], "eps_solver_mode": "soft_penalty",
        "mu": 0.01, "alpha_smooth": 1e-9,  # user values, as the GUI context stores them
        "weight_regularization_mode": out["weight_regularization_mode"], "regularization": reg,
    }
    tab = SimpleNamespace(_last_fit_context=context, _parse_float=lambda x, default: float(x))
    refit_k, ok, details = SpectroscopyTab._refit_from_data(
        tab, np.asarray(out["Y"]), np.asarray(out["k"]), max_iter=100, tol=1e-9)
    assert ok, details
    np.testing.assert_allclose(refit_k, out["k"], atol=2e-5, rtol=0)


def test_inner_solver_converges_on_a_near_singular_smoothed_system():
    # nearly collinear C (log beta 1) plus the null space of the smoothness
    # operator: cond(H) ~ 1e10 and the absolute gradient test of the inner
    # Newton was unreachable in floating point ('did not converge')
    data = generate(1, 0.0, n_lambda=121)
    reg = R.resolve("dimensionless_v1", mu=0.01, alpha=1e-6, n_lambda=121, wavelengths=data["wl"],
                    totals=data["c_tot"], weights_row=None)
    C = np.asarray(NewtonRaphson(data["c_tot"], M11, [], "Free").concentraciones(np.array([1.0]))[0])
    Y = data["y"]
    A = nnls_utils._solve_weighted_penalty_newton(C, Y, np.ones_like(Y), 0.0, reg["mu_effective"], None,
                                                  reg["alpha_effective"], reg["smooth_matrix"], 300)
    # the accepted point is a minimum to the precision of the objective
    G = C.T @ (C @ A - Y) + reg["mu_effective"] * np.minimum(A, 0) + reg["alpha_effective"] * A @ reg["smooth_matrix"]
    scale = np.abs(C.T @ Y).max() + reg["alpha_effective"] * np.abs(A @ reg["smooth_matrix"]).max()
    assert np.abs(G).max() <= 1e-6 * scale


def test_inner_solver_converges_on_a_fine_irregular_mesh(tmp_path):
    # smallest spacing 0.016 nm: L has entries ~3e11 and alpha A L A^T cancels
    # far below the rounding of its terms; the Armijo test must allow for the
    # rounding error of the evaluations (it used to stall and raise)
    from validation.dimensionless_regularization import channels, fit, generate as gen
    wl = channels(121, irregular=True)
    assert np.diff(wl).min() < 0.02
    r = fit(*gen(wl, 0.0, 0), 0, "dimensionless_v1", 0.0, 1e-10, tmp_path)
    assert "error" not in r and r["inner"] == "verified"
    # same regularization bias as on the regular mesh (resolution independence)
    regular = fit(*gen(channels(121), 0.0, 0), 0, "dimensionless_v1", 0.0, 1e-10, tmp_path)
    assert abs(r["log_beta"] - regular["log_beta"]) < 0.01
