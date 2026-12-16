import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


ROOT = _repo_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hmfit_core import run_spectroscopy
from hmfit_core.solvers import NewtonRaphson
from hmfit_core.processors.spectroscopy_processor import compute_spectral_weights


def _build_dataset(path: Path, *, seed: int, tail_noise: float = 0.0) -> None:
    rng = np.random.default_rng(seed)

    wavelengths = np.linspace(240.0, 600.0, 31, dtype=float)
    m = 10
    h_tot = np.full(m, 1.0e-3, dtype=float)
    g_tot = np.linspace(0.0, 2.0e-3, m, dtype=float)
    c_tot = np.column_stack([h_tot, g_tot])

    modelo = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], dtype=float)
    solver = NewtonRaphson(c_tot, modelo, nas=[], model_sett="Free")
    c_abs, _ = solver.concentraciones(np.array([3.0], dtype=float))

    wl = wavelengths
    eps = np.zeros((3, wl.size), dtype=float)
    eps[0, :] = 1.2e3 * np.exp(-((wl - 265.0) ** 2) / (2.0 * 22.0**2))
    eps[1, :] = 0.8e3 * np.exp(-((wl - 320.0) ** 2) / (2.0 * 26.0**2))
    eps[2, :] = 1.6e3 * np.exp(-((wl - 350.0) ** 2) / (2.0 * 30.0**2))

    y = c_abs @ eps
    y += np.linspace(0.020, -0.010, m, dtype=float)[:, None]
    y += rng.normal(scale=2.0e-4, size=y.shape)

    tail = wl >= 450.0
    if tail_noise > 0.0:
        y[:, tail] += rng.normal(scale=tail_noise, size=(m, int(np.count_nonzero(tail))))

    spec_df = pd.DataFrame(y.T, index=wl, columns=[f"p{i+1}" for i in range(m)])
    conc_df = pd.DataFrame({"H": h_tot, "G": g_tot})

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        spec_df.to_excel(writer, sheet_name="Spectra", index=True)
        conc_df.to_excel(writer, sheet_name="Conc", index=False)


def _base_config(file_path: Path) -> dict:
    return {
        "file_path": str(file_path),
        "spectra_sheet": "Spectra",
        "conc_sheet": "Conc",
        "column_names": ["H", "G"],
        "receptor_label": "H",
        "guest_label": "G",
        "efa_enabled": False,
        "efa_eigenvalues": 0,
        "modelo": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        "non_abs_species": [],
        "algorithm": "Newton-Raphson",
        "model_settings": "Free",
        "optimizer": "powell",
        "initial_k": [3.0],
        "bounds": [(0.0, 6.0)],
        "channels_raw": "All",
        "channels_mode": "all",
        "channels_resolved": [],
        "show_stability_diagnostics": False,
        "multi_start_runs": 1,
        # historical basic estimator, explicit so that the unconstrained default of new
        # projects does not change the meaning of the comparison
        "eps_solver_mode": "soft_penalty",
        "mu": 1e-2,
        "alpha_smooth": 0.0,
    }


def _as_species_by_lambda(a_export, n_lambda: int) -> np.ndarray:
    arr = np.asarray(a_export, dtype=float)
    if arr.ndim != 2:
        raise AssertionError(f"Expected 2D absorptivity matrix, got shape={arr.shape}")
    if arr.shape[0] == n_lambda:
        return arr.T
    return arr


#: alpha_smooth of the original advanced configuration (the golden references); it shrinks
#: the spectra far more than the data constrain them (docs/GOLDEN_ACCEPTANCE_AUDIT.md)
HISTORICAL_ADVANCED_ALPHA = 0.02
#: advanced configuration of the scientific acceptance gate (approved re-specification)
ACCEPTANCE_ADVANCED_ALPHA = 0.0


def _run_golden(seed: int, tail_noise: float, tmp_path: Path, *, alpha_smooth: float = HISTORICAL_ADVANCED_ALPHA):
    xlsx = tmp_path / f"golden_{seed}.xlsx"
    _build_dataset(xlsx, seed=seed, tail_noise=tail_noise)

    cfg_default = _base_config(xlsx)
    out_default = run_spectroscopy(cfg_default)
    assert out_default.get("success", False), out_default.get("error")

    cfg_enh = dict(cfg_default)
    cfg_enh.update(
        {
            "baseline_mode": "range",
            "baseline_start": 450.0,
            "baseline_end": 600.0,
            "baseline_auto_quantile": 0.20,
            "weighting_mode": "std",
            "weighting_power": 1.0,
            "weighting_normalize": True,
            "eps_solver_mode": "soft_bound",
            "mu": 1e-2,
            "delta_mode": "relative",
            "delta_rel": 0.005,
            "alpha_smooth": float(alpha_smooth),
        }
    )
    out_enh = run_spectroscopy(cfg_enh)
    assert out_enh.get("success", False), out_enh.get("error")
    return out_default, out_enh


@pytest.mark.parametrize('seed,tail_noise', [(1, 0.0), (2, 0.0), (3, 1.5e-3)])
def test_spectro_golden_regression_soft_bound(seed: int, tail_noise: float, tmp_path: Path) -> None:
    out_default, out_enh = _run_golden(seed, tail_noise, tmp_path)
    k_default = float(out_default["export_data"]["k"][0])
    k_enh = float(out_enh["export_data"]["k"][0])
    assert abs(k_enh - k_default) < 0.6

    export = out_enh["export_data"]
    lb = np.asarray(export.get("lower_bound"), dtype=float).ravel()
    assert lb.size > 0
    n_lambda = len(export.get("nm") or [])
    a_solver = _as_species_by_lambda(export.get("A_solver"), n_lambda=n_lambda)
    assert a_solver.shape[0] == lb.size
    min_per_species = np.min(a_solver, axis=1)
    assert np.all(min_per_species >= (lb - 1e-8))
    references = json.loads((ROOT / 'tests/data/spectroscopy_golden_4967989.json').read_text())['cases']
    for variant, result in [('basic', out_default), ('advanced', out_enh)]:
        ref = next(r for r in references if r['seed'] == seed and r['variant'] == variant)
        export = result['export_data']
        np.testing.assert_allclose(export['k'], ref['k'], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(export['A_solver'], ref['A_solver'], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(export['yfit'], ref['actual_prediction'], rtol=1e-5, atol=1e-8)


@pytest.mark.scientific_acceptance
@pytest.mark.parametrize('seed,tail_noise', [(1, 0.0), (2, 0.0), (3, 1.5e-3)])
def test_spectro_golden_scientific_fit_quality(seed: int, tail_noise: float, tmp_path: Path) -> None:
    """Advanced configuration (baseline range, std weighting, soft bound) without smoothing:
    its fit must be about as good as the basic one."""
    out_default, out_enh = _run_golden(seed, tail_noise, tmp_path, alpha_smooth=ACCEPTANCE_ADVANCED_ALPHA)
    rms_default = float(out_default["statistics"]["RMS"])
    rms_enh = float(out_enh["statistics"]["RMS"])
    assert np.isfinite(rms_default) and np.isfinite(rms_enh)
    assert rms_enh <= (1.5 * rms_default)


def test_baseline_range_fallback_when_channels_missing(tmp_path: Path) -> None:
    xlsx = tmp_path / "baseline_fallback.xlsx"
    _build_dataset(xlsx, seed=7, tail_noise=0.0)

    cfg = _base_config(xlsx)
    all_nm = np.linspace(240.0, 600.0, 31, dtype=float).tolist()
    cfg.update(
        {
            "channels_mode": "custom",
            "channels_resolved": [nm for nm in all_nm if nm < 430.0],
            "baseline_mode": "range",
            "baseline_start": 450.0,
            "baseline_end": 600.0,
            "baseline_auto_quantile": 0.20,
        }
    )
    out = run_spectroscopy(cfg)
    assert out.get("success", False), out.get("error")

    meta = out["export_data"]["baseline_meta"]
    assert str(meta.get("mode")) == "auto"
    assert str(meta.get("requested_mode")) == "range"
    warnings = [str(w).lower() for w in (out.get("warnings") or [])]
    assert any("falling back to auto baseline" in w for w in warnings)


@pytest.mark.parametrize("mode", ["std", "max"])
def test_weighting_degenerate_profile_fallback_to_uniform(mode: str) -> None:
    y = np.zeros((8, 12), dtype=float)
    w, meta = compute_spectral_weights(y, mode=mode, normalize=True, power=1.0)
    assert w.shape == (12,)
    assert np.allclose(w, 1.0, atol=0.0, rtol=0.0)
    assert "warning" in meta


@pytest.mark.parametrize('seed,tail_noise', [(1, 0.0), (3, 1.5e-3)])
def test_spectro_golden_excessive_smoothing_is_detected(seed: int, tail_noise: float, tmp_path: Path) -> None:
    """Evidence kept from the original advanced configuration (alpha_smooth = 0.02): the RMS is
    the one of the spectra actually fitted, it is far above the basic fit, the smoothing is
    flagged as dominating the data, and the result is never reported as a clean local fit."""
    out_default, out_enh = _run_golden(seed, tail_noise, tmp_path, alpha_smooth=HISTORICAL_ADVANCED_ALPHA)
    export = out_enh["export_data"]
    rms = float(out_enh["statistics"]["RMS"])
    resid = np.asarray(export["residuals"], dtype=float)
    assert rms == pytest.approx(float(np.sqrt(np.mean(resid ** 2))), rel=1e-12)
    # residuals are those of the fitted spectra (yfit), not of an unconstrained projection
    yfit = np.asarray(export["yfit"], dtype=float)
    y_used = yfit - resid if yfit.shape == resid.shape else None
    assert y_used is not None and np.all(np.isfinite(y_used))
    assert rms > 1.5 * float(out_default["statistics"]["RMS"])
    scale = export.get("regularization_scale") or out_enh.get("regularization_scale") or {}
    assert scale.get("smoothing_dominates") is True
    assert any("Smoothness penalty dominates" in str(w) for w in (out_enh.get("warnings") or []))
    inner = export.get("inner_optimality") or {}
    overall = (export.get("optimization_validation") or {}).get("overall_status")
    if inner.get("status") != "verified":
        assert overall != "locally_verified"


def test_spectro_golden_unconstrained_ols_mode(tmp_path: Path) -> None:
    """New default estimator on the golden data: OLS absorptivities of either sign, no lower
    bound, and a data misfit no larger than with the soft penalty (a superset of estimates)."""
    xlsx = tmp_path / "golden_1.xlsx"
    _build_dataset(xlsx, seed=1)
    cfg = _base_config(xlsx)
    out_soft = run_spectroscopy(cfg)
    cfg_ols = dict(cfg, eps_solver_mode="unconstrained", mu=1e-2, delta_rel=0.005)
    out_ols = run_spectroscopy(cfg_ols)
    assert out_ols.get("success", False), out_ols.get("error")
    export = out_ols["export_data"]
    assert export.get("eps_solver_mode") == "unconstrained"
    lb = export.get("lower_bound")
    assert lb is None or np.asarray(lb, dtype=float).size == 0
    assert float(out_ols["statistics"]["RMS"]) <= float(out_soft["statistics"]["RMS"]) * (1 + 1e-9)
    assert abs(float(export["k"][0]) - float(out_soft["export_data"]["k"][0])) < 0.6
    neg = export.get("negative_absorptivities") or {}
    assert "species" in neg
