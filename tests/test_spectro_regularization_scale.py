"""Diagnostic of the dimensionless strength of mu and alpha_smooth.

The golden "enhanced" configuration uses alpha_smooth = 0.02 with
concentrations in M, so alpha*lambda_max(L) is ~2e4 times the largest data
curvature; the same alpha with concentrations in mM is ~0.02 times it. The
diagnostic must report this scaling, warn only in the dominant case and leave
the estimate unchanged (the golden regression references cover the latter).
"""
from pathlib import Path

import numpy as np
import pytest

from hmfit_core import run_spectroscopy
from hmfit_core.processors.spectroscopy_processor import regularization_scale_report
from validation.pre_thermo_spectro_ablation import ENHANCED, base_config, generate, write_xlsx

WARNING = "Smoothness penalty dominates the data"


def _fit(tmp_path: Path, unit_power: int, **overrides):
    data = generate(1, 0.0, unit_power=unit_power)
    path = tmp_path / f"golden_{unit_power}.xlsx"
    write_xlsx(data, path)
    cfg = base_config(path, unit_power)
    cfg.update(ENHANCED)
    cfg.update(overrides)
    out = run_spectroscopy(cfg)
    assert out["success"], out.get("error")
    return out


def test_golden_enhanced_smoothing_is_reported_as_dominant(tmp_path):
    out = _fit(tmp_path, 0)
    scale = out["export_data"]["regularization_scale"]
    assert scale["smoothing_dominates"] is True
    assert 1e4 < scale["rho_alpha"] < 1e5
    assert 1e2 < scale["rho_mu"] < 1e4
    assert any(WARNING in w for w in out["warnings"])
    assert WARNING in out["results_text"]


def test_same_alpha_in_millimolar_is_not_dominant(tmp_path):
    molar = _fit(tmp_path, 0)["export_data"]["regularization_scale"]
    out = _fit(tmp_path, 3)
    milli = out["export_data"]["regularization_scale"]
    assert milli["smoothing_dominates"] is False
    assert not any(WARNING in w for w in out["warnings"])
    # Same chemistry, concentrations x1e3: both ratios scale by 1e-6, up to the
    # different fitted constant (C is evaluated at each fit's own estimate).
    assert milli["rho_alpha"] / molar["rho_alpha"] == pytest.approx(1e-6, rel=0.5)
    assert milli["rho_mu"] / molar["rho_mu"] == pytest.approx(1e-6, rel=0.5)


def test_weak_smoothing_is_not_reported(tmp_path):
    out = _fit(tmp_path, 0, alpha_smooth=1e-8)
    scale = out["export_data"]["regularization_scale"]
    assert scale["smoothing_dominates"] is False
    assert scale["rho_alpha"] < 0.1


def test_report_uses_the_multipliers_of_the_absolute_inner_problem():
    C = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    L = np.diag([1.0, 4.0, 1.0])
    legacy = regularization_scale_report(C, np.array([0.5, 0.5, 0.5]), 1.0, 1.0, L, "legacy", 3)
    absolute = regularization_scale_report(C, np.array([0.5, 0.5, 0.5]), 1.0, 1.0, L, "absolute", 3)
    curvature = float(np.linalg.eigvalsh(C.T @ C).max())
    assert legacy["data_curvature_max"] == pytest.approx(curvature)
    assert absolute["data_curvature_max"] == pytest.approx(0.25 * curvature)
    assert legacy["rho_alpha"] == pytest.approx(4.0 / curvature)


# --------------------------------------------------------------- P1.3 / P1.4
def test_curvatures_rank_and_inactive_negativity_penalty():
    C = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    x = np.linspace(0.0, 1.0, 9)
    L = np.diag(np.arange(1.0, 10.0))
    A = np.vstack([1.0 + x, 2.0 - x])  # no negative coefficient
    Y = C @ A
    rep = regularization_scale_report(C, None, 0.5, 0.1, L, "absolute", 9, A=A, Y=Y)
    eig = np.linalg.eigvalsh(C.T @ C)
    assert rep["data_curvature_max"] == pytest.approx(eig[-1])
    assert rep["data_curvature_min"] == pytest.approx(eig[0])
    assert rep["effective_rank"] == 2 and rep["n_species"] == 2
    assert rep["rho_alpha_weak"] == pytest.approx(0.1 * 9.0 / eig[0])
    assert rep["mu_penalty_active"] is False and rep["negative_coefficients"] == 0
    assert rep["penalized_coefficient_change"] == pytest.approx(0.0, abs=1e-12)
    # hard NNLS uses neither penalty
    hard = regularization_scale_report(C, None, 0.5, 0.1, L, "absolute", 9, A=A, Y=Y,
                                       eps_solver_mode="nnls_hard")
    assert hard["rho_mu"] == 0.0 and hard["smoothing_active"] is False


def test_linear_spectra_are_not_attenuated():
    from hmfit_core.utils.regularization import continuous_second_derivative
    x = np.linspace(400.0, 700.0, 41)
    L = continuous_second_derivative(x)
    C = np.array([[1.0, 0.2], [0.5, 1.0], [0.3, 0.3], [1.0, 1.0]])
    A = np.vstack([1.0 + (x - 400) / 300, 2.0 - (x - 400) / 300])
    rep = regularization_scale_report(C, None, 0.0, 1e3, L, "absolute", 41, A=A, Y=C @ A)
    assert rep["spectral_attenuation_best"] < 1e-6 and rep["spectral_attenuation_species"] < 1e-6
    bump = np.exp(-((x - 550.0) / 5.0) ** 2)
    narrow = 0.1 * A + bump  # a narrow band dominates the spectrum
    rough = regularization_scale_report(C, None, 0.0, 1.0, L, "absolute", 41, A=narrow, Y=C @ narrow)
    assert rough["spectral_attenuation_species"] > 0.1


@pytest.mark.parametrize("seed,tail_noise", [(1, 0.0), (2, 0.0), (3, 1.5e-3)])
def test_golden_absolute_alpha_is_detected_as_over_regularization(tmp_path, seed, tail_noise):
    """The historical enhanced configuration (alpha_smooth = 0.02, absolute, M).

    Kept as an explicit over-regularization case: the detector must fire, the
    penalties must visibly change the fit and the constant is biased (true
    log beta 3). The historical acceptance test (RMS_enh <= 1.5 RMS_default)
    is unchanged and fails on the same cases.
    """
    data = generate(seed, tail_noise)
    path = tmp_path / "g.xlsx"
    write_xlsx(data, path)
    cfg = base_config(path)
    cfg.update(ENHANCED)
    out = run_spectroscopy(cfg)
    scale = out["export_data"]["regularization_scale"]
    assert scale["smoothing_dominates"] is True
    assert scale["penalized_fit_change"] > 0.1
    assert scale["spectral_attenuation_species"] > 0.3
    assert any(WARNING in w for w in out["warnings"])
    assert abs(out["export_data"]["k"][0] - 3.0) > 0.25
