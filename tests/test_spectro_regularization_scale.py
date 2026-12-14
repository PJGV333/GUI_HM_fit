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
