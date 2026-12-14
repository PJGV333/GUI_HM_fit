"""P0.3: separate status fields and an independent balance check (no false success)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from hmfit_core import run_spectroscopy  # noqa: E402
from hmfit_core.api import run_nmr_fit  # noqa: E402
from hmfit_core.exports import write_results_xlsx  # noqa: E402
from hmfit_core.utils.scientific_status import build_scientific_status  # noqa: E402
from test_nmr_export_coefficients import _case as _nmr_case  # noqa: E402
from test_spectro_golden_regression import _base_config, _build_dataset  # noqa: E402

M11 = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
FIELDS = {"optimizer_success", "speciation_converged", "mass_balance_valid", "inner_solver_converged",
          "physical_solution_valid", "scientific_status", "uncertainty_status"}


def _species(H, G, K):
    b = H + G + 1 / K
    hg = 2 * H * G / (b + np.sqrt((H - G) ** 2 + (2 * (H + G) + 1 / K) / K))
    return np.column_stack([H - hg, G - hg, hg])


def test_optimizer_success_does_not_imply_valid_balances():
    T = np.array([[1e-3, 5e-4], [1e-3, 1e-3]])
    C = _species(T[:, 0], T[:, 1], 1e4)
    good = build_scientific_status(optimizer_success=True, model=M11, totals=T, species=C,
                                   inner_solver_converged=True, uncertainty_status="analytic")
    assert good["scientific_status"] == "valid" and good["mass_balance_valid"]
    bad_c = C.copy()
    bad_c[1, 1] *= 1.001  # 0.1 % error in one guest balance
    bad = build_scientific_status(optimizer_success=True, model=M11, totals=T, species=bad_c,
                                  inner_solver_converged=True, uncertainty_status="analytic")
    assert bad["optimizer_success"] is True
    assert bad["scientific_status"] == "invalid" and not bad["mass_balance_valid"]
    assert bad["uncertainty_status"] == "not_available"
    assert bad["diagnostics"]["worst_balance_component"] == 1
    assert bad["diagnostics"]["worst_balance_point"] == 1


def test_negative_or_non_finite_species_are_not_physical():
    T = np.array([[1e-3, 5e-4]])
    C = _species(T[:, 0], T[:, 1], 1e4)
    C[0, 2] = -C[0, 2]
    st = build_scientific_status(optimizer_success=True, model=M11, totals=T, species=C)
    assert not st["physical_solution_valid"] and st["scientific_status"] == "invalid"
    st = build_scientific_status(optimizer_success=True, speciation_error="iteration limit reached")
    assert not st["speciation_converged"] and st["scientific_status"] == "invalid"


def test_spectroscopy_reports_status_in_results_text_json_and_xlsx(tmp_path):
    path = tmp_path / "golden.xlsx"
    _build_dataset(path, seed=1)
    cfg = _base_config(path)
    cfg.update(render_graphs=False, mu=0.0)
    out = run_spectroscopy(cfg)
    st = out["scientific_status"]
    assert FIELDS <= set(st)
    assert st["mass_balance_valid"] and st["speciation_converged"] and st["physical_solution_valid"]
    assert st["diagnostics"]["max_rel_balance_error"] <= 1e-8
    assert out["export_data"]["scientific_status"] == st
    assert "Scientific status:" in out["results_text"]
    xlsx = tmp_path / "out.xlsx"
    write_results_xlsx(xlsx, constants=out["constants"], statistics=out["statistics"],
                       results_text=out["results_text"], export_data=out["export_data"])
    sheet = pd.read_excel(xlsx, sheet_name="Scientific_status", header=1)
    values = dict(zip(sheet["metric"], sheet["value"]))
    assert values["scientific_status"] == st["scientific_status"]
    assert bool(values["mass_balance_valid"]) is True


def test_nmr_reports_status_with_exact_zero_component(tmp_path):
    # the receptor total is exactly 0 in the first point of each series
    out = run_nmr_fit(_nmr_case(tmp_path))
    st = out["scientific_status"]
    assert FIELDS <= set(st)
    assert st["mass_balance_valid"] and st["physical_solution_valid"]
    assert st["inner_solver_converged"] is None
    Co = np.asarray(out["export_data"]["Co"], float)
    CT = np.asarray(out["export_data"]["C_T"], float)
    zero = CT[:, 0] == 0.0
    assert zero.any()
    # species containing R (free R, RQX, RX) are exact zeros at those points
    assert np.all(Co[zero][:, [0, 3, 4]] == 0.0)
    assert "Scientific status:" in out["results_text"]


def test_gui_status_chip_marks_invalid_result_as_failed():
    from hmfit_gui_qt.widgets.fit_status import FAILED, summarize_fit
    st = build_scientific_status(optimizer_success=True, speciation_error="iteration limit reached")
    summary = summarize_fit({"success": True, "scientific_status": st, "warnings": []})
    assert summary["status"] == FAILED and "INVALID" in summary["label"]
    assert any("did not converge" in w for w in summary["warnings"])
