"""Limits of the bootstrap: what the program says about them, and that the Errors tab, Diagnostics,
the workbook, the full report and the reopened project say the same. Real interface (Qt offscreen)
on the small data of the manual; seconds, no campaign."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hmfit_core.reporting import project as P  # noqa: E402
from hmfit_core.reporting.full_report import to_text  # noqa: E402
from hmfit_core.reporting.run_record import ANALYSIS_CHECKS, PASSED, WARNING, RunRecord  # noqa: E402
from hmfit_core.utils.errors import describe_resampling, effective_units, resampling_notes  # noqa: E402
from hmfit_core.utils.residual_diagnostics import titration_residual_checks  # noqa: E402
from test_prebeta_corrections import DATA, _config, _t17, _t20  # noqa: E402

H11 = [("NH", "H"), ("ArH 1", "H"), ("ArH 2", "H")]


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


# --------------------------------------------------------------------------- effective units and notes
def test_effective_units_known_cases():
    n = 24
    assert effective_units(np.ones((1, n)), np.arange(n)) == pytest.approx([n])          # a mean: all points count
    J = np.zeros((1, n))
    J[0, [3, 9]] = 1.0
    assert effective_units(J, np.arange(n)) == pytest.approx([2.0])                       # two points decide
    wide = np.repeat(J, 5, axis=0).reshape(1, 5, n).transpose(0, 2, 1).reshape(1, -1)     # five channels per point
    assert effective_units(wide, np.repeat(np.arange(n), 5)) == pytest.approx([2.0])
    assert np.isnan(effective_units(np.zeros((1, n)), np.arange(n))).all()


def test_the_note_depends_on_the_effective_points_not_only_on_their_number():
    assert resampling_notes(200, "row", 2, 60.0) == []
    many_but_two_decide = resampling_notes(24, "row", 2, 1.9)
    assert len(many_but_two_decide) == 1 and "Do not report it as a 95 % interval" in many_but_two_decide[0]
    balanced = resampling_notes(24, "row", 2, 14.0)[0]
    assert "too short" in balanced and "Do not report" not in balanced


def test_scalar_data_and_residual_bootstrap_name_their_real_unit():
    d = describe_resampling(block="element", n_units=15, scalar=True, J=np.ones((1, 15)), groups=np.arange(15))
    assert d["resample_by"] == "titration point" and d["n_effective_units"] == pytest.approx(15)
    d = describe_resampling(block="row", n_units=60, kind="residual", J=np.ones((1, 60)), groups=np.arange(60))
    assert d["resample_by"] == "data element" and d["n_effective_units"] is None and "replacement" in d["text"]


def test_correlated_residuals_are_reported_for_titrations():
    rng = np.random.default_rng(5)
    fit = np.zeros((20, 40))                                # simulated: samples x wavelengths
    white = rng.normal(size=fit.shape)
    shifted = white * 0.1 + rng.normal(size=(20, 1))        # each spectrum has its own baseline
    for noise, expected in ((white, False), (shifted, True)):
        for box in (np.asarray, lambda a: np.asarray(a).tolist()):
            c = titration_residual_checks("spectroscopy", {"Y": box(noise.T), "yfit": box(fit.T)})
            assert bool(c["channel_note"]) is expected and c["serial_note"] == ""
    drift = np.linspace(-1, 1, 20)[:, None] + 0.1 * white[:, :3]
    assert titration_residual_checks("nmr", {"Chemical_Shifts": drift, "Calculated_Chemical_Shifts": 0 * drift})["serial_note"]


def test_a_suspicious_but_undecided_correlation_is_not_called_passed():
    """Tutorial 3: r1 = 0.45 over 13 samples (a complex is missing) is not significant alone."""
    from hmfit_core.reporting.run_record import NOT_ASSESSED, _residual_rows
    from hmfit_core.run_nmr import run_nmr

    row, = _residual_rows("nmr", run_nmr(_nmr([[1, 1]], [3.0]))["export_data"])
    assert row["status"] == NOT_ASSESSED and "13" in row["details"]


# --------------------------------------------------------------------------- the whole way, four modules
def _decorated(tab):
    from hmfit_gui_qt.widgets.module_panels import decorate_module        # as the main window does

    decorate_module(tab)
    return tab


def _wait_errors(panel, qapp, timeout=90):
    end = time.monotonic() + timeout
    while getattr(panel, "_errors_worker", None) is not None and time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.01)
    assert panel._errors_worker is None, "the analysis did not finish"


def _equilibrium(qapp, module, cfg):
    from test_xlsx_reports import _wait
    from hmfit_gui_qt.tabs.nmr_tab import NMRTab
    from hmfit_gui_qt.tabs.spectroscopy_tab import SpectroscopyTab

    tab = _decorated((SpectroscopyTab if module == "spectroscopy" else NMRTab)())
    cfg = {**cfg, "bounds": [{"min": -2.0, "max": 15.0}] * len(cfg["initial_k"])}
    tab.load_config(cfg)
    tab._on_process_clicked()
    _wait(tab, qapp)
    panel = getattr(tab.model_opt_plots, "errors_panel", tab.model_opt_plots)
    return tab, tab.diagnostics, panel, tab._on_save_results_clicked


def _acid_base(qapp, tmp_path):
    """The classic editor, opened from the workspace: the only acid-base view with an Errors tab."""
    from test_xlsx_reports import _wait
    from hmfit_gui_qt.tabs.acid_base_workspace import AcidBaseWorkspace

    ws = AcidBaseWorkspace()
    ws.open_classic_editor({"file_path": str(DATA / "T07_pka_uvvis.csv"), "data_type": "spectroscopy",
                            "component_name": "A", "pka_initial": "6.0"})
    tab = ws._classic
    tab._keep_workspace = ws                       # its parent
    tab._on_process_clicked()
    _wait(tab, qapp)
    return tab, tab.diagnostics, tab.errors_panel, tab._on_save_results_clicked


def _kinetics(qapp, tmp_path):
    from test_kinetics_workflow_gui import MECH, _dataset, _run1_csv
    from test_xlsx_reports import _wait
    from hmfit_gui_qt.tabs.kinetics_tab import KineticsTab

    _run1_csv(tmp_path / "run1.csv")
    kt = _decorated(KineticsTab())
    kt.model_opt_plots.set_mechanism_text(MECH)
    kt._on_validate_mechanism()
    kt._add_datasets([_dataset(tmp_path / "run1.csv", y0={"A": 1e-3, "B": 0.0, "C": 0.0})])
    kt._on_process_clicked()
    _wait(kt, qapp)
    return kt, kt.diagnostics, kt.model_opt_plots.errors_panel, kt._on_save_results_clicked


def _nmr(model, start):
    return _config("T03_nmr_musketeer_H1.xlsx", ["H", "G"], model, start, signals=H11)


def _dimer():
    c = _config("T24_dimer.xlsx", ["D"], [[2]], [4.0])
    c.update(column_names=["D"], guest_label="")
    return c


CASES = {
    "uv": lambda q, t: _equilibrium(q, "spectroscopy", _t20(None)),
    "uv_efa3": lambda q, t: _equilibrium(q, "spectroscopy", _t20(3)),
    "uv_efa2": lambda q, t: _equilibrium(q, "spectroscopy", _t20(2)),
    "uv_dimer": lambda q, t: _equilibrium(q, "spectroscopy", _dimer()),
    "nmr_11": lambda q, t: _equilibrium(q, "nmr", _nmr([[1, 1]], [3.0])),
    "nmr_12": lambda q, t: _equilibrium(q, "nmr", _nmr([[1, 1], [1, 2]], [3.0, 4.0])),
    "nmr_noncoop": lambda q, t: _equilibrium(q, "nmr", _t17(2.5)),
    "acid_base": _acid_base,
    "kinetics": _kinetics,
}


@pytest.mark.parametrize("name", list(CASES))
def test_errors_diagnostics_workbook_report_and_reopening_agree(name, qapp, tmp_path, monkeypatch):
    from test_xlsx_reports import _assert_consolidated, _rows, _save

    tab, workspace, panel, save = CASES[name](qapp, tmp_path)
    try:
        rec = workspace.current_record
        assert rec.ok
        before = [(p["id"], p.get("value"), p.get("se")) for p in rec.parameters]
        combo = panel.combo_error_method
        method = "bootstrap_linear"
        combo.setCurrentIndex(combo.findData(method))
        panel.spin_error_b.setValue(200)
        panel.edit_error_seed.setText("7")
        panel._on_error_compute_clicked()
        _wait_errors(panel, qapp)
        out, a = panel._errors_last_output, rec.error_analysis
        assert out["method"] == method and a["run_id"] == rec.run_id and a["seed"] == 7 and a["B"] == 200
        assert [(p["id"], p.get("value"), p.get("se")) for p in rec.parameters] == before    # the fit is not touched
        # what was resampled, and its limits, in the Errors tab ...
        assert a["resample_by"] in ("titration point", "pH point", "time point (spectrum)", "data element")
        assert f"Resampling unit={a['resample_by']} ({a['n_resampling_units']} units" in out["summary"]
        shown = panel.text_error_summary.toPlainText()
        assert sorted(shown.splitlines()) == sorted(out["summary"].splitlines())
        for note in a.get("notes") or []:
            assert note in out["summary"]
            if name != "acid_base":                       # its diagnostics are listed in their own block
                assert shown.startswith(("WARNING:", "NOTE:"))
        # ... with the numbers of the table: one row per constant
        names = [str(n) for n in out["param_names"]]
        assert [row["Parameter"] for row in a["parameters"]][:len(names)] == names or out.get("results_rows")
        if name == "uv_efa2":                    # not enough singular values: no error, with the reason
            assert all(row["SE"] is None and row["Note"] for row in a["parameters"])
        elif not out.get("results_rows"):
            se = np.asarray(out["se_log10"] if out.get("se_log10") is not None else out["se"], float)
            np.testing.assert_allclose([row["SE"] for row in a["parameters"]], se)
        # ... in Diagnostics ...
        rows = [d for d in rec.diagnostics if d["check"] in ANALYSIS_CHECKS]
        assert a["resample_by"] in rows[0]["details"] and rows[0]["status"] == (WARNING if a.get("notes") else PASSED)
        assert [d["details"] for d in rows[1:]] == (a.get("notes") or [])
        # ... in the workbook ...
        path = tmp_path / f"{name}_result.xlsx"
        _save(tab, path, monkeypatch, save)
        _assert_consolidated(path)
        unc = {r[0]: r[1] for r in _rows(path, "Uncertainty") if r and r[0]}
        assert unc["Resampling unit"] == a["resample_by"] and unc["Number of units"] == a["n_resampling_units"]
        assert "bootstrap" in unc["Method"]
        diag = " ".join(str(c) for r in _rows(path, "Diagnostics") for c in r if c)
        text = to_text(rec)
        for note in a.get("notes") or []:
            assert note in unc["Notes"] and note in diag and note in text
        # ... and after reopening the file
        payload = P.read_project_sheet(path)
        again = RunRecord.from_dict(payload["stored_results"], config=payload["config"])
        assert again.error_analysis["parameters"] == a["parameters"] and again.error_analysis.get("notes") == a.get("notes")
        assert [d for d in again.diagnostics if d["check"] in ANALYSIS_CHECKS] == rows
        if name in ("uv", "uv_efa3", "uv_efa2"):          # a second analysis replaces the rows of the first
            combo.setCurrentIndex(combo.findData("analytic"))
            panel._on_error_compute_clicked()
            _wait_errors(panel, qapp)
            assert "resample_by" not in rec.error_analysis and "B" not in rec.error_analysis
            assert not [d for d in rec.diagnostics if d["check"] == ANALYSIS_CHECKS[0]]
    finally:
        tab.close()


def test_saved_configuration_keeps_the_efa_route_of_the_bootstrap(qapp, tmp_path, monkeypatch):
    """Reopen a project with EFA, repeat the fit, and refit: the replicates still start from the
    experimental spectra and every one repeats the truncation."""
    from hmfit_core.utils import svd_reconstruction as svd
    from test_xlsx_reports import _save, _wait
    from hmfit_gui_qt.tabs.spectroscopy_tab import SpectroscopyTab

    tab, _ws, _panel, save = _equilibrium(qapp, "spectroscopy", _t20(3))
    path = tmp_path / "efa.xlsx"
    _save(tab, path, monkeypatch, save)
    tab.close()
    payload = P.read_project_sheet(path)
    cfg = P.materialize_inputs(payload["config"], payload["inputs"], tmp_path / "again")
    calls = {"origin": 0}
    origin = svd.simulated_origin
    monkeypatch.setattr(svd, "simulated_origin", lambda *a, **k: (calls.__setitem__("origin", calls["origin"] + 1), origin(*a, **k))[1])
    tab = SpectroscopyTab()
    try:
        tab.load_config(cfg)
        tab._on_process_clicked()
        _wait(tab, qapp)
        panel = getattr(tab.model_opt_plots, "errors_panel", tab.model_opt_plots)
        ctx = panel._errors_context
        assert ctx["efa_context"] is not None and np.shape(ctx["efa_context"]["Y_exp"]) == np.shape(ctx["Y"])
        out = tab.model_opt_plots._compute_errors_from_context(ctx, options={
            "method": "bootstrap_full_refit_audit", "B": 60, "seed": 3, "wild": "rademacher", "wild_block": "element",
            "lam": 1e-3, "include_16_84": False, "max_iter": 50, "tol": 1e-8, "fail_policy": "skip"})
        assert calls["origin"] == 1
        analytic = tab.model_opt_plots._compute_errors_from_context(ctx, options={"method": "analytic"})
        # resampling the reconstruction residuals instead would give less than half of the error
        ratio = np.asarray(out["se_log10"], float) / np.asarray(analytic["se_log10"], float)
        assert np.all((0.7 < ratio) & (ratio < 1.4)), ratio
    finally:
        tab.close()
