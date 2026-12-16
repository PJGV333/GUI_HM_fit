"""Phase 4.1: the four module tabs share actions, states, diagnostics and Errors panel."""
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _wait(qapp, cond, timeout=120.0):
    import time

    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return False


def _kinetics_tab(qapp):
    from hmfit.kinetics.data.fit_dataset import KineticsFitDataset
    from hmfit.kinetics.mechanism_editor.parser import parse_mechanism
    from hmfit.kinetics.model.kinetics_model import KineticsModel
    from hmfit_gui_qt.tabs.kinetics_tab import KineticsTab
    from hmfit_gui_qt.widgets.kinetics_model_opt_plots import KineticsParamState

    mech = "species: A, B\nA -> B ; k1\n"
    t = np.linspace(0.0, 60.0, 25)
    y0 = {"A": 1e-3, "B": 0.0}
    C = KineticsModel(parse_mechanism(mech)).solve_concentrations(t, y0, {"k1": 0.05})
    D = C @ np.array([[800.0, 100.0], [200.0, 900.0]]) + np.random.default_rng(0).normal(0, 1e-3, (25, 2))
    tab = KineticsTab()
    tab.model_opt_plots.set_mechanism_text(mech)
    tab._on_validate_mechanism()
    tab._datasets.append(KineticsFitDataset(t=t, y0=dict(y0), D=D, name="run1"))
    tab._refresh_dataset_list()
    tab._dataset_list.setCurrentRow(0)
    tab.model_opt_plots.set_params_state(KineticsParamState(
        param_names=["k1"], values=[0.03], bounds=[(0.0, None)], fixed_mask=[False], log_mask=[False]))
    tab._update_fit_state()
    return tab


def test_kinetics_uses_shared_actions_diagnostics_and_errors(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    from hmfit_gui_qt.widgets.error_analysis_widget import ErrorAnalysisWidget
    from hmfit_gui_qt.widgets.module_panels import ActionsBar, DiagnosticsPanel

    tab = _kinetics_tab(qapp)
    assert isinstance(tab.actions_bar, ActionsBar) and isinstance(tab.diagnostics, DiagnosticsPanel)
    assert isinstance(tab.model_opt_plots.errors_panel, ErrorAnalysisWidget)
    assert tab.btn_process.text() == "Process Data" and tab.btn_process.isEnabled()
    assert not tab.btn_save.isEnabled()
    tab.btn_process.click()
    assert tab.btn_cancel.isEnabled() and not tab.btn_process.isEnabled()
    assert tab.diagnostics.lbl_fit_status.text() == "Fit: running..."
    assert _wait(qapp, lambda: tab._worker is None)
    qapp.processEvents()
    assert tab.btn_save.isEnabled() and not tab.btn_cancel.isEnabled()
    assert tab.diagnostics.lbl_fit_status.text().startswith("Fit: finished")

    # Plot export (PNG and CSV) through the shared PlotController.
    mop = tab.model_opt_plots
    assert mop.btn_export_png.isEnabled() and mop.btn_export_csv.isEnabled()
    png, csv = tmp_path / "plot.png", tmp_path / "plot.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(png), "")))
    mop.btn_export_png.click()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(csv), "")))
    mop.btn_export_csv.click()
    assert png.stat().st_size > 0 and csv.read_text().strip()

    # Errors: kinetics methods (no audit label, no log10K header) and the kinetics workbook.
    panel = mop.errors_panel
    assert [panel.combo_error_method.itemData(i) for i in range(panel.combo_error_method.count())] == [
        "analytic", "bootstrap_linear", "bootstrap_onestep", "bootstrap_full_refit"]
    assert panel.combo_error_bootstrap is not None
    out = panel.compute_now()
    assert panel.table_error_results.horizontalHeaderItem(8).text() == "%err"
    assert panel.table_error_results.horizontalHeaderItem(1).text() == "Estimate"
    xlsx = tmp_path / "errors.xlsx"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(xlsx), "")))
    panel.btn_error_export.click()
    import pandas as pd

    sheets = pd.read_excel(xlsx, sheet_name=None)
    assert list(sheets) == ["Results", "Correlation", "Meta"]
    assert float(sheets["Results"].loc[0, "SE"]) == pytest.approx(float(np.asarray(out["se"])[0]), rel=1e-12)

    # Reset Calculation returns the module to its initial state, as in every module.
    tab.reset_tab()
    assert tab._datasets == [] and tab._model is None and tab.model_opt_plots.mechanism_text() == ""
    assert not tab.btn_process.isEnabled() and not tab.btn_save.isEnabled()
    assert tab.diagnostics.lbl_fit_status.text() == "Fit: -" and not panel.has_errors_context()
    tab.deleteLater()


def test_kinetics_import_config_clears_previous_results(qapp):
    tab = _kinetics_tab(qapp)
    tab.btn_process.click()
    assert _wait(qapp, lambda: tab._worker is None)
    qapp.processEvents()
    assert tab.btn_save.isEnabled()
    tab._apply_config({"mechanism_text": "species: A, B\nA -> B ; k1\n", "params": {"k1": {"value": 0.02}}})
    assert tab._last_result is None and not tab.btn_save.isEnabled()
    assert tab.table_fit_summary.rowCount() == 0
    assert not tab.model_opt_plots.errors_panel.has_errors_context()
    tab.deleteLater()


def _acid_tab(qapp, tmp_path):
    import pandas as pd

    from hmfit_core.acid_base import make_simple_acid_base_system
    from hmfit_core.potentiometry import PotentiometryExperiment, simulate_pH_titration
    from hmfit_gui_qt.tabs.acid_base_tab import AcidBaseTab

    system = make_simple_acid_base_system(analytical_concentration=1.0e-2, pka=[5.0], base_charge=-1)
    vols = np.linspace(0.0, 18.0, 30)
    exp = PotentiometryExperiment(initial_volume=10.0, titrant_volumes=vols, analyte_concentration=1.0e-2,
                                  titrant_concentration=1.0e-2, titrant_type="base")
    pH = simulate_pH_titration(exp, system) + np.random.default_rng(1).normal(0, 2e-3, vols.size)
    path = tmp_path / "pot.xlsx"
    pd.DataFrame({"volume_mL": vols, "pH": pH}).to_excel(path, index=False, sheet_name="Pot")
    tab = AcidBaseTab()
    assert not tab.btn_process.isEnabled()          # no data
    cfg = {"file_path": str(path), "sheet_name": "Pot", "data_type": "potentiometry",
           "titrant_concentration": 1.0e-2, "initial_volume": 10.0, "titrant_type": "base"}
    tab.load_config(cfg)
    tab.spin_analyte_conc.setValue(1.0e-2)
    tab._set_parameter_value("pKa1", "4.2")
    return tab, cfg


def test_potentiometry_shared_actions_plots_and_stale_results(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    from hmfit_gui_qt.widgets.module_panels import ActionsBar, DiagnosticsPanel

    tab, cfg = _acid_tab(qapp, tmp_path)
    assert isinstance(tab.actions_bar, ActionsBar) and isinstance(tab.diagnostics, DiagnosticsPanel)
    assert tab._data_group.title() == "DATA / INPUT"
    assert tab.diagnostics.chk_show_diag.isHidden()  # meaningless for this core
    assert tab.btn_process.isEnabled() and not tab.btn_save.isEnabled()
    assert not tab.btn_render_graphs.isEnabled() and not tab.btn_export_png.isEnabled()
    tab.btn_process.click()
    assert tab.btn_cancel.isEnabled() and tab.diagnostics.lbl_fit_status.text() == "Fit: running..."
    assert _wait(qapp, lambda: tab._worker is None)
    qapp.processEvents()
    assert tab.btn_save.isEnabled() and tab.btn_render_graphs.isEnabled()
    assert tab.diagnostics.lbl_fit_status.text().startswith("Fit: finished")

    png, csv = tmp_path / "fit.png", tmp_path / "fit.csv"
    assert tab.btn_export_png.isEnabled() and tab.btn_export_csv.isEnabled()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(png), "")))
    tab.btn_export_png.click()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(csv), "")))
    tab.btn_export_csv.click()
    assert png.read_bytes()[:4] == b"\x89PNG" and "pH_observed" in csv.read_text()

    # Importing a configuration removes the previous results.
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(tmp_path / "c.json"), "")))
    import json

    (tmp_path / "c.json").write_text(json.dumps(cfg))
    tab.btn_import.click()
    assert tab._last_result is None and not tab.btn_save.isEnabled() and not tab.btn_export_png.isEnabled()
    assert tab.diagnostics.lbl_fit_status.text() == "Fit: -"

    tab.reset_tab()
    assert not tab.btn_process.isEnabled() and "pKa1" not in tab.log.toPlainText()
    tab.deleteLater()


@pytest.mark.parametrize("key", ["spectro", "nmr"])
def test_import_config_clears_previous_results(qapp, tmp_path, key):
    """Same rule in every module: after Import Config no result of the previous run stays."""
    from tools.ui_audit.phase4_capture import make_inputs

    from hmfit_gui_qt.tabs.nmr_tab import NMRTab
    from hmfit_gui_qt.tabs.spectroscopy_tab import SpectroscopyTab

    cfg = make_inputs(tmp_path)[key]
    tab = (SpectroscopyTab if key == "spectro" else NMRTab)()
    tab.load_config(cfg)
    assert tab.btn_process.isEnabled() and not tab.btn_save.isEnabled()
    tab.btn_process.click()
    assert tab.btn_cancel.isEnabled() and not tab.btn_import.isEnabled()
    assert _wait(qapp, lambda: tab._worker is None, timeout=300)
    qapp.processEvents()
    assert tab._last_result is not None and tab.btn_save.isEnabled()
    tab.load_config(cfg)
    assert tab._last_result is None and not tab.btn_save.isEnabled()
    assert tab.diagnostics.lbl_fit_status.text() == "Fit: -"
    assert not tab.model_opt_plots.errors_panel.has_errors_context()
    tab.deleteLater()


def test_reset_asks_only_when_work_would_be_lost(qapp, tmp_path, monkeypatch):
    """One rule in the four modules: confirm Reset Calculation only when there is work to lose."""
    from tools.ui_audit.phase4_capture import make_inputs

    import hmfit_gui_qt.widgets.module_panels as panels
    from hmfit_gui_qt.tabs.acid_base_tab import AcidBaseTab
    from hmfit_gui_qt.tabs.kinetics_tab import KineticsTab
    from hmfit_gui_qt.tabs.nmr_tab import NMRTab
    from hmfit_gui_qt.tabs.spectroscopy_tab import SpectroscopyTab

    asked: list[bool] = []
    answer = {"value": False}

    def fake_confirm(parent):
        asked.append(True)
        return answer["value"]

    monkeypatch.setattr(panels, "confirm_reset", fake_confirm)
    inputs = make_inputs(tmp_path)
    for cls, load in (
        (SpectroscopyTab, lambda t: t.load_config(inputs["spectro"])),
        (NMRTab, lambda t: t.load_config(inputs["nmr"])),
        (AcidBaseTab, lambda t: t.load_config(inputs["acid"])),
        (KineticsTab, None),
    ):
        tab = cls()
        asked.clear()
        tab.btn_reset.click()                      # nothing to lose: no question
        assert asked == []
        if load is None:
            tab = _kinetics_tab(qapp)
        else:
            load(tab)
        assert tab._has_work()
        answer["value"] = False
        tab.btn_reset.click()                      # declined: the work stays
        assert asked == [True] and tab._has_work()
        answer["value"] = True
        tab.btn_reset.click()                      # accepted: initial state
        assert asked == [True, True] and not tab._has_work()
        tab.deleteLater()
