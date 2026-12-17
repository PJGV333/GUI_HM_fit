"""Results workspace, responsive layout and reproducible XLSX reports.

* the run record and its presentation (fixed constants, N/A, formatting, no "None");
* the project block of a results workbook: integrity, versions, incomplete or altered files;
* one save -> open -> recompute round trip per module (spectroscopy, NMR with missing
  shifts, acid-base titration, kinetics with two runs), with the original data deleted;
* the layout: splitters honoured after a fit, maximize/restore, preferences per module,
  Reset Calculation keeps the layout; the console keeps everything it filters.

Small simulated data only (seconds per test); no bootstrap beyond a few replicates.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _repro_folder(tmp_path, monkeypatch):
    """Inputs restored from a workbook go to the test folder, not the user's data folder."""
    import hmfit_gui_qt.widgets.project_import as pi

    monkeypatch.setattr(pi, "reproduction_folder", lambda run_id: tmp_path / "reproduced" / run_id)


@pytest.fixture(autouse=True)
def _fresh_layout_preferences():
    """Splitter preferences saved by one test must not reach another."""
    from PySide6.QtCore import QSettings

    QSettings().remove("layout")
    yield
    QSettings().remove("layout")


@pytest.fixture(autouse=True)
def _no_modal_dialogs(monkeypatch):
    """A modal message box would block an offscreen test: record it instead."""
    from PySide6.QtWidgets import QMessageBox

    shown: list[str] = []

    def record(kind):
        def box(*args, **_kw):
            shown.append(f"{kind}: {args[2] if len(args) > 2 else ''}")
            return QMessageBox.StandardButton.Ok
        return staticmethod(box)

    for kind in ("warning", "critical", "information", "question"):
        monkeypatch.setattr(QMessageBox, kind, record(kind))
    return shown


def _pump(qapp, seconds=0.05):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.005)


def _wait(tab, qapp, timeout=90):
    end = time.monotonic() + timeout
    while getattr(tab, "_worker", None) is not None and time.monotonic() < end:
        _pump(qapp, 0.02)
    _pump(qapp, 0.1)
    assert getattr(tab, "_worker", None) is None, "fit did not finish"


def _save_via_dialog(tab, path, monkeypatch, save_slot):
    from PySide6.QtWidgets import QFileDialog

    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(path), "Excel (*.xlsx)")))
    save_slot()
    assert Path(path).is_file()


# ---------------------------------------------------------------------- no Qt needed
def test_number_formatting_and_full_precision_copy():
    from hmfit_core.reporting.formatting import copy_text, format_number

    assert format_number(2.378140787, "log") == "2.3781"
    assert format_number(0.117883, "se_log") == "0.1179"
    assert format_number(27.1449, "percent") == "27.14"
    assert format_number(1.322e6, "linear") == "1.3220e6"
    assert format_number(1e-7, "generic") == "1.00000e-7"
    assert format_number(None, "log") == "N/A" and format_number(float("nan"), "log") == "N/A"
    assert float(copy_text(2.378140787756635)) == 2.378140787756635


def _payload_workbook(tmp_path):
    """A small project workbook written with the real writer (no fit needed)."""
    from hmfit_core.reporting.project import embed_inputs
    from hmfit_core.reporting.run_record import build_run_record
    from hmfit_core.reporting.xlsx_report import write_report_workbook

    data = tmp_path / "data.csv"
    data.write_text("x,y\n1,2\n3,4\n", encoding="utf-8")
    config = {"file_path": str(data), "initial_k": [2.0], "fixed_mask": [False]}
    result = {"success": True, "constants": [{"name": "K1", "log10K": 2.0, "SE_log10K": 0.1}],
              "statistics": {"RMS": 1e-3}, "export_data": {}, "results_text": "x"}
    pcfg, inputs = embed_inputs(config)
    rec = build_run_record("nmr", config, result, inputs=inputs)
    path = tmp_path / "report.xlsx"
    info = write_report_workbook(str(path), rec, legacy=None, project_config=pcfg, inputs=inputs)
    return path, info, rec


def test_project_block_round_trip_and_integrity(tmp_path):
    from hmfit_core.reporting import project as P

    path, info, rec = _payload_workbook(tmp_path)
    assert info["reproducible"] and info["sheets"][0] == "Summary" and info["sheets"][-1] == "HMFit_Project"
    payload = P.read_project_sheet(str(path))
    assert payload["run_id"] == rec.run_id and payload["schema_version"] == P.SCHEMA_VERSION
    assert P.classify_workbook(str(path))["kind"] == "project"
    out = P.materialize_inputs(payload["config"], payload["inputs"], tmp_path / "m")
    assert Path(out["file_path"]).read_text(encoding="utf-8").replace("\r\n", "\n") == "x,y\n1,2\n3,4\n"
    # no absolute path of the author's computer is needed (nor stored in the config)
    assert str(tmp_path) not in json.dumps(payload["config"])


def _edit_project_sheet(path, mutate):
    import openpyxl

    wb = openpyxl.load_workbook(path)
    mutate(wb["HMFit_Project"])
    wb.save(path)


def _data_cells(ws):
    """The cells holding the encoded blocks (rows numbered 1, 2, ... after the header)."""
    return [row[1] for row in ws.iter_rows(min_row=1) if isinstance(row[0].value, int)]


@pytest.mark.parametrize("case", ["tampered", "unknown_version", "missing_block"])
def test_altered_project_blocks_are_refused_with_a_reason(tmp_path, case):
    from hmfit_core.reporting import project as P

    path, _info, _rec = _payload_workbook(tmp_path)
    if case == "tampered":
        def mutate(ws):
            cell = _data_cells(ws)[0]
            text = str(cell.value)
            cell.value = text[:-3] + ("A" if text[-3] != "A" else "B") + text[-2:]
    elif case == "unknown_version":
        def mutate(ws):
            for row in ws.iter_rows():
                if row[0].value == "hmfit_project_schema_version":
                    row[1].value = 99
    else:
        def mutate(ws):
            cells = _data_cells(ws)
            ws.delete_rows(cells[-1].row)
    _edit_project_sheet(path, mutate)
    with pytest.raises(P.ProjectError) as err:
        P.read_project_sheet(str(path))
    message = str(err.value).lower()
    expected = {"tampered": ("integrity", "decoded", "sha"), "unknown_version": ("version",),
                "missing_block": ("block", "incomplete")}[case]
    assert any(word in message for word in expected), message


def test_old_results_workbook_is_recognised_and_explained(tmp_path):
    import pandas as pd

    from hmfit_core.reporting import project as P

    path = tmp_path / "old.xlsx"
    with pd.ExcelWriter(path) as xw:
        pd.DataFrame({"name": ["K1"], "log10K": [2.0]}).to_excel(xw, sheet_name="Constants", index=False)
        pd.DataFrame({"metric": ["RMS"], "value": [1e-3]}).to_excel(xw, sheet_name="Statistics", index=False)
        pd.DataFrame({"text": ["report"]}).to_excel(xw, sheet_name="Report", index=False)
    info = P.classify_workbook(str(path))
    assert info["kind"] == "legacy_report" and info["missing"]
    data = tmp_path / "data.xlsx"
    pd.DataFrame({"t": [0, 1], "A": [0.1, 0.2]}).to_excel(data, index=False)
    assert P.classify_workbook(str(data))["kind"] == "data"


# ---------------------------------------------------------------------- record presentation
def test_fixed_constant_is_shown_as_fixed_and_never_as_none(qapp):
    from hmfit_core.reporting.run_record import build_run_record
    from hmfit_gui_qt.widgets.results_workspace import ResultsWorkspace

    config = {"initial_k": [2.0, 3.0], "fixed_mask": [False, True], "bounds": [[0, 6], [3.0, 3.0]],
              "modelo": [[1, 0], [0, 1], [1, 1], [1, 2]], "column_names": ["H", "G"]}
    result = {"success": True, "constants": [
        {"name": "K1", "log10K": 2.0, "SE_log10K": 0.05}, {"name": "K2", "log10K": 3.0, "SE_log10K": 0.0}],
        "statistics": {"RMS": 1e-3}, "export_data": {"fixed_mask": [False, True]}}
    rec = build_run_record("spectroscopy", config, result)
    assert [p["status"] for p in rec.parameters] == ["Free", "Fixed"]
    assert rec.parameters[1]["se"] is None
    ws = ResultsWorkspace()
    ws.configure(module="spectroscopy")
    ws.show_record(rec)
    texts = [ws.model.display(r, c) for r in range(ws.model.rowCount()) for c in range(ws.model.columnCount())]
    assert "Fixed" in texts and "None" not in " ".join(texts)
    assert "0.0000" not in [ws.model.display(1, c) for c in range(ws.model.columnCount())]
    tsv = ws.model.to_tsv()
    assert tsv.splitlines()[0].startswith("Species\t") and "2.0" in tsv
    statuses = []
    it = ws.tree.invisibleRootItem()
    for i in range(it.childCount()):
        for j in range(it.child(i).childCount()):
            statuses.append(it.child(i).child(j).text(1))
    assert statuses and all(s.split(" ", 1)[1] in ("Passed", "Warning", "Failed", "Not assessed", "Not applicable")
                            for s in statuses)
    ws.deleteLater()


def test_console_filters_hide_but_keep_and_clear_keeps_results(qapp):
    from hmfit_gui_qt.widgets.results_workspace import ResultsWorkspace

    ws = ResultsWorkspace()
    ws.set_running_status("Test", [("Data", "d.xlsx")])
    ws.log.info("[DEBUG] internal shapes (3, 4)\nOptimizer: trf\nIter 1: f(x)=1.0")
    view = ws.log.toPlainText()
    assert "[DEBUG]" not in view and "Optimizer: trf" in view and "Iter 1" in view
    ws.chk_show_iterations.setChecked(False)
    assert "Iter 1" not in ws.log.toPlainText()
    full = ws.log.export_text()
    assert "[DEBUG]" in full and "Iter 1" in full          # Copy / Save keep everything
    ws.show_result_status({"success": True, "statistics": {"RMS": 0.1}})
    ws.btn_clear_log.click()
    assert ws.fit_chip.kind() != "neutral"                  # results are not cleared with the log
    ws.deleteLater()


def test_failed_run_does_not_show_the_previous_results(qapp):
    from hmfit_gui_qt.widgets.results_workspace import ResultsWorkspace

    ws = ResultsWorkspace()
    ws.configure(module="nmr")
    good = {"success": True, "constants": [{"name": "K1", "log10K": 2.0, "SE_log10K": 0.1}],
            "statistics": {"RMS": 1e-3}, "export_data": {}}
    ws.set_running_status("NMR", config={"initial_k": [2.0]})
    ws.show_result_status(good)
    ws.finish_run(good)
    assert ws.model.rowCount() == 1
    first = ws.last_record
    ws.set_running_status("NMR", config={"initial_k": [2.0]})
    ws.set_failed_status("singular matrix")
    assert ws.model.rowCount() == 0 and ws.current_record is not first
    assert "singular matrix" in ws.lbl_message.text() and first.run_id in ws.lbl_message.text()
    assert ws.last_record is first
    ws.deleteLater()


# ---------------------------------------------------------------------- module round trips
def _roundtrip(tab_cls, qapp, tmp_path, monkeypatch, *, prepare, process, save_slot, data_paths,
               check_equal, tab_kwargs=None):
    tab = tab_cls(**(tab_kwargs or {}))
    tab.resize(1366, 768)
    tab.show()
    try:
        prepare(tab)
        process(tab)
        _wait(tab, qapp)
        rec = tab.diagnostics.current_record
        assert rec is not None and rec.ok, getattr(rec, "error_message", "no record")
        xlsx = tmp_path / "results.xlsx"
        _save_via_dialog(tab, xlsx, monkeypatch, lambda: save_slot(tab))
    finally:
        tab.close()
    for p in data_paths:                    # the original data are gone (moved / deleted)
        Path(p).unlink(missing_ok=True)
    from hmfit_core.reporting import project as P

    assert P.classify_workbook(str(xlsx))["kind"] == "project"
    other = tab_cls(**(tab_kwargs or {}))
    other.resize(1366, 768)
    other.show()
    try:
        assert other._open_results_file(str(xlsx), quiet=True) is True
        stored = other.diagnostics.current_record
        assert stored.source == "stored" and stored.run_id == rec.run_id
        assert other.diagnostics.source_chip.label.text() == "Stored results"
        assert [p["value"] for p in stored.parameters] == pytest.approx([p["value"] for p in rec.parameters])
        process(other)
        _wait(other, qapp)
        again = other.diagnostics.current_record
        assert again.ok and again.extra.get("recomputed_from") == rec.run_id
        check_equal(rec, again)
    finally:
        other.close()
    return xlsx


def _same_parameters(a, b, tol=1e-6):
    va = [p["value"] for p in a.parameters]
    vb = [p["value"] for p in b.parameters]
    assert va == pytest.approx(vb, abs=tol)
    sa = [p["se"] for p in a.parameters]
    sb = [p["se"] for p in b.parameters]
    assert [s is None for s in sa] == [s is None for s in sb]
    assert [s for s in sa if s is not None] == pytest.approx([s for s in sb if s is not None], rel=1e-4, abs=1e-9)


def test_spectroscopy_roundtrip(qapp, tmp_path, monkeypatch):
    from test_spectro_golden_regression import _base_config, _build_dataset

    from hmfit_gui_qt.tabs.spectroscopy_tab import SpectroscopyTab

    data = tmp_path / "golden spectra (run 1).xlsx"         # spaces and brackets in the name
    _build_dataset(data, seed=1)
    cfg = _base_config(data)
    cfg.update(render_graphs=False)
    _roundtrip(SpectroscopyTab, qapp, tmp_path, monkeypatch,
               prepare=lambda t: t.load_config(cfg), process=lambda t: t._on_process_clicked(),
               save_slot=lambda t: t._on_save_results_clicked(), data_paths=[data],
               check_equal=_same_parameters)


def test_nmr_roundtrip_with_missing_shifts(qapp, tmp_path, monkeypatch):
    from validation import literature_benchmark as lb

    from hmfit_gui_qt.tabs.nmr_tab import NMRTab

    case = lb.load_case("r09a-r1-11-3n")
    conc, shifts = lb.numeric_table(case)
    shifts = np.array(shifts, dtype=float, copy=True)
    shifts[3, 1] = np.nan                                   # an empty cell in the shifts
    data = tmp_path / "caseB.xlsx"
    cfg = lb.gui_config(case, str(data), conc, shifts)
    cfg["weights_mode"] = "unit"
    xlsx = _roundtrip(NMRTab, qapp, tmp_path, monkeypatch,
                      prepare=lambda t: t.load_config(cfg), process=lambda t: t._on_process_clicked(),
                      save_slot=lambda t: t._on_save_results_clicked(), data_paths=[data],
                      check_equal=_same_parameters)
    import openpyxl

    names = openpyxl.load_workbook(xlsx, read_only=True).sheetnames
    for sheet in ("Summary", "Parameters", "Statistics", "Diagnostics", "Run_Info", "HMFit_Project"):
        assert sheet in names
    assert names[0] == "Summary" and names[-1] == "HMFit_Project"


def test_acid_base_titration_roundtrip(qapp, tmp_path, monkeypatch):
    from test_acid_base_workspace import _load, _synthetic

    from hmfit_gui_qt.tabs.acid_base_workspace import AcidBaseWorkspace

    vols, ph = _synthetic()
    _roundtrip(AcidBaseWorkspace, qapp, tmp_path, monkeypatch,
               prepare=lambda t: _load(t, tmp_path, vols, ph), process=lambda t: t._on_process(),
               save_slot=lambda t: t._on_save_results(), data_paths=[tmp_path / "titration.csv"],
               check_equal=lambda a, b: _same_parameters(a, b, tol=1e-6))


def test_kinetics_two_runs_roundtrip(qapp, tmp_path, monkeypatch):
    from test_kinetics_workflow_gui import MECH, _dataset, _run1_csv

    from hmfit_gui_qt.tabs.kinetics_tab import KineticsTab

    p1, p2 = tmp_path / "run1.csv", tmp_path / "run2.csv"
    _run1_csv(p1)
    _run1_csv(p2)

    def prepare(tab):
        tab.model_opt_plots.set_mechanism_text(MECH)
        tab._on_validate_mechanism()
        d1 = _dataset(p1, y0={"A": 1e-3, "B": 0.0, "C": 0.0})
        d2 = _dataset(p2, y0={"A": 1e-3, "B": 0.0, "C": 0.0})
        d2.name = "run2"
        tab._add_datasets([d1, d2])
        # start near the generating constants (0.05, 0.004): a well-determined fit
        table = tab.model_opt_plots.params_table
        for row in range(table.rowCount()):
            name = table.item(row, 0).text()
            table.item(row, 1).setText({"k1": "0.03", "k2": "0.006"}.get(name, table.item(row, 1).text()))

    def check(a, b):
        assert [p["value"] for p in a.parameters] == pytest.approx([0.05, 0.004], rel=0.05)
        _same_parameters(a, b, tol=1e-9)
        assert a.n_experiments == b.n_experiments == 2

    _roundtrip(KineticsTab, qapp, tmp_path, monkeypatch, prepare=prepare, process=lambda t: t._on_process_clicked(),
               save_slot=lambda t: t._on_save_results_clicked(), data_paths=[p1, p2], check_equal=check)


def test_failed_import_keeps_the_current_work(qapp, tmp_path, monkeypatch):
    from hmfit_gui_qt.tabs.nmr_tab import NMRTab

    path, _info, _rec = _payload_workbook(tmp_path)
    _edit_project_sheet(path, lambda ws: setattr(_data_cells(ws)[0], "value", "HMF1:garbage"))
    tab = NMRTab()
    try:
        before = tab._collect_config() if hasattr(tab, "_collect_config") else None
    except Exception:
        before = None
    tab.lbl_file_status.setText("current work")
    assert tab._open_results_file(str(path), quiet=True) is False
    assert tab.lbl_file_status.text() == "current work"
    assert tab.diagnostics.current_record is None
    tab.deleteLater()


# ---------------------------------------------------------------------- layout
@pytest.mark.parametrize("size", [(1280, 720), (1366, 768), (1600, 900), (1920, 1080), (2560, 1440)])
def test_window_fits_the_screen_and_splitters_follow_the_user(qapp, size):
    from hmfit_gui_qt.main_window import MainWindow

    w = MainWindow()
    w.resize(*size)
    w.show()
    _pump(qapp, 0.2)
    try:
        assert w.width() <= size[0] and w.height() <= size[1]
        for tab in _module_tabs(w):
            _bring_to_front(tab)
            _pump(qapp, 0.1)
            main = tab._main_split
            total = sum(main.sizes())
            floor = main.widget(0).minimumSizeHint().width()
            assert floor <= 420, f"{type(tab).__name__}: the left panel cannot be narrowed below {floor} px"
            main.moveSplitter(int(0.3 * total), 1)
            _pump(qapp, 0.05)
            assert abs(main.sizes()[0] - max(int(0.3 * total), floor)) <= 2
            main.moveSplitter(int(0.6 * total), 1)
            _pump(qapp, 0.05)
            left = main.sizes()[0]
            assert abs(left - int(0.6 * total)) <= 2
            tab.resize(tab.width() - 1, tab.height())      # a layout request must not move it back
            _pump(qapp, 0.05)
            assert abs(main.sizes()[0] - left) <= 2
    finally:
        w.close()


def _bring_to_front(widget):
    from PySide6.QtWidgets import QStackedWidget

    w = widget
    while w.parentWidget() is not None:
        parent = w.parentWidget()
        if isinstance(parent, QStackedWidget):
            parent.setCurrentWidget(w)
        w = parent


def _module_tabs(window):
    from hmfit_gui_qt.tabs.kinetics_tab import KineticsTab
    from hmfit_gui_qt.tabs.nmr_tab import NMRTab
    from hmfit_gui_qt.tabs.spectroscopy_tab import SpectroscopyTab

    tabs = []
    for cls in (SpectroscopyTab, NMRTab, KineticsTab):
        tabs += [t for t in window.findChildren(cls) if getattr(t, "_main_split", None) is not None]
    return tabs


def test_maximize_restore_and_persistence_survive_reset(qapp):
    from PySide6.QtCore import QSettings

    from hmfit_gui_qt.tabs.nmr_tab import NMRTab
    from hmfit_gui_qt.widgets.module_panels import decorate_module

    QSettings().remove("layout/nmr")
    tab = NMRTab()
    decorate_module(tab)
    tab.resize(1366, 768)
    tab.show()
    _pump(qapp, 0.2)
    lay = tab._module_layout
    right = tab.diagnostics.parentWidget()
    sizes = right.sizes()
    tab.diagnostics.btn_max_plot.click()
    assert lay.maximized == "plot" and right.sizes()[1] < sizes[1]
    tab.diagnostics.btn_max_plot.click()
    assert lay.maximized is None and right.sizes() == sizes
    tab.diagnostics.btn_max_results.click()
    assert right.sizes()[0] < sizes[0]
    tab.diagnostics.btn_max_results.click()
    total = sum(right.sizes())
    right.moveSplitter(int(0.4 * total), 1)
    lay.save()
    stored = float(QSettings().value("layout/nmr/plot_fraction"))
    assert stored == pytest.approx(right.sizes()[0] / total, abs=0.02)
    tab.reset_tab()
    assert QSettings().value("layout/nmr/plot_fraction") is not None   # Reset Calculation keeps it
    tab.close()
    other = NMRTab()
    decorate_module(other)
    other.resize(1600, 900)
    other.show()
    _pump(qapp, 0.3)
    r2 = other.diagnostics.parentWidget()
    assert r2.sizes()[0] / sum(r2.sizes()) == pytest.approx(stored, abs=0.03)
    other.diagnostics.btn_restore_layout.click()
    assert QSettings().value("layout/nmr/plot_fraction") is None
    other.close()


def test_seeded_bootstrap_is_attached_to_its_run(qapp, tmp_path):
    """A few replicates with a seed: the analysis is stored with the run it belongs to."""
    from validation import literature_benchmark as lb

    from hmfit_gui_qt.tabs.nmr_tab import NMRTab

    case = lb.load_case("r09a-r1-11-3n")
    conc, shifts = lb.numeric_table(case)
    cfg = lb.gui_config(case, str(tmp_path / "b.xlsx"), conc, shifts)
    cfg["weights_mode"] = "unit"
    from hmfit_gui_qt.widgets.module_panels import decorate_module

    tab = NMRTab()
    decorate_module(tab)
    tab.show()
    try:
        tab.load_config(cfg)
        tab._on_process_clicked()
        _wait(tab, qapp)
        rec = tab.diagnostics.current_record
        panel = tab.model_opt_plots.errors_panel if hasattr(tab.model_opt_plots, "errors_panel") else tab.model_opt_plots
        end = time.monotonic() + 30
        while getattr(panel, "_errors_worker", None) is not None and time.monotonic() < end:
            _pump(qapp, 0.05)
        keys = [panel.combo_error_method.itemData(i) for i in range(panel.combo_error_method.count())]
        method = next(k for k in keys if k and k != "analytic")      # first resampling method
        panel.combo_error_method.setCurrentIndex(keys.index(method))
        panel.spin_error_b.setMinimum(5)
        panel.spin_error_b.setValue(10)
        panel.edit_error_seed.setText("123")
        panel._on_error_compute_clicked()
        end = time.monotonic() + 60
        while getattr(panel, "_errors_worker", None) is not None and time.monotonic() < end:
            _pump(qapp, 0.05)
        analysis = rec.error_analysis
        assert analysis is not None and analysis["run_id"] == rec.run_id
        assert str(analysis.get("seed")) == "123" and int(analysis.get("B")) == 10
        assert analysis.get("method") == method
    finally:
        tab.close()
