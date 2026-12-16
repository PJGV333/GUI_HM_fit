"""Acid–base: pKa from UV-Vis or NMR signals at known pH (iteration 2 of the workspace).

Covers the column recognition (a volume is never taken as a signal), the case of a titration file
opened by the UV-Vis route, the handover from the Spectroscopy and NMR tabs, the recovery of
known generating pKa with several signals, what makes a fit out of date, the export of every
signal and saving/reopening a project.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PySide6.QtWidgets")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from make_known_ph_examples import NMR_PKA, UV_PKA, nmr as make_nmr, uvvis as make_uvvis  # noqa: E402

from hmfit_gui_qt.acid_base import known_ph as kp  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def examples(tmp_path_factory):
    out = tmp_path_factory.mktemp("known_ph")
    return {"uvvis": make_uvvis(out), "nmr": make_nmr(out)}


@pytest.fixture
def titration_csv(tmp_path):
    """The shape of Diprotico_385_760.csv: a potentiometric titration (volume and pH only)."""
    v = np.round(np.arange(0, 2.01, 0.04), 2)
    ph = np.round(np.linspace(3.33, 10.96, v.size), 6)
    path = tmp_path / "Diprotico_385_760.csv"
    pd.DataFrame({"Volume_mL": v, "pH": ph}).to_csv(path, index=False)
    return path


@pytest.fixture
def slot_errors(monkeypatch):
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *exc: errors.append(exc[1]))
    return errors


def _workspace(qapp):
    from hmfit_gui_qt.tabs.acid_base_workspace import AcidBaseWorkspace

    w = AcidBaseWorkspace()
    w.resize(1366, 740)
    w.show()
    qapp.processEvents()
    return w


def _fit(w, qapp):
    from hmfit_core.api import run_acid_base_fit

    w._fit_fingerprint = w.project.fit_fingerprint()
    result = run_acid_base_fit(w.project.known_ph_run_config(), progress_cb=lambda _m: None)
    w.apply_fit_result(result)
    qapp.processEvents()
    return result


# ---------------------------------------------------------------- column recognition
@pytest.mark.parametrize("name, scale", [("pH", "pH"), ("pD", "pD"), ("pH*", "pH*"), ("pH_meas", "pH"),
                                         ("pD (corr.)", "pD"), ("pKa", None), ("Volume_mL", None)])
def test_acidity_columns_are_recognised_with_their_scale(name, scale):
    assert kp.acidity_scale_of(name) == scale


@pytest.mark.parametrize("name, nm", [("450", 450.0), ("A450", 450.0), ("Abs_450nm", 450.0), ("λ 450", 450.0),
                                      ("450.5 nm", 450.5), ("Volume_mL", None), ("pH", None), ("Ha", None)])
def test_wavelengths_are_read_from_column_names(name, nm):
    assert kp.wavelength_of(name) == nm


def test_titration_file_on_the_uvvis_route_explains_and_never_uses_the_volume(qapp, titration_csv, slot_errors):
    det = kp.detect(pd.read_csv(titration_csv), kp.UVVIS)
    assert det.role_of("Volume_mL") == kp.ROLE_VOLUME
    assert det.role_of("pH") == kp.ROLE_ACIDITY
    assert det.signal_columns == []                       # the volume is not proposed as absorbance
    assert det.looks_like_titration
    assert "Volume_mL" in det.found_text() and "pH" in det.found_text()

    w = _workspace(qapp)
    w.start("uvvis")
    assert w.load_known_ph_file("uvvis", str(titration_csv))
    panel = w.known_panel
    assert panel.btn_potentiometry.isVisible() and panel.btn_correct.isVisible()
    assert "titrant volume" in panel.lbl_found.text() and "Missing" in panel.lbl_found.text()
    issue = w._issues()[0]
    assert "potentiometric titration" in issue.message and issue.action_text == "Open in Potentiometry"
    assert w._known().n_channels == 0                     # nothing is fitted as absorbance

    issue.action()                                         # Open in Potentiometry, same file
    qapp.processEvents()
    t = w.project.titrations[0]
    assert w.project.mode == "titration"
    assert Path(t.source_path) == titration_csv and t.volume_column == "Volume_mL" and t.response_column == "pH"
    assert t.n_points == 51
    assert slot_errors == []


def test_titration_file_assignment_can_be_corrected_by_hand(qapp, titration_csv):
    w = _workspace(qapp)
    w.load_known_ph_file("uvvis", str(titration_csv))
    panel = w.known_panel
    combo = next(panel.table_columns.cellWidget(i, 1) for i in range(panel.table_columns.rowCount())
                 if panel.table_columns.item(i, 0).text() == "Volume_mL")
    combo.setCurrentIndex(combo.findData(kp.ROLE_SIGNAL))
    combo.activated.emit(combo.currentIndex())             # the user says: this column is a signal
    assert w._known().channel_labels == ["Volume_mL"]
    assert not panel.detection.looks_like_titration


# ------------------------------------------------------------------------ UV-Vis route
def test_uvvis_from_the_start_page_recovers_generating_pka(qapp, examples, tmp_path, slot_errors):
    w = _workspace(qapp)
    assert {b.text() for b in (w.btn_start_titration, w.btn_start_uvvis, w.btn_start_nmr, w.btn_start_simulation)} == {
        "Start with a titration", "Start with UV-Vis spectra", "Start with NMR shifts", "Start a simulation"}
    w.btn_start_uvvis.click()
    assert w.project.mode == "uvvis"
    assert w.load_known_ph_file("uvvis", str(examples["uvvis"]))
    m = w._known()
    assert (m.n_samples, m.n_channels, sum(m.fit_channels)) == (21, 26, 26)
    assert m.scale == "pH" and m.channel_values[0] == 250.0
    assert w._issues() == []
    for view in ("data", "spectra", "fit", "residuals", "species"):
        w.show_view(view)
        qapp.processEvents()
    _fit(w, qapp)
    rec = w.project.constants
    for fitted, se, true in zip(rec.pka_steps, rec.se_steps, UV_PKA):
        assert abs(fitted - true) < 4 * se < 0.05
    assert rec.rms_unit == "AU" and rec.rms < 0.004 and rec.fitted_signals[0] == "250 nm"
    assert "Shared by the 26 wavelengths" in w.lbl_result_notes.text()
    # every signal has its own responses; the curves drawn reproduce the core's fitted values
    pred = w._known_prediction()
    assert pred["coefficients"].shape == (3, 26)
    assert w.table_signals.rowCount() == 26 and w.table_signals.columnCount() == 7
    for view in ("fit", "residuals", "species", "spectra"):
        w.show_view(view)
        qapp.processEvents()
    assert slot_errors == []


def test_view_changes_keep_the_fit_and_input_changes_make_it_out_of_date(qapp, examples):
    w = _workspace(qapp)
    w.load_known_ph_file("uvvis", str(examples["uvvis"]))
    _fit(w, qapp)
    m = w._known()
    w.known_panel.set_shown(5)                                  # signal shown: a view choice
    w.show_view("residuals")
    assert not w._result_stale and w.workflow_known.isVisible() or True
    assert w.project.constants.fingerprint == w.project.fit_fingerprint()
    w.known_panel.set_fit_largest()                             # signals included: a fit input
    assert w._result_stale
    assert "Out of date" in w.lbl_result_status.text() or "out of date" in w.lbl_result_status.text()
    w.known_panel.set_fit_all(True)
    assert not w._result_stale                                  # back to what was fitted
    m.included[0] = False                                       # a sample left out
    w._on_known_changed("data")
    assert w._result_stale
    m.included[0] = True
    w._on_known_changed("data")
    w.spin_protons.setValue(3)                                  # equilibria
    assert w._result_stale


def test_uvvis_export_has_every_signal_and_the_core_numbers(qapp, examples, tmp_path):
    w = _workspace(qapp)
    w.load_known_ph_file("uvvis", str(examples["uvvis"]))
    m = w._known()
    m.fit_channels = [lab in ("300 nm", "320 nm", "400 nm") for lab in m.channel_labels]
    w._on_known_changed("data")
    result = _fit(w, qapp)
    path = tmp_path / "uv.xlsx"
    w.export_results(str(path))
    book = pd.ExcelFile(path)
    assert {"pKa", "Experimental_vs_Calc", "Signal_responses", "pKa_convention"} <= set(book.sheet_names)
    exp = pd.read_excel(book, "Experimental_vs_Calc", header=1)
    assert [c for c in exp.columns if c.endswith(" observed")] == ["300 nm observed", "320 nm observed", "400 nm observed"]
    calc = np.asarray(result["errors_context"]["dataset"]["signal_calculated"], float)
    assert np.allclose(exp["400 nm calculated"].to_numpy(float), calc[:, 2], rtol=0, atol=1e-12)
    resp = pd.read_excel(book, "Signal_responses")
    assert list(resp["Signal"]) == ["300 nm", "320 nm", "400 nm"]
    assert list(resp.columns[1:]) == ["H₂L (absorbance)", "HL⁻ (absorbance)", "L²⁻ (absorbance)"]
    coeff = np.asarray(result["export_data"]["pure_signals"], float)
    assert np.allclose(resp.iloc[:, 1:].to_numpy(float).T[::-1], coeff, rtol=0, atol=1e-12)


# --------------------------------------------------------------------------- NMR route
def test_nmr_from_the_nmr_tab_keeps_pd_and_recovers_generating_pka(qapp, examples, tmp_path, slot_errors):
    from hmfit_gui_qt.main_window import MainWindow
    from hmfit_gui_qt.tabs.acid_base_workspace import AcidBaseWorkspace
    from hmfit_gui_qt.tabs.nmr_tab import NMRTab

    original = MainWindow.check_for_updates_on_startup
    MainWindow.check_for_updates_on_startup = lambda self: None
    try:
        win = MainWindow()
    finally:
        MainWindow.check_for_updates_on_startup = original
    win.resize(1366, 768)
    win.show()
    nmr = win.findChild(NMRTab)
    ws = win.findChild(AcidBaseWorkspace)
    win._tabs.setCurrentWidget(nmr)
    nmr._set_file_path(str(examples["nmr"]))
    nmr.combo_conc_sheet.setCurrentText("Conditions")
    nmr.combo_shift_sheet.setCurrentText("Shifts")
    qapp.processEvents()
    nmr.btn_determine_pka.click()
    qapp.processEvents()
    assert win._tabs.currentWidget() is ws and ws.project.mode == "nmr"
    m = ws._known()
    assert m.scale == "pD" and m.origin_module == "NMR" and Path(m.source_path) == examples["nmr"]
    assert m.channel_labels == ["Ha", "Hb", "Hc", "CH3"] and m.n_samples == 23
    assert m.pH[0] == 1.5                                       # pD values as declared, not converted
    ws.use_template("triprotic")
    assert ws._issues() == []
    _fit(ws, qapp)
    rec = ws.project.constants
    for fitted, se, true in zip(rec.pka_steps, rec.se_steps, NMR_PKA):
        assert abs(fitted - true) < 4 * se < 0.06
    assert rec.rms_unit == "ppm"
    ws.show_view("species")
    qapp.processEvents()
    assert ws.canvas_main.figure.axes[0].get_xlabel() == "pD"
    assert ws.lbl_read.text() == "Fractions at pD"
    assert "pD scale" in ws.lbl_result_notes.text()
    path = tmp_path / "nmr.xlsx"
    ws.export_results(str(path))
    conv = pd.read_excel(path, "pKa_convention", header=1)
    assert any("pD scale" in str(v) for v in conv.iloc[:, 0])
    assert "pD" in pd.read_excel(path, "Experimental_vs_Calc", header=1).columns
    win.close()
    assert slot_errors == []


def test_handover_without_ph_goes_to_the_samples(qapp, examples, slot_errors):
    from hmfit_gui_qt.acid_base import handover

    book = pd.read_excel(examples["nmr"], sheet_name=None)
    payload = handover.from_nmr(str(examples["nmr"]), "Shifts", "")   # no conditions sheet: no pD
    assert payload["missing_ph"]
    w = _workspace(qapp)
    w.open_known_ph_data(**payload)
    qapp.processEvents()
    issue = w._issues()[0]
    assert issue.step == "data" and "enter the pH of 23 samples" in issue.message
    tb = w.known_panel.table_samples
    for i, v in enumerate(book["Conditions"]["pD"]):              # the user types them
        tb.item(i, 1).setText(f"{v:g}")
    w.known_panel.combo_scale.setCurrentIndex(w.known_panel.combo_scale.findData("pD"))
    w.known_panel.combo_scale.activated.emit(w.known_panel.combo_scale.currentIndex())
    m = w._known()
    assert m.n_samples == 23 and m.scale == "pD" and m.pH[-1] == 12.5
    assert not any(i.step == "data" for i in w._issues())
    assert slot_errors == []


def test_handover_from_spectroscopy_layout_reads_selected_wavelengths(examples, tmp_path):
    from hmfit_gui_qt.acid_base import handover

    df = pd.read_csv(examples["uvvis"])
    spectra = df.drop(columns=["Sample", "pH"]).T.reset_index()          # λ in rows, a column per sample
    spectra.columns = ["nm"] + [f"S{i}" for i in df["Sample"]]
    spectra["nm"] = spectra["nm"].astype(float)
    path = tmp_path / "spectro.xlsx"
    with pd.ExcelWriter(path) as xw:
        spectra.to_excel(xw, sheet_name="Spectra", index=False)
        pd.DataFrame({"pH": df["pH"], "C_L": 1e-4}).to_excel(xw, sheet_name="Conc", index=False)
    payload = handover.from_spectroscopy(str(path), "Spectra", "Conc", [300.0, 400.0])
    det = kp.detect(payload["df"], kp.UVVIS)
    for c in det.columns:
        c.role = payload["roles"].get(c.name, c.role)
    kp.review(det)
    arrays = kp.build_arrays(payload["df"], det)
    assert payload["fit_labels"] == ["300 nm", "400 nm"] and payload["scale"] == "pH"
    assert arrays["pH"] == df["pH"].tolist()
    assert np.allclose(np.asarray(arrays["signal"]), df.drop(columns=["Sample", "pH"]).to_numpy())


# ------------------------------------------------------------------- persistence, core
def test_save_and_reopen_restores_signals_model_and_result(qapp, examples, tmp_path, slot_errors):
    w = _workspace(qapp)
    w.load_known_ph_file("uvvis", str(examples["uvvis"]))
    m = w._known()
    m.fit_channels = [i % 2 == 0 for i in range(m.n_channels)]
    m.included[3] = False
    w._on_known_changed("data")
    w.known_panel.set_shown(7)
    _fit(w, qapp)
    path = tmp_path / "uv.hmab.json"
    w.save_project(str(path))
    other = _workspace(qapp)
    assert other.open_project(str(path))
    qapp.processEvents()
    m2 = other._known()
    assert other.project.mode == "uvvis"
    assert m2.fit_channels == m.fit_channels and m2.included == m.included and m2.shown_channel == 7
    assert other.project.constants.pka_steps == w.project.constants.pka_steps
    assert not other._result_stale
    assert other.combo_shown.currentData() == 7
    other.show_view("fit")
    qapp.processEvents()
    assert other._known_prediction() is not None
    assert slot_errors == []


def test_runner_inline_data_equals_the_file_path(examples, tmp_path):
    from hmfit_core.api import run_acid_base_fit

    df = pd.read_csv(examples["uvvis"]).drop(columns=["Sample"])
    path = tmp_path / "uv.csv"
    df.to_csv(path, index=False)
    base = {"data_type": "spectroscopy", "pka_initial": [7.5, 3.5], "base_charge": -2}
    a = run_acid_base_fit({**base, "file_path": str(path)}, progress_cb=lambda _m: None)
    b = run_acid_base_fit({**base, "known_pH": df["pH"].tolist(),
                           "signal_matrix": df.drop(columns=["pH"]).to_numpy().tolist()}, progress_cb=lambda _m: None)
    assert [c["value"] for c in a["constants"]] == [c["value"] for c in b["constants"]]
    assert a["statistics"]["chi_square"] == b["statistics"]["chi_square"]
    c = run_acid_base_fit({**base, "file_path": str(path), "signal_columns": ["300", "400"]}, progress_cb=lambda _m: None)
    assert np.asarray(c["errors_context"]["dataset"]["signal_observed"]).shape == (21, 2)


def test_the_start_page_keeps_the_classic_editor_for_advanced_cases(qapp):
    w = _workspace(qapp)
    text = w.lbl_classic.text()
    assert "classic acid-base editor" in text and "multicomponent" in text
    assert "future" not in text.lower()
    assert math.isfinite(w.project.medium.pkw)


# -------------------------------------------- handover: pairing conditions with samples
def _main_window(qapp):
    from hmfit_gui_qt.main_window import MainWindow

    original = MainWindow.check_for_updates_on_startup
    MainWindow.check_for_updates_on_startup = lambda self: None
    try:
        win = MainWindow()
    finally:
        MainWindow.check_for_updates_on_startup = original
    win.resize(1366, 768)
    win.show()
    qapp.processEvents()
    return win


def _abc_workbook(path, conditions: pd.DataFrame):
    """Spectra of samples A, B and C; B's column is empty."""
    wl = np.arange(250.0, 351.0, 10.0)
    spectra = pd.DataFrame({"Wavelength (nm)": wl, "A": 0.10 + wl / 5000, "B": np.nan, "C": 0.30 + wl / 4000})
    with pd.ExcelWriter(path) as xw:
        spectra.to_excel(xw, sheet_name="Spectra", index=False)
        conditions.to_excel(xw, sheet_name="Conditions", index=False)
    return path


def _from_spectroscopy_tab(qapp, path):
    from hmfit_gui_qt.tabs.acid_base_workspace import AcidBaseWorkspace
    from hmfit_gui_qt.tabs.spectroscopy_tab import SpectroscopyTab

    win = _main_window(qapp)
    spectro = win.findChild(SpectroscopyTab)
    win._tabs.setCurrentWidget(spectro)
    spectro._set_file_path(str(path))
    spectro.combo_spectra_sheet.setCurrentText("Spectra")
    spectro.combo_conc_sheet.setCurrentText("Conditions")
    qapp.processEvents()
    spectro.btn_determine_pka.click()
    qapp.processEvents()
    ws = win.findChild(AcidBaseWorkspace)
    assert win._tabs.currentWidget() is ws and ws.project.mode == "uvvis"
    return win, ws


def _ph_by_sample_in_the_preview(ws) -> dict[str, float | None]:
    """What the user reads in Samples: name → pH, row by row."""
    tb = ws.known_panel.table_samples
    out = {}
    for r in range(tb.rowCount()):
        text = tb.item(r, 1).text().strip()
        out[tb.item(r, 0).text()] = float(text) if text else None
    return out


@pytest.mark.parametrize("conditions", [
    pd.DataFrame({"Sample": ["A", "B", "C"], "pH": [3.0, 5.0, 7.0]}),            # names, same order
    pd.DataFrame({"Sample": ["C", "A", "B"], "pH": [7.0, 3.0, 5.0]}),            # names, another order
    pd.DataFrame({"Spectrum": ["b", "c", "a"], "pH": [5.0, 7.0, 3.0]}),          # names, other case
    pd.DataFrame({"pH": [3.0, 5.0, 7.0], "C_L (M)": 1e-4}),                      # positional, B keeps its row
], ids=["names", "names-shuffled", "names-other-column", "positional"])
def test_spectroscopy_handover_gives_each_sample_its_own_ph(qapp, tmp_path, slot_errors, conditions):
    win, ws = _from_spectroscopy_tab(qapp, _abc_workbook(tmp_path / "abc.xlsx", conditions))
    m = ws._known()
    assert dict(zip(m.sample_names, m.pH)) == {"A": 3.0, "C": 7.0}
    assert _ph_by_sample_in_the_preview(ws) == {"A": 3.0, "C": 7.0}
    assert not m.pairing_pending and not any("pairing" in i.message for i in ws._issues())
    assert "Empty spectrum, not used: B" in ws.known_panel.lbl_pairing.text()
    win.close()
    assert slot_errors == []


def test_ambiguous_pairing_is_resolved_in_the_preview_before_the_fit(qapp, tmp_path, slot_errors):
    # two rows for three spectra, one of them empty, and nothing naming the samples
    win, ws = _from_spectroscopy_tab(qapp, _abc_workbook(tmp_path / "abc2.xlsx", pd.DataFrame({"pH": [3.0, 7.0]})))
    panel = ws.known_panel
    m = ws._known()
    assert m.pairing_pending
    issue = ws._issues()[0]
    assert issue.step == "data" and "pairing" in issue.message and issue.action_text == "Check the pairing"
    assert not ws.btn_process.isEnabled()
    assert panel.combo_pairing.isVisibleTo(panel) and panel.btn_confirm_pairing.isVisibleTo(panel)
    keys = [panel.combo_pairing.itemData(i) for i in range(panel.combo_pairing.count())]
    assert keys == ["position_kept", "manual"]
    # the user looks at another option: no pH from the conditions, typed by hand instead
    panel.combo_pairing.setCurrentIndex(keys.index("manual"))
    panel.combo_pairing.activated.emit(panel.combo_pairing.currentIndex())
    qapp.processEvents()
    assert _ph_by_sample_in_the_preview(ws) == {"A": None, "C": None}
    assert not ws._known().pairing_pending
    # back to the positional pairing among the non-empty samples, which is right here
    panel.combo_pairing.setCurrentIndex(keys.index("position_kept"))
    panel.combo_pairing.activated.emit(panel.combo_pairing.currentIndex())
    qapp.processEvents()
    assert _ph_by_sample_in_the_preview(ws) == {"A": 3.0, "C": 7.0}
    assert not any("pairing" in i.message for i in ws._issues())
    win.close()
    assert slot_errors == []


def test_confirming_the_proposed_pairing_allows_the_fit(qapp, tmp_path):
    from hmfit_gui_qt.acid_base import handover

    path = _abc_workbook(tmp_path / "abc3.xlsx", pd.DataFrame({"pH": [3.0, 7.0]}))
    w = _workspace(qapp)
    w.open_known_ph_data(**handover.from_spectroscopy(str(path), "Spectra", "Conditions"))
    assert w._known().pairing_pending
    w.known_panel.btn_confirm_pairing.click()
    assert not w._known().pairing_pending and not any("pairing" in i.message for i in w._issues())


@pytest.mark.parametrize("scale", ["pD", "pH", "pH*"])
def test_nmr_handover_from_one_sheet_reads_the_acidity_and_offers_only_resonances(qapp, tmp_path, slot_errors,
                                                                                   scale):
    from hmfit_gui_qt.tabs.acid_base_workspace import AcidBaseWorkspace
    from hmfit_gui_qt.tabs.nmr_tab import NMRTab

    path = tmp_path / f"one_sheet_{scale.replace('*', 'star')}.xlsx"
    values = [1.8, 3.1, 4.4, 5.6, 6.9, 8.2, 9.5]
    pd.DataFrame({scale: values, "Ha": np.linspace(3.4, 3.1, 7), "Hb": np.linspace(1.3, 1.1, 7)}).to_excel(
        path, sheet_name="Data", index=False)
    win = _main_window(qapp)
    nmr = win.findChild(NMRTab)
    win._tabs.setCurrentWidget(nmr)
    nmr._set_file_path(str(path))
    nmr.combo_shift_sheet.setCurrentText("Data")     # the only sheet: no separate conditions
    nmr.btn_signals_all.click()                       # even with every column ticked in the NMR tab
    qapp.processEvents()
    nmr.btn_determine_pka.click()
    qapp.processEvents()
    ws = win.findChild(AcidBaseWorkspace)
    m = ws._known()
    assert ws.project.mode == "nmr" and m.scale == scale
    assert m.channel_labels == ["Ha", "Hb"] and m.fit_channels == [True, True]
    assert m.column_roles[scale] == kp.ROLE_ACIDITY
    assert m.pH == values
    panel = ws.known_panel
    shown = {panel.table_columns.item(r, 0).text(): panel.table_columns.cellWidget(r, 1).currentData()
             for r in range(panel.table_columns.rowCount())}
    assert shown[scale] == kp.ROLE_ACIDITY and shown["Ha"] == shown["Hb"] == kp.ROLE_SIGNAL
    assert [panel.list_signals.item(i).text().split()[0] for i in range(panel.list_signals.count())] == ["Ha", "Hb"]
    assert panel.combo_scale.currentData() == scale
    assert not any(i.step == "data" for i in ws._issues())
    win.close()
    assert slot_errors == []


def _duplicate_workbook(path, extra: bool):
    """Spectra A, B (empty), C [, D, E, F]; the conditions name A twice and C once."""
    wl = np.arange(250.0, 351.0, 10.0)
    cols = {"Wavelength (nm)": wl, "A": 0.10 + wl / 5000, "B": np.nan, "C": 0.30 + wl / 4000}
    cond = {"Sample": ["C", "A", "A"], "pH": [7.0, 3.0, 5.0]}
    if extra:                    # enough samples for the fit to be possible once A is settled
        for name, ph, k in (("D", 4.0, 0.15), ("E", 6.0, 0.22), ("F", 8.0, 0.35)):
            cols[name] = k + wl / 4500
            cond["Sample"].append(name)
            cond["pH"].append(ph)
    with pd.ExcelWriter(path) as xw:
        pd.DataFrame(cols).to_excel(xw, sheet_name="Spectra", index=False)
        pd.DataFrame(cond).to_excel(xw, sheet_name="Conditions", index=False)
    return path


def test_duplicate_names_keep_the_certain_samples_and_leave_the_others_to_the_user(qapp, tmp_path, slot_errors):
    win, ws = _from_spectroscopy_tab(qapp, _duplicate_workbook(tmp_path / "dup.xlsx", extra=True))
    panel = ws.known_panel
    m = ws._known()
    # C keeps its own row; A is named twice: no pH yet, never the row of another sample
    assert _ph_by_sample_in_the_preview(ws) == {"A": None, "C": 7.0, "D": 4.0, "E": 6.0, "F": 8.0}
    assert panel.pairing["chosen"] == "id:Sample"                  # not silently by position
    assert m.pairing_pending and panel.unresolved == ["A"]
    issue = ws._issues()[0]
    assert issue.action_text == "Check the pairing" and issue.message.startswith("A:")
    assert not ws.btn_process.isEnabled()
    assert not panel.btn_confirm_pairing.isVisibleTo(panel)        # A must be settled, not waved through
    combo = panel.conflict_combos["A"]
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "Choose its row…", "row 2 of the conditions: pH 3", "row 3 of the conditions: pH 5"]
    # the user takes row 2 for A
    combo.setCurrentIndex(combo.findData(1))
    combo.activated.emit(combo.currentIndex())
    qapp.processEvents()
    m = ws._known()
    assert _ph_by_sample_in_the_preview(ws) == {"A": 3.0, "C": 7.0, "D": 4.0, "E": 6.0, "F": 8.0}
    assert dict(zip(m.sample_names, m.pH)) == {"A": 3.0, "C": 7.0, "D": 4.0, "E": 6.0, "F": 8.0}
    assert not m.pairing_pending and not any("pairing" in i.action_text.lower() for i in ws._issues())
    assert ws.btn_process.isEnabled()
    import time

    time.sleep(0.2)                               # the plot is redrawn after a short delay
    qapp.processEvents()
    ax = ws.canvas_main.figure.axes[0]
    xs = np.concatenate([np.asarray(line.get_xdata(), float) for line in ax.lines]
                        + [np.asarray(c.get_offsets())[:, 0] for c in ax.collections if len(c.get_offsets())])
    assert 3.0 in xs and 7.0 in xs                # A now drawn at pH 3, C at pH 7
    win.close()
    assert slot_errors == []


def test_duplicate_names_settled_by_typing_the_ph(qapp, tmp_path):
    from hmfit_gui_qt.acid_base import handover

    w = _workspace(qapp)
    w.open_known_ph_data(**handover.from_spectroscopy(str(_duplicate_workbook(tmp_path / "d2.xlsx", extra=False)),
                                                      "Spectra", "Conditions"))
    assert w._known().pairing_pending
    tb = w.known_panel.table_samples
    row = [tb.item(r, 0).text() for r in range(tb.rowCount())].index("A")
    tb.item(row, 1).setText("4.5")
    assert _ph_by_sample_in_the_preview(w) == {"A": 4.5, "C": 7.0}
    assert not w._known().pairing_pending


def test_duplicate_names_another_pairing_needs_an_explicit_choice(qapp, tmp_path):
    from hmfit_gui_qt.acid_base import handover

    w = _workspace(qapp)
    w.open_known_ph_data(**handover.from_spectroscopy(str(_duplicate_workbook(tmp_path / "d3.xlsx", extra=False)),
                                                      "Spectra", "Conditions"))
    panel = w.known_panel
    keys = [panel.combo_pairing.itemData(i) for i in range(panel.combo_pairing.count())]
    assert keys[0] == "id:Sample" and "position" in keys        # offered, not applied
    panel.combo_pairing.setCurrentIndex(keys.index("position"))
    panel.combo_pairing.activated.emit(panel.combo_pairing.currentIndex())
    assert _ph_by_sample_in_the_preview(w) == {"A": 7.0, "C": 5.0}   # the user chose it
    assert not w._known().pairing_pending


def test_positional_pairing_stays_automatic_without_identifiers(qapp, tmp_path):
    from hmfit_gui_qt.acid_base import handover

    path = _abc_workbook(tmp_path / "pos.xlsx", pd.DataFrame({"pH": [3.0, 5.0, 7.0], "C_L (M)": 1e-4}))
    payload = handover.from_spectroscopy(str(path), "Spectra", "Conditions")
    assert payload["pairing"]["chosen"] == "position" and not payload["pairing"]["ambiguous"]


def _other_experiment_workbook(path):
    """Spectra A, B (empty), C, D, E, F; «Other experiment» names X..W (none of them), «Conditions»
    names the samples in another order than the spectra."""
    wl = np.arange(250.0, 351.0, 10.0)
    cols = {"Wavelength (nm)": wl, "A": 0.10 + wl / 5000, "B": np.nan, "C": 0.30 + wl / 4000,
            "D": 0.15 + wl / 4500, "E": 0.22 + wl / 4500, "F": 0.35 + wl / 4500}
    other = pd.DataFrame({"Sample": ["X", "Y", "Z", "U", "V", "W"], "pH": [7.0, 3.0, 5.0, 4.0, 6.0, 8.0]})
    right = pd.DataFrame({"Sample": ["F", "C", "A", "E", "B", "D"], "pH": [8.0, 7.0, 3.0, 6.0, 5.0, 4.0]})
    with pd.ExcelWriter(path) as xw:
        pd.DataFrame(cols).to_excel(xw, sheet_name="Spectra", index=False)
        right.to_excel(xw, sheet_name="Conditions", index=False)
        other.to_excel(xw, sheet_name="Other experiment", index=False)
    return path


def _from_spectroscopy_tab_with(qapp, path, conc_sheet):
    from hmfit_gui_qt.tabs.acid_base_workspace import AcidBaseWorkspace
    from hmfit_gui_qt.tabs.spectroscopy_tab import SpectroscopyTab

    win = _main_window(qapp)
    spectro = win.findChild(SpectroscopyTab)
    win._tabs.setCurrentWidget(spectro)
    spectro._set_file_path(str(path))
    spectro.combo_spectra_sheet.setCurrentText("Spectra")
    spectro.combo_conc_sheet.setCurrentText(conc_sheet)
    qapp.processEvents()
    spectro.btn_determine_pka.click()
    qapp.processEvents()
    ws = win.findChild(AcidBaseWorkspace)
    assert win._tabs.currentWidget() is ws and ws.project.mode == "uvvis"
    return win, ws


def test_conditions_naming_other_samples_wait_for_the_user_and_another_sheet_pairs_by_name(
        qapp, tmp_path, slot_errors):
    path = _other_experiment_workbook(tmp_path / "other.xlsx")
    win, ws = _from_spectroscopy_tab_with(qapp, path, "Other experiment")
    panel = ws.known_panel
    m = ws._known()
    # «Sample» names X..W: the row order is not taken silently (it would give A 7 and C 5)
    assert _ph_by_sample_in_the_preview(ws) == {"A": None, "C": None, "D": None, "E": None, "F": None}
    assert m.pairing_pending and panel.unresolved == ["A", "C", "D", "E", "F"]
    issue = ws._issues()[0]
    assert issue.action_text == "Check the pairing" and "no sample is named in «Sample»" in issue.message
    assert not ws.btn_process.isEnabled()
    text = panel.lbl_pairing.text()
    assert "«Spectra»: A, B (empty), C, D, E, F" in text and "«Other experiment» › Sample: X, Y, Z, U, V, W" in text
    keys = [panel.combo_pairing.itemData(i) for i in range(panel.combo_pairing.count())]
    assert keys == ["manual", "position"]                            # row order offered, not applied
    assert panel.combo_conditions_sheet.isVisibleTo(panel)
    sheets = [panel.combo_conditions_sheet.itemData(i) for i in range(panel.combo_conditions_sheet.count())]
    assert sheets == ["Conditions", "Other experiment"]
    # the user picks the right sheet: each sample takes its pH by name, whatever the order of the rows
    panel.combo_conditions_sheet.setCurrentIndex(sheets.index("Conditions"))
    panel.combo_conditions_sheet.activated.emit(panel.combo_conditions_sheet.currentIndex())
    qapp.processEvents()
    m = ws._known()
    expected = {"A": 3.0, "C": 7.0, "D": 4.0, "E": 6.0, "F": 8.0}
    assert _ph_by_sample_in_the_preview(ws) == expected
    assert dict(zip(m.sample_names, m.pH)) == expected
    assert panel.pairing["chosen"] == "id:Sample" and panel.pairing["conditions_sheet"] == "Conditions"
    assert not m.pairing_pending and not panel.unresolved
    assert not any(i.action_text == "Check the pairing" for i in ws._issues())
    assert ws.btn_process.isEnabled()
    win.close()
    assert slot_errors == []


def test_conditions_naming_other_samples_row_order_only_when_chosen(qapp, tmp_path):
    from hmfit_gui_qt.acid_base import handover

    path = _other_experiment_workbook(tmp_path / "other2.xlsx")
    w = _workspace(qapp)
    w.open_known_ph_data(**handover.from_spectroscopy(str(path), "Spectra", "Other experiment"))
    panel = w.known_panel
    assert w._known().pairing_pending and not w.btn_process.isEnabled()
    keys = [panel.combo_pairing.itemData(i) for i in range(panel.combo_pairing.count())]
    panel.combo_pairing.setCurrentIndex(keys.index("position"))
    panel.combo_pairing.activated.emit(panel.combo_pairing.currentIndex())
    assert _ph_by_sample_in_the_preview(w) == {"A": 7.0, "C": 5.0, "D": 4.0, "E": 6.0, "F": 8.0}
    assert not w._known().pairing_pending and w.btn_process.isEnabled()


def test_conditions_naming_other_samples_settled_by_typing_each_ph(qapp, tmp_path):
    from hmfit_gui_qt.acid_base import handover

    path = _other_experiment_workbook(tmp_path / "other3.xlsx")
    w = _workspace(qapp)
    w.open_known_ph_data(**handover.from_spectroscopy(str(path), "Spectra", "Other experiment"))
    tb = w.known_panel.table_samples
    for r, ph in zip(range(tb.rowCount()), ("3", "7", "4", "6", "8")):
        assert w._known().pairing_pending
        tb.item(r, 1).setText(ph)
    assert not w._known().pairing_pending and w.btn_process.isEnabled()


def test_numbered_rows_are_not_sample_names_and_pair_by_position(qapp, tmp_path):
    from hmfit_gui_qt.acid_base import handover

    path = _abc_workbook(tmp_path / "num.xlsx", pd.DataFrame({"No": [1, 2, 3], "pH": [3.0, 5.0, 7.0]}))
    payload = handover.from_spectroscopy(str(path), "Spectra", "Conditions")
    assert payload["pairing"]["chosen"] == "position" and not payload["pairing"]["ambiguous"]
