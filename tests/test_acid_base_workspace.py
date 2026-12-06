"""Acid–base · pKa & speciation workspace (iteration 1): potentiometric titration and simulation
with known pKa. The chemistry is the validated core's; these tests check the correspondence the
screen shows (deprotonation steps <-> cumulative log β), the project model and the two journeys."""
import json
import time

import numpy as np
import pytest

from hmfit_gui_qt.acid_base import chemistry as chem
from hmfit_gui_qt.acid_base.project import (
    PH_KNOWN_INPUT,
    PH_OBSERVED,
    AcidBaseProject,
    Chemistry,
    Titration,
    fitted_record,
    from_legacy_config,
)

TRUE_STEPS = [3.85, 7.60]   # H2L ⇌ HL⁻ + H⁺ ; HL⁻ ⇌ L²⁻ + H⁺


def _synthetic(noise=0.003, *, emf=None, seed=7):
    from hmfit_core.potentiometry import PotentiometryExperiment, simulate_pH_titration

    vols = np.linspace(0.0, 2.0, 51)
    system = chem.make_system("L", -2, TRUE_STEPS, concentration=2e-3, pkw=14.0, temperature_k=298.15)
    exp = PotentiometryExperiment(initial_volume=20.0, titrant_volumes=vols, analyte_concentration=2e-3,
                                  titrant_concentration=0.05, titrant_type="base")
    ph = simulate_pH_titration(exp, system, {})
    rng = np.random.default_rng(seed)
    if emf is None:
        return vols, ph + rng.normal(0, noise, ph.size)
    e0, s = emf
    return vols, e0 + s * ph + rng.normal(0, 0.2, ph.size)


# ------------------------------------------------------------------ chemistry (no Qt)
def test_diprotic_steps_match_core_cumulative_constants():
    rows = chem.constant_rows("L", -2, TRUE_STEPS)
    assert [r.reaction for r in rows] == ["H₂L ⇌ HL⁻ + H⁺", "HL⁻ ⇌ L²⁻ + H⁺"]
    # the core numbers pKa from the most basic site and stores log βn = Σ pKa
    assert [r.core_name for r in rows] == ["pKa2", "pKa1"]
    assert rows[1].log_beta == pytest.approx(7.60) and rows[0].log_beta == pytest.approx(11.45)
    assert chem.steps_to_core(TRUE_STEPS) == [7.60, 3.85]
    assert chem.core_to_steps([7.60, 3.85]) == TRUE_STEPS
    from hmfit_core.acid_base import log_beta_to_pka, pka_to_log_beta

    assert chem.core_to_steps(list(log_beta_to_pka(pka_to_log_beta([7.60, 3.85])))) == pytest.approx(TRUE_STEPS)


def test_half_points_and_species_order_from_the_core():
    checks = chem.half_point_check("L", -2, TRUE_STEPS)
    for (reaction, ph, fa, fb), step in zip(checks, TRUE_STEPS):
        assert ph == step and fa == pytest.approx(0.5, abs=1e-3) and fb == pytest.approx(0.5, abs=1e-3)
    d = chem.distribution_vs_pH("L", -2, TRUE_STEPS, pH_min=0, pH_max=14)
    labels = chem.species_labels("L", -2, 2)
    assert labels == ["L²⁻", "HL⁻", "H₂L"]
    assert labels[int(np.argmax(d.fractions[0]))] == "H₂L"       # acid side
    assert labels[int(np.argmax(d.fractions[-1]))] == "L²⁻"      # basic side
    mid = np.argmin(np.abs(d.x - np.mean(TRUE_STEPS)))
    assert labels[int(np.argmax(d.fractions[mid]))] == "HL⁻"
    assert np.allclose(d.fractions.sum(axis=1), 1.0)


def test_order_warning_for_decreasing_steps():
    assert chem.order_warning([7.6, 3.85])
    assert not chem.order_warning(TRUE_STEPS)


# ------------------------------------------------------------------ project model
def test_project_round_trip_and_ph_roles(tmp_path):
    vols, ph = _synthetic()
    p = AcidBaseProject(chemistry=Chemistry.from_template("diprotic"))
    p.titrations.append(Titration(name="run", volumes=(vols * 1000).tolist(), volume_unit="µL", response=ph.tolist(),
                                  included=[True] * vols.size, initial_volume_mL=20, analyte_concentration_M=2e-3,
                                  titrant_concentration_M=0.05))
    assert p.titrations[0].pH_role == PH_OBSERVED
    assert np.allclose(p.titrations[0].volumes_mL, vols)
    m = p.add_known_ph_measurement(technique="uvvis", pH=[2.0, 4.0, 6.0], signal=[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
                                   channel_labels=["250 nm", "300 nm"], origin_module="Spectroscopy")
    assert m.pH_role == PH_KNOWN_INPUT
    cfg = p.titration_run_config(0)
    assert cfg["pka_initial"] == chem.steps_to_core(p.chemistry.pka_steps)
    assert "electrode_e0" not in cfg
    path = tmp_path / "p.json"
    p.save(path)
    q = AcidBaseProject.load(path)
    assert q.to_dict() == AcidBaseProject.from_dict(json.loads(path.read_text())).to_dict()
    assert q.known_ph_measurements[0].pH_role == PH_KNOWN_INPUT
    assert q.titrations[0].pH_role == PH_OBSERVED


def test_legacy_config_routes_only_potentiometry():
    assert from_legacy_config({"data_type": "spectroscopy"}) is None
    p = from_legacy_config({"data_type": "potentiometry", "file_path": "x.csv", "pka_initial": [9.0, 4.0],
                            "base_charge": -2, "initial_volume": 25.0})
    assert p is not None and p.chemistry.pka_steps == [4.0, 9.0]


# ------------------------------------------------------------------ workspace (Qt)
pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def ws(qapp):
    from hmfit_gui_qt.tabs.acid_base_workspace import AcidBaseWorkspace

    w = AcidBaseWorkspace()
    w.resize(1366, 740)
    w.show()
    yield w
    w.close()
    w.deleteLater()


def _pump(qapp, seconds=0.05):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.005)


def _fit(ws, qapp, timeout=90):
    ws._on_process()
    end = time.monotonic() + timeout
    while ws._worker is not None and time.monotonic() < end:
        _pump(qapp, 0.02)
    _pump(qapp, 0.1)
    assert ws._worker is None, "fit did not finish"


def _load(ws, tmp_path, vols, y, col="pH"):
    import pandas as pd

    path = tmp_path / "titration.csv"
    pd.DataFrame({"V NaOH (mL)": vols, col: y}).to_csv(path, index=False)
    ws.start("titration")
    assert ws.load_data_file(str(path))
    ws.edit_conc.setText("2e-3")
    ws.edit_conc.editingFinished.emit()
    ws.edit_titrant_conc.setText("0.05")
    ws.edit_titrant_conc.editingFinished.emit()
    ws.use_template("diprotic")
    return path


def test_start_page_offers_the_two_journeys(ws):
    assert ws.stack.currentIndex() == 0
    assert ws.btn_start_titration.text() and ws.btn_start_simulation.text()
    ws.btn_start_titration.click()
    assert ws.project.mode == "titration" and ws.stack.currentIndex() == 1
    assert ws.banner.isVisible() and "import the titration" in ws.banner.lbl_message.text()
    assert not ws.btn_process.isEnabled()


def test_titration_recovers_generating_pka_and_reopens(ws, qapp, tmp_path):
    vols, ph = _synthetic()
    _load(ws, tmp_path, vols, ph)
    t = ws.project.titrations[0]
    assert (t.volume_column, t.response_column, t.response_kind, t.n_points) == ("V NaOH (mL)", "pH", "pH", 51)
    assert not ws.group_calibration.isVisible()          # pH data: no calibration asked for
    assert ws.btn_process.isEnabled()
    _fit(ws, qapp)
    rec = ws.project.constants
    assert rec.origin == "fitted"
    assert rec.pka_steps == pytest.approx(TRUE_STEPS, abs=0.01)
    assert all(se is not None and se < 0.01 for se in rec.se_steps)
    assert rec.rms_unit == "pH" and rec.rms < 0.005
    # the table shows deprotonation order with SE and the core name
    tb = ws.table_result
    assert tb.item(0, 0).text() == "H₂L ⇌ HL⁻ + H⁺" and tb.item(0, 4).text() == "pKa2"
    assert float(tb.item(0, 1).text()) == pytest.approx(3.85, abs=0.01)
    assert tb.item(0, 2).text() not in ("—", "not estimable")
    # the fine model curve agrees with the core's calculated pH at the measured volumes
    view = ws._titration_view()
    assert view.model_x.size > vols.size and np.abs(view.residuals).max() < 0.02
    assert "fitted" in ws._source_text(rec)
    # edits make the result stale, not wrong
    ws.spin_pkw.setValue(13.9)
    assert ws._result_stale and "out of date" in ws.lbl_result_status.text()
    ws.spin_pkw.setValue(14.0)
    path = tmp_path / "proj.json"
    ws.save_project(str(path))
    from hmfit_gui_qt.tabs.acid_base_workspace import AcidBaseWorkspace

    w2 = AcidBaseWorkspace()
    try:
        w2.resize(1366, 740)
        w2.show()
        assert w2.open_project(str(path))
        _pump(qapp)
        assert w2.project.constants.pka_steps == pytest.approx(rec.pka_steps)
        assert w2._view == "fit" and "saved" in w2.lbl_result_status.text().lower()
        assert w2._titration_view().model_y is not None
    finally:
        w2.close()
        w2.deleteLater()


def test_potential_in_mv_asks_for_calibration_and_fits_electrode(ws, qapp, tmp_path):
    vols, emf = _synthetic(emf=(400.0, -59.16))
    _load(ws, tmp_path, vols, emf, col="E (mV)")
    t = ws.project.titrations[0]
    assert t.response_kind == "mV"
    assert not ws.group_calibration.isHidden()            # on the Conditions tab
    assert "E₀" in ws.banner.lbl_message.text() and not ws.btn_process.isEnabled()
    ws.edit_e0.setText("395")
    ws.edit_e0.editingFinished.emit()
    ws.radio_cal_fit.setChecked(True)
    assert ws.btn_process.isEnabled(), ws.banner.lbl_message.text()
    cfg = ws.project.titration_run_config(0)
    assert cfg["signal_type"] == "mV" and cfg["fit_electrode"] and cfg["electrode_e0"] == 395.0
    _fit(ws, qapp)
    rec = ws.project.constants
    assert rec.rms_unit == "mV"
    assert rec.pka_steps == pytest.approx(TRUE_STEPS, abs=0.03)
    assert rec.other_parameters["electrode_e0"] == pytest.approx(400.0, abs=2.0)
    assert rec.other_parameters["electrode_slope"] == pytest.approx(-59.16, abs=0.3)


def test_simulation_reaches_distribution_without_file_or_fit(ws, qapp, monkeypatch):
    import hmfit_core.api as api

    monkeypatch.setattr(api, "run_acid_base_fit", lambda *a, **k: pytest.fail("no optimizer in simulation"))
    ws.btn_start_simulation.click()
    _pump(qapp, 0.2)
    assert ws.project.mode == "simulation" and not ws.project.titrations
    assert not ws._data_group.isVisible() and not ws.banner.isVisible()
    assert ws._view == "species" and ws.canvas_main._message is None
    assert ws.lbl_source_constants.text().count("Entered")
    ax = ws.canvas_main.figure.axes[0]
    assert "pKa entered (known)" in ax.get_title()
    # editing a pKa redraws with the new value
    ws.table_eq.item(1, 1).setText("8.2")
    _pump(qapp, 0.2)
    assert ws.project.chemistry.pka_steps[1] == 8.2
    assert "8.20" in [t.get_text() for t in ws.canvas_main.figure.axes[0].texts]
    assert not ws.btn_process.isVisible()   # nothing to run: the diagram follows every edit


def test_saved_fit_and_entered_constants_are_labelled_apart(ws, qapp, tmp_path):
    vols, ph = _synthetic()
    _load(ws, tmp_path, vols, ph)
    assert ws._record_in_use().origin == "entered"
    assert "not fitted" in ws._source_text(ws._record_in_use())
    _fit(ws, qapp)
    ws.show_view("species")
    _pump(qapp, 0.2)
    assert "fitted to" in ws.canvas_main.figure.axes[0].get_title()


def test_bad_pka_entry_is_refused_and_logged(ws):
    ws.start("simulation")
    ws.table_eq.item(0, 1).setText("abc")
    assert ws.project.chemistry.pka_steps[0] == pytest.approx(3.5)
    assert ws.table_eq.item(0, 1).text() == "3.5"
