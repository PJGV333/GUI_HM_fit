"""Kinetics: observed and silent species (hmfit.kinetics.observation.signal_assignment).

Reference: S03 of the validation bank (2,4-D in soil, parent compound only; CRAN mkin,
D24_2014, RefSol 03-G, mean of the replicates). The independent solutions (SciPy on the closed
form, amplitudes by linear least squares, no intercept) are

* only A observed:   k = 0.41589761 1/d, RMS = 3.28866863;
* A and B observed:  k = 0.45681874 1/d, RMS = 2.82930911.

Before, only the second model could be fitted: every species contributed to every signal.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pytest

from hmfit.kinetics.data.fit_dataset import KineticsFitDataset
from hmfit.kinetics.fit.objective import GlobalKineticsObjective
from hmfit.kinetics.fit.optimizer import fit_global
from hmfit.kinetics.fit.sensitivities import kinetics_jacobian
from hmfit.kinetics.mechanism_editor.parser import parse_mechanism
from hmfit.kinetics.model.kinetics_model import KineticsModel
from hmfit.kinetics.observation.signal_assignment import SignalAssignmentError, observation_record

S03_T = [0.0, 0.1, 0.3, 1.0, 3.0, 5.0, 10.0, 17.0, 26.0]
S03_Y = [98.8, 87.65, 78.45, 56.6, 28.65, 14.7, 3.1, 2.4, 2.1]
AB = "species: A, B\nA -> B; k1"
ABC = "species: A, B, C\nA -> B; k1\nB -> C; k2"


def _s03(**kw):
    kw.setdefault("technique", "scalar")
    return KineticsFitDataset(t=np.array(S03_T), y0={"A": 1.0, "B": 0.0}, D=np.array(S03_Y)[:, None],
                              channel_labels=["parent_pct"], name="S03", time_unit="d", signal_unit="%", **kw)


def _fit(ds, mech=AB, names=("k1",), start=(-0.5,)):
    model = KineticsModel(parse_mechanism(mech))
    obj = GlobalKineticsObjective(model, [ds], list(names), log_params=set(names))
    return obj, fit_global(obj, dict(zip(names, start)), bounds=(-6.0, 3.0), ftol=1e-12, xtol=1e-12, gtol=1e-12)


@pytest.mark.parametrize("species,k,rms,n_linear", [(["A"], 0.41589761, 3.28866863, 1),
                                                    (["A", "B"], 0.45681874, 2.82930911, 2)])
def test_s03_reference_both_models(species, k, rms, n_linear):
    ds = _s03(observation_mode="common", observed_species=species)
    obj, res = _fit(ds)
    assert res.params["k1"] == pytest.approx(k, rel=1e-5)
    assert np.sqrt(res.ssq / 9) == pytest.approx(rms, rel=1e-6)
    assert res.result.n_linear == n_linear and res.result.dof == 9 - 1 - n_linear
    _C, A, _ = obj.predict_dataset(res.params, ds)
    if species == ["A"]:
        assert A[1, 0] == 0.0                                    # exactly zero, not a small number
    # per channel: the same model, the same numbers
    per = _s03(observation_mode="per_channel",
               signal_assignment=[{"species": species, "mode": "single" if len(species) == 1 else "independent"}])
    _, res2 = _fit(per)
    assert res2.params["k1"] == pytest.approx(res.params["k1"], rel=1e-10)
    assert res2.result.dof == res.result.dof
    rec = observation_record(ds, ["A", "B"])
    assert rec["silent_species"] == [s for s in ("A", "B") if s not in species] and rec["baseline"] == "none"


def test_scalar_signal_has_no_default_and_is_not_an_integral():
    with pytest.raises(SignalAssignmentError, match="contribute to each signal"):
        _fit(_s03())
    with pytest.raises(SignalAssignmentError, match="at least one observed species"):
        _fit(_s03(observation_mode="common"))
    with pytest.raises(SignalAssignmentError, match="not in the mechanism"):
        _fit(_s03(observation_mode="common", observed_species=["X"]))
    # spectra keep the full model by default, and may still name it
    _, full = _fit(_s03(technique="spec_channels"))
    _, named = _fit(_s03(technique="spec_channels", observation_mode="all"))
    assert full.params["k1"] == named.params["k1"] == pytest.approx(0.45681874, rel=1e-5)


def test_known_coefficient_estimates_nothing_linear():
    """A concentration in the unit of c0 has coefficient 1: no amplitude, one more dof."""
    t = np.linspace(0, 10, 15)
    ds = KineticsFitDataset(t=t, y0={"A": 2.0, "B": 0.0}, D=(2.0 * np.exp(-0.3 * t))[:, None], channel_labels=["[A]"],
                            technique="scalar", signal_assignment=[
                                {"species": ["A"], "mode": "known", "coefficients": [1.0]}])
    _, res = _fit(ds)
    assert res.params["k1"] == pytest.approx(0.3, rel=1e-6)
    assert res.result.n_linear == 0 and res.result.dof == 14
    for bad in ([], [0.0], [float("nan")], ["x"], [1.0, 2.0]):
        ds.signal_assignment = [{"species": ["A"], "mode": "known", "coefficients": bad}]
        with pytest.raises(ValueError):
            _fit(ds)


def _abc(nnls=False, weights=None):
    t = np.linspace(0, 60, 25)
    model = KineticsModel(parse_mechanism(ABC))
    y0 = {"A": 1.0, "B": 0.0, "C": 0.0}
    base = KineticsFitDataset(t=t, y0=y0, D=np.zeros((25, 4)), technique="spec_channels")
    C = model.solve_concentrations(t, y0, {"k1": 0.2, "k2": 0.05}, base)
    A = np.array([[1.0, 0.4, 0.0, 2.0], [0.0, 0.8, 0.0, 0.0], [0.0, 0.0, 0.7, 1.0]])
    D = C @ A + np.random.default_rng(3).normal(0, 2e-3, (25, 4))
    ds = KineticsFitDataset(t=t, y0=y0, D=D, channel_labels=list("wxyz"), technique="spec_channels", weights=weights,
                            observation_mode="per_channel", signal_assignment=[
                                {"species": ["A"], "mode": "single"}, {"species": ["A", "B"], "mode": "independent"},
                                {"species": ["C"], "mode": "single"},
                                {"species": ["A", "C"], "mode": "known", "coefficients": [2.0, 1.0]}])
    return GlobalKineticsObjective(model, [ds], ["k1", "k2"], nnls=nnls, log_params={"k1", "k2"}), ds


@pytest.mark.parametrize("weights", [None, "row", "matrix"])
def test_per_channel_jacobian_and_counts(weights):
    rng = np.random.default_rng(0)
    W = {None: None, "row": rng.uniform(0.5, 2, 25), "matrix": rng.uniform(0.5, 2, (25, 4))}[weights]
    obj, ds = _abc(weights=W)
    x = np.log10([0.18, 0.06])
    J, why = kinetics_jacobian(obj, x)
    assert why is None
    h = 1e-6
    Jfd = np.column_stack([(obj.residuals(x + h * e) - obj.residuals(x - h * e)) / (2 * h) for e in np.eye(2)])
    assert np.allclose(J, Jfd, atol=3e-5 * np.abs(Jfd).max())
    res = fit_global(obj, {"k1": -0.8, "k2": -1.2}, bounds=(-5, 2))
    assert res.result.n_linear == 4 and res.result.dof == 100 - 2 - 4
    assert res.params["k1"] == pytest.approx(0.2, rel=0.05)


def test_nnls_only_over_the_observed_species():
    obj, ds = _abc(nnls=True)
    _C, A, _ = obj.predict_dataset({"k1": 0.2, "k2": 0.05}, ds)
    assert np.all(A >= 0) and np.all(A[1:, 0] == 0) and A[2, 1] == 0 and np.all(A[:2, 2] == 0)
    assert A[:, 3].tolist() == [2.0, 0.0, 1.0]


# ------------------------------------------------------------------------------------ GUI
@pytest.fixture
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _wait(tab, app, seconds=30):
    end = time.time() + seconds
    while (tab._is_running or tab._worker is not None) and time.time() < end:
        app.processEvents()
        time.sleep(0.01)
    assert not tab._is_running and tab._last_result is not None


def test_dialog_modes(qapp):
    from hmfit_gui_qt.widgets.kinetics_signal_species import SignalSpeciesDialog, observation_text

    ds = _s03()
    dlg = SignalSpeciesDialog(ds, ["A", "B"])
    try:
        assert dlg.observation()["observation_mode"] == "per_channel" and dlg.assignments() == [None]
        dlg.mode_combo_obs.setCurrentIndex(dlg.mode_combo_obs.findData("common"))
        with pytest.raises(ValueError):
            dlg.observation()                                     # nothing preselected
        dlg.common_checks[0].setChecked(True)
        assert dlg.observation() == {"observation_mode": "common", "observed_species": ["A"], "signal_assignment": []}
        dlg.mode_combo_obs.setCurrentIndex(dlg.mode_combo_obs.findData("per_channel"))
        dlg.species_combos[0].setCurrentIndex(dlg.species_combos[0].findData("A"))
        dlg.mode_combos[0].setCurrentIndex(dlg.mode_combos[0].findData("known"))
        dlg.ratio_edits[0].setText("100")
        chosen = dlg.observation()["signal_assignment"]
        assert chosen == [{"species": ["A"], "mode": "known", "coefficients": [100.0]}]
    finally:
        dlg.deleteLater()
    ds.signal_assignment = chosen
    again = SignalSpeciesDialog(ds, ["A", "B"])
    try:
        assert again.assignments() == chosen
    finally:
        again.deleteLater()
    assert observation_text(ds, ["A", "B"]) == "A · silent: B"
    big = KineticsFitDataset(t=np.array([0.0, 1.0]), y0={}, D=np.zeros((2, 401)),
                             channel_labels=[str(i) for i in range(401)], technique="spec_full")
    dlg = SignalSpeciesDialog(big, ["A", "B"])
    try:
        assert dlg.table.rowCount() == 0 and dlg.observation()["observation_mode"] == "all"
    finally:
        dlg.deleteLater()


def test_fit_report_and_replay_from_xlsx(qapp, tmp_path, monkeypatch):
    """Run, save the results workbook, open it in a new tab and repeat: same model, same k."""
    import openpyxl

    from hmfit_gui_qt.tabs import kinetics_tab as kt

    monkeypatch.setattr("hmfit_gui_qt.widgets.project_import.reproduction_folder", lambda run_id: tmp_path / "re")
    tab, again = kt.KineticsTab(), None
    try:
        tab.model_opt_plots.set_mechanism_text(AB)
        tab._on_validate_mechanism()
        tab._add_datasets([_s03()])
        assert any("observed by the signals" in i.message for i in tab._readiness_issues())       # nothing is assumed
        tab._datasets[0].observation_mode = "common"
        tab._datasets[0].observed_species = ["A"]
        tab._refresh_dataset_list()
        tab._update_fit_state()
        assert not tab._readiness_issues()
        assert "silent: B" in tab.lbl_signal_species.text()
        tab._on_process_clicked()
        _wait(tab, qapp)
        first = dict(tab._last_result["params"])
        assert first["k1"] == pytest.approx(0.41589761, rel=1e-4)
        rec = tab._last_result["signal_assignments"][0]
        assert rec["observed_species"] == ["A"] and rec["silent_species_ids"] == ["Sp2"]
        out = tmp_path / "s03.xlsx"
        monkeypatch.setattr(kt.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(out), "")))
        tab._on_save_results_clicked()
        wb = openpyxl.load_workbook(out, read_only=True)
        model = " ".join(str(c) for r in wb["Model"].iter_rows(values_only=True) for c in r if c is not None)
        diag = " ".join(str(c) for r in wb["Diagnostics"].iter_rows(values_only=True) for c in r if c is not None)
        wb.close()
        assert "Silent (contribution fixed at 0)" in model
        assert "observed: A [Sp1]" in diag and "silent (contribution fixed at 0): B [Sp2]" in diag

        again = kt.KineticsTab()
        assert again._import_config_or_results(str(out)) is not False
        assert again._datasets[0].observation_mode == "common" and again._datasets[0].observed_species == ["A"]
        assert again._datasets[0].technique == "scalar"
        again._on_process_clicked()
        _wait(again, qapp)
        assert again._last_result["params"]["k1"] == first["k1"]
        assert again._last_result["dof"] == tab._last_result["dof"] == 7
    finally:
        tab.close()
        if again is not None:
            again.close()
