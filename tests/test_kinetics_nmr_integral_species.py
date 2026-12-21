"""Kinetics, NMR integrals: each integral follows only the species assigned to it.

Regression for the full ``D = C A`` fit applied to integrals: every species contributed to
every integral with a free coefficient (n_species x n_signals linear parameters), so an
integral of B could be explained with A and C, and the degrees of freedom were understated.
Now I_s(t) = sum over the assigned species of a_si c_i(t) (a_si = 0 otherwise, no baseline),
with one species, several independent coefficients, or a known ratio and one scale factor.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from hmfit.kinetics.data.fit_dataset import KineticsFitDataset
from hmfit.kinetics.fit.objective import GlobalKineticsObjective
from hmfit.kinetics.fit.optimizer import _count_linear_parameters, fit_global
from hmfit.kinetics.fit.sensitivities import kinetics_jacobian
from hmfit.kinetics.mechanism_editor.parser import parse_mechanism
from hmfit.kinetics.model.kinetics_model import KineticsModel
from hmfit.kinetics.observation.signal_assignment import (
    SignalAssignmentError,
    assignment_table,
    parse_assignment,
)

ABC = "species: A, B, C\nA -> B ; k1\nB -> C ; k2\n"
TRUE = {"k1": 0.04, "k2": 0.01}
Y0 = {"A": 1e-3, "B": 0.0, "C": 0.0}


def _dataset(assignment, *, noise=0.0, coeffs=None, weights=None):
    model = KineticsModel(parse_mechanism(ABC))
    t = np.linspace(0.0, 400.0, 81)
    C = model.solve_concentrations(t, Y0, TRUE)
    # integral 1: A (3 nuclei); integral 2: B; integral 3: B and C overlapping, ratio 3:6
    A_true = coeffs if coeffs is not None else np.array([[3e3, 0, 0], [0, 2e3, 3e3], [0, 0, 6e3]])
    D = C @ A_true + np.random.default_rng(3).normal(0, noise, (t.size, 3))
    ds = KineticsFitDataset(t=t, y0=dict(Y0), D=D, channel_labels=["I1", "I2", "I3"], technique="nmr_integrals",
                            name="run", signal_assignment=list(assignment), weights=weights)
    return model, ds


SINGLE_RATIO = [{"species": ["A"], "mode": "single"}, {"species": ["B"], "mode": "single"},
                {"species": ["B", "C"], "mode": "ratio", "ratios": [3, 6]}]


def test_unassigned_signals_are_named_and_block_the_fit():
    model, ds = _dataset([{"species": ["A"]}, None, None])
    obj = GlobalKineticsObjective(model, [ds], param_names=["k1", "k2"])
    with pytest.raises(SignalAssignmentError) as info:
        obj.residuals(np.array([0.04, 0.01]))
    assert info.value.pending == ["I2", "I3"] and "I2, I3" in str(info.value)
    with pytest.raises(SignalAssignmentError):
        fit_global(obj, {"k1": 0.03, "k2": 0.02}, bounds=(1e-6, 1.0))
    for bad in ({"species": ["B", "C"]},                                  # several: mode required
                {"species": ["B", "C"], "mode": "ratio", "ratios": [3]},
                {"species": ["B", "C"], "mode": "ratio", "ratios": [3, -6]},
                {"species": ["X"]}, {"species": ["B"], "mode": "ratio", "ratios": [1]}):
        with pytest.raises(ValueError):
            parse_assignment(bad, signal="I3", species_names=["A", "B", "C"])
    assert parse_assignment({"species": []}, signal="I3", species_names=["A", "B", "C"]) is None


def test_single_and_ratio_constraints_enter_the_model_exactly():
    model, ds = _dataset(SINGLE_RATIO)
    obj = GlobalKineticsObjective(model, [ds], param_names=["k1", "k2"])
    C, A, D_hat = obj.predict_dataset(TRUE, ds)
    assert np.allclose(D_hat, ds.D, rtol=0, atol=1e-9)              # the true model is reproduced
    assert A[1, 0] == 0 and A[2, 0] == 0 and A[0, 1] == 0 and A[2, 1] == 0 and A[0, 2] == 0
    assert A[2, 2] / A[1, 2] == pytest.approx(2.0, rel=1e-12)        # 3:6 held exactly
    # linear coefficients estimated: 1 + 1 + 1 (one scale factor), not 3 x 3
    assert _count_linear_parameters(obj, np.array([0.04, 0.01])) == 3
    model, ds = _dataset([{"species": ["A"], "mode": "single"}, {"species": ["B"], "mode": "single"},
                          {"species": ["B", "C"], "mode": "independent"}])
    obj = GlobalKineticsObjective(model, [ds], param_names=["k1", "k2"])
    assert _count_linear_parameters(obj, np.array([0.04, 0.01])) == 4
    rows = assignment_table(ds, ["A", "B", "C"])
    assert rows[2]["species_ids"] == ["Sp2", "Sp3"] and rows[2]["coefficients_refined"] == 2
    assert rows[0]["excluded_species"] == ["B", "C"]


def test_fit_recovers_constants_dof_and_uncertainties_use_assigned_coefficients():
    model, ds = _dataset(SINGLE_RATIO, noise=1e-3)
    obj = GlobalKineticsObjective(model, [ds], param_names=["k1", "k2"])
    res = fit_global(obj, {"k1": 0.03, "k2": 0.02}, bounds=(1e-6, 1.0))
    k = res.params
    assert k["k1"] == pytest.approx(0.04, rel=0.02) and k["k2"] == pytest.approx(0.01, rel=0.05)
    assert res.result.n_linear == 3
    assert res.result.dof == ds.D.size - 2 - 3
    # an unconstrained C A fit of the same data would have counted 3 x 3 coefficients
    full = KineticsFitDataset(t=ds.t, y0=ds.y0, D=ds.D, channel_labels=ds.channel_labels, technique="spec_channels")
    res_full = fit_global(GlobalKineticsObjective(model, [full], param_names=["k1", "k2"]),
                          {"k1": 0.03, "k2": 0.02}, bounds=(1e-6, 1.0))
    assert res_full.result.n_linear == 9 and res.result.dof > res_full.result.dof


@pytest.mark.parametrize("weighted", [False, True])
def test_analytic_jacobian_matches_finite_differences(weighted):
    assignment = [{"species": ["A"], "mode": "single"},
                  {"species": ["A", "B"], "mode": "independent"},
                  {"species": ["B", "C"], "mode": "ratio", "ratios": [3, 6]}]
    weights = None
    if weighted:
        weights = np.tile([1.0, 2.0, 0.5], (81, 1))
    model, ds = _dataset(assignment, noise=2e-3, weights=weights)
    obj = GlobalKineticsObjective(model, [ds], param_names=["k1", "k2"])
    x = np.array([0.035, 0.012])
    J, why = kinetics_jacobian(obj, x)
    assert why is None and J is not None
    h = 1e-7
    Jfd = np.column_stack([(obj.residuals(x + h * e) - obj.residuals(x - h * e)) / (2 * h) for e in np.eye(2)])
    assert np.allclose(J, Jfd, rtol=2e-5, atol=1e-6 * np.max(np.abs(Jfd)))


def test_other_techniques_unchanged():
    model, ds = _dataset(SINGLE_RATIO)
    spec = KineticsFitDataset(t=ds.t, y0=ds.y0, D=ds.D, channel_labels=ds.channel_labels, technique="spec_channels",
                              signal_assignment=list(SINGLE_RATIO))
    obj = GlobalKineticsObjective(model, [spec], param_names=["k1", "k2"])
    C, A, D_hat = obj.predict_dataset(TRUE, spec)
    A_ls = np.linalg.lstsq(C, spec.D, rcond=1e-10)[0]
    assert np.allclose(A, A_ls)                                       # full C A as before


def test_gui_editor_assigns_and_round_trips(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication

    from hmfit_gui_qt.tabs.kinetics_tab import _dataset_from_config, _dataset_to_config
    from hmfit_gui_qt.widgets.kinetics_signal_species import SignalSpeciesDialog, assignment_summary

    app = QApplication.instance() or QApplication([])
    _model, ds = _dataset([None, None, None])
    assert assignment_summary(ds, ["A", "B", "C"]) == (0, 3, ["I1", "I2", "I3"])
    dlg = SignalSpeciesDialog(ds, ["A", "B", "C"])
    try:
        assert dlg.assignments() == [None, None, None]                 # nothing preselected
        dlg.assign_all_combo.setCurrentIndex(dlg.assign_all_combo.findData("B"))
        dlg._on_assign_all(dlg.assign_all_combo.findData("B"))
        assert [a["species"] for a in dlg.assignments()] == [["B"], ["B"], ["B"]]
        dlg.species_combos[0].setCurrentIndex(dlg.species_combos[0].findData("A"))
        row = 2
        dlg.species_combos[row].setCurrentIndex(dlg.species_combos[row].findData("__several__"))
        dlg.checks[row][1].setChecked(True)
        dlg.checks[row][2].setChecked(True)
        dlg.mode_combos[row].setCurrentIndex(dlg.mode_combos[row].findData("ratio"))
        dlg.ratio_edits[row].setText("3:6")
        chosen = dlg.assignments()
        assert chosen[2] == {"species": ["B", "C"], "mode": "ratio", "ratios": [3.0, 6.0]}
        dlg.ratio_edits[row].setText("3")
        with pytest.raises(ValueError):
            dlg.assignments()
        app.processEvents()
    finally:
        dlg.deleteLater()
    ds.signal_assignment = chosen
    entry = _dataset_to_config(ds, None)
    back = _dataset_from_config(entry, None)
    assert back.signal_assignment == chosen and back.technique == "nmr_integrals"


def test_linear_count_failure_is_never_zero(monkeypatch):
    """A failure to count the linear coefficients leaves dof and uncertainties undefined
    (it used to return 0: dof overstated, uncertainties understated)."""
    import hmfit.kinetics.fit.optimizer as opt_mod

    model, ds = _dataset(SINGLE_RATIO, noise=1e-3)
    obj = GlobalKineticsObjective(model, [ds], param_names=["k1", "k2"])

    def boom(*_a, **_k):
        raise RuntimeError("design unavailable")

    monkeypatch.setattr(opt_mod, "n_linear_assigned", boom)
    with pytest.raises(RuntimeError):
        _count_linear_parameters(obj, np.array([0.04, 0.01]))
    res = fit_global(obj, {"k1": 0.03, "k2": 0.02}, bounds=(1e-6, 1.0))
    assert res.result.n_linear is None and res.result.dof is None
    assert np.all(np.isnan(res.errors))
    assert any("could not be determined" in n for n in res.notes)


def test_wrong_assignment_negative_response_is_reported():
    from hmfit_core.reporting.run_record import build_run_record
    from hmfit_gui_qt.tabs.kinetics_tab import _signal_assignment_record

    # the decay of A assigned to B and C: A = A0 - B - C gives negative responses
    wrong = [{"species": ["B", "C"], "mode": "independent"}, {"species": ["B"], "mode": "single"},
             {"species": ["B", "C"], "mode": "independent"}]
    model, ds = _dataset(wrong, noise=2e-3)
    obj = GlobalKineticsObjective(model, [ds], param_names=["k1", "k2"])
    res = fit_global(obj, {"k1": 0.03, "k2": 0.02}, bounds=(1e-6, 1.0))
    C, A, D_hat = obj.predict_dataset(res.params, ds)
    rec = _signal_assignment_record([ds], ["A", "B", "C"], [{"A": A}])
    assert rec[0]["negative_responses"] and rec[0]["negative_responses"][0].startswith("I1:")
    row = next(r for r in build_run_record("kinetics", {}, {"signal_assignments": rec}).diagnostics
               if r["check"].startswith("NMR integral species"))
    assert row["status"] == "Warning" and "Negative response factors" in row["details"]
    # the model is not changed to hide it: least squares, not NNLS
    assert np.any(A[:, 0] < 0)


def test_full_nmr_spectra_have_no_parent_constraint():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication

    from hmfit.kinetics.gui.import_wizard import ImportWizard as KineticsImportWizard
    from hmfit_core.reporting.run_record import build_run_record
    from hmfit_gui_qt.tabs.kinetics_tab import _signal_assignment_record

    QApplication.instance() or QApplication([])
    wiz = KineticsImportWizard()
    try:
        spec = wiz._channel_spec_widget
        spec.set_channels(["7.10", "7.05"])
        assert not spec.assign_all_combo.isVisibleTo(wiz) and not spec._items[0].combo_parent.isVisibleTo(wiz)
    finally:
        wiz.deleteLater()
    # fitted as D = C A^T over every species; an old stored parent is reported as a label only
    model, ds = _dataset([None, None, None])
    full = KineticsFitDataset(t=ds.t, y0=ds.y0, D=ds.D, channel_labels=["7.10", "7.05", "7.00"],
                              technique="nmr_full", channel_parents=["A", "B", "B"])
    obj = GlobalKineticsObjective(model, [full], param_names=["k1", "k2"])
    C, A, _ = obj.predict_dataset(TRUE, full)
    assert np.allclose(A, np.linalg.lstsq(C, full.D, rcond=1e-10)[0])
    rec = _signal_assignment_record([full], ["A", "B", "C"])
    assert "labels only" in rec[0]["observation_model"]
    row = next(r for r in build_run_record("kinetics", {}, {"signal_assignments": rec}).diagnostics
               if r["check"].startswith("NMR spectra observation model"))
    assert row["status"] == "Not applicable"
