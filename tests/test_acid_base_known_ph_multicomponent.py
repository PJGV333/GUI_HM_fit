"""Acid-base at known pH with several acid-base components (UV-Vis and NMR).

Regression: both observables used the species fractions of component 0 only
(``component_index`` default 0): an NMR signal of component B was modelled with A's
fractions, and the absorbance of B's species was ignored (true pKa_A 4.5 came out 4.96 and
5.35). Now each NMR signal has an explicit parent component, UV-Vis is Beer-Lambert over the
absorbing species of every component, and the fitted component is explicit.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from hmfit_core.acid_base import (
    AcidBaseLinearModel,
    NMRAcidBaseDataset,
    SpectroscopicAcidBaseDataset,
    component_log_beta,
    distribution_fractions_from_pH,
    fit_nmr_acid_base,
    fit_spectroscopy_acid_base,
    make_simple_acid_base_system,
)
from hmfit_core.acid_base_model_utils import acid_base_system_from_model
from hmfit_core.acid_base_multicomponent import AcidBaseAssignmentError, MultiComponentKnownPHModel

MODEL = {"components": [{"name": "A", "charge": -1, "analytical_concentration": 1e-3},
                        {"name": "B", "charge": 0, "analytical_concentration": 1e-3}],
         "species": [{"name": "A", "parent_component": "A", "h_count": 0},
                     {"name": "HA", "parent_component": "A", "h_count": 1, "log_beta": 4.5},
                     {"name": "B", "parent_component": "B", "h_count": 0},
                     {"name": "HB", "parent_component": "B", "h_count": 1, "log_beta": 8.0}]}
PH = np.linspace(2.0, 11.0, 25)


def _data():
    system = acid_base_system_from_model(MODEL)
    FA = distribution_fractions_from_pH(PH, component_log_beta(system.components[0]))
    FB = distribution_fractions_from_pH(PH, component_log_beta(system.components[1]))
    nmr = np.column_stack([FA @ [7.0, 7.6], FB @ [3.0, 3.5], FA @ [1.2, 1.0]])
    uv = FA @ np.array([[1.0, 0.2], [0.1, 0.9]]) + FB @ np.array([[0.5, 0.0], [0.0, 0.7]])
    return system, NMRAcidBaseDataset(pH=PH, shifts=nmr, nuclei_labels=["NH", "ArH 1", "ArH 2"]), \
        SpectroscopicAcidBaseDataset(pH=PH, signal=uv, wavelengths=None)


def test_nmr_signal_components_explicit_and_recovered():
    system, nmr, _ = _data()
    r = fit_nmr_acid_base(nmr, system, initial_pka=[5.0],
                          fit_options={"fitted_component": "A", "signal_components": ["A", "B", "A"]})
    assert r.fitted_pka[0] == pytest.approx(4.5, abs=1e-8)
    lay = r.known_ph_layout
    assert [s["component_id"] for s in lay["signals"]] == ["C1", "C2", "C1"]
    assert lay["held_components"][0]["component"] == "B" and lay["held_components"][0]["pKa"] == pytest.approx([8.0])
    r = fit_nmr_acid_base(nmr, system, initial_pka=[7.0],
                          fit_options={"fitted_component": "B", "signal_components": {"NH": "A", "ArH 1": "B", "ArH 2": "A"}})
    assert r.fitted_pka[0] == pytest.approx(8.0, abs=1e-8)


def test_several_components_never_default_to_component_zero():
    system, nmr, uv = _data()
    with pytest.raises(AcidBaseAssignmentError, match="Choose the component whose pKa are fitted"):
        fit_nmr_acid_base(nmr, system, initial_pka=[5.0])
    with pytest.raises(AcidBaseAssignmentError) as info:
        fit_nmr_acid_base(nmr, system, initial_pka=[5.0], fit_options={"fitted_component": "A"})
    assert "NMR signals before fitting: NH, ArH 1, ArH 2." in str(info.value)
    with pytest.raises(AcidBaseAssignmentError) as info:                 # the proton is not eligible
        fit_nmr_acid_base(nmr, system, initial_pka=[5.0],
                          fit_options={"fitted_component": "A", "signal_components": ["A", "H", None]})
    assert info.value.pending == ["ArH 1", "ArH 2"]
    with pytest.raises(AcidBaseAssignmentError):
        fit_spectroscopy_acid_base(uv, system, initial_pka=[5.0])


def test_uv_beer_lambert_over_all_absorbing_species():
    system, _, uv = _data()
    for comp, start, true in (("A", 5.0, 4.5), ("B", 7.0, 8.0)):
        r = fit_spectroscopy_acid_base(uv, system, initial_pka=[start], fit_options={"fitted_component": comp})
        assert r.fitted_pka[0] == pytest.approx(true, abs=1e-6)
        assert r.known_ph_layout["design_rank"] == 3 and "identifiability_note" in r.known_ph_layout
    # B does not absorb: its species are left out of the design (explicit choice)
    FA = distribution_fractions_from_pH(PH, component_log_beta(system.components[0]))
    only_a = SpectroscopicAcidBaseDataset(pH=PH, signal=FA @ np.array([[1.0, 0.2], [0.1, 0.9]]), wavelengths=None)
    r = fit_spectroscopy_acid_base(only_a, system, initial_pka=[5.0],
                                   fit_options={"fitted_component": "A", "absorbing_species": ["A", "HA"]})
    assert r.fitted_pka[0] == pytest.approx(4.5, abs=1e-8)
    assert [s["species"] for s in r.known_ph_layout["absorbing_species"]] == ["A", "HA"]


def test_analytic_jacobian_matches_finite_differences():
    system, nmr, uv = _data()
    rng = np.random.default_rng(1)
    noisy = NMRAcidBaseDataset(pH=PH, shifts=nmr.shifts + rng.normal(0, 1e-3, nmr.shifts.shape),
                               nuclei_labels=nmr.nuclei_labels)
    m = MultiComponentKnownPHModel(noisy, system, {"fitted_component": "A", "signal_components": ["A", "B", "A"],
                                                   "sigma": 0.01}, kind="nmr")
    x = np.array([4.7])
    J = m.jacobian(x)
    h = 1e-6
    Jfd = ((m.residual(x + h) - m.residual(x - h)) / (2 * h))[:, None]
    assert m.stats["analytic_jacobians"] == 1
    assert np.allclose(J, Jfd, rtol=1e-5, atol=1e-7 * np.abs(Jfd).max())


def test_single_component_path_unchanged():
    system = make_simple_acid_base_system(pka=[4.0, 9.0])
    F = distribution_fractions_from_pH(PH, component_log_beta(system.components[0]))
    ds = SpectroscopicAcidBaseDataset(pH=PH, signal=F @ np.array([[1.0, 0.1], [0.5, 0.6], [0.2, 1.0]]),
                                      wavelengths=None)
    r = fit_spectroscopy_acid_base(ds, system, initial_pka=[4.5, 8.0])
    assert r.known_ph_layout is None                      # the historical single-component path
    assert r.fitted_pka == pytest.approx([4.0, 9.0], abs=1e-4)
    m = AcidBaseLinearModel(ds, system, {}, kind="spectroscopy")
    assert np.allclose(m.residual_full(np.array([4.0, 9.0])), 0.0, atol=1e-10)


def test_runner_and_classic_tab_record_the_assignment(tmp_path, monkeypatch):
    from hmfit_core.run_acid_base import run_acid_base

    system, nmr, _ = _data()
    cfg = {"data_type": "nmr", "acid_base_model": MODEL, "component_name": "A", "pka_initial": "5.0",
           "known_pH": PH.tolist(), "signal_matrix": nmr.shifts.tolist(), "channel_labels": nmr.nuclei_labels,
           "signal_components": {"NH": "A", "ArH 1": "B", "ArH 2": "A"}, "defer_graphs": True}
    out = run_acid_base(cfg, progress_cb=lambda _m: None)
    lay = out["export_data"]["known_ph_layout"]
    assert lay["fitted_component_id"] == "C1" and lay["signals"][1]["component_id"] == "C2"
    del cfg["signal_components"]
    with pytest.raises(AcidBaseAssignmentError):
        run_acid_base(cfg, progress_cb=lambda _m: None)

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication

    from hmfit_gui_qt.tabs.acid_base_tab import AcidBaseTab

    QApplication.instance() or QApplication([])
    tab = AcidBaseTab()
    try:
        monkeypatch.setattr(tab, "_nmr_signal_columns", lambda: ["NH", "ArH 1"])
        two = {"components": [{"name": "A"}, {"name": "B"}, {"name": "H", "is_proton": True}], "species": []}
        with pytest.raises(ValueError, match="NMR signals before fitting: NH, ArH 1"):
            tab._known_ph_assignment({}, two, "nmr")
        tab._nmr_signal_components = {"NH": "A", "ArH 1": "B"}
        cfg = {}
        tab._known_ph_assignment(cfg, two, "nmr")
        assert cfg["signal_components"] == {"NH": "A", "ArH 1": "B"} and cfg["signal_component_source"] == "explicit"
        one = {"components": [{"name": "L"}, {"name": "H", "is_proton": True}], "species": []}
        cfg = {}
        tab._known_ph_assignment(cfg, one, "nmr")                      # one eligible: visible and recorded
        assert cfg["signal_components"] == {"NH": "L", "ArH 1": "L"}
        assert cfg["signal_component_source"] == "only eligible component"
    finally:
        tab.deleteLater()
