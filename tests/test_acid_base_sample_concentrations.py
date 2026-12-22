"""Acid-base at known pH with total concentrations that change along the samples.

Before, UV-Vis assumed the same concentration in every sample: with an uncorrected dilution
1 -> 0.7 the pKa was biased by about -0.06, without any warning. The totals now enter the
design (Beer-Lambert); the signals are never modified.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from hmfit_core import acid_base_samples as S
from hmfit_core.acid_base import (
    NMRAcidBaseDataset,
    SpectroscopicAcidBaseDataset,
    component_log_beta,
    distribution_fractions_from_pH,
    fit_nmr_acid_base,
    fit_spectroscopy_acid_base,
    make_simple_acid_base_system,
)
from hmfit_core.acid_base_errors import _imposed_ph_model, compute_errors_acid_base_from_context
from hmfit_core.acid_base_model_utils import acid_base_system_from_model
from hmfit_core.acid_base_multicomponent import MultiComponentKnownPHModel
from hmfit_core.run_acid_base import run_acid_base

PH = np.linspace(2.0, 11.0, 24)
VOL = np.linspace(0.0, 3.0 / 7.0, 24)                # V0 = 1: factor 1 -> 0.7
EPS = np.array([[1200.0, 300.0], [150.0, 2100.0]])   # L, HL at two wavelengths
MODEL = {"components": [{"name": "A", "charge": -1, "analytical_concentration": 1e-3},
                        {"name": "B", "charge": 0, "analytical_concentration": 1e-3}],
         "species": [{"name": "A", "parent_component": "A", "h_count": 0},
                     {"name": "HA", "parent_component": "A", "h_count": 1, "log_beta": 4.5},
                     {"name": "B", "parent_component": "B", "h_count": 0},
                     {"name": "HB", "parent_component": "B", "h_count": 1, "log_beta": 8.0}]}
EPS_B = np.array([[500.0, 0.0], [90.0, 700.0]])


def _single():
    system = make_simple_acid_base_system(pka=[6.5])
    F = distribution_fractions_from_pH(PH, component_log_beta(system.components[0]))
    C = 1e-3 / (1.0 + VOL)
    return system, F, C


def _two():
    system = acid_base_system_from_model(MODEL)
    F = [distribution_fractions_from_pH(PH, component_log_beta(c)) for c in system.components]
    return system, F


def test_dilution_in_the_model_not_in_the_signal():
    system, F, C = _single()
    Y = C[:, None] * (F @ EPS)
    plain = fit_spectroscopy_acid_base(SpectroscopicAcidBaseDataset(pH=PH, signal=Y), system, [6.0])
    assert abs(plain.fitted_pka[0] - 6.5) > 0.03                         # what the constant model does
    ds = SpectroscopicAcidBaseDataset(pH=PH, signal=Y, totals=C[:, None])
    r = fit_spectroscopy_acid_base(ds, system, [6.0])
    assert r.fitted_pka[0] == pytest.approx(6.5, abs=1e-8)
    m = MultiComponentKnownPHModel(ds, system, kind="spectroscopy")
    _R, _calc, coeffs, _F = m._residual_matrix([6.5])
    assert np.allclose(coeffs[0][2], EPS, rtol=1e-8)                      # molar responses
    assert m.n_linear([6.5]) == 4
    # path length per sample: the same role as the concentration
    path = np.where(np.arange(24) % 2, 1.0, 0.2)
    r = fit_spectroscopy_acid_base(SpectroscopicAcidBaseDataset(
        pH=PH, signal=Y * path[:, None], totals=C[:, None], path_length=path), system, [6.0])
    assert r.fitted_pka[0] == pytest.approx(6.5, abs=1e-8)


def test_constant_totals_reproduce_the_historical_fit():
    system, F, _ = _single()
    Y = 1e-3 * (F @ EPS) + np.random.default_rng(1).normal(0, 5e-3, (24, 2))
    a = fit_spectroscopy_acid_base(SpectroscopicAcidBaseDataset(pH=PH, signal=Y), system, [6.0])
    b = fit_spectroscopy_acid_base(SpectroscopicAcidBaseDataset(pH=PH, signal=Y, totals=np.full((24, 1), 1e-3)),
                                   system, [6.0])
    assert a.known_ph_layout is None
    assert b.fitted_pka[0] == pytest.approx(a.fitted_pka[0], abs=1e-7)
    assert b.reduced_chi_square == pytest.approx(a.reduced_chi_square, rel=1e-10)
    assert float(b.residuals @ b.residuals) == pytest.approx(float(a.residuals @ a.residuals), rel=1e-10)


@pytest.mark.parametrize("case,rank,own", [("proportional", 3, False), ("independent", 4, True),
                                           ("proportional+baseline", 4, False), ("independent+baseline", 5, True)])
def test_structural_rank_follows_the_totals(case, rank, own):
    system, F = _two()
    CA = 1e-3 / (1 + VOL)
    CB = 0.5 * CA if case.startswith("prop") else 1e-3 * (0.3 + np.abs(np.sin(np.arange(24))))
    base = case.endswith("baseline")
    Y = CA[:, None] * (F[0] @ EPS) + CB[:, None] * (F[1] @ EPS_B) + (0.05 if base else 0.0)
    ds = SpectroscopicAcidBaseDataset(pH=PH, signal=Y, totals=np.column_stack([CA, CB]))
    opts = {"fitted_component": "A", "baseline": base}
    r = fit_spectroscopy_acid_base(ds, system, [5.0], opts)
    assert r.fitted_pka[0] == pytest.approx(4.5, abs=1e-6)
    lay = r.known_ph_layout
    assert lay["design_rank"] == rank and ("identifiability_note" in lay) == (not own)
    m = MultiComponentKnownPHModel(ds, system, opts, kind="spectroscopy")
    noisy = Y + np.random.default_rng(2).normal(0, 1e-3, Y.shape)
    m.Y = noisy
    theta = np.array([4.8])
    # same column space as the model written with one column per species: same residual
    X = m._species_design(m.fractions(theta), m.blocks[0][1])
    ref = noisy - X @ np.linalg.lstsq(X, noisy, rcond=1e-11)[0]
    assert np.allclose(m.residual(theta), ref.reshape(-1), atol=1e-10)
    J = m.jacobian(theta)
    h = 1e-5
    Jfd = (m.residual(theta + h) - m.residual(theta - h)) / (2 * h)
    assert m.stats["fd_jacobians"] == 0 and np.allclose(J[:, 0], Jfd, atol=1e-6 * np.abs(Jfd).max())
    E = MultiComponentKnownPHModel(ds, system, opts, kind="spectroscopy")._residual_matrix([4.5])[2][0][2]
    if own:
        assert np.allclose(E[:4], np.vstack([EPS, EPS_B]), rtol=1e-5, atol=1e-2)
    else:
        assert np.isnan(E[:4]).all()
        if base:                                       # diluted totals do not mix with the baseline
            assert np.allclose(E[4], 0.05, atol=1e-9)


def test_only_the_tied_responses_are_nan():
    """Constant A total + baseline are tied; B, with its own totals, keeps its responses."""
    system, F = _two()
    CA, CB = np.full(24, 1e-3), 1e-3 * (0.3 + np.abs(np.sin(np.arange(24))))
    Y = CA[:, None] * (F[0] @ EPS) + CB[:, None] * (F[1] @ EPS_B) + 0.05
    m = MultiComponentKnownPHModel(SpectroscopicAcidBaseDataset(pH=PH, signal=Y, totals=np.column_stack([CA, CB])),
                                   system, {"fitted_component": "A", "baseline": True}, kind="spectroscopy")
    E = m._residual_matrix([4.5])[2][0][2]
    assert np.isnan(E[[0, 1, 4]]).all() and np.allclose(E[2:4], EPS_B, atol=1e-5)


def test_declaration_errors_and_no_double_correction():
    ok = {"mode": "volumes", "initial_volume": 2.0, "added_volume": [0, 1.0], "initial": {"L": 1e-3},
          "titrant": {"L": 4e-3}}
    assert S.resolve(ok, ["L"], 2)["totals"][:, 0].tolist() == pytest.approx([1e-3, 2e-3])
    for spec, text in [
        ({"mode": "corrected", "totals": {"L": [1, 1]}}, "correct twice"),
        ({"mode": "constant", "totals": {"L": [1, 1]}}, "choose how they are used"),
        ({"mode": "per_sample", "totals": {"L": [1e-3, None]}}, "sample 2"),
        ({"mode": "per_sample", "totals": {"L": [1e-3, -1]}}, "sample 2"),
        ({"mode": "per_sample", "totals": {"L": [0, 0]}}, "0 in every sample"),
        ({"mode": "per_sample", "totals": {"L": [1e-3]}}, "1 values for 2"),
        ({"mode": "per_sample", "totals": {}}, "Give the total concentration of L"),
        ({**ok, "initial_volume": 0}, "initial volume"),
        ({**ok, "initial": {}}, "initial concentration of L"),
        ({**ok, "path_length": 0}, "Path length"),
        ({"mode": "other"}, "Unknown"),
    ]:
        with pytest.raises(S.SampleConcentrationError, match=text):
            S.resolve(spec, ["L"], 2)
    assert S.resolve({"mode": "corrected"}, ["L"], 2)["totals"] is None


def _file(tmp_path, nmr=False):
    system, F, C = _single()
    rng = np.random.default_rng(5)
    if nmr:
        Y = F @ np.array([[7.0], [7.6]]) + rng.normal(0, 1e-3, (24, 1))
        df = pd.DataFrame({"pH": PH, "V": VOL, "H1": Y[:, 0]})
    else:
        Y = C[:, None] * (F @ EPS) + rng.normal(0, 2e-3, (24, 2))
        df = pd.DataFrame({"pH": PH, "V": VOL, "400": Y[:, 0], "450": Y[:, 1]})
    path = tmp_path / ("nmr.csv" if nmr else "uv.csv")
    df.to_csv(path, index=False)
    return path


SPEC = {"mode": "volumes", "initial_volume": 1.0, "volume_column": "V", "initial": {"L": 1e-3}}


def test_runner_volume_column_errors_and_bootstrap(tmp_path):
    cfg = {"data_type": "spectroscopy", "file_path": str(_file(tmp_path)), "component_name": "L", "base_charge": -1,
           "pka_initial": "6.0", "sample_concentrations": SPEC, "defer_graphs": True}
    out = run_acid_base(cfg, progress_cb=lambda _m: None)
    ctx = out["errors_context"]
    assert np.asarray(ctx["dataset"]["signal_observed"]).shape == (24, 2)       # V is not a signal
    pka = ctx["theta_hat"][0]
    assert pka == pytest.approx(6.5, abs=0.02)
    rec = out["export_data"]["sample_concentrations"]
    assert rec["totals"]["L"][-1] == pytest.approx(0.7e-3)
    assert isinstance(_imposed_ph_model(ctx, None), MultiComponentKnownPHModel)
    boot = compute_errors_acid_base_from_context(ctx, {"method": "bootstrap_full_refit_audit", "B": 20, "seed": 1})
    assert "pka" in str(boot).lower()
    from hmfit_core.reporting.run_record import diagnostics_rows

    text = " ".join(str(r) for r in diagnostics_rows("acid_base", cfg, out))
    assert "computed from the volumes added" in text


def test_nmr_totals_cancel_and_are_recorded(tmp_path):
    cfg = {"data_type": "nmr", "file_path": str(_file(tmp_path, nmr=True)), "component_name": "L", "base_charge": -1,
           "pka_initial": "6.0", "signal_columns": ["H1"], "defer_graphs": True}
    a = run_acid_base(cfg, progress_cb=lambda _m: None)
    b = run_acid_base({**cfg, "sample_concentrations": SPEC}, progress_cb=lambda _m: None)
    assert a["errors_context"]["theta_hat"] == b["errors_context"]["theta_hat"]
    assert "cancels" in b["export_data"]["sample_concentrations"]["use"]
    system, F, C = _single()
    r = fit_nmr_acid_base(NMRAcidBaseDataset(pH=PH, shifts=F @ np.array([[7.0], [7.6]]), nuclei_labels=["H1"]),
                          system, [6.0])
    assert r.known_ph_layout is None


def test_titration_test_keeps_the_sigma_of_each_channel():
    """Channels with proportional sigma share a design; each keeps its own weight in both SSE."""
    system, F = _two()
    rng = np.random.default_rng(7)
    flat = 0.3 + rng.normal(0, 1.0, PH.size)                                   # sigma 1: no information
    resolved = 0.3 + 0.05 * F[0][:, 1] + rng.normal(0, 1e-3, PH.size)          # sigma 1e-3: clear titration
    for order in ([0, 1], [1, 0]):
        Y = np.column_stack([flat, resolved])[:, order]
        sigma = np.array([1.0, 1e-3])[order]
        m = MultiComponentKnownPHModel(
            SpectroscopicAcidBaseDataset(pH=PH, signal=Y), system,
            {"fitted_component": "A", "absorbing_species": ["A", "HA"], "baseline": False,
             "sigma": np.tile(sigma, (PH.size, 1))}, kind="spectroscopy")
        t = m.titration_test([4.5])
        # without the titration each channel is a constant
        assert t["sse_without_component"] == pytest.approx(float(np.sum(((Y - Y.mean(axis=0)) / sigma) ** 2)))
        assert t["F"] > 0 and t["significant"]


def test_multicomponent_bootstrap_uses_the_fitted_model():
    """Regression: refits of a two-component fit used the single-component model."""
    system, F = _two()
    Y = F[0] @ np.array([[1.0, 0.2], [0.1, 0.9]]) + F[1] @ np.array([[0.5, 0.0], [0.0, 0.7]])
    Y = Y + np.random.default_rng(4).normal(0, 1e-3, Y.shape)
    ctx = {"analysis_kind": "spectroscopy", "dataset": {"pH": PH.tolist(), "signal_observed": Y.tolist()},
           "model": {"acid_base_model": MODEL}, "fit_options": {"fitted_component": "B", "component_index": 1}}
    m = _imposed_ph_model(ctx, None)
    assert isinstance(m, MultiComponentKnownPHModel) and m.fitted == 1
    assert np.sqrt(np.mean(m.residual([8.0]) ** 2)) < 2e-3


# ------------------------------------------------------------------------------------ GUI
@pytest.fixture
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_dialog(qapp):
    from hmfit_gui_qt.widgets.sample_concentrations import SampleConcentrationsDialog, summary_text

    d = SampleConcentrationsDialog(["1", "2"], ["A", "B"], None, file_columns={"V": [0.0, 1.0]}, volume_hint="V")
    try:
        assert d.spec() == {"mode": "constant"}
        d.combo_mode.setCurrentIndex(d.combo_mode.findData("volumes"))
        d.edit_v0.setText("1")
        d.table_stock.item(0, 1).setText("1e-3")
        assert "initial concentration of B" in d.lbl_status.text()
        d.table_stock.item(1, 1).setText("2e-3")
        spec = d.spec()
        assert spec["added_volume"] == [0.0, 1.0] and spec["titrant"] == {"A": 0.0, "B": 0.0}
        assert d.table.item(1, 4).text() == "0.001"
        assert summary_text(spec) == "Concentrations: from the volumes added"
        d.combo_mode.setCurrentIndex(d.combo_mode.findData("per_sample"))
        d.table.setCurrentCell(0, 3)
        d.paste("1\t2\n3\t4\n")
        assert d.spec()["totals"] == {"A": [1.0, 3.0], "B": [2.0, 4.0]}
    finally:
        d.deleteLater()


def test_column_that_fills_the_volumes_is_not_a_signal(qapp, tmp_path):
    """The dialog copies the values; the file column stays a condition, also after reopening."""
    from hmfit_gui_qt.widgets.sample_concentrations import SampleConcentrationsDialog

    path = _file(tmp_path)
    df = pd.read_csv(path) if str(path).endswith(".csv") else pd.read_excel(path)
    columns = {str(c): df[c].tolist() for c in df.columns if str(c) != "pH"}
    names = [str(i) for i in range(len(df))]
    spec = {"mode": "volumes", "initial_volume": 1.0, "initial": {"L": 1e-3}}
    for _ in range(2):                                     # second time: reopened with its own result
        d = SampleConcentrationsDialog(names, ["L"], spec, file_columns=columns, volume_hint="V")
        try:
            spec = d.spec()
        finally:
            d.deleteLater()
        assert spec["source_columns"] == {"added_volume": "V"}
    out = run_acid_base({"data_type": "spectroscopy", "file_path": str(path), "component_name": "L",
                         "base_charge": -1, "pka_initial": "6.0", "sample_concentrations": spec,
                         "defer_graphs": True}, progress_cb=lambda _m: None)
    ctx = out["errors_context"]
    assert np.asarray(ctx["dataset"]["signal_observed"]).shape == (24, 2)
    assert ctx["theta_hat"][0] == pytest.approx(6.5, abs=0.02)
    d = SampleConcentrationsDialog(names, ["L"], None, file_columns=columns)
    try:
        d.combo_mode.setCurrentIndex(d.combo_mode.findData("per_sample"))
        d.combo_fill.setCurrentIndex(d.combo_fill.findData("V"))
        d._on_fill(d.combo_fill.currentIndex())
        assert S.used_columns(d.spec()) == {"V"}
        d.combo_mode.setCurrentIndex(d.combo_mode.findData("constant"))
        assert S.used_columns(d.spec()) == set()
    finally:
        d.deleteLater()


def test_workspace_project_config_and_fingerprint():
    from hmfit_gui_qt.acid_base.project import AcidBaseProject, KnownPHMeasurement

    p = AcidBaseProject(mode="uvvis")
    m = KnownPHMeasurement(pH=[2.0, 5.0, 8.0], signal=[[0.1], [0.2], [0.3]], channel_labels=["400 nm"],
                           included=[True, False, True])
    p.known_ph_measurements.append(m)
    p.chemistry.name = "X"
    before = p.fit_fingerprint()
    assert "sample_concentrations" not in p.known_ph_run_config()
    m.sample_concentrations = {"mode": "per_sample", "totals": {"Compound": [1.0, 2.0, 3.0]}}
    assert p.known_ph_run_config()["sample_concentrations"]["totals"] == {"X": [1.0, 3.0]}
    assert p.fit_fingerprint() != before


def test_classic_tab_reproduces_from_the_workbook(qapp, tmp_path, monkeypatch):
    from hmfit_gui_qt.tabs.acid_base_tab import AcidBaseTab

    tab = AcidBaseTab()
    try:
        cfg = {"data_type": "spectroscopy", "file_path": str(_file(tmp_path)), "component_name": "L",
               "sample_concentrations": SPEC}
        tab.load_config(cfg)
        assert "from the volumes added" in tab.btn_sample_concentrations.text()
        assert tab._sample_concentrations == SPEC
        tab.load_config({k: v for k, v in cfg.items() if k != "sample_concentrations"})
        assert "same in every sample" in tab.btn_sample_concentrations.text()
    finally:
        tab.close()
