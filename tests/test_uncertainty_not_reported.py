"""Uncertainties that the data do not support are not reported as ordinary ones.

A fitted value is always kept; its SE is NaN with the reason. Three different situations are
told apart: structurally not identifiable, not located by the data (practical), estimated.
"""
from __future__ import annotations

import numpy as np
import pytest

from hmfit_core.acid_base import component_log_beta, distribution_fractions_from_pH, make_simple_acid_base_system
from hmfit_core.run_acid_base import run_acid_base
from hmfit_core.utils.errors import PARAM_STATUS_NOTES, not_located_log10, parameter_status_codes


def test_log10_limit_and_status():
    mask, notes = not_located_log10([0.01, 651.0, np.nan, 5574.0], 10, names=["K1", "K2", "K3", "K4"],
                                    exclude=[False, False, False, True])
    assert mask.tolist() == [False, True, False, False]
    assert len(notes) == 1 and notes[0].startswith("K2 is not located") and "decades" in notes[0]
    codes = parameter_status_codes([0.01, np.nan, np.nan, 0.0], fixed_mask=[0, 0, 0, 1],
                                   nonidentifiable=[0, 0, 1, 0], not_located=[0, 1, 0, 0], dof=5)
    assert codes == ["", "not_located", "nonidentifiable", "fixed"]
    assert set(codes) - {""} <= set(PARAM_STATUS_NOTES)


def _run(pka, ph, seed=0, noise=2e-3, coeff=(1.0, 0.2), n=20):
    pH = np.linspace(*ph, n)
    system = make_simple_acid_base_system(pka=[pka])
    F = distribution_fractions_from_pH(pH, component_log_beta(system.components[0]))
    y = F @ np.asarray(coeff) + np.random.default_rng(seed).normal(0, noise, n)
    return run_acid_base({"data_type": "spectroscopy", "known_pH": pH.tolist(), "signal_matrix": y[:, None].tolist(),
                          "channel_labels": ["400"], "component_name": "L", "base_charge": -1, "pka_initial": "6.0",
                          "defer_graphs": True}, progress_cb=lambda _m: None)


def _core(out):
    from hmfit_core.acid_base_errors import compute_errors_acid_base_from_context

    return compute_errors_acid_base_from_context(out["errors_context"], {"method": "analytic"})["core_metrics"]


def test_single_component_titration_is_located():
    core = _core(_run(6.5, (3, 10)))
    prac = core["identifiability"]["practical"]
    assert prac["not_located"] == [] and np.isfinite(core["se"][0])
    assert "profile" in prac["scan_kind"]


def test_single_component_without_titration_is_not_located_nor_structural():
    out = _run(6.5, (3, 10), coeff=(0.5, 0.5), noise=1e-2, seed=3)
    core = _core(out)
    prac = core["identifiability"]["practical"]
    assert prac["not_located"] == ["pKa1"]
    assert prac["categories"]["pKa1"] in ("insufficient_evidence", "open_interval", "wide_interval")
    assert not np.isfinite(core["se"][0]) and np.isfinite(core["theta_hat"][0])
    assert not bool(np.asarray(core["nonidentifiable"])[0]) and bool(np.asarray(core["not_located"])[0])


def test_pka_outside_the_measured_range_is_noted():
    core = _core(_run(8.3, (4, 8), noise=2e-4, n=30))
    assert core["identifiability"]["practical"]["categories"].get("pKa1") == "outside_domain"
    assert any("outside the measured pH" in n for n in core["notes"]) and np.isfinite(core["se"][0])


def test_two_constants_scan_is_called_conditional():
    pH = np.linspace(2, 11, 30)
    system = make_simple_acid_base_system(pka=[4.0, 8.0])
    F = distribution_fractions_from_pH(pH, component_log_beta(system.components[0]))
    y = F @ np.array([1.0, 0.4, 0.1]) + np.random.default_rng(0).normal(0, 1e-3, 30)
    out = run_acid_base({"data_type": "spectroscopy", "known_pH": pH.tolist(), "signal_matrix": y[:, None].tolist(),
                         "channel_labels": ["400"], "component_name": "L", "base_charge": -2, "pka_initial": "4.5, 7.5",
                         "defer_graphs": True}, progress_cb=lambda _m: None)
    assert "not a full likelihood profile" in _core(out)["identifiability"]["practical"]["scan_kind"]


def test_kinetic_constant_at_a_floor_has_no_finite_error():
    pytest.importorskip("PySide6")
    from hmfit_gui_qt.tabs.kinetics_tab import _build_parameter_error_summary

    k = 1e-8
    out, warnings = _build_parameter_error_summary(
        params={"k": k, "q": 0.1}, param_names=["k", "q"], covariance=np.diag([0.0082 ** 2, 0.001 ** 2]),
        condition_number=10.0, log_params={"k", "q"}, fixed_mask=[False, False], dof=20)
    text = str(out)
    assert "not located by the data" in text and any("k is not located" in w for w in warnings)


def test_spectroscopy_api_without_estimator_key_is_unconstrained(monkeypatch):
    import hmfit_core.processors.spectroscopy_processor as sp
    from hmfit_core.run_spectroscopy import run_spectroscopy

    seen, messages = {}, []
    monkeypatch.setattr(sp, "process_spectroscopy_data", lambda **kw: seen.update(kw) or {})
    base = {"file_path": "x", "spectra_sheet": "a", "conc_sheet": "b", "column_names": ["H"]}
    run_spectroscopy(base, progress_cb=messages.append)
    assert seen["eps_solver_mode"] == "unconstrained" and any("soft_penalty" in m for m in messages)
    run_spectroscopy({**base, "eps_solver_mode": "soft_penalty"}, progress_cb=messages.append)
    assert seen["eps_solver_mode"] == "soft_penalty"


def test_kinetics_full_refit_bootstrap_with_recorded_seeds():
    """The refit of the bootstrap uses the starts of the fit (their recorded seeds)."""
    pytest.importorskip("PySide6")
    from hmfit.kinetics.data.fit_dataset import KineticsFitDataset
    from hmfit.kinetics.mechanism_editor.parser import parse_mechanism
    from hmfit.kinetics.model.kinetics_model import KineticsModel
    from hmfit_gui_qt.tabs.kinetics_tab import _run_kinetics_fit

    model = KineticsModel(parse_mechanism("species: A, B\nA -> B; k1"))
    t, y0 = np.linspace(0, 100, 15), {"A": 1.0, "B": 0.0}
    D = model.solve_concentrations(t, y0, {"k1": 0.05}) @ np.array([[1.0, 0.1], [0.2, 0.8]])
    out = _run_kinetics_fit(
        {"model": model, "datasets": [KineticsFitDataset(t=t, y0=y0, D=D)], "params0": [0.03],
         "bounds": (np.zeros(1), np.full(1, 10.0)), "param_names": ["k1"], "log_params": [], "fixed_mask": [False],
         "method": "trust-region", "backend": "scipy", "nnls": False, "multi_start_runs": 3,
         "multi_start_seeds": [4, 5, 6]}, progress_cb=lambda *_a, **_k: None)
    theta, ok, _info = out["refit_fn"]([D], [0.04])
    assert ok and theta[0] == pytest.approx(0.05, rel=1e-5)
    assert np.array_equal(theta, out["refit_fn"]([D], [0.04])[0])
