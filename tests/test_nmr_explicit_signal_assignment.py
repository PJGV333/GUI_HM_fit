"""Explicit parent-component assignment of NMR signals (no automatic assignment).

Defect: the retired "Auto (1:1)" option produced a stoichiometry column of ones, so species
without the observed nucleus contributed a limiting shift to the signal. On the published
titration of Soloviev & Hunter (Chem. Sci. 2024, DOI 10.1039/D4SC03354J, Fig. 3b/3c) this
gave K1 = 327.04 (1:1) and K1 = 292.28, beta12 = 6113 (1:2) instead of the Musketeer values
293.10 and 328.37 / 34763.57 that the explicit assignment (all signals on H) reproduces.

delta_s = sum_i(nu_ij c_i delta_is) / sum_i(nu_ij c_i), nu_ij = coefficient of the parent j.
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hmfit_core.api import run_nmr_fit
from hmfit_core.nmr_assignment import (
    NMRAssignmentError,
    build_stoichiometry_map,
    missing_assignment_message,
    resolve_nmr_stoichiometry,
)

M11 = [[1, 0], [0, 1], [1, 1]]
M12 = [[1, 0], [0, 1], [1, 1], [1, 2]]
M21 = [[1, 0], [0, 1], [1, 1], [2, 1]]

# Soloviev & Hunter 2024, series H1 (1H NMR), as in HMFit_Musketeer.xlsx (sheets C_H1, D_H1)
H1_H = [0.000208377] * 13
H1_G = [0.0, 0.00038287344398340244, 0.0007625826446280991, 0.0015126639344262293, 0.002250548780487805,
        0.0029765322580645156, 0.004393928571428571, 0.00576703125, 0.008388409090909089, 0.010855588235294115,
        0.015378749999999998, 0.023068125, 0.030757499999999997]
H1_SHIFTS = {
    "NH": [9.87242, 9.94166, 10.0068, 10.1172, 10.1987, 10.2626, 10.3533, 10.4134, 10.491, 10.5332, 10.5783,
           10.6171, 10.6322],
    "ArH 1": [8.55347, 8.52114, 8.49054, 8.43688, 8.39688, 8.36657, 8.3222, 8.29082, 8.25294, 8.22981, 8.2059,
              8.17928, 8.16567],
    "ArH 2": [6.83022, 6.83254, 6.83434, 6.83665, 6.83861, 6.8409, 6.84355, 6.84524, 6.84809, 6.84986, 6.85314,
              6.85668, 6.86],
}
SIG = list(H1_SHIFTS)


# --------------------------------------------------------------------------- the map
@pytest.mark.parametrize("model,parent,expected", [
    (M11, "H", [1, 0, 1]), (M11, "G", [0, 1, 1]),
    (M12, "H", [1, 0, 1, 1]), (M12, "G", [0, 1, 1, 2]),          # coefficient 2 kept
    (M21, "H", [1, 0, 1, 2]), (M21, "G", [0, 1, 1, 1]),
])
def test_signal_column_is_the_model_column_of_its_parent(model, parent, expected):
    S = build_stoichiometry_map(model, ["H", "G"], ["s"], [parent])
    np.testing.assert_array_equal(S[:, 0], expected)


def test_component_order_does_not_matter_only_the_name():
    # columns given as G, H: the parent is found by name
    model_gh = [[0, 1], [1, 0], [1, 1], [2, 1]]
    S = build_stoichiometry_map(model_gh, ["G", "H"], ["a", "b"], ["H", "G"])
    np.testing.assert_array_equal(S, [[1, 0], [0, 1], [1, 1], [1, 2]])


@pytest.mark.parametrize("bad", ["", None, "Auto (1:1)", "auto", "Mezcla", "Select component…", "X", "h"])
def test_missing_retired_or_unknown_parents_are_errors(bad):
    with pytest.raises(NMRAssignmentError) as exc:
        build_stoichiometry_map(M11, ["H", "G"], ["NH", "ArH 1"], ["H", bad])
    assert exc.value.pending == ["ArH 1"]
    assert str(exc.value) == missing_assignment_message(["ArH 1"])


def test_message_names_all_pending_signals():
    assert missing_assignment_message(["NH", "ArH 1", "ArH 2"]) == (
        "Assign a parent component to the following NMR signals before fitting: NH, ArH 1, ArH 2.")


def test_component_absent_from_every_species_is_an_error():
    with pytest.raises(NMRAssignmentError):
        build_stoichiometry_map([[1, 0], [1, 0]], ["H", "G"], ["s"], ["G"])


# --------------------------------------------------------------------------- configurations
def _cfg(**kw):
    return dict({"signal_names": SIG, "column_names": ["H", "G"], "modelo": M12}, **kw)


def test_no_assignment_and_no_map_is_an_error_not_ones():
    with pytest.raises(NMRAssignmentError) as exc:
        resolve_nmr_stoichiometry(_cfg())
    assert exc.value.pending == SIG


def test_legacy_auto_configuration_is_not_converted_nor_its_stored_map_reused():
    legacy = _cfg(signal_data=[{"col_name": s, "parent": "Auto (1:1)"} for s in SIG],
                  stoichiometry_map=np.ones((4, 3)).tolist())
    with pytest.raises(NMRAssignmentError) as exc:
        resolve_nmr_stoichiometry(legacy)
    assert exc.value.pending == SIG


def test_stored_map_must_follow_the_explicit_assignments():
    cfg = _cfg(signal_data=[{"col_name": s, "parent": "H"} for s in SIG], stoichiometry_map=np.ones((4, 3)).tolist())
    with pytest.raises(NMRAssignmentError, match="does not follow"):
        resolve_nmr_stoichiometry(cfg)
    cfg["stoichiometry_map"] = np.column_stack([[1, 0, 1, 1]] * 3).tolist()
    S, source = resolve_nmr_stoichiometry(cfg)
    assert source == "signal_data" and np.array_equal(S, cfg["stoichiometry_map"])


def test_explicit_map_from_a_scientific_script_is_accepted_even_if_all_ones():
    S, source = resolve_nmr_stoichiometry(_cfg(stoichiometry_map=np.ones((4, 3)).tolist()))
    assert source == "stoichiometry_map" and np.all(np.asarray(S) == 1)
    with pytest.raises(NMRAssignmentError):
        resolve_nmr_stoichiometry(_cfg(stoichiometry_map=np.ones((5, 3)).tolist()))


# --------------------------------------------------------------------------- core entry points
@pytest.fixture(scope="module")
def h1_book(tmp_path_factory):
    path = Path(tmp_path_factory.mktemp("h1")) / "h1.xlsx"
    with pd.ExcelWriter(path) as w:
        pd.DataFrame({"H": H1_H, "G": H1_G}).to_excel(w, sheet_name="C_H1", index=False)
        pd.DataFrame(H1_SHIFTS).to_excel(w, sheet_name="D_H1", index=False)
    return path


def _fit_cfg(book, model, k0, **kw):
    return dict({"file_path": str(book), "nmr_sheet": "D_H1", "conc_sheet": "C_H1", "column_names": ["H", "G"],
                 "signal_names": SIG, "receptor_label": "H", "guest_label": "G", "modelo": model,
                 "non_abs_species": [], "algorithm": "Newton-Raphson", "model_settings": "Free",
                 "optimizer": "trf", "initial_k": k0, "bounds": [(-2.0, 12.0)] * len(k0),
                 "k_fixed": [False] * len(k0), "weights_mode": "unit", "weights_schema_version": 1,
                 "multi_start_runs": 1, "render_graphs": False}, **kw)


def _run(cfg):
    with contextlib.redirect_stdout(io.StringIO()):
        return run_nmr_fit(cfg, progress_cb=lambda _m: None)


def test_core_refuses_a_fit_without_assignment(h1_book):
    from hmfit_core.processors.nmr_processor import process_nmr_data

    with pytest.raises(NMRAssignmentError):
        _run(_fit_cfg(h1_book, M11, [2.0]))
    with pytest.raises(NMRAssignmentError):
        _run(_fit_cfg(h1_book, M11, [2.0], signal_data=[{"col_name": s, "parent": "Auto (1:1)"} for s in SIG]))
    with pytest.raises(NMRAssignmentError):
        process_nmr_data(str(h1_book), "D_H1", "C_H1", ["H", "G"], SIG, "H", "G", M11, [2.0],
                         [{"min": -2, "max": 12}], "Newton-Raphson", "trf", "Free", [])
    with pytest.raises(NMRAssignmentError):     # wrong shape: never ignored
        process_nmr_data(str(h1_book), "D_H1", "C_H1", ["H", "G"], SIG, "H", "G", M11, [2.0],
                         [{"min": -2, "max": 12}], "Newton-Raphson", "trf", "Free", [],
                         stoichiometry_map=np.ones((4, 3)).tolist())


@pytest.mark.parametrize("model,k0,expected,rms", [
    (M11, [2.0], [293.10], 0.005148),                       # Fig. 3b
    (M12, [2.0, 4.0], [328.37, 34763.57], 0.001568),        # Fig. 3c
])
def test_musketeer_reference_with_explicit_assignment(h1_book, model, k0, expected, rms):
    out = _run(_fit_cfg(h1_book, model, k0, signal_data=[{"col_name": s, "parent": "H"} for s in SIG]))
    ed = out["export_data"]
    np.testing.assert_allclose(10 ** np.asarray(ed["k"]), expected, rtol=2e-4)
    assert dict(ed["stats_table"])["RMS"] == pytest.approx(rms, abs=2e-6)
    # traceability from the run's own snapshot
    assert ed["signal_parents"] == ["H"] * 3 and ed["signal_assignment_source"] == "signal_data"
    h_col = [row[0] for row in model]
    assert ed["stoichiometry_map_full"] == [[float(v)] * 3 for v in h_col]
    contrib = [f"Sp{i + 1}" for i, v in enumerate(h_col) if v]
    assert [r["contributing_species"] for r in ed["signal_assignment"]] == [contrib] * 3
    assert [r["parent_id"] for r in ed["signal_assignment"]] == ["C1"] * 3


def test_species_without_the_parent_add_no_limiting_shift(h1_book):
    """H signals in 1:1: two limiting shifts (H, HG) per signal; a column of ones adds G's."""
    from hmfit_core.optimization.nmr import NMRResidualModel
    from hmfit_core.solvers import NewtonRaphson

    CT = np.column_stack([H1_H, H1_G])
    dq = np.column_stack([H1_SHIFTS[s] for s in SIG])
    solver = NewtonRaphson(CT, np.asarray(M11, float).T, [], "Free")
    C = solver.concentraciones(np.array([2.47]))[0]
    D = np.ones_like(dq)
    S_h = build_stoichiometry_map(M11, ["H", "G"], SIG, ["H"] * 3)
    explicit = NMRResidualModel(solver=solver, dq=dq, d_cols=D, mask=np.isfinite(dq),
                                weights_per_signal=np.ones(3), stoichiometry=S_h)
    ones = NMRResidualModel(solver=solver, dq=dq, d_cols=D, mask=np.isfinite(dq),
                            weights_per_signal=np.ones(3), stoichiometry=np.ones((3, 3)))
    assert explicit.linear_parameter_count(C) == 6
    assert ones.linear_parameter_count(C) == 9
    with pytest.raises(ValueError):                          # a map that does not fit is an error
        NMRResidualModel(solver=solver, dq=dq, d_cols=D, mask=np.isfinite(dq), weights_per_signal=np.ones(3),
                         stoichiometry=np.ones((4, 3))).linear_parameter_count(C)


def test_bootstrap_refit_without_map_fails_explicitly():
    from hmfit_core.processors.nmr_refit import NMRRefit

    ctx = {"technique": "nmr", "weights_mode": "unit", "k_hat": [2.47], "C_T": np.column_stack([H1_H, H1_G]),
           "dq": np.column_stack([H1_SHIFTS[s] for s in SIG]), "modelo_solver": np.asarray(M11, float).T,
           "non_abs_species": [], "column_names": ["H", "G"], "signal_names": SIG, "stoichiometry_map": [],
           "optimizer": "trf", "bounds": [(-2, 12)]}
    theta, ok, info = NMRRefit(ctx)(np.asarray(ctx["dq"]), np.array([2.47]))
    assert ok is False and info.get("failure_reason") == "missing_signal_assignment"


def test_no_automatic_assignment_left_in_the_production_code():
    root = Path(__file__).resolve().parents[1]
    sources = [p for d in ("hmfit_core", "hmfit_gui_qt") for p in (root / d).rglob("*.py")
               if p.name != "nmr_processor_prev.py"]
    for p in sources:
        text = p.read_text(encoding="utf-8")
        if p.name != "nmr_assignment.py":    # where the retired labels are recognised (and refused)
            assert '"Mezcla"' not in text and '"Auto (1:1)"' not in text, p
        if p.name != "nmr_processor.py":     # the research helper is defined there, used nowhere in a fit
            assert "build_D_cols(" not in text, p
