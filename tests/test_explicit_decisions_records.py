"""Integration: the recorded decisions (multi-start seeds, kinetic NMR integral species,
acid-base known-pH components) reach the result record, its Diagnostics and the XLSX report,
and the recorded seeds replay to the same fit (docs/SCIENTIFIC_DEVELOPMENT_GUIDE.md)."""
from __future__ import annotations

import pytest

from hmfit_core.reporting.run_record import build_run_record


def test_acid_base_known_ph_layout_reaches_diagnostics_and_xlsx(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from hmfit_core.reporting.xlsx_report import write_report_workbook
    from hmfit_core.run_acid_base import run_acid_base
    from test_acid_base_known_ph_multicomponent import MODEL, PH, _data

    _system, nmr, _ = _data()
    cfg = {"data_type": "nmr", "acid_base_model": MODEL, "component_name": "A", "pka_initial": "5.0",
           "known_pH": PH.tolist(), "signal_matrix": nmr.shifts.tolist(), "channel_labels": nmr.nuclei_labels,
           "signal_components": {"NH": "A", "ArH 1": "B", "ArH 2": "A"}, "defer_graphs": True}
    out = run_acid_base(cfg, progress_cb=lambda _m: None)
    record = build_run_record("acid_base", cfg, out)
    rows = [r for r in record.diagnostics if r["check"] == "Known-pH components"]
    assert len(rows) == 1
    det = rows[0]["details"]
    assert "fitted: A (C1)" in det and "B (C2) pKa [8.0]" in det and "ArH 1: B (C2)" in det
    path = tmp_path / "ab.xlsx"
    write_report_workbook(path, record)
    wb = openpyxl.load_workbook(path, read_only=True)
    text = [str(c) for row in wb["Diagnostics"].iter_rows(values_only=True) for c in row if c]
    assert sum("Known-pH components" == t for t in text) == 1          # one row, not duplicated


def test_kinetics_integral_species_and_multistart_seeds_recorded(monkeypatch):
    # kinetics: assignment record → Diagnostics row with Sp ids and the observation model
    from hmfit.kinetics.observation.signal_assignment import OBSERVATION_MODEL_TEXT

    kin = {"signal_assignments": [{"dataset": "run 1", "observation_model": OBSERVATION_MODEL_TEXT,
                                   "signals": [{"signal": "I1", "description": "A", "species_ids": ["Sp1"]},
                                               {"signal": "I2", "description": "B : C = 1 : 2",
                                                "species_ids": ["Sp2", "Sp3"]}]}]}
    rec = build_run_record("kinetics", {}, kin)
    row = next(r for r in rec.diagnostics if r["check"] == "NMR integral species (run 1)")
    assert "I2: B : C = 1 : 2 [Sp2, Sp3]" in row["details"] and "no baseline" in row["details"]

    # multi-start: generated seeds are recorded in the run record (replay is checked in
    # test_multistart_seeds) and reported once in Diagnostics
    from test_multistart_seeds import _nmr_mocks, _run_nmr

    nmr_mod, _ = _nmr_mocks(monkeypatch, [0, 1, 2])
    out = _run_nmr(nmr_mod, seeds=None)
    ms = out["export_data"]["multistart"]
    assert ms["seed_source"] == "generated" and len(ms["seeds_used"]) == 3
    rec = build_run_record("nmr", {}, out)
    rows = [r for r in rec.diagnostics if r["check"] == "Multi-start seeds"]
    assert len(rows) == 1 and "(generated; recorded, reused on replay)" in rows[0]["details"]
    assert ", ".join(str(x) for x in ms["seeds_used"]) in rows[0]["details"]
