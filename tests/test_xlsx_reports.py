"""XLSX results reports: universal identifiers, Model sheet, export modes, reproducibility
and integrity of the visible experimental data.

* identifiers C1.., Sp1.., Rxn1.. (presentation layer only): two and three components,
  custom and missing names, negative and non-integer coefficients, non-consecutive species
  subsets, kinetic mechanisms, NMR signals kept exactly with their parent component;
* the two export modes ("Required data only", "All source worksheets") on one NMR run and
  one spectroscopy run with extra, unused worksheets in the source workbook; acid-base and
  kinetics (inline data) record the mode and stay reproducible;
* reproducibility: project read back, hashes, materialized inputs (only the required
  worksheets), recompute without the original file;
* integrity, on one small workbook: changed cell, deleted sheet, added row and column,
  cosmetic-only change, an older project, GUI changes after the fit, a changed source file.

Small data only (seconds per test). No bootstrap, Monte Carlo or benchmark.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hmfit_core.reporting import project as P  # noqa: E402
from hmfit_core.reporting.identity import build_identity, composition_text  # noqa: E402
from hmfit_core.reporting.run_record import RunRecord  # noqa: E402


def _record(module="nmr", config=None, parameters=None, result=None):
    rec = RunRecord(module=module, run_id="TEST-1", status="completed", created_at="2026-12-17T00:00:00")
    rec.config = config or {}
    rec.parameters = parameters or []
    rec.result = result
    return rec


def _p(pid, **kw):
    row = {"id": pid, "name": pid, "status": "Free", "derived": False, "value": 1.0, "se": 0.1}
    row.update(kw)
    return row


# ---------------------------------------------------------------------- identifiers
def test_two_components_three_species_ids_and_equilibrium():
    rec = _record(config={"modelo": [[1, 0], [0, 1], [1, 1]], "column_names": ["R", "G"], "model_settings": "Free",
                          "signal_data": [{"col_name": "NH-2", "parent": "R"}, {"col_name": "NH-1", "parent": "R"},
                                          {"col_name": "Me", "parent": "G"}]},
                  parameters=[_p("K1")])
    ident = build_identity(rec)
    assert [c["id"] for c in ident.components] == ["C1", "C2"]
    assert [c["name"] for c in ident.components] == ["R", "G"]
    assert [s["id"] for s in ident.species] == ["Sp1", "Sp2", "Sp3"]
    assert [s["coeffs"] for s in ident.species] == [[1, 0], [0, 1], [1, 1]]
    assert ident.species[2]["composition"] == "C1 + C2" and ident.species[2]["name"] == ""   # no invented formula
    assert ident.parameters["K1"] == {"species": "Sp3", "equilibrium": "C1 + C2 ⇌ Sp3", "type": "log10 β",
                                      "equilibrium_note": ""}
    assert [(s["name"], s["parent_id"], s["parent_name"]) for s in ident.signals] == [
        ("NH-2", "C1", "R"), ("NH-1", "C1", "R"), ("Me", "C2", "G")]


def test_three_components_negative_noninteger_and_stepwise():
    modelo = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 2, 0], [1, 0, -1], [0.5, 1, 1]]
    rec = _record(config={"modelo": modelo, "column_names": ["M", "L", "H"], "model_settings": "Step by step"},
                  parameters=[_p("K1"), _p("K2"), _p("K3"), _p("K4")])
    ident = build_identity(rec)
    assert [c["id"] for c in ident.components] == ["C1", "C2", "C3"]
    assert [s["id"] for s in ident.species] == [f"Sp{i}" for i in range(1, 8)]
    assert ident.species[5]["coeffs"] == [1, 0, -1] and ident.species[5]["composition"] == "C1 - C3"
    assert ident.species[6]["composition"] == "0.5 C1 + C2 + C3"
    assert ident.parameters["K1"]["species"] == "Sp4" and ident.parameters["K1"]["equilibrium"] == "C1 + C2 ⇌ Sp4"
    assert ident.parameters["K2"]["equilibrium"] == "Sp4 + C2 ⇌ Sp5"            # stepwise, unambiguous
    assert ident.parameters["K3"]["equilibrium"] == ""                         # negative coefficient: not written
    assert ident.parameters["K4"]["species"] == "Sp7"
    assert composition_text([2, 0, 1], ["C1", "C2", "C3"]) == "2 C1 + C3"


def test_unnamed_components_and_mismatched_constant_count_are_not_guessed():
    rec = _record(config={"modelo": [[1, 0], [0, 1], [1, 1], [1, 2]]}, parameters=[_p("K1")])
    ident = build_identity(rec)
    assert [c["name"] for c in ident.components] == ["", ""]
    assert ident.parameters == {}                                             # 1 constant, 2 complexes: not inferred
    assert any("not inferred" in n for n in ident.notes)


def test_non_consecutive_subset_keeps_its_species_ids(tmp_path):
    from hmfit_core.exports import write_results_xlsx
    import openpyxl

    co = np.arange(15, dtype=float).reshape(3, 5) + 1.0
    sel = co[:, [1, 3, 4]]
    out = tmp_path / "legacy.xlsx"
    write_results_xlsx(out, export_data={"C": sel, "Co": co, "C_T": co[:, :2], "non_abs_species": [0, 2],
                                         "k": [2.0], "percK": [5.0], "k_ini": [1.5]})
    wb = openpyxl.load_workbook(out, read_only=True)
    head = lambda name: [c for c in next(wb[name].iter_rows(min_row=2, max_row=2, values_only=True)) if c]  # noqa: E731
    assert head("Selected_species") == ["Point", "Sp2", "Sp4", "Sp5"]
    assert head("All_species") == ["Point", "Sp1", "Sp2", "Sp3", "Sp4", "Sp5"]
    assert head("Tot_con_comp") == ["Point", "C1", "C2"]
    first = list(wb["Selected_species"].iter_rows(min_row=3, max_row=3, values_only=True))[0]
    assert first[0] == 1                                                        # points numbered from 1
    k = head("K_calculated")
    assert k[0] == "Parameter ID" and "log10" in k[1] and k[2] == "Relative SE of linear constant (%)"
    assert "Error (%)" not in k and "Constants" not in k
    assert "log10" in head("Init_guess_K")[1]


def test_kinetic_mechanism_species_and_reactions():
    text = "species: A, B, C, D\nA + B <-> C ; k1, km1\n2 C -> D ; k2\n"
    rec = _record(module="kinetics", config={"mechanism_text": text},
                  parameters=[_p("k1"), _p("km1"), _p("k2")])
    ident = build_identity(rec)
    assert ident.components == []                                               # no artificial components
    assert [(s["id"], s["name"]) for s in ident.species] == [("Sp1", "A"), ("Sp2", "B"), ("Sp3", "C"), ("Sp4", "D")]
    rx = {r["id"]: r for r in ident.reactions}
    assert list(rx) == ["Rxn1", "Rxn2", "Rxn3"]
    assert rx["Rxn1"]["equation"] == "Sp1 + Sp2 → Sp3" and rx["Rxn2"]["equation"] == "Sp3 → Sp1 + Sp2"
    assert rx["Rxn3"]["net"] == [0, 0, -2, 1] and rx["Rxn3"]["orders"] == {"Sp3": 2.0}
    assert rx["Rxn3"]["rate_law"] == "r = k2 · [Sp3]^2"
    assert ident.parameters["km1"]["reaction"] == "Rxn2"


# ---------------------------------------------------------------------- dependency resolution
def test_required_sheets_from_configuration_not_names():
    cfg = {"file_path": P.EMBED_TOKEN + "a.xlsx", "conc_sheet": "C_X", "nmr_sheet": "D_X",
           "titrations": [{"source_path": P.EMBED_TOKEN + "b.xlsx", "sheet_name": "T1"},
                          {"source_path": P.EMBED_TOKEN + "b.xlsx", "sheet_name": "T2"},
                          {"source_path": P.EMBED_TOKEN + "c.csv"}]}
    req = P.required_sheets(cfg)
    assert req == {"a.xlsx": ["C_X", "D_X"], "b.xlsx": ["T1", "T2"], "c.csv": None}
    inputs = {"files": [
        {"name": "a.xlsx", "kind": "xlsx", "sheet_order": ["N", "C_X", "D_X", "Z"],
         "sheets": [{"name": n, "cells": [[n]]} for n in ("N", "C_X", "D_X", "Z")], "sha256_embedded": "x"},
        {"name": "c.csv", "kind": "text", "text": "1,2"}], "missing": []}
    sub, policy = P.filter_inputs(cfg, inputs, "required")
    assert [s["name"] for s in sub["files"][0]["sheets"]] == ["C_X", "D_X"]
    assert sub["files"][0]["sheet_order"] == ["N", "C_X", "D_X", "Z"] and sub["files"][0]["subset"] is True
    assert policy[0]["excluded"] == ["N", "Z"] and sub["files"][1]["text"] == "1,2"
    full, _ = P.filter_inputs(cfg, inputs, "all")
    assert len(full["files"][0]["sheets"]) == 4
    # a sheet named by the configuration but absent: conservative, everything kept
    cfg2 = dict(cfg, nmr_sheet="MISSING")
    sub2, pol2 = P.filter_inputs(cfg2, inputs, "required")
    assert len(sub2["files"][0]["sheets"]) == 4 and not pol2[0]["determined"]
    ch = P.export_choices(cfg, inputs)
    assert ch["differs"] and ch["n_required"] == 2 and ch["total"] == 4


# ---------------------------------------------------------------------- one NMR run, both modes
from test_results_workspace import (  # noqa: E402,F401  (fixtures shared with the workspace tests)
    _fresh_layout_preferences, _no_modal_dialogs, _repro_folder, _wait, qapp)


def _nmr_source(path: Path):
    """Literature case B (Roelens 2009) as a workbook with unused extra worksheets."""
    import openpyxl
    from validation import literature_benchmark as lb

    case = lb.load_case("r09a-r1-11-3n")
    conc, shifts = lb.numeric_table(case)
    wb = openpyxl.Workbook()
    wb.active.title = "Notes"
    wb["Notes"].append(["free text", "not data"])
    c = wb.create_sheet("C_RG")
    c.append(["R", "G"])
    for row in conc:
        c.append([float(v) for v in row])
    d = wb.create_sheet("D_RG")
    d.append(["NH-2", "NH-1", "Me"])
    for row in shifts:
        d.append([None if not np.isfinite(v) else float(v) for v in row])
    wb.create_sheet("Other").append([1, 2, 3])
    wb.save(path)
    M, S = lb.model_matrices(case)
    k0 = [float(case["reference"]["log_beta"]["RG"]["log_beta"]) + lb.START_OFFSET]
    return {"file_path": str(path), "nmr_sheet": "D_RG", "conc_sheet": "C_RG", "column_names": ["R", "G"],
            "signal_names": ["NH-2", "NH-1", "Me"],
            "signal_data": [{"col_name": "NH-2", "parent": "R"}, {"col_name": "NH-1", "parent": "R"},
                            {"col_name": "Me", "parent": "G"}],
            "receptor_label": "R", "guest_label": "G", "modelo": M, "non_abs_species": [],
            "algorithm": "Newton-Raphson", "model_settings": "Free", "optimizer": "powell", "initial_k": k0,
            "bounds": [{"min": None, "max": None}], "fixed_mask": [False], "k_fixed": [False],
            "show_stability_diagnostics": False, "multi_start_runs": 1, "multi_start_parallel": False,
            "multi_start_max_workers": None, "equation_text": "", "stoichiometry_map": S, "weights_mode": "unit"}


def _save(tab, path, monkeypatch, slot, mode="required"):
    from PySide6.QtWidgets import QFileDialog

    seen = {}

    def fake(parent, title, default, filters):
        f = filters.split(";;")
        seen["filters"] = f
        return str(path), (f[1] if mode == "all" else f[0])

    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(fake))
    slot()
    assert Path(path).is_file()
    return seen["filters"]


def _sheets(path):
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True)
    try:
        return list(wb.sheetnames)
    finally:
        wb.close()


def _assert_consolidated(path):
    """Consolidated historical sheets are gone (not hidden), no sheet is empty, every link of
    the Summary index resolves and the index lists every sheet."""
    import openpyxl

    from hmfit_core.reporting.xlsx_report import CONSOLIDATED_SHEETS

    wb = openpyxl.load_workbook(path)
    try:
        names = wb.sheetnames
        assert not set(CONSOLIDATED_SHEETS) & set(names)
        assert all(wb[n].sheet_state == "visible" for n in names if n != "HMFit_Project")
        empty = [n for n in names if not any(v is not None for row in wb[n].iter_rows(values_only=True) for v in row)]
        assert not empty, empty
        links = [c.hyperlink.location or c.hyperlink.target for row in wb["Summary"].iter_rows() for c in row
                 if c.hyperlink is not None]
        targets = {l.split("!")[0].strip("#'") for l in links}
        assert targets <= set(names) and set(names) - {"Summary"} <= targets
    finally:
        wb.close()
    return names


def _rows(path, sheet):
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        return [list(r) for r in wb[sheet].iter_rows(values_only=True)]
    finally:
        wb.close()


@pytest.fixture
def nmr_run(qapp, tmp_path, monkeypatch):
    from hmfit_gui_qt.tabs.nmr_tab import NMRTab

    src = tmp_path / "Roelens_like.xlsx"
    cfg = _nmr_source(src)
    tab = NMRTab()
    tab.load_config(cfg)
    tab._on_process_clicked()
    _wait(tab, qapp)
    rec = tab.diagnostics.current_record
    assert rec is not None and rec.ok
    req, full = tmp_path / "required.xlsx", tmp_path / "all.xlsx"
    filters = _save(tab, req, monkeypatch, tab._on_save_results_clicked)
    _save(tab, full, monkeypatch, tab._on_save_results_clicked, mode="all")
    yield {"tab": tab, "rec": rec, "src": src, "cfg": cfg, "required": req, "all": full, "filters": filters}
    tab.close()


def test_nmr_report_both_modes_and_reproducibility(nmr_run, tmp_path):
    rec, req, full = nmr_run["rec"], nmr_run["required"], nmr_run["all"]
    # Save results offers the two modes, required first, with counts and sheet names
    assert nmr_run["filters"][0].startswith("Excel, required data only (recommended): 2 of 4 source worksheets")
    assert "C_RG, D_RG" in nmr_run["filters"][0] and nmr_run["filters"][1].startswith("Excel, all source worksheets: 4 of 4")
    names = _sheets(req)
    assert names[:9] == ["Summary", "Parameters", "Statistics", "Model", "Uncertainty", "Diagnostics", "Optimization",
                         "Run_Info", "Exp_C_RG"] and names[9] == "Exp_D_RG" and names[-1] == "HMFit_Project"
    assert "Exp_Notes" not in names and "Exp_Other" not in names and "Legacy_Model" not in names
    assert {"Exp_Notes", "Exp_Other", "Exp_C_RG", "Exp_D_RG"} <= set(_sheets(full))
    # regression control (literature case B): values of the run, presented, not recomputed
    k1 = next(p for p in rec.parameters if p["id"] == "K1")
    assert k1["value"] == pytest.approx(2.3781428144, abs=2e-4)
    assert k1["se"] == pytest.approx(0.1179, abs=2e-4) and k1["rel_se_pct"] == pytest.approx(27.14, abs=0.05)
    assert rec.n_observations == 58
    par = _rows(req, "Parameters")
    head = par[0]
    row = dict(zip(head, par[1]))
    assert row["Parameter ID"] == "K1" and row["Species ID"] == "Sp3" and row["Scale of refined value"] == "log10 β"
    assert row["Linear value"] == pytest.approx(238.86, abs=0.05)
    # Model sheet: matrix, signals with their parents, nothing numeric-indexed
    model = _rows(req, "Model")
    flat = [[c for c in r if c is not None] for r in model]
    i = flat.index(["Species ID", "C1", "C2"])
    assert flat[i + 1:i + 4] == [["Sp1", 1, 0], ["Sp2", 0, 1], ["Sp3", 1, 1]]
    j = flat.index(["Signal", "Parent component ID", "Parent component name", "Contributing species (coefficient)"])
    # from the run's snapshot: explicit parent and the effective map (species that contain the parent)
    assert flat[j + 1:j + 4] == [["NH-2", "C1", "R", "Sp1, Sp3"], ["NH-1", "C1", "R", "Sp1, Sp3"],
                                 ["Me", "C2", "G", "Sp2, Sp3"]]
    assert ["C1", "R"] in flat and ["C2", "G"] in flat
    # statistics headers and scales
    kcal = _rows(req, "K_calculated")[1]
    assert kcal[:3] == ["Parameter ID", "Refined value (log10 β)", "Relative SE of linear constant (%)"]
    assert "Error (%)" not in str(_rows(req, "K_calculated"))
    stats = _rows(req, "Statistics")
    assert "0" not in [str(c) for c in stats[0]] and stats[0][-1] == "Core name"
    core = {r[-1]: r for r in stats[1:] if r and r[-1]}           # every core statistic kept, by its core name
    assert {"RMS", "Error absoluto medio", "LOF", "covfit", "objective_evaluations", "weight NH-2"} <= set(core)
    shifts = _rows(req, "Chemical_Shifts")
    assert shifts[1][:4] == ["Point", "NH-2", "NH-1", "Me"] and shifts[2][1] is None   # missing stays missing
    # Summary index: every hyperlink points to a sheet of the workbook
    import openpyxl

    wb = openpyxl.load_workbook(req)
    links = [c.hyperlink.location or c.hyperlink.target for row in wb["Summary"].iter_rows() for c in row
             if c.hyperlink is not None]
    wb.close()
    assert links and all(l.split("!")[0].strip("#'") in names for l in links)
    _assert_consolidated(req)
    _assert_consolidated(full)
    # Scientific_status / Optimization_validation: every field in the Diagnostics core record
    from hmfit_core.optimization.validation import validation_rows
    from hmfit_core.utils.scientific_status import status_rows

    diag = [r for r in _rows(req, "Diagnostics") if r and r[0] in ("Scientific status", "Optimization validation")]
    got = {(r[0], r[1]) for r in diag}
    ed = rec.result["export_data"]
    want = {("Scientific status", str(k)) for k, _v in status_rows(ed["scientific_status"])}
    want |= {("Optimization validation", str(k)) for k, _v in validation_rows(ed["optimization_validation"])}
    assert want == got
    assert ["Optimization validation", "validation_status", ed["optimization_validation"]["validation_status"]] \
        in [list(r[:3]) for r in diag]
    # the embedded project: 2 worksheets, identity of the original file kept
    payload = P.read_project_sheet(req)
    f = payload["inputs"]["files"][0]
    assert [s["name"] for s in f["sheets"]] == ["C_RG", "D_RG"]
    assert f["sheet_order"] == ["Notes", "C_RG", "D_RG", "Other"] and f["sha256_source"] == P.sha256_file(nmr_run["src"])
    assert f["sha256_embedded"] != f["sha256_embedded_all_sheets"]
    assert payload["export"]["mode"] == "required"
    assert P.compare_visible_inputs(req, payload) == []
    full_payload = P.read_project_sheet(full)
    assert len(full_payload["inputs"]["files"][0]["sheets"]) == 4 and full_payload["export"]["mode"] == "all"
    assert full_payload["inputs"]["files"][0]["sha256_source"] == f["sha256_source"]
    info = {r[1]: r[2] for r in _rows(req, "Run_Info")[1:] if r and r[1]}
    assert info["SHA-256 of the configuration"] == payload["integrity"]["config"]
    assert info["SHA-256 of the stored results"] == payload["integrity"]["stored_results"]
    assert info["Roelens_like.xlsx: worksheets used by the calculation"] == "C_RG, D_RG"
    assert not any("/" in str(v) and str(nmr_run["src"].parent) in str(v) for v in info.values())  # no private paths
    # rebuild without the original file: only the required worksheets are materialized
    mat = P.materialize_inputs(payload["config"], payload["inputs"], tmp_path / "rebuilt")
    assert _sheets(mat["file_path"]) == ["C_RG", "D_RG"]
    assert mat["conc_sheet"] == "C_RG" and mat["nmr_sheet"] == "D_RG"


def test_nmr_required_report_recomputes_without_source(nmr_run, qapp):
    from hmfit_gui_qt.tabs.nmr_tab import NMRTab

    nmr_run["src"].unlink()
    other = NMRTab()
    try:
        assert other._open_results_file(str(nmr_run["required"]), quiet=True) is True
        other._on_process_clicked()
        _wait(other, qapp)
        again = other.diagnostics.current_record
        assert again.ok and again.extra.get("recomputed_from") == nmr_run["rec"].run_id
        assert again.parameters[0]["value"] == pytest.approx(nmr_run["rec"].parameters[0]["value"], abs=1e-6)
    finally:
        other.close()


def test_report_is_the_run_snapshot_not_the_gui_state(nmr_run, tmp_path, monkeypatch):
    tab, rec = nmr_run["tab"], nmr_run["rec"]
    import dataclasses

    state = tab.model_opt_plots.collect_state()               # GUI edited after the fit
    tab.model_opt_plots.apply_state(dataclasses.replace(state, initial_k=[5.0]))
    assert tab._collect_config()["initial_k"] == [5.0]
    import openpyxl

    wb = openpyxl.load_workbook(nmr_run["src"])               # source file edited after the fit
    wb["C_RG"]["A3"] = 0.5
    wb.save(nmr_run["src"])
    out = tmp_path / "after_edits.xlsx"
    _save(tab, out, monkeypatch, tab._on_save_results_clicked)
    payload = P.read_project_sheet(out)
    assert payload["config"]["initial_k"] == pytest.approx(nmr_run["cfg"]["initial_k"])
    assert payload["stored_results"]["run_id"] == rec.run_id
    cells = payload["inputs"]["files"][0]["sheets"][0]["cells"]
    assert cells[2][0] != 0.5                                  # embedded data = snapshot at run start
    info = [r[2] for r in _rows(out, "Run_Info") if r and r[1] == "Source check"]
    assert info and "CHANGED on disk since the run" in info[0]


# ---------------------------------------------------------------------- integrity
def test_compare_visible_inputs_detects_structure_and_ignores_cosmetics(nmr_run, tmp_path):
    import shutil

    import openpyxl
    from openpyxl.styles import Font, PatternFill

    base = nmr_run["required"]
    payload = P.read_project_sheet(base)

    def variant(name, edit):
        path = tmp_path / f"{name}.xlsx"
        shutil.copy(base, path)
        wb = openpyxl.load_workbook(path)
        edit(wb)
        wb.save(path)
        return P.compare_visible_inputs(path, payload)

    assert any("cell row 3, column 1" in m for m in variant("cell", lambda wb: wb["Exp_C_RG"].cell(3, 1, 9.9)))
    assert any("header" in m for m in variant("header", lambda wb: wb["Exp_D_RG"].cell(1, 2, "NH-X")))
    assert variant("deleted", lambda wb: wb.remove(wb["Exp_C_RG"])) == ["Exp_C_RG: the experimental-data sheet was deleted"]
    assert any("row(s) added" in m for m in variant("row", lambda wb: wb["Exp_C_RG"].append([1.0, 2.0])))
    assert any("column(s) added" in m for m in variant("col", lambda wb: wb["Exp_C_RG"].cell(2, 3, 7.0)))
    assert any("row(s) removed" in m for m in variant("rowdel", lambda wb: wb["Exp_C_RG"].delete_rows(21)))

    def cosmetic(wb):
        ws = wb["Exp_D_RG"]
        ws.column_dimensions["A"].width = 40
        ws["A1"].font = Font(bold=True, color="FF0000")
        ws["B2"].fill = PatternFill("solid", fgColor="FFFF00")
        ws.cell(40, 8).fill = PatternFill("solid", fgColor="00FF00")   # formatted but empty cell
        ws.cell(41, 1, "   ")                                         # blank text
        ws["C3"] = int(ws["C3"].value) if float(ws["C3"].value).is_integer() else ws["C3"].value
    assert variant("cosmetic", cosmetic) == []


def test_older_project_without_export_information_is_read(tmp_path):
    """A project written before export modes (no 'export', no subset fields) is still valid."""
    from openpyxl import Workbook

    src = tmp_path / "data.xlsx"
    wb = Workbook()
    wb.active.title = "Spectra"
    wb.active.append([1.0, 2.0])
    wb.save(src)
    cfg, inputs = P.embed_inputs({"file_path": str(src), "spectra_sheet": "Spectra"})
    for f in inputs["files"]:
        f.pop("sheet_order", None)
    rec = _record(module="spectroscopy", config={})
    payload = P.build_payload(rec, cfg, inputs)               # no export= argument (older writer)
    assert "export" not in payload
    out = Workbook()
    P.write_project_sheet(out, payload)
    path = tmp_path / "old_project.xlsx"
    out.save(path)
    got = P.read_project_sheet(path)
    assert got["inputs"]["files"][0]["sheets"][0]["name"] == "Spectra"
    sub, policy = P.filter_inputs(got["config"], got["inputs"], "required")
    assert policy[0]["determined"] and [s["name"] for s in sub["files"][0]["sheets"]] == ["Spectra"]


# ---------------------------------------------------------------------- other modules
def test_spectroscopy_report_both_modes(qapp, tmp_path, monkeypatch):
    import openpyxl
    from test_spectro_golden_regression import _base_config, _build_dataset

    from hmfit_gui_qt.tabs.spectroscopy_tab import SpectroscopyTab

    data = tmp_path / "uvvis.xlsx"
    _build_dataset(data, seed=1)
    wb = openpyxl.load_workbook(data)
    wb.create_sheet("Unused").append(["x", 1])
    wb.save(data)
    cfg = _base_config(data)
    cfg.update(render_graphs=False)
    tab = SpectroscopyTab()
    try:
        tab.load_config(cfg)
        tab._on_process_clicked()
        _wait(tab, qapp)
        assert tab.diagnostics.current_record.ok
        req, full = tmp_path / "req.xlsx", tmp_path / "all.xlsx"
        _save(tab, req, monkeypatch, tab._on_save_results_clicked)
        _save(tab, full, monkeypatch, tab._on_save_results_clicked, mode="all")
    finally:
        tab.close()
    assert "Exp_Unused" not in _sheets(req) and "Exp_Unused" in _sheets(full)
    assert {"Exp_Spectra", "Exp_Conc"} <= set(_sheets(req))
    assert [s["name"] for s in P.read_project_sheet(req)["inputs"]["files"][0]["sheets"]] == ["Spectra", "Conc"]
    flat = [[c for c in r if c is not None] for r in _rows(req, "Model")]
    assert ["Species ID", "C1", "C2"] in flat
    assert _rows(req, "Selected_species")[1][0] == "Point"
    assert "Legacy_Model" not in _sheets(req)
    _assert_consolidated(req)
    _assert_consolidated(full)


def test_acid_base_and_kinetics_inline_data_record_the_mode(qapp, tmp_path, monkeypatch):
    from test_acid_base_workspace import _load, _synthetic

    from hmfit_gui_qt.tabs.acid_base_workspace import AcidBaseWorkspace

    vols, ph = _synthetic()
    ab = AcidBaseWorkspace()
    try:
        _load(ab, tmp_path, vols, ph)
        ab._on_process()
        _wait(ab, qapp)
        out = tmp_path / "ab.xlsx"
        filters = _save(ab, out, monkeypatch, ab._on_save_results)
    finally:
        ab.close()
    assert filters == ["Excel (*.xlsx)"]                     # nothing to choose: data are inline
    payload = P.read_project_sheet(out)
    assert payload["export"]["mode"] == "required" and payload["reproducible"]
    names = _sheets(out)
    assert names.index("Model") == 3 and names[-1] == "HMFit_Project"
    par = _rows(out, "Parameters")
    rows = [dict(zip(par[0], r)) for r in par[1:] if r and r[0] and any(c is not None for c in r[1:])]
    pka = [r for r in rows if str(r["Parameter ID"]).startswith("pKa")]
    assert pka and all(r["Scale of refined value"] == "pKa" for r in pka)
    beta = [r for r in rows if str(r["Parameter ID"]).startswith("log_beta")]
    assert beta and all(r["Status"] == "Derived" and r["SE (refined scale)"] is None for r in beta)
    _assert_consolidated(out)
    # chemical names kept, mapped to Sp IDs from the model structure (protonation number)
    flat = [[c for c in r if c is not None] for r in _rows(out, "Model")]
    i = flat.index(["Species ID", "Chemical name", "Component", "Protonation number", "Charge",
                    "Associated parameters"])
    species = []
    for r in flat[i + 1:]:
        if not r or not str(r[0]).startswith("Sp"):
            break
        species.append(r)
    assert [r[0] for r in species] == [f"Sp{k}" for k in range(1, len(species) + 1)] and len(species) >= 2
    assert [r[3] for r in species] == list(range(len(species)))              # engine order: H0, H1, ...
    names = [r[1] for r in species]
    head = [c for c in _rows(out, "Species_vs_pH")[1] if c is not None]
    assert head[1:] == [f"Sp{k} ({n})" for k, n in enumerate(names, start=1)]
    # every pKa is linked to its acid species and keeps the chemical equilibrium
    for r in pka:
        sid = r["Species ID"]
        assert sid and f"[{sid} ⇌ " in r["Equilibrium / reaction"] and "⇌" in r["Equilibrium / reaction"].split("[")[0]
    # the core's numbering of the relabelled pKa is kept (old Constants sheet: core_parameter)
    assert sorted(r["Core name"] for r in pka) == sorted(f"pKa{k}" for k in range(1, len(pka) + 1))


def test_kinetics_report_model_sheet(qapp, tmp_path, monkeypatch):
    from test_kinetics_workflow_gui import MECH, _dataset, _run1_csv

    from hmfit_gui_qt.tabs.kinetics_tab import KineticsTab

    p1 = tmp_path / "run1.csv"
    _run1_csv(p1)
    kt = KineticsTab()
    try:
        kt.model_opt_plots.set_mechanism_text(MECH)
        kt._on_validate_mechanism()
        kt._add_datasets([_dataset(p1, y0={"A": 1e-3, "B": 0.0, "C": 0.0})])
        kt._on_process_clicked()
        _wait(kt, qapp)
        out = tmp_path / "kin.xlsx"
        _save(kt, out, monkeypatch, kt._on_save_results_clicked)
    finally:
        kt.close()
    names = _sheets(out)
    assert "Legacy_Model" in names and names.index("Model") == 3
    flat = [[c for c in r if c is not None] for r in _rows(out, "Model")]
    assert ["Reaction ID", "Sp1", "Sp2", "Sp3"] in flat
    assert ["Rxn1", -1, 1, 0] in flat and ["Rxn2", 0, -1, 1] in flat
    assert not any(r and r[0] == "Component ID" for r in flat)
    par = _rows(out, "Parameters")
    rows = [dict(zip(par[0], r)) for r in par[1:] if r and r[0] and any(c is not None for c in r[1:])]
    assert [r["Reaction ID"] for r in rows] == ["Rxn1", "Rxn2"]
    assert rows[0]["Equilibrium / reaction"] == "Sp1 → Sp2"
    assert P.read_project_sheet(out)["export"]["mode"] == "required"
    _assert_consolidated(out)
    text = " ".join(str(c) for r in _rows(out, "Model") for c in r if c is not None)
    assert "elementary" in text and "not an experimental demonstration" in text


# ---------------------------------------------------------------------- acid-base identity
def _ab_record(export_data, constants=()):
    params = [_p(c["id"], reaction=c.get("reaction", ""), parameterization=c.get("type", "")) for c in constants]
    return _record(module="acid_base", parameters=params, result={"export_data": export_data})


def test_acid_base_species_with_ph_like_names_are_kept():
    """Regression: a prefix filter on "ph" dropped PhOH, PhO-, PhNH2 from the species."""
    dist = {"pH": [1.0, 2.0], "PhO-": [0.1, 0.2], "PhOH": [0.9, 0.8], "PhNH2": [0.0, 0.0], "volume_mL": [0, 1]}
    ident = build_identity(_ab_record({"species_vs_pH": dist}))                     # older result: columns only
    assert [(s["id"], s["name"]) for s in ident.species] == [("Sp1", "PhO-"), ("Sp2", "PhOH"), ("Sp3", "PhNH2")]
    assert any("protonation numbers are not stated" in n for n in ident.notes)


def test_acid_base_species_from_the_model_structure_and_links():
    table = [{"component": "PhOH", "name": "PhO⁻", "charge": -1, "protons": 0},
             {"component": "PhOH", "name": "PhOH", "charge": 0, "protons": 1}]
    rec = _ab_record({"species_table": table, "species_vs_pH": {"pH": [7.0], "PhO⁻": [0.5], "PhOH": [0.5]}},
                     [{"id": "pKa₁", "reaction": "PhOH ⇌ PhO⁻ + H⁺", "type": "pKa"}, {"id": "log_beta1"}])
    ident = build_identity(rec)
    assert [(s["id"], s["name"], s["protons"], s["charge"]) for s in ident.species] == [
        ("Sp1", "PhO⁻", 0, -1), ("Sp2", "PhOH", 1, 0)]
    assert ident.parameters["pKa₁"]["species"] == "Sp2"
    assert ident.parameters["pKa₁"]["equilibrium"] == "PhOH ⇌ PhO⁻ + H⁺ [Sp2 ⇌ Sp1 + H⁺]"
    assert ident.parameters["log_beta1"]["equilibrium"] == "PhO⁻ + H⁺ ⇌ PhOH [Sp1 + H⁺ ⇌ Sp2]"
    assert ident.species[1]["parameter"] == "pKa₁, log_beta1"


def test_acid_base_ambiguous_names_are_not_linked():
    table = [{"component": "A", "name": "L", "charge": 0, "protons": 0},
             {"component": "A", "name": "HL", "charge": 1, "protons": 1},
             {"component": "B", "name": "L", "charge": 0, "protons": 0},
             {"component": "B", "name": "HL", "charge": 1, "protons": 1}]
    rec = _ab_record({"species_table": table}, [{"id": "pKa1", "reaction": "HL ⇌ L + H⁺"}, {"id": "log_beta1"}])
    ident = build_identity(rec)
    assert [s["id"] for s in ident.species] == ["Sp1", "Sp2", "Sp3", "Sp4"]       # no renumbering, no merging
    assert "species" not in ident.parameters["pKa1"] and "species" not in ident.parameters["log_beta1"]


# ---------------------------------------------------------------------- kinetics fidelity
def test_kinetics_mass_action_elementary_assumption_and_shared_constant():
    text = "species: A, B, C, D\nA + B <-> C ; k1, km1\nA -> D ; k3\nB -> D ; k3\n"
    ident = build_identity(_record(module="kinetics", config={"mechanism_text": text},
                                   parameters=[_p("k1"), _p("km1"), _p("k3")]))
    assert "elementary" in ident.convention and "not an experimental demonstration" in ident.convention_text
    rx = {r["id"]: r for r in ident.reactions}
    assert rx["Rxn1"]["rate_law"] == "r = k1 · [Sp1] · [Sp2]"                   # forward
    assert rx["Rxn2"]["rate_law"] == "r = km1 · [Sp3]"                          # reverse, its own constant
    assert rx["Rxn1"]["net"] == [-1, -1, 1, 0] and rx["Rxn2"]["net"] == [1, 1, -1, 0]   # signs: products +
    assert ident.parameters["k1"]["reaction"] == "Rxn1" and ident.parameters["km1"]["reaction"] == "Rxn2"
    assert ident.parameters["k3"]["reaction"] == "Rxn3, Rxn4"                    # shared, both listed
