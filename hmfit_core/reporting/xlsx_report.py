# SPDX-License-Identifier: GPL-3.0-or-later
"""Results workbook: a readable scientific report *and* a reproducible HM Fit project.

Layout (sheets that do not apply to a technique are omitted):

* ``Summary``         - first sheet, printable: run, data, model, outcome, warnings, main
                        parameters, global statistics, reproducibility and an index of sheets;
* ``Parameters``      - one row per parameter, numeric columns (machine readable);
* ``Statistics``      - global statistics with units (weighted/unweighted distinguished);
* ``Diagnostics``     - Check | Status | Details by section (Passed / Warning / Failed /
                        Not assessed / Not applicable);
* ``Uncertainty``     - the uncertainty analysis attached to this run, or "Not performed";
* ``Covariance`` / ``Correlation`` - when available;
* ``Optimization``    - optimizer and solver settings of the run;
* ``Run_Info``        - identifiers, versions, input files and their SHA-256;
* ``Exp_<sheet>``     - visible copies of the experimental input (as read at run time);
* technique sheets    - the historical sheets of each module, unchanged (those whose name
                        is now used by a general sheet are renamed, see ``LEGACY_RENAMES``);
* ``HMFit_Project``   - the reproducible project (see ``project``).

Numbers are written as numbers (never "2.3781 ± 0.1179" strings), at full float64
precision; the display format only rounds what is shown. Scientific matrices never use
merged cells.
"""
from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any, Callable

from .formatting import as_float, format_number
from .run_record import DIAGNOSTIC_SECTIONS, RunRecord

ACCENT = "2A62A8"
HEADER_FILL = "E6EFF9"
ALT_FILL = "F5F7FA"
TEXT = "1F2937"
MUTED = "5A6371"
STATUS_FILLS = {"Passed": "E3F1E7", "Warning": "FFF3D6", "Failed": "F9E0E0", "Not assessed": "EEEEEE",
                "Not applicable": "F7F8FA"}

# Historical sheet names now used by the general sheets.
LEGACY_RENAMES = {"Summary": "Legacy_Summary", "Parameters": "Legacy_Parameters",
                  "Statistics": "Legacy_Statistics", "Diagnostics": "Legacy_Diagnostics"}

SHEET_DESCRIPTIONS = {
    "Summary": "This page: run, model, outcome, main results and the index of sheets.",
    "Parameters": "Every parameter: initial value, bounds, fixed/free, final value, SE, CI, status.",
    "Statistics": "Global fit statistics with units (weighted and unweighted kept apart).",
    "Diagnostics": "Scientific and numerical checks: Check | Status | Details.",
    "Uncertainty": "Uncertainty analysis of this run (method, settings, seeds, replicates).",
    "Covariance": "Covariance matrix of the fitted parameters.",
    "Correlation": "Correlation matrix of the fitted parameters.",
    "Optimization": "Optimizer, solver and preprocessing settings of the run.",
    "Run_Info": "Run identifier, software versions, input files and SHA-256 checksums.",
    "Model": "Chemical model / stoichiometry / mechanism.",
    "HMFit_Project": "Internal: everything needed to repeat the calculation (do not edit).",
    "Constants": "Fitted constants as returned by the core (historical sheet).",
    "Report": "Text report of the core (historical sheet).",
    "Legacy_Statistics": "Statistics as written by earlier HM Fit versions.",
    "Legacy_Summary": "Kinetics summary as written by earlier HM Fit versions.",
    "Legacy_Parameters": "Parameter sheet as written by earlier HM Fit versions.",
    "Legacy_Diagnostics": "Diagnostics as written by earlier HM Fit versions.",
    "Scientific_status": "Independent scientific status (historical sheet).",
    "Optimization_validation": "Optimization validation fields (historical sheet).",
    "Inner_Optimality": "Spectral inner subproblem optimality (historical sheet).",
    "Selected_species": "Concentrations of the observed (absorbing) species (M).",
    "All_species": "Concentrations of all species (M).",
    "Tot_con_comp": "Total (analytical) concentrations of the components (M).",
    "Molar_Absortivities": "Fitted molar absorptivities by absorbing group.",
    "Molar_Absortivities_Species": "Molar absorptivities by species.",
    "Absorptivity_Groups": "Species sharing one absorptivity.",
    "Y_observed": "Absorbances fitted (after preprocessing).",
    "Y_raw": "Absorbances before baseline correction.",
    "Y_corrected": "Absorbances after baseline correction.",
    "Y_calculated": "Calculated absorbances.",
    "Residuals": "Residuals, calculated minus observed (unweighted).",
    "Baseline": "Per-spectrum baseline values.",
    "Weights": "Weights used in the residuals.",
    "Chemical_Shifts": "Observed chemical shifts (ppm); missing observations are empty cells.",
    "Calculated_Chemical_Shifts": "Calculated chemical shifts (ppm).",
    "Coefficients": "Limiting chemical shifts of the species (ppm).",
    "K_calculated": "Fitted constants and relative errors (historical sheet).",
    "Init_guess_K": "Initial values of the constants (historical sheet).",
    "Stats": "Statistics table of the core (historical sheet).",
    "Fit_summary": "Acid–base fit summary (historical sheet).",
    "pKa": "pKa values with uncertainties.",
    "log_beta": "Cumulative log β values.",
    "Derived_constants": "Derived constants.",
    "Experimental_vs_Calc": "Observed and calculated values per point.",
    "Species_vs_pH": "Distribution of species versus pH.",
    "Species_vs_Volume": "Distribution of species versus titrant volume.",
    "Error_diagnostics": "Diagnostics of the uncertainty analysis.",
    "Bootstrap_samples": "Bootstrap replicate estimates.",
    "pKa_convention": "pKa numbering convention used.",
    "RawData": "Kinetic data of every dataset.",
    "FitData": "Observed and fitted kinetic signals.",
    "Concentrations_Ct": "Simulated concentrations versus time.",
    "Absorptivity_Profiles": "Fitted spectral profiles of the species.",
    "Absorbance_Profiles": "Observed and calculated absorbance profiles.",
    "Shift_Residuals": "NMR residuals per signal, calculated minus observed (ppm).",
    "Signal_Weights": "NMR per-signal weights of the final fit.",
}


# --------------------------------------------------------------------------- styling helpers
def _styles():
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    thin = Side(style="thin", color="CDD2DA")
    return {
        "title": Font(bold=True, size=14, color=ACCENT),
        "h2": Font(bold=True, size=11, color=TEXT),
        "header": Font(bold=True, color=TEXT),
        "muted": Font(italic=True, color=MUTED),
        "link": Font(color=ACCENT, underline="single"),
        "header_fill": PatternFill("solid", fgColor=HEADER_FILL),
        "alt_fill": PatternFill("solid", fgColor=ALT_FILL),
        "border": Border(bottom=thin),
        "wrap": Alignment(wrap_text=True, vertical="top"),
        "fill": PatternFill,
    }


def _number_format(kind: str, value: Any) -> str:
    x = as_float(value)
    if x is None:
        return "General"
    if kind in ("log", "se_log"):
        return "0.0000" if (x == 0 or 1e-4 <= abs(x) < 1e7) else "0.000E+00"
    if kind == "percent":
        return "0.00" if (x == 0 or 1e-2 <= abs(x) < 1e7) else "0.00E+00"
    if kind == "count":
        return "0"
    return "0.0000E+00" if (x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e5)) else "General"


def _write_table(ws, header: list[str], rows: list[list[Any]], *, start_row: int = 1, kinds: list[str] | None = None,
                 widths: list[int] | None = None, filters: bool = True, freeze: bool = True) -> int:
    st = _styles()
    for j, h in enumerate(header, start=1):
        c = ws.cell(row=start_row, column=j, value=h)
        c.font, c.fill, c.border = st["header"], st["header_fill"], st["border"]
    for i, row in enumerate(rows, start=start_row + 1):
        for j, v in enumerate(row, start=1):
            if isinstance(v, float) and not math.isfinite(v):
                v = None
            c = ws.cell(row=i, column=j, value=v)
            if isinstance(v, str) and v.startswith("="):
                c.value = "'" + v
            if kinds and j - 1 < len(kinds) and isinstance(v, (int, float)) and not isinstance(v, bool):
                c.number_format = _number_format(kinds[j - 1], v)
            if (i - start_row) % 2 == 0:
                c.fill = st["alt_fill"]
    if freeze:
        ws.freeze_panes = ws.cell(row=start_row + 1, column=1)
    if filters and rows:
        from openpyxl.utils import get_column_letter

        ws.auto_filter.ref = f"A{start_row}:{get_column_letter(len(header))}{start_row + len(rows)}"
    _autowidth(ws, header, rows, widths)
    return start_row + len(rows) + 1


def _autowidth(ws, header, rows, widths=None) -> None:
    from openpyxl.utils import get_column_letter

    for j, h in enumerate(header, start=1):
        if widths and j - 1 < len(widths) and widths[j - 1]:
            w = widths[j - 1]
        else:
            longest = max([len(str(h))] + [len(format_number(r[j - 1]) if isinstance(r[j - 1], float) else str(r[j - 1]))
                                            for r in rows[:200] if j - 1 < len(r) and r[j - 1] is not None])
            w = min(max(10, longest + 2), 60)
        ws.column_dimensions[get_column_letter(j)].width = w


# --------------------------------------------------------------------------- general sheets
PARAMETER_COLUMNS = [
    ("Parameter ID", "id", "text"), ("Chemical species", "species", "text"), ("Reaction", "reaction", "text"),
    ("Parameter name", "name", "text"), ("Units", "units", "text"), ("Parameterization", "parameterization", "text"),
    ("Initial value", "initial", "log"), ("Lower bound", "lower", "log"), ("Upper bound", "upper", "log"),
    ("Fixed/free", None, "text"), ("Final value", "value", "log"), ("Standard error", "se", "se_log"),
    ("Relative standard error (%)", "rel_se_pct", "percent"), ("Linear value", "linear_value", "generic"),
    ("SE of linear value", "linear_se", "generic"), ("Confidence interval lower", "ci_low", "log"),
    ("Confidence interval upper", "ci_high", "log"), ("Confidence level", "ci_level", "generic"),
    ("Uncertainty method", "uncertainty_method", "text"), ("Parameter status", "status", "text"),
]


def parameter_table(record: RunRecord) -> tuple[list[str], list[list[Any]], list[str]]:
    header = [c[0] for c in PARAMETER_COLUMNS]
    kinds = [c[2] for c in PARAMETER_COLUMNS]
    rows = []
    for p in record.parameters:
        vk = p.get("value_kind", "log")
        row = []
        for title, key, kind in PARAMETER_COLUMNS:
            if key is None:
                row.append("derived" if p.get("derived") else ("fixed" if p.get("fixed") else "free"))
            else:
                v = p.get(key)
                row.append(v if not isinstance(v, (list, dict)) else str(v))
        rows.append(row)
        if vk != "log":
            kinds = [("generic" if k in ("log", "se_log") else k) for k in kinds] if record.module == "kinetics" else kinds
    return header, rows, kinds


def _ws_parameters(wb, record: RunRecord) -> None:
    ws = wb.create_sheet("Parameters")
    header, rows, kinds = parameter_table(record)
    if not rows:
        ws.append(["No parameters in this calculation."])
        return
    _write_table(ws, header, rows, kinds=kinds)


def _ws_statistics(wb, record: RunRecord, raw: dict[str, Any] | None) -> None:
    ws = wb.create_sheet("Statistics")
    rows = [[s["name"], s["value"] if not isinstance(s["value"], (list, dict)) else str(s["value"]), s.get("unit", ""),
             s.get("kind", ""), s.get("description", "")] for s in record.statistics]
    for k, v in (raw or {}).items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            rows.append([f"core: {k}", v, "", "raw", "Value as returned by the core"])
    _write_table(ws, ["Statistic", "Value", "Unit", "Kind", "Description"], rows,
                 kinds=["text", "generic", "text", "text", "text"], widths=[34, 18, 18, 12, 70])


def _ws_diagnostics(wb, record: RunRecord) -> None:
    st = _styles()
    ws = wb.create_sheet("Diagnostics")
    order = {s: i for i, s in enumerate(DIAGNOSTIC_SECTIONS)}
    rows = sorted(record.diagnostics, key=lambda d: order.get(d["section"], 99))
    table = [[f"{order.get(d['section'], 98) + 1}. {d['section']}", d["check"], d["status"], d["details"],
              "technical" if d.get("technical") else ""] for d in rows]
    _write_table(ws, ["Section", "Check", "Status", "Details", "Level"], table, widths=[34, 46, 15, 100, 11])
    for i, d in enumerate(rows, start=2):
        c = ws.cell(row=i, column=3)
        c.fill = st["fill"]("solid", fgColor=STATUS_FILLS.get(d["status"], "FFFFFF"))
        ws.cell(row=i, column=4).alignment = st["wrap"]


def _ws_uncertainty(wb, record: RunRecord) -> None:
    ws = wb.create_sheet("Uncertainty")
    ea = record.error_analysis
    rows: list[list[Any]] = [["Run ID", record.run_id]]
    if not ea:
        rows += [["Status", "Not performed"],
                 ["Note", "No uncertainty analysis (bootstrap, Monte Carlo or explicit analytic analysis) was run for "
                          "this calculation; the standard errors in Parameters are the linearized estimates of the "
                          "fit. Nothing is computed during export."]]
        _write_table(ws, ["Field", "Value"], rows, filters=False, widths=[34, 110])
        return
    rows.append(["Status", "Performed"])
    for key in ("method", "strategy", "bootstrap_type", "resample_by", "seed", "seed_mechanism", "B", "n_requested",
                "n_valid", "n_failed", "fail_policy", "refit_strategy", "n_starts", "refit_limits", "computed_at",
                "elapsed_s", "dof", "notes"):
        if key in ea and ea[key] is not None:
            v = ea[key]
            rows.append([key, v if isinstance(v, (int, float, str, bool)) else str(v)])
    end = _write_table(ws, ["Field", "Value"], rows, filters=False, widths=[34, 110])
    table = ea.get("parameters") or []
    if table:
        header = list(table[0].keys())
        _write_table(ws, header, [[r.get(h) for h in header] for r in table], start_row=end + 2, freeze=False,
                     filters=False, kinds=["text"] + ["generic"] * (len(header) - 1))


def _matrix_sheet(wb, name: str, matrix: Any, names: list[str]) -> bool:
    try:
        import numpy as np

        m = np.asarray(matrix, dtype=float)
    except (TypeError, ValueError):
        return False
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.size == 0:
        return False
    names = names if len(names) == m.shape[0] else [f"p{i + 1}" for i in range(m.shape[0])]
    ws = wb.create_sheet(name)
    _write_table(ws, ["Parameter"] + names, [[names[i]] + [float(v) for v in m[i]] for i in range(m.shape[0])],
                 filters=False, kinds=["text"] + ["generic"] * m.shape[0])
    return True


def _kv_sheet(wb, name: str, items: list[tuple[str, Any]]) -> None:
    ws = wb.create_sheet(name)
    rows = [[k, v if isinstance(v, (int, float, str, bool)) or v is None else str(v)] for k, v in items]
    _write_table(ws, ["Setting", "Value"], rows, filters=False, widths=[36, 100])


OPTIMIZATION_KEYS = (
    "algorithm", "optimizer", "model_settings", "optimization_strategy", "strategy", "multi_start_runs",
    "multi_start_seeds", "multi_start_parallel", "weights_mode", "weighting_mode", "weighting_power",
    "weighting_normalize", "baseline_mode", "baseline_start", "baseline_end", "efa_enabled", "efa_eigenvalues",
    "eps_solver_mode", "mu", "delta_mode", "delta_rel", "alpha_smooth", "channels_mode", "channels_raw",
    "channels_resolved", "initial_k", "bounds", "fixed_mask", "method", "backend", "nnls", "data_type",
    "fit_signal", "sigma_pH", "sigma_E", "temperature", "ionic_strength", "kw", "pkw", "titrant_concentration",
    "initial_volume", "titrant_type", "analyte_concentration", "pka_initial", "pka_fit_mask",
)


def _ws_optimization(wb, record: RunRecord) -> None:
    cfg = record.config or {}
    items = [(k, cfg[k]) for k in OPTIMIZATION_KEYS if k in cfg]
    items.append(("optimizer (as run)", record.optimizer))
    _kv_sheet(wb, "Optimization", items)


def _ws_run_info(wb, record: RunRecord, inputs: dict[str, Any] | None, reproducible: bool) -> None:
    items = [("Run ID", record.run_id), ("Module", record.module_title), ("Technique", record.technique),
             ("Calculation", record.calculation_type), ("Status", record.status), ("Outcome", record.outcome),
             ("Started", record.created_at), ("Elapsed (s)", record.elapsed_s), ("Data", record.data_name),
             ("Results source", "stored results (opened from file)" if record.source == "stored" else
              "computed in this session"),
             ("Reproducible from this workbook", "yes" if reproducible else "no")]
    for f in (inputs or {}).get("files") or []:
        items.append((f"Input file {f['name']} SHA-256 (original bytes)", f.get("sha256_source")))
        items.append((f"Input file {f['name']} SHA-256 (embedded cells)", f.get("sha256_embedded")))
    for m in (inputs or {}).get("missing") or []:
        items.append(("Input file NOT embedded (not found at export)", m))
    for k, v in sorted(record.versions.items()):
        items.append((f"Version: {k}", v))
    _kv_sheet(wb, "Run_Info", items)


def _ws_model(wb, record: RunRecord) -> None:
    from .project import model_subset

    _kv_sheet(wb, "Model", list(model_subset(record.config or {}).items()))


def _ws_visible_inputs(wb, record: RunRecord, inputs: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    from .project import EXCEL_MAX_COLS, EXCEL_MAX_ROWS, decode_cell

    mapping: dict[str, dict[str, Any]] = {}
    used = set(wb.sheetnames)
    for f in (inputs or {}).get("files") or []:
        for s in f.get("sheets") or []:
            cells = s.get("cells") or []
            if len(cells) > EXCEL_MAX_ROWS or (cells and len(cells[0]) > EXCEL_MAX_COLS):
                continue
            base = ("Exp_" + str(s["name"]))[:31]
            name, i = base, 2
            while name in used:
                suffix = f"_{i}"
                name, i = base[:31 - len(suffix)] + suffix, i + 1
            used.add(name)
            ws = wb.create_sheet(name)
            ws.sheet_properties.tabColor = ACCENT
            for row in cells:
                values = []
                for v in row:
                    v = decode_cell(v)
                    if isinstance(v, float) and not math.isfinite(v):
                        v = None
                    if isinstance(v, str) and v.startswith("="):
                        v = "'" + v
                    values.append(v)
                ws.append(values)
            mapping[name] = {"file": f["name"], "sheet": s["name"], "first_row": 1}
    return mapping


def _ws_summary(wb, record: RunRecord, sheets: list[str], reproducible: bool, missing: list[str]) -> None:
    st = _styles()
    ws = wb.create_sheet("Summary", 0)
    ws.sheet_view.showGridLines = False
    ws.column_dimensions["A"].width = 30
    for col, w in zip("BCDEFGH", (22, 16, 16, 16, 14, 14, 30)):
        ws.column_dimensions[col].width = w
    r = 1
    ws.cell(row=r, column=1, value="HM Fit — results report").font = st["title"]
    r += 2
    info = [("Technique", record.technique), ("System / data", record.data_name or "—"),
            ("Date and time", record.created_at), ("HM Fit version", record.versions.get("hmfit", "unknown")),
            ("Run ID", record.run_id), ("Experimental file", record.data_name or "—"),
            ("Model", _model_text(record)), ("Optimizer", record.optimizer or "—"),
            ("Outcome", record.outcome),
            ("Observations", record.n_observations if record.n_observations is not None else "—"),
            ("Elapsed time (s)", round(record.elapsed_s, 3) if record.elapsed_s is not None else "—")]
    for k, v in info:
        ws.cell(row=r, column=1, value=k).font = st["header"]
        c = ws.cell(row=r, column=2, value=v)
        c.alignment = st["wrap"]
        r += 1
    r += 1
    if record.warnings or record.notes:
        ws.cell(row=r, column=1, value="Warnings and limitations").font = st["h2"]
        r += 1
        for w in record.warnings:
            ws.cell(row=r, column=1, value="Warning")
            ws.cell(row=r, column=2, value=str(w)).alignment = st["wrap"]
            r += 1
        for n in record.notes:
            ws.cell(row=r, column=1, value="Note")
            ws.cell(row=r, column=2, value=str(n)).alignment = st["wrap"]
            r += 1
        r += 1
    ws.cell(row=r, column=1, value="Main parameters").font = st["h2"]
    r += 1
    header = ["Species / reaction", "Parameter", "Value", "SE", "Relative SE (%)", "Status", "Method"]
    rows = []
    for p in record.parameters[:60]:
        rows.append([p.get("species") or p.get("reaction") or "", p.get("name"), p.get("value"), p.get("se"),
                     p.get("rel_se_pct"), p.get("status"), p.get("uncertainty_method") or ""])
    kind = "generic" if record.module == "kinetics" else "log"
    r = _write_table(ws, header, rows, start_row=r, kinds=["text", "text", kind, "se_log" if kind == "log" else kind,
                                                           "percent", "text", "text"],
                     filters=False, freeze=False, widths=[30, 22, 16, 16, 16, 14, 30]) + 1
    main = [s for s in record.statistics if s.get("kind") == "main"]
    if main:
        ws.cell(row=r, column=1, value="Global statistics").font = st["h2"]
        r += 1
        r = _write_table(ws, ["Statistic", "Value", "Unit"], [[s["name"], s["value"], s.get("unit", "")] for s in main],
                         start_row=r, kinds=["text", "generic", "text"], filters=False, freeze=False,
                         widths=[30, 22, 16]) + 1
    ws.cell(row=r, column=1, value="Reproducibility").font = st["h2"]
    r += 1
    text = ("This workbook contains the HMFit_Project sheet: open it with “Open HM Fit results…” (Import Config) "
            "to restore the data, model, initial values, bounds and settings of this run and repeat it with "
            "Process Data. The original experimental file is not needed." if reproducible else
            "Not reproducible from this workbook alone: " + "; ".join(missing or ["the project data is missing"]))
    ws.cell(row=r, column=1, value="Status")
    ws.cell(row=r, column=2, value=text).alignment = st["wrap"]
    ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=8)   # prose only, never a data matrix
    ws.row_dimensions[r].height = 45
    r += 2
    ws.cell(row=r, column=1, value="Sheets in this workbook").font = st["h2"]
    r += 1
    for name in sheets:
        c = ws.cell(row=r, column=1, value=name)
        c.hyperlink = f"#'{name}'!A1"
        c.font = st["link"]
        desc = SHEET_DESCRIPTIONS.get(name) or ("Experimental input as read at run time." if name.startswith("Exp_")
                                                else "")
        ws.cell(row=r, column=2, value=desc).alignment = st["wrap"]
        ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=8)
        r += 1
    ws.page_setup.orientation = "portrait"
    ws.page_setup.fitToWidth = 1
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToHeight = 0


def _model_text(record: RunRecord) -> str:
    cfg = record.config or {}
    if record.module == "kinetics":
        text = str(cfg.get("mechanism_text") or "").strip()
        return text.replace("\n", "; ")[:500] or "—"
    species = [p.get("reaction") or p.get("species") for p in record.parameters if not p.get("derived")]
    species = [s for s in species if s]
    if species:
        return "; ".join(species)
    if record.module == "acid_base":
        return ", ".join(p["name"] for p in record.parameters if not p.get("derived")) or "—"
    return "—"


# --------------------------------------------------------------------------- module extras
def _nmr_extra_sheets(wb, record: RunRecord) -> None:
    import numpy as np

    ed = (record.result or {}).get("export_data") or {}
    obs, cal = ed.get("Chemical_Shifts"), ed.get("Calculated_Chemical_Shifts")
    names = [str(s) for s in ed.get("signal_names") or []]
    try:
        o, c = np.asarray(obs, float), np.asarray(cal, float)
    except (TypeError, ValueError):
        return
    if o.ndim == 2 and o.shape == c.shape and o.size:
        names = names if len(names) == o.shape[1] else [f"signal_{j + 1}" for j in range(o.shape[1])]
        res = c - o
        rows = [[i + 1] + [float(v) if np.isfinite(v) else None for v in res[i]] for i in range(res.shape[0])]
        ws = wb.create_sheet("Shift_Residuals")
        _write_table(ws, ["point"] + names, rows, kinds=["count"] + ["generic"] * len(names), filters=False)
    w = ed.get("weights_used_for_fit")
    if w is not None and names:
        ws = wb.create_sheet("Signal_Weights")
        wv = np.asarray(w, float).ravel()
        _write_table(ws, ["signal", "weight", "weights mode"],
                     [[names[j] if j < len(names) else f"signal_{j + 1}", float(wv[j]),
                       str(ed.get("weights_mode") or "")] for j in range(wv.size)], filters=False)


# --------------------------------------------------------------------------- entry point
def write_report_workbook(path: str | Path, record: RunRecord, *,
                          legacy: Callable[[Any], None] | None = None,
                          project_config: dict[str, Any] | None = None,
                          inputs: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write the results workbook of ``record``; returns a summary (sheets, reproducible).

    ``legacy(writer)`` writes the historical technique sheets with a pandas ExcelWriter.
    ``project_config`` is the configuration to restore (input paths replaced by embedded
    tokens); ``inputs`` the embedded input files. Written atomically (temporary file +
    rename), so a failed export never leaves a half-written workbook at ``path``.
    """
    import pandas as pd

    from .project import build_payload, write_project_sheet

    path = Path(path)
    fd, tmp = tempfile.mkstemp(suffix=".xlsx", dir=str(path.parent if path.parent.exists() else None))
    os.close(fd)
    try:
        with pd.ExcelWriter(tmp, engine="openpyxl") as writer:
            if legacy is not None:
                legacy(writer)
            wb = writer.book
            for old, new in LEGACY_RENAMES.items():
                if old in wb.sheetnames:
                    wb[old].title = new
            if "Sheet" in wb.sheetnames and len(wb.sheetnames) > 1 and wb["Sheet"].max_row <= 1:
                del wb["Sheet"]
            general: list[str] = []
            _ws_parameters(wb, record)
            _ws_statistics(wb, record, (record.result or {}).get("statistics")
                           if isinstance((record.result or {}).get("statistics"), dict) else None)
            _ws_diagnostics(wb, record)
            _ws_uncertainty(wb, record)
            general += ["Parameters", "Statistics", "Diagnostics", "Uncertainty"]
            res = record.result or {}
            ed = res.get("export_data") or {}
            names = [p["id"] for p in record.parameters if not p.get("derived")]
            ea = record.error_analysis or {}
            cov = ea.get("covariance") if ea.get("covariance") is not None else res.get("covariance")
            if cov is None and "Covariance" not in wb.sheetnames:
                cov = ed.get("covariance_matrix")
            corr = ea.get("correlation") if ea.get("correlation") is not None else res.get("correlations")
            if corr is None and "Correlation" not in wb.sheetnames:
                corr = ed.get("correlation_matrix")
            free_names = [p["id"] for p in record.parameters if not p.get("derived") and p.get("status") != "Fixed"]
            if cov is not None and "Covariance" not in wb.sheetnames:
                if _matrix_sheet(wb, "Covariance", cov, free_names if len(free_names) == len(cov) else names):
                    general.append("Covariance")
            if corr is not None and "Correlation" not in wb.sheetnames:
                if _matrix_sheet(wb, "Correlation", corr, free_names if len(free_names) == len(corr) else names):
                    general.append("Correlation")
            if record.module == "nmr":
                _nmr_extra_sheets(wb, record)
            _ws_optimization(wb, record)
            if "Model" not in wb.sheetnames:
                _ws_model(wb, record)
            files = (inputs or {}).get("files") or []
            missing = list((inputs or {}).get("missing") or [])
            reproducible = project_config is not None and not missing
            _ws_run_info(wb, record, inputs, reproducible)
            mapping = _ws_visible_inputs(wb, record, inputs)
            record.extra["visible_input_sheets"] = mapping
            # order: Summary, general sheets, run info, inputs, technique sheets, project
            front = ["Parameters", "Statistics", "Diagnostics", "Uncertainty", "Covariance", "Correlation",
                     "Optimization", "Model", "Run_Info"] + list(mapping)
            order = [n for n in front if n in wb.sheetnames]
            order += [n for n in wb.sheetnames if n not in order]
            wb._sheets = [wb[n] for n in order]                     # noqa: SLF001 (openpyxl ordering)
            sheets = list(order)
            if project_config is not None:
                sheets.append("HMFit_Project")
            if not files and record.module in ("spectroscopy", "nmr") and project_config is not None:
                reproducible = False
                missing = missing or ["the experimental input could not be embedded"]
            _ws_summary(wb, record, sheets, reproducible, missing)
            if project_config is not None:
                write_project_sheet(wb, build_payload(record, project_config, inputs))
            wb.active = 0
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return {"path": str(path), "sheets": ["Summary"] + sheets, "reproducible": reproducible}


__all__ = ["write_report_workbook", "parameter_table", "LEGACY_RENAMES", "SHEET_DESCRIPTIONS"]
