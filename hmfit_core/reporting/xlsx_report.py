# SPDX-License-Identifier: GPL-3.0-or-later
"""Results workbook: a readable scientific report *and* a reproducible HM Fit project.

Sheet order (sheets that do not apply to a run are omitted):

1. ``Summary``      - run, data, model, outcome, main parameters and statistics, warnings,
                      export mode, reproducibility and a hyperlinked index of the sheets;
2. ``Parameters``   - one row per parameter with universal IDs, scale, initial/refined
                      values, SE, relative SE, CI, units, bounds, status and method;
3. ``Statistics``   - statistics the run computed, with unit, weighting and definition;
4. ``Model``        - model information, components (C), stoichiometric matrix, species
                      (Sp), equilibria/reactions (Rxn) and parameters, constraints;
5. ``Uncertainty``  - method, scale and conditions of the uncertainties; analyses attached;
6. ``Covariance`` / ``Correlation`` - when available;
7. ``Diagnostics``  - Check | Status | Details (Passed / Warning / Failed / Not assessed /
                      Not applicable);
8. ``Optimization`` - settings requested and what the run reported;
9. ``Run_Info``     - identifiers, versions, export mode, inputs and the hashes;
10. ``Exp_<sheet>`` - the experimental worksheets embedded (as read at run time);
11. module sheets   - the historical sheets of each module (renamed when their name is now
                      used by a general sheet, see ``LEGACY_RENAMES``);
12. ``HMFit_Project`` - the reproducible project (see ``project``).

Numbers are written as numbers at full float64 precision; cell formats only round the
display. Scientific matrices never use merged cells and never carry a pandas index.
Identifiers (C1.., Sp1.., Rxn1..) come from ``identity`` and are the same in every sheet.
"""
from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any, Callable

from .formatting import as_float, format_number
from .identity import ModelIdentity, _num, build_identity
from .run_record import DIAGNOSTIC_SECTIONS, RunRecord

ACCENT = "2A62A8"
HEADER_FILL = "E6EFF9"
SECTION_FILL = "D5E3F3"
ALT_FILL = "F5F7FA"
TEXT = "1F2937"
MUTED = "5A6371"
STATUS_FILLS = {"Passed": "E3F1E7", "Warning": "FFF3D6", "Failed": "F9E0E0", "Not assessed": "EEEEEE",
                "Not applicable": "F7F8FA"}

# Historical sheet names now used by the general sheets.
LEGACY_RENAMES = {"Summary": "Legacy_Summary", "Parameters": "Legacy_Parameters",
                  "Statistics": "Legacy_Statistics", "Diagnostics": "Legacy_Diagnostics",
                  "Model": "Legacy_Model"}
# Historical sheets whose whole content is in a general sheet (dropped, not renamed).
LEGACY_DUPLICATES = {
    "spectroscopy": {"Model"},      # numeric components x species matrix -> Model, stoichiometric matrix
    "nmr": {"Model"},
}
# Historical sheets consolidated into the general sheets (every module): their fields were
# audited one by one and each is in the destination below, so the report no longer carries
# them. The core writer without a RunRecord (write_results_xlsx(record=None)) still writes them.
CONSOLIDATED_SHEETS = {
    "Constants": "Parameters (refined value, SE, relative SE of K, fixed/free status)",
    "Report": "Summary, Parameters, Statistics, Diagnostics and Optimization (the text report of the core)",
    "Scientific_status": "Diagnostics (checks, and every field in the core validation record)",
    "Optimization_validation": "Diagnostics (checks, and every field in the core validation record) and "
                               "Optimization",
    "Stats": "Statistics (with the core's names in the Core name column)",
}

SHEET_DESCRIPTIONS = {
    "Summary": "This page: run, model, outcome, main results, export mode and the index of sheets.",
    "Parameters": "Every parameter: IDs, scale, initial and refined values, SE, relative SE, CI, bounds, status.",
    "Statistics": "Statistics computed by the run, with unit, weighting and definition.",
    "Model": "Components (C), stoichiometric matrix, species (Sp), equilibria/reactions, parameters, constraints.",
    "Uncertainty": "How the uncertainties were obtained (method, scale, conditions) and analyses attached.",
    "Covariance": "Covariance matrix of the free parameters (refined scale).",
    "Correlation": "Correlation matrix of the free parameters.",
    "Diagnostics": "Scientific and numerical checks: Check | Status | Details.",
    "Optimization": "Optimizer and settings requested, and what the run reported.",
    "Run_Info": "Run identifier, versions, export mode, input files and hashes.",
    "HMFit_Project": "Internal: everything needed to repeat the calculation (do not edit).",
    "Legacy_Statistics": "Statistics as written by earlier HM Fit versions (core names).",
    "Legacy_Summary": "Kinetics summary as written by earlier HM Fit versions.",
    "Legacy_Parameters": "Parameter sheet as written by earlier HM Fit versions.",
    "Legacy_Diagnostics": "Diagnostics as written by earlier HM Fit versions.",
    "Legacy_Model": "Model and settings as written by earlier HM Fit versions.",
    "Inner_Optimality": "Spectral inner subproblem optimality (historical sheet).",
    "Selected_species": "Concentrations of the observed species (M); columns are species IDs.",
    "All_species": "Concentrations of all species (M); columns are species IDs.",
    "Tot_con_comp": "Total (analytical) concentrations of the components (M); columns are component IDs.",
    "Molar_Absortivities": "Fitted molar absorptivities by absorbing group.",
    "Molar_Absortivities_Species": "Molar absorptivities by species.",
    "Absorptivity_Groups": "Species sharing one absorptivity.",
    "Y_observed": "Absorbances fitted (after preprocessing; with EFA, the reconstructed spectra).",
    "Y_raw": "Absorbances as measured (before baseline correction and EFA).",
    "Y_experimental": "Experimental absorbances of the fitted channels (own baseline correction, without EFA).",
    "Residuals_recon": "Calculated minus reconstructed absorbances (EFA; unweighted): the residuals of the objective.",
    "Discarded_EFA": "Experimental minus reconstructed absorbances: what EFA discarded.",
    "Y_corrected": "Absorbances after baseline correction.",
    "Y_calculated": "Calculated absorbances.",
    "Residuals": "Residuals, calculated minus experimental values (unweighted).",
    "Baseline": "Per-spectrum baseline values.",
    "Weights": "Weights used in the residuals.",
    "Chemical_Shifts": "Observed chemical shifts (ppm); missing observations are empty cells.",
    "Calculated_Chemical_Shifts": "Calculated chemical shifts (ppm).",
    "Coefficients": "Limiting chemical shifts of the observed species (ppm); rows are species IDs.",
    "K_calculated": "Refined constants (log10 scale) and relative SE of the linear constant (historical sheet).",
    "Init_guess_K": "Initial values of the constants (log10 scale; historical sheet).",
    "Fit_summary": "Acid–base fit summary (historical sheet).",
    "pKa": "pKa values with uncertainties.",
    "log_beta": "Cumulative log10 β values.",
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
    "Shift_Residuals": "NMR residuals per signal, calculated minus observed (ppm); missing values empty.",
    "Signal_Weights": "NMR per-signal weights of the final fit.",
}


# --------------------------------------------------------------------------- style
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
        "section_fill": PatternFill("solid", fgColor=SECTION_FILL),
        "alt_fill": PatternFill("solid", fgColor=ALT_FILL),
        "border": Border(bottom=thin),
        "wrap": Alignment(wrap_text=True, vertical="top"),
        "fill": PatternFill,
    }


def number_format(kind: str, value: Any) -> str:
    """Display format only (the cell keeps full precision); small nonzero values never show as 0."""
    x = as_float(value)
    if x is None:
        return "General"
    ax = abs(x)
    if kind == "count":
        return "0"
    if kind in ("log", "se_log"):                      # log10 K 2.3781, SE 0.1179, pKa
        return "0.0000" if (x == 0 or 1e-4 <= ax < 1e7) else "0.000E+00"
    if kind == "percent":                              # 27.14
        return "0.00" if (x == 0 or 1e-2 <= ax < 1e7) else "0.00E+00"
    if x == 0:
        return "0"
    if ax >= 1e6 or ax < 1e-3:                         # 4.91E-05
        return "0.00E+00"
    if ax >= 100:                                      # K 238.86
        return "0.00"
    if ax >= 1:
        return "0.0000"
    return "0.000000"                                  # RMS 0.006570


def _cell_value(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, (list, dict, tuple)):
        return str(v)
    if isinstance(v, str) and v.startswith("="):
        return "'" + v                                  # text, never a formula
    return v


def _write_table(ws, header: list[str], rows: list[list[Any]], *, start_row: int = 1, kinds: list[str] | None = None,
                 widths: list[int] | None = None, filters: bool = True, freeze: bool = True,
                 wrap_cols: tuple[int, ...] = ()) -> int:
    st = _styles()
    for j, h in enumerate(header, start=1):
        c = ws.cell(row=start_row, column=j, value=h)
        c.font, c.fill, c.border = st["header"], st["header_fill"], st["border"]
        c.alignment = st["wrap"]
    for i, row in enumerate(rows, start=start_row + 1):
        for j, v in enumerate(row, start=1):
            v = _cell_value(v)
            c = ws.cell(row=i, column=j, value=v)
            if kinds and j - 1 < len(kinds) and isinstance(v, (int, float)) and not isinstance(v, bool):
                c.number_format = number_format(kinds[j - 1], v)
            if j in wrap_cols:
                c.alignment = st["wrap"]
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
            longest = max([min(len(str(h)), 28)] + [len(format_number(r[j - 1]) if isinstance(r[j - 1], float)
                                                         else str(r[j - 1]))
                                                     for r in rows[:200] if j - 1 < len(r) and r[j - 1] is not None])
            w = min(max(10, longest + 2), 60)
        ws.column_dimensions[get_column_letter(j)].width = w


def _section(ws, row: int, title: str, note: str = "") -> int:
    st = _styles()
    c = ws.cell(row=row, column=1, value=title)
    c.font = st["h2"]
    if note:
        n = ws.cell(row=row + 1, column=1, value=note)
        n.font = st["muted"]
        return row + 2
    return row + 1


def polish_legacy_sheet(ws, *, header_row: int = 2, sample_rows: int = 100) -> None:
    """Common look for a historical sheet: bold header, frozen panes, readable widths.
    Touches only the header row and the widths (never millions of cells)."""
    from openpyxl.utils import get_column_letter

    st = _styles()
    max_col = min(ws.max_column or 1, 200)
    for j in range(1, max_col + 1):
        c = ws.cell(row=header_row, column=j)
        if c.value is not None:
            c.font, c.fill, c.border = st["header"], st["header_fill"], st["border"]
    title = ws.cell(row=1, column=1)
    if header_row == 2 and isinstance(title.value, str):
        title.font = st["h2"]
    ws.freeze_panes = ws.cell(row=header_row + 1, column=1)
    for j in range(1, max_col + 1):
        longest = 0
        for (v,) in ws.iter_rows(min_row=header_row, max_row=header_row + sample_rows, min_col=j, max_col=j,
                                 values_only=True):
            if v is not None:
                longest = max(longest, len(format_number(v)) if isinstance(v, float) else len(str(v)))
        ws.column_dimensions[get_column_letter(j)].width = min(max(10, longest + 2), 60)


# --------------------------------------------------------------------------- Parameters
PARAMETER_COLUMNS = [
    ("Parameter ID", "text"), ("Species ID", "text"), ("Reaction ID", "text"), ("Equilibrium / reaction", "text"),
    ("Parameter name", "text"), ("Parameter type", "text"), ("Scale of refined value", "text"),
    ("Initial value", "log"), ("Refined value", "log"), ("Linear value", "generic"), ("log10 value", "log"),
    ("SE (refined scale)", "se_log"), ("SE of linear value", "generic"), ("Relative SE of linear value (%)", "percent"),
    ("CI lower", "log"), ("CI upper", "log"), ("CI level", "generic"), ("Units", "text"), ("Lower bound", "log"),
    ("Upper bound", "log"), ("Status", "text"), ("Bound state", "text"), ("Uncertainty method", "text"),
]


def _status_parts(p: dict[str, Any]) -> tuple[str, str]:
    raw = str(p.get("status") or "")
    if p.get("derived") or raw == "Derived":
        return "Derived", ""
    if p.get("fixed") or raw == "Fixed":
        return "Fixed", ""
    if raw == "Linked":
        return "Linked", ""
    return "Free", ("At bound" if raw == "At bound" else "")


def _scale(record: RunRecord, p: dict[str, Any], ident: ModelIdentity) -> str:
    if record.module in ("spectroscopy", "nmr"):
        link = ident.parameters.get(str(p.get("id"))) or {}
        if p.get("derived"):
            return link.get("type") or "log10 K (derived)"
        return link.get("type") or "log10"
    if record.module == "acid_base":
        name = str(p.get("name") or "").lower()
        if name.startswith("pka"):
            return "pKa"
        if "log" in name or "β" in name or "beta" in name:
            return "log10 β"
        if "pkw" in name:
            return "pKw"
        return "linear"
    return "linear"


def parameter_table(record: RunRecord, ident: ModelIdentity | None = None) -> tuple[list[str], list[list[Any]], list[str]]:
    ident = ident or build_identity(record)
    header = [c[0] for c in PARAMETER_COLUMNS]
    kinds = [c[1] for c in PARAMETER_COLUMNS]
    if record.module == "kinetics":
        kinds = [("generic" if k in ("log", "se_log") else k) for k in kinds]
        kinds[header.index("log10 value")] = "log"
    rows = []
    for p in record.parameters:
        link = ident.parameters.get(str(p.get("id"))) or {}
        status, bound = _status_parts(p)
        fixed = status == "Fixed"
        scale = _scale(record, p, ident)
        log10 = p.get("log10_value")
        if log10 is None and scale.startswith("log10"):
            log10 = p.get("value")
        rows.append([
            p.get("id"), link.get("species") or "", link.get("reaction") or "",
            link.get("equilibrium") or p.get("reaction") or "", p.get("name"),
            p.get("parameterization") or link.get("type") or "", scale,
            p.get("initial"), p.get("value"), p.get("linear_value"), log10,
            None if fixed else p.get("se"), None if fixed else p.get("linear_se"),
            None if fixed else p.get("rel_se_pct"),
            p.get("ci_low"), p.get("ci_high"), p.get("ci_level"), p.get("units"), p.get("lower"), p.get("upper"),
            status, bound, "" if fixed else (p.get("uncertainty_method") or ""),
        ])
    if any(p.get("core_name") for p in record.parameters):      # names relabelled for display
        header = header + ["Core name"]
        kinds = kinds + ["text"]
        for row, p in zip(rows, record.parameters):
            row.append(p.get("core_name") or None)
    if any(p.get("notes") for p in record.parameters):
        header = header + ["Notes"]
        kinds = kinds + ["text"]
        for row, p in zip(rows, record.parameters):
            row.append(p.get("notes") or None)
    return header, rows, kinds


def _ws_parameters(wb, record: RunRecord, ident: ModelIdentity) -> None:
    ws = wb.create_sheet("Parameters")
    header, rows, kinds = parameter_table(record, ident)
    if not rows:
        ws.append(["No parameters in this calculation."])
        return
    _write_table(ws, header, rows, kinds=kinds)
    ws.cell(row=len(rows) + 3, column=1,
            value="Fixed parameters carry no SE (empty, never 0). Empty cells mean 'not available'. "
                  "Relative SE of the linear value: 100·SE(K)/K by the delta method (first order).").font = \
        _styles()["muted"]


# --------------------------------------------------------------------------- Statistics
def _weighting_of(name: str) -> str:
    n = name.lower()
    if "unweighted" in n:
        return "unweighted"
    if "weighted" in n or "χ²" in n or "chi" in n:
        return "weighted"
    return ""


def _verified_definitions(record: RunRecord) -> dict[str, str]:
    """Definitions of RMS and s² stated only when the run's own numbers satisfy them."""
    vals = {s["name"]: as_float(s["value"]) for s in record.statistics}
    rss = next((v for k, v in vals.items() if k.startswith("RSS") and "weighted objective" not in k), None)
    n = vals.get("Number of observations")
    dof = vals.get("Degrees of freedom")
    out: dict[str, str] = {}

    def close(a, b):
        return a is not None and b is not None and abs(a - b) <= 1e-6 * max(abs(a), abs(b), 1e-300)

    for name, v in vals.items():
        if name.startswith("RMS") and "weighted objective" not in name and rss is not None and n:
            if close(v, math.sqrt(rss / n)):
                out[name] = "√(RSS/N), N = number of observations"
            elif dof and close(v, math.sqrt(rss / dof)):
                out[name] = "√(RSS/ν), ν = degrees of freedom"
        if name.startswith("Reduced variance") and rss is not None and dof and close(v, rss / dof):
            out[name] = "s² = RSS/ν, ν = degrees of freedom"
        if name.startswith("RSS") and "weighted" not in name.replace("unweighted", ""):
            out[name] = "Σ (calculated − observed)², unweighted residuals"
        if name.startswith("MAE"):
            out[name] = "mean |calculated − observed|"
    return out


def _ws_statistics(wb, record: RunRecord) -> None:
    ws = wb.create_sheet("Statistics")
    rows, kinds_col = [], []
    defs = _verified_definitions(record)
    for s in record.statistics:
        v = s["value"]
        rows.append([s["name"], v, s.get("unit", ""), _weighting_of(s["name"]), s.get("kind", ""),
                     s.get("description", "") or defs.get(s["name"]) or "As computed by the core for this run",
                     s.get("core") or None])
        kinds_col.append("count" if isinstance(v, int) and not isinstance(v, bool) else "generic")
    if not rows:
        ws.append(["No statistics were computed for this calculation."])
        return
    _write_table(ws, ["Statistic", "Value", "Unit", "Weighting", "Level", "Definition", "Core name"], rows,
                 kinds=["text", "generic", "text", "text", "text", "text", "text"],
                 widths=[34, 16, 20, 13, 11, 80, 26], wrap_cols=(6,))
    for i, k in enumerate(kinds_col, start=2):     # integer counts shown as integers
        if k == "count":
            ws.cell(row=i, column=2).number_format = "0"
    ws.cell(row=len(rows) + 3, column=1,
            value="RMS, RSS and s² are distinct statistics. Core name: the name the calculation core uses "
                  "(empty when the statistic is computed for this report).").font = _styles()["muted"]


# --------------------------------------------------------------------------- Model
def _ws_model(wb, record: RunRecord, ident: ModelIdentity) -> None:
    ws = wb.create_sheet("Model")
    st = _styles()
    cfg = record.config or {}
    r = 1
    ws.cell(row=r, column=1, value="Model").font = st["title"]
    r += 2
    # 1. Model information
    r = _section(ws, r, "Model information")
    kind = {"equilibrium": "Chemical equilibrium (mass balance)", "kinetics": "Kinetic mechanism (ODE)",
            "acid_base": "Acid–base protonation model", "none": "Not available"}.get(ident.kind, ident.kind)
    info = [("Model type", kind), ("Module", record.module_title), ("Technique", record.technique),
            ("Components", len(ident.components) if ident.kind == "equilibrium" else
             (", ".join(dict.fromkeys(sp.get("component") for sp in ident.species if sp.get("component")))
              or "none defined by the model")),
            ("Species", len(ident.species)), ("Reactions", len(ident.reactions) if ident.kind == "kinetics" else
                                              "—"),
            ("Parameters", len([p for p in record.parameters if not p.get("derived")])),
            ("Derived parameters", len([p for p in record.parameters if p.get("derived")])),
            ("Constant / rate convention", ident.convention or "—"),
            ("Convention detail", ident.convention_text or "—")]
    if record.module in ("spectroscopy", "nmr"):
        info.append(("Concentration units", "M (as entered in the data)"))
        info.append(("Constant units", "log10 of K or β with concentrations in M"))
    for k, v in info:
        ws.cell(row=r, column=1, value=k).font = st["header"]
        ws.cell(row=r, column=2, value=_cell_value(v)).alignment = st["wrap"]
        r += 1
    for n in ident.notes:
        ws.cell(row=r, column=1, value="Note").font = st["header"]
        ws.cell(row=r, column=2, value=n).alignment = st["wrap"]
        r += 1
    r += 1
    # 2. Components
    if ident.components:
        r = _section(ws, r, "Component definitions")
        r = _write_table(ws, ["Component ID", "Component name"], [[c["id"], c["name"]] for c in ident.components],
                         start_row=r, filters=False, freeze=False, widths=[16, 30]) + 1
        mapping = cfg.get("equation_component_mapping")
        if cfg.get("model_definition_mode") == "equations" and isinstance(mapping, dict) and mapping:
            ids = {c["name"]: c["id"] for c in ident.components}
            r = _section(ws, r, "Equation component assignment",
                         "Component of the equation editor -> concentration column of the data, as used for "
                         "this run (matched by name, or set by the user).")
            r = _write_table(ws, ["Equation component", "Experimental component", "Component ID"],
                             [[str(e), str(c), ids.get(str(c), "")] for e, c in mapping.items()],
                             start_row=r, filters=False, freeze=False, widths=[22, 26, 16]) + 1
    # 3. Stoichiometric matrix
    if ident.kind == "equilibrium" and ident.species:
        r = _section(ws, r, "Stoichiometric matrix", ident.orientation)
        comp = ident.component_labels()
        r = _write_table(ws, ["Species ID"] + comp, [[s["id"]] + list(s["coeffs"]) for s in ident.species],
                         start_row=r, kinds=["text"] + ["generic"] * len(comp), filters=False, freeze=False) + 1
    elif ident.kind == "kinetics" and ident.reactions:
        r = _section(ws, r, "Stoichiometric matrix", ident.orientation)
        sids = ident.species_labels()
        r = _write_table(ws, ["Reaction ID"] + sids, [[x["id"]] + list(x["net"]) for x in ident.reactions],
                         start_row=r, kinds=["text"] + ["generic"] * len(sids), filters=False, freeze=False) + 1
    # 4. Species
    if ident.species:
        r = _section(ws, r, "Species definitions")
        if ident.kind == "equilibrium":
            obs_title = "Observed (signal)" if record.module == "nmr" else "Absorbing / observed"
            rows = [[s["id"], s["name"], s["composition"], s["role"], s["observed"], s["parameter"],
                     s["parameter_type"], s["status"]] for s in ident.species]
            header = ["Species ID", "Species name", "Composition", "Role", obs_title, "Associated parameter",
                      "Parameter type", "Status"]
        elif ident.kind == "acid_base":
            rows = [[s["id"], s["name"], s.get("component") or "", s.get("protons"), s.get("charge"),
                     s["parameter"]] for s in ident.species]
            header = ["Species ID", "Chemical name", "Component", "Protonation number", "Charge",
                      "Associated parameters"]
        else:
            rows = [[s["id"], s["name"], s["role"], s["observed"]] for s in ident.species]
            header = ["Species ID", "Species name", "Role", "Observed (signal)"]
        r = _write_table(ws, header, rows, start_row=r, filters=False, freeze=False, wrap_cols=(4,)) + 1
    # 5. Equilibria / reactions and parameters
    params = {str(p.get("id")): p for p in record.parameters}
    if ident.kind == "kinetics" and ident.reactions:
        r = _section(ws, r, "Reactions and rate laws",
                     "Each step is modelled as elementary under mass action (the only rate law of HM Fit's kinetic "
                     "model): the orders follow from the step as written. A global stoichiometry alone does not "
                     "determine a rate law; these orders are a modelling assumption, not a measured property.")
        rows = []
        for x in ident.reactions:
            p = params.get(x["k_name"]) or {}
            orders = ", ".join(f"{k}: {_num(v)}" for k, v in x["orders"].items()) or "zero order"
            rows.append([x["id"], x["equation"], x["rate_law"], orders, x["k_name"], p.get("units") or "",
                         p.get("initial"), p.get("value"), p.get("se"), _status_parts(p)[0] if p else ""])
        r = _write_table(ws, ["Reaction ID", "Reaction", "Rate law", "Orders", "Parameter ID", "Units",
                              "Initial value", "Refined value", "SE", "Status"], rows, start_row=r,
                         kinds=["text"] * 6 + ["generic"] * 3 + ["text"], filters=False, freeze=False,
                         wrap_cols=(2, 3)) + 1
    if record.parameters:
        kinetic = record.module == "kinetics"
        r = _section(ws, r, "Parameters" if kinetic else "Equilibria and parameters",
                     "Rate and temperature parameters with the reaction they belong to." if kinetic else
                     "An equilibrium is written only when the model makes it unambiguous; β is never converted "
                     "to K.")
        rows = []
        for p in record.parameters:
            link = ident.parameters.get(str(p.get("id"))) or {}
            status, _bound = _status_parts(p)
            fixed = status == "Fixed"
            rows.append([p.get("id"), link.get("species") or link.get("reaction") or "",
                         link.get("equilibrium") or p.get("reaction") or link.get("equilibrium_note") or "",
                         _scale(record, p, ident), p.get("initial"), p.get("value"), None if fixed else p.get("se"),
                         p.get("lower"), p.get("upper"), status])
        kind = "generic" if record.module == "kinetics" else "log"
        r = _write_table(ws, ["Parameter ID", "Species / reaction ID", "Reaction" if kinetic else "Equilibrium",
                              "Type", "Initial value",
                              "Refined value", "SE (refined scale)", "Lower bound", "Upper bound", "Status"], rows,
                         start_row=r, kinds=["text"] * 4 + [kind] * 5 + ["text"], filters=False, freeze=False,
                         wrap_cols=(3,)) + 1
    # NMR signals
    if ident.signals:
        r = _section(ws, r, "Signals", "Signal names exactly as in the data; parent = the component that carries "
                                       "the observed nucleus, assigned explicitly. Contributing species = the "
                                       "effective stoichiometry map of the run: delta_s = sum_i(nu_ij c_i delta_is) / "
                                       "sum_i(nu_ij c_i), with nu_ij the coefficient of the parent in each species.")
        r = _write_table(ws, ["Signal", "Parent component ID", "Parent component name",
                              "Contributing species (coefficient)"],
                         [[s["name"], s["parent_id"], s["parent_name"], s.get("contributing", "")]
                          for s in ident.signals], start_row=r,
                         filters=False, freeze=False, widths=[18, 22, 26, 34]) + 1
    # 6. Constraints actually used
    r = _section(ws, r, "Model constraints")
    rows = _constraints(record, ident, cfg)
    _write_table(ws, ["Constraint", "Value", "Applies to"], rows, start_row=r, filters=False, freeze=False,
                 widths=[34, 60, 30], wrap_cols=(2,))
    ws.column_dimensions["A"].width = max(ws.column_dimensions["A"].width or 0, 30)
    ws.column_dimensions["B"].width = max(ws.column_dimensions["B"].width or 0, 24)


def _constraints(record: RunRecord, ident: ModelIdentity, cfg: dict[str, Any]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    fixed = [str(p.get("id")) for p in record.parameters if _status_parts(p)[0] == "Fixed"]
    derived = [str(p.get("id")) for p in record.parameters if p.get("derived")]
    free = [str(p.get("id")) for p in record.parameters if _status_parts(p)[0] == "Free"]
    rows.append(["Free parameters", ", ".join(free) or "none", "Parameters"])
    rows.append(["Fixed parameters", ", ".join(fixed) or "none", "Parameters"])
    if derived:
        rows.append(["Derived parameters", ", ".join(derived), "Parameters"])
    bounded = [str(p.get("id")) for p in record.parameters
               if p.get("lower") is not None or p.get("upper") is not None]
    rows.append(["Bounds", ("finite bounds on " + ", ".join(bounded)) if bounded else "none (unbounded)",
                 "Parameters"])
    at_bound = [str(p.get("id")) for p in record.parameters if _status_parts(p)[1]]
    if at_bound:
        rows.append(["Active bounds at the solution", ", ".join(at_bound), "Parameters"])
    if record.module in ("spectroscopy", "nmr"):
        rows.append(["Constant parameterization", ident.convention or "Free", "Constants"])
        if ident.convention in ("Non-cooperative", "Statistical"):
            rows.append(["Cooperativity", "non-cooperative (statistical factors)", "Complexes"])
        nas = cfg.get("non_abs_species") or []
        if nas:
            ids = [f"Sp{int(i) + 1}" for i in nas if str(i).lstrip("-").isdigit()]
            rows.append(["Non-absorbing / unobserved species" if record.module == "spectroscopy" else
                         "Unobserved species", ", ".join(ids), "Species"])
        for key, label in (("mu", "Absorptivity regularization μ"), ("alpha_smooth", "Absorptivity smoothing α"),
                           ("delta_mode", "Absorptivity penalty mode"), ("nnls", "Non-negative absorptivities"),
                           ("absorptivity_constraints", "Absorptivity constraints")):
            if cfg.get(key) not in (None, "", 0, 0.0, False):
                rows.append([label, cfg.get(key), "Linear parameters"])
    if record.module == "kinetics":
        fixed_sp = [s["id"] for s in ident.species if s["role"].startswith("Fixed")]
        if fixed_sp:
            rows.append(["Species at fixed concentration", ", ".join(fixed_sp), "Species"])
        if cfg.get("nnls"):
            rows.append(["Non-negative spectral profiles (NNLS)", True, "Linear parameters"])
        logp = (record.result or {}).get("log_params") or []
        if logp:
            rows.append(["Optimized on log10 scale", ", ".join(map(str, logp)), "Parameters"])
    if record.module == "acid_base":
        mask = cfg.get("pka_fit_mask")
        if mask is not None:
            rows.append(["pKa fit mask", str(mask), "pKa"])
    return rows


# --------------------------------------------------------------------------- Uncertainty
_UNC_LABELS = {
    "method": "Method", "strategy": "Strategy", "bootstrap_type": "Bootstrap type", "resample_by": "Resampling unit",
    "n_resampling_units": "Number of units", "n_effective_units": "Effective units (least supported constant)",
    "seed": "Seed", "seed_mechanism": "Seed mechanism", "B": "Replicates requested (B)",
    "n_requested": "Replicates requested", "n_valid": "Replicates accepted", "n_failed": "Replicates failed",
    "fail_policy": "Failure policy", "refit_strategy": "Refit strategy", "n_starts": "Starts per refit",
    "refit_limits": "Refit limits", "computed_at": "Computed at", "elapsed_s": "Elapsed (s)",
    "dof": "Degrees of freedom", "notes": "Notes", "ci_level": "Interval level", "interval": "Interval type",
    "acceptance": "Acceptance criteria", "warnings": "Warnings",
}


def _ws_uncertainty(wb, record: RunRecord) -> None:
    ws = wb.create_sheet("Uncertainty")
    st = _styles()
    methods = sorted({str(p.get("uncertainty_method")) for p in record.parameters if p.get("uncertainty_method")})
    weights = str(((record.result or {}).get("export_data") or {}).get("weights_mode")
                  or (record.config or {}).get("weights_mode") or "")
    rows: list[list[Any]] = [
        ["Run ID", record.run_id],
        ["SE in Parameters: origin", "; ".join(methods) or "No standard errors available"],
        ["SE in Parameters: scale", "refined scale of each parameter (see 'Scale of refined value')"],
        ["Conditions", "Analytic linearized estimate: conditional on the selected minimum" +
         ("; conditional on the final IRLS weights" if weights == "irls" else "") +
         ". Not a bootstrap or Monte Carlo interval."],
        ["Fixed parameters", "no SE (not estimated)"],
        ["Computed during export", "nothing (values are those of the run)"],
    ]
    r = _section(ws, 1, "Uncertainty of the fitted parameters")
    r = _write_table(ws, ["Field", "Value"], rows, start_row=r, filters=False, widths=[34, 110], wrap_cols=(2,)) + 1
    ea = record.error_analysis
    r = _section(ws, r, "Uncertainty analysis attached to this run")
    if not ea:
        ws.cell(row=r, column=1, value="Status").font = st["header"]
        ws.cell(row=r, column=2, value="Not performed (no bootstrap, Monte Carlo or explicit analysis was run "
                                       "for this calculation).").alignment = st["wrap"]
        return
    rows = [["Status", "Performed"],
            ["Role", "Separate analysis; its values are reported here and do not replace the SE in Parameters"]]
    for key, label in _UNC_LABELS.items():
        if key in ea and ea[key] is not None:
            value = ea[key]
            if isinstance(value, list):
                value = "\n".join(str(v) for v in value)
            rows.append([label, round(value, 1) if key == "n_effective_units" else _cell_value(value)])
    r = _write_table(ws, ["Field", "Value"], rows, start_row=r, filters=False, freeze=False, widths=[34, 110],
                     wrap_cols=(2,)) + 1
    table = ea.get("parameters") or []
    if table and isinstance(table[0], dict):
        r = _section(ws, r, "Analysis results per parameter")
        header = list(table[0].keys())
        _write_table(ws, header, [[row.get(h) for h in header] for row in table], start_row=r, freeze=False,
                     filters=False, kinds=["text"] + ["generic"] * (len(header) - 1))


def _matrix_sheet(wb, name: str, matrix: Any, names: list[str], note: str) -> bool:
    try:
        import numpy as np

        m = np.asarray(matrix, dtype=float)
    except (TypeError, ValueError):
        return False
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.size == 0:
        return False
    names = names if len(names) == m.shape[0] else [f"p{i + 1}" for i in range(m.shape[0])]
    ws = wb.create_sheet(name)
    _write_table(ws, ["Parameter ID"] + names, [[names[i]] + [float(v) for v in m[i]] for i in range(m.shape[0])],
                 filters=False, kinds=["text"] + ["generic"] * m.shape[0])
    if name == "Correlation":
        for i in range(m.shape[0]):
            for j in range(m.shape[0]):
                ws.cell(row=i + 2, column=j + 2).number_format = "0.0000"
    ws.cell(row=m.shape[0] + 3, column=1, value=note).font = _styles()["muted"]
    if name == "Correlation" and m.shape[0] > 1:
        off = [(abs(m[i, j]), names[i], names[j]) for i in range(m.shape[0]) for j in range(i + 1, m.shape[0])
               if math.isfinite(m[i, j])]
        if off:
            v, a, b = max(off)
            ws.cell(row=m.shape[0] + 4, column=1,
                    value=f"Largest |correlation|: {v:.4f} ({a}, {b}).").font = _styles()["muted"]
    return True


# --------------------------------------------------------------------------- Diagnostics / Optimization
def _ws_diagnostics(wb, record: RunRecord) -> None:
    st = _styles()
    ws = wb.create_sheet("Diagnostics")
    order = {s: i for i, s in enumerate(DIAGNOSTIC_SECTIONS)}
    rows = sorted(record.diagnostics, key=lambda d: order.get(d["section"], 99))
    if not rows:
        ws.append(["No diagnostics were produced for this calculation."])
        return
    table = [[f"{order.get(d['section'], 98) + 1}. {d['section']}", d["check"], d["status"], d["details"],
              "technical" if d.get("technical") else ""] for d in rows]
    _write_table(ws, ["Section", "Check", "Status", "Details", "Level"], table, widths=[34, 46, 15, 100, 11],
                 wrap_cols=(4,))
    for i, d in enumerate(rows, start=2):
        ws.cell(row=i, column=3).fill = st["fill"]("solid", fgColor=STATUS_FILLS.get(d["status"], "FFFFFF"))
    record_rows = core_record_rows(record)
    if record_rows:
        r = len(rows) + 3
        ws.cell(row=r, column=1, value="Core validation record (technical)").font = st["h2"]
        ws.cell(row=r + 1, column=1,
                value="Every field of the scientific status and of the optimization validation, as returned by the "
                      "calculation core (machine-readable codes). The checks above are derived from it."
                ).font = st["muted"]
        r += 2
        for c, h in enumerate(["Record", "Field", "Value"], start=1):
            ws.cell(row=r, column=c, value=h).font = st["header"]
        for rec, key, value in record_rows:
            r += 1
            ws.cell(row=r, column=1, value=rec)
            ws.cell(row=r, column=2, value=key)
            cell = ws.cell(row=r, column=3, value=_cell_value(value))
            if isinstance(value, float):
                cell.number_format = "General"


def core_record_rows(record: RunRecord) -> list[tuple[str, str, Any]]:
    """(record, field, value) of the core's scientific status and optimization validation."""
    res = record.result or {}
    ed = res.get("export_data") or {}
    out: list[tuple[str, str, Any]] = []
    status = res.get("scientific_status") or ed.get("scientific_status")
    if isinstance(status, dict) and "scientific_status" in status:
        from hmfit_core.utils.scientific_status import status_rows

        out += [("Scientific status", str(k), v) for k, v in status_rows(status)]
    val = res.get("optimization_validation") or ed.get("optimization_validation")
    if isinstance(val, dict) and "validation_status" in val:
        from hmfit_core.optimization.validation import validation_rows

        out += [("Optimization validation", str(k), v if not isinstance(v, (list, dict)) else str(v))
                for k, v in validation_rows(val)]
    return out


OPTIMIZATION_KEYS = (
    "algorithm", "optimizer", "model_settings", "optimization_strategy", "strategy", "multi_start_runs",
    "multi_start_seeds", "multi_start_parallel", "weights_mode", "weighting_mode", "weighting_power",
    "weighting_normalize", "baseline_mode", "baseline_start", "baseline_end", "efa_enabled", "efa_eigenvalues",
    "eps_solver_mode", "mu", "delta_mode", "delta_rel", "alpha_smooth", "channels_mode", "channels_raw",
    "channels_resolved", "initial_k", "bounds", "fixed_mask", "method", "backend", "nnls", "data_type",
    "fit_signal", "sigma_pH", "sigma_E", "temperature", "ionic_strength", "kw", "pkw", "titrant_concentration",
    "initial_volume", "titrant_type", "analyte_concentration", "pka_initial", "pka_fit_mask",
)
# What the run reported (result or export data), when present.
RUN_REPORTED_KEYS = (
    "optimizer_method", "optimizer_used", "solver_used", "solver_model_settings", "jacobian", "jacobian_method",
    "fallback", "fallback_used", "weights_mode", "irls_cycles", "n_irls_cycles", "irls_converged",
    "multi_start_runs", "multi_start_best", "termination_reason", "message", "status", "nfev", "nit", "njev",
    "success", "uncertainty_status",
)


def _ws_optimization(wb, record: RunRecord) -> None:
    cfg = record.config or {}
    res = record.result or {}
    ed = res.get("export_data") or {}
    rows: list[list[Any]] = [["Requested", k, _cell_value(cfg[k])] for k in OPTIMIZATION_KEYS if k in cfg]
    rows.append(["As run", "optimizer (as run)", record.optimizer or "not reported"])
    seen = set()
    for src in (res, ed, res.get("optimizer_result") if isinstance(res.get("optimizer_result"), dict) else {}):
        for k in RUN_REPORTED_KEYS:
            v = src.get(k) if isinstance(src, dict) else None
            if k in seen or v is None or isinstance(v, (dict, list)) and not v:
                continue
            seen.add(k)
            rows.append(["As run", k, _cell_value(v)])
    ws = wb.create_sheet("Optimization")
    _write_table(ws, ["Origin", "Setting", "Value"], rows, filters=False, widths=[12, 36, 100], wrap_cols=(3,))


# --------------------------------------------------------------------------- Run_Info
def _ws_run_info(wb, record: RunRecord, payload: dict[str, Any] | None, digest: str | None,
                 policy: list[dict[str, Any]], mode: str, reproducible: bool, source_notes: list[str]) -> None:
    from .project import EXPORT_MODES, SCHEMA_VERSION

    rows: list[list[Any]] = [
        ["Run", "Run ID", record.run_id], ["Run", "Module", record.module_title],
        ["Run", "Technique", record.technique], ["Run", "Calculation", record.calculation_type],
        ["Run", "Status", record.status], ["Run", "Outcome", record.outcome], ["Run", "Started", record.created_at],
        ["Run", "Elapsed (s)", record.elapsed_s],
        ["Run", "Results source", "stored results (opened from file)" if record.source == "stored" else
         "computed in this session"],
        ["Software", "HM Fit version", record.versions.get("hmfit", "unknown")],
        ["Software", "Project schema version", SCHEMA_VERSION],
    ]
    for k, v in sorted(record.versions.items()):
        if k != "hmfit":
            rows.append(["Software", f"Version: {k}", v])
    rows.append(["Export", "Export mode", EXPORT_MODES.get(mode, mode)])
    if mode == "all":
        rows.append(["Export", "Scope of 'All source worksheets'", ALL_MODE_SCOPE])
    rows.append(["Export", "Reproducible from this workbook", "yes" if reproducible else "no"])
    if payload is not None:
        rows.append(["Export", "Exported at", payload.get("exported_at")])
        rows.append(["Export", "Seed mechanism", payload.get("seed_mechanism")])
    integ = (payload or {}).get("integrity") or {}
    files = {f.get("name"): f for f in ((payload or {}).get("inputs") or {}).get("files") or []}
    for p in policy:
        name = p.get("file")
        f = files.get(name) or {}
        rows.append(["Input", "Source file", name])
        if p.get("kind") == "xlsx":
            rows.append(["Input", f"{name}: worksheets in the source", f"{p['sheets_total']}: "
                         + ", ".join(p.get("sheet_order") or [])])
            rows.append(["Input", f"{name}: worksheets used by the calculation",
                         ", ".join(p["required"]) if p.get("determined") and p.get("required") is not None else
                         "not determined (" + (p.get("reason") or "conservative") + ")"])
            rows.append(["Input", f"{name}: worksheets embedded", ", ".join(p.get("included") or []) or "none"])
            if p.get("excluded"):
                rows.append(["Input", f"{name}: worksheets not embedded", ", ".join(p["excluded"])])
        rows.append(["Hash", f"{name}: SHA-256 of the original file bytes", f.get("sha256_source")])
        rows.append(["Hash", f"{name}: SHA-256 of the embedded data", f.get("sha256_embedded")])
        if f.get("sha256_embedded_all_sheets"):
            rows.append(["Hash", f"{name}: SHA-256 of all worksheets as read at run time",
                         f["sha256_embedded_all_sheets"]])
    for m in ((payload or {}).get("inputs") or {}).get("missing") or []:
        rows.append(["Input", "Input file NOT embedded (not found at run time)", m])
    for n in source_notes:
        rows.append(["Input", "Source check", n])
    if integ:
        rows += [["Hash", "SHA-256 of the configuration", integ.get("config")],
                 ["Hash", "SHA-256 of the model", integ.get("model")],
                 ["Hash", "SHA-256 of the embedded inputs (all files)", integ.get("inputs")],
                 ["Hash", "SHA-256 of the stored results", integ.get("stored_results")]]
    if digest:
        rows.append(["Hash", "SHA-256 of the project (HMFit_Project payload)", digest])
    rows.append(["Hash", "Note", "SHA-256 values detect accidental modification; they are not a cryptographic proof "
                                 "of authorship or authenticity."])
    ws = wb.create_sheet("Run_Info")
    _write_table(ws, ["Group", "Field", "Value"], rows, filters=False, widths=[11, 48, 90], wrap_cols=(3,))


# --------------------------------------------------------------------------- experimental data
def _plan_visible_inputs(existing: set[str], inputs: dict[str, Any] | None) -> list[tuple[str, dict, dict]]:
    from .project import EXCEL_MAX_COLS, EXCEL_MAX_ROWS

    plan = []
    used = set(existing) | {"Summary", "Parameters", "Statistics", "Model", "Uncertainty", "Covariance",
                            "Correlation", "Diagnostics", "Optimization", "Run_Info", "HMFit_Project"}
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
            plan.append((name, f, s))
    return plan


def _ws_visible_inputs(wb, plan: list[tuple[str, dict, dict]]) -> None:
    from .project import decode_cell

    st = _styles()
    for name, _f, s in plan:
        ws = wb.create_sheet(name)
        ws.sheet_properties.tabColor = ACCENT
        for row in s.get("cells") or []:
            ws.append([_cell_value(decode_cell(v)) for v in row])
        for c in ws[1] if ws.max_row else []:
            if c.value is not None:
                c.font = st["header"]
        ws.freeze_panes = "A2"


# --------------------------------------------------------------------------- Summary
def _model_text(record: RunRecord, ident: ModelIdentity) -> str:
    if ident.kind == "equilibrium" and ident.species:
        return (f"{len(ident.components)} components (" + ", ".join(ident.component_labels()) + f"), "
                f"{len(ident.species)} species (Sp1–Sp{len(ident.species)}); constants: "
                f"{ident.convention or 'Free'}")
    if ident.kind == "kinetics" and ident.reactions:
        return (f"{len(ident.species)} species, {len(ident.reactions)} elementary reactions "
                f"(Rxn1–Rxn{len(ident.reactions)}); {ident.convention}")
    if record.module == "acid_base":
        return ", ".join(str(p["name"]) for p in record.parameters if not p.get("derived")) or "—"
    return "—"


ALL_MODE_SCOPE = ("All source worksheets: the cell values of every worksheet of the source workbook are included "
                  "as data; formats, formulas, charts and other objects of the original file are not copied, so "
                  "this is not an exact copy of the original file (its SHA-256 identifies it in Run_Info).")


def _ws_summary(wb, record: RunRecord, ident: ModelIdentity, sheets: list[str], reproducible: bool,
                missing: list[str], mode: str, policy: list[dict[str, Any]],
                exp_desc: dict[str, str] | None = None) -> None:
    exp_desc = exp_desc or {}
    from .project import EXPORT_MODES

    st = _styles()
    ws = wb.create_sheet("Summary", 0)
    ws.sheet_view.showGridLines = False
    for col, w in zip("ABCDEFGH", (30, 22, 18, 16, 16, 16, 14, 30)):
        ws.column_dimensions[col].width = w
    r = 1
    ws.cell(row=r, column=1, value="HM Fit — results report").font = st["title"]
    r += 2
    weighting = str(((record.result or {}).get("export_data") or {}).get("weights_mode")
                    or (record.config or {}).get("weights_mode") or (record.config or {}).get("weighting_mode") or "")
    n_free = len([p for p in record.parameters if _status_parts(p)[0] == "Free"])
    info = [("HM Fit version", record.versions.get("hmfit", "unknown")), ("Run ID", record.run_id),
            ("Date and time", record.created_at), ("Technique", record.technique),
            ("Source file", record.data_name or "—"), ("Calculation", record.calculation_type),
            ("Model", _model_text(record, ident)),
            ("Datasets" if record.module == "kinetics" else "Points",
             record.n_experiments if record.n_experiments is not None else "—"),
            ("Valid observations", record.n_observations if record.n_observations is not None else "—"),
            ("Refined parameters", n_free), ("Optimizer", record.optimizer or "—"),
            ("Weighting", weighting or "—"), ("Status", record.status), ("Outcome", record.outcome),
            ("Export mode", EXPORT_MODES.get(mode, mode))]
    for k, v in info:
        ws.cell(row=r, column=1, value=k).font = st["header"]
        c = ws.cell(row=r, column=2, value=_cell_value(v))
        c.alignment = st["wrap"]
        if isinstance(v, int) and not isinstance(v, bool):
            c.number_format = "0"
        r += 1
    r += 1
    if record.warnings or record.notes:
        ws.cell(row=r, column=1, value="Scientific warnings and limitations").font = st["h2"]
        r += 1
        for label, items in (("Warning", record.warnings), ("Note", record.notes)):
            for w in items:
                ws.cell(row=r, column=1, value=label).font = st["header"]
                ws.cell(row=r, column=2, value=str(w)).alignment = st["wrap"]
                ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=8)   # prose only
                ws.row_dimensions[r].height = 30 if len(str(w)) > 110 else None
                r += 1
        r += 1
    ws.cell(row=r, column=1, value="Main parameters").font = st["h2"]
    r += 1
    rows = []
    for p in record.parameters[:60]:
        link = ident.parameters.get(str(p.get("id"))) or {}
        status, _b = _status_parts(p)
        fixed = status == "Fixed"
        rows.append([p.get("id"), link.get("species") or link.get("reaction") or "", _scale(record, p, ident),
                     p.get("value"), None if fixed else p.get("se"), None if fixed else p.get("rel_se_pct"),
                     status, p.get("units") or ""])
    kind = "generic" if record.module == "kinetics" else "log"
    r = _write_table(ws, ["Parameter ID", "Species / reaction", "Scale", "Refined value", "SE",
                          "Relative SE (%)", "Status", "Units"], rows, start_row=r,
                     kinds=["text", "text", "text", kind, "se_log" if kind == "log" else kind, "percent", "text",
                            "text"], filters=False, freeze=False) + 1
    main = [s for s in record.statistics if s.get("kind") == "main"]
    if main:
        ws.cell(row=r, column=1, value="Global statistics").font = st["h2"]
        r += 1
        r = _write_table(ws, ["Statistic", "Value", "Unit"], [[s["name"], s["value"], s.get("unit", "")]
                                                            for s in main],
                         start_row=r, kinds=["text", "generic", "text"], filters=False, freeze=False) + 1
    ws.cell(row=r, column=1, value="Reproducibility").font = st["h2"]
    r += 1
    used = []
    for p in policy:
        if p.get("kind") == "xlsx":
            used.append(f"{p['file']}: {len(p.get('included') or [])} of {p['sheets_total']} worksheets embedded "
                        f"({', '.join(p.get('included') or [])})")
    text = ("This workbook contains the HMFit_Project sheet: open it with “Open HM Fit results…” (Import Config) "
            "to restore the data, model, initial values, bounds and settings of this run and repeat it with "
            "Process Data. The original experimental file is not needed." if reproducible else
            "Not reproducible from this workbook alone: " + "; ".join(missing or ["the project data is missing"]))
    extra = [("Scope", ALL_MODE_SCOPE)] if mode == "all" and used else []
    for label, value in [("Status", text)] + [("Data embedded", u) for u in used] + extra:
        ws.cell(row=r, column=1, value=label).font = st["header"]
        ws.cell(row=r, column=2, value=value).alignment = st["wrap"]
        ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=8)   # prose only
        ws.row_dimensions[r].height = 45 if len(value) > 110 else None
        r += 1
    r += 1
    ws.cell(row=r, column=1, value="Sheets in this workbook").font = st["h2"]
    r += 1
    for name in sheets:
        c = ws.cell(row=r, column=1, value=name)
        c.hyperlink = f"#'{name}'!A1"
        c.font = st["link"]
        desc = SHEET_DESCRIPTIONS.get(name) or exp_desc.get(name, "")
        ws.cell(row=r, column=2, value=desc).alignment = st["wrap"]
        ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=8)
        r += 1
    ws.page_setup.orientation = "portrait"
    ws.page_setup.fitToWidth = 1
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToHeight = 0


# --------------------------------------------------------------------------- module extras
def _nmr_extra_sheets(wb, record: RunRecord, ident: ModelIdentity) -> None:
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
        _write_table(ws, ["Point"] + names, rows, kinds=["count"] + ["generic"] * len(names), filters=False)
    w = ed.get("weights_used_for_fit")
    if w is not None and names:
        ws = wb.create_sheet("Signal_Weights")
        wv = np.asarray(w, float).ravel()
        parent = {s["name"]: s["parent_id"] for s in ident.signals}
        _write_table(ws, ["Signal", "Parent component ID", "Weight", "Weights mode"],
                     [[names[j] if j < len(names) else f"signal_{j + 1}",
                       parent.get(names[j] if j < len(names) else "", ""), float(wv[j]),
                       str(ed.get("weights_mode") or "")] for j in range(wv.size)],
                     kinds=["text", "text", "generic", "text"], filters=False)


def _source_notes(record: RunRecord, inputs: dict[str, Any] | None) -> list[str]:
    """Compare the source file on disk (if still there) with the run's snapshot."""
    from .project import sha256_file

    notes = []
    path = str((record.config or {}).get("file_path") or "")
    files = {f.get("name"): f for f in (inputs or {}).get("files") or []}
    if not path or not files:
        return notes
    name = os.path.basename(path)
    f = files.get(name)
    if f is None or not f.get("sha256_source"):
        return notes
    try:
        if not os.path.isfile(path):
            notes.append(f"{name}: no longer at its original location; the embedded snapshot of the run is used")
        elif sha256_file(path) != f["sha256_source"]:
            notes.append(f"{name}: CHANGED on disk since the run. This report and its embedded data are the snapshot "
                         "taken when the calculation started, not the current file.")
        else:
            notes.append(f"{name}: unchanged since the run (SHA-256 matches)")
    except OSError as exc:
        notes.append(f"{name}: could not be checked ({exc})")
    return notes


# --------------------------------------------------------------------------- entry point
FRONT_ORDER = ["Parameters", "Statistics", "Model", "Uncertainty", "Covariance", "Correlation", "Diagnostics",
               "Optimization", "Run_Info"]


def write_report_workbook(path: str | Path, record: RunRecord, *,
                          legacy: Callable[[Any], None] | None = None,
                          project_config: dict[str, Any] | None = None,
                          inputs: dict[str, Any] | None = None,
                          export_mode: str = "required") -> dict[str, Any]:
    """Write the results workbook of ``record``; returns a summary (sheets, reproducible, mode).

    ``legacy(writer)`` writes the historical technique sheets with a pandas ExcelWriter.
    ``project_config`` is the configuration to restore (input paths replaced by embedded
    tokens); ``inputs`` the input files embedded when the run started (the run's snapshot).
    ``export_mode``: "required" embeds and shows only the worksheets the calculation reads
    (recommended); "all" every worksheet of the source. Written atomically (temporary file +
    rename), so a failed export never leaves a half-written workbook at ``path``.
    """
    import pandas as pd

    from .project import EXPORT_ALL, build_payload, encode_payload, filter_inputs, write_project_sheet

    mode = export_mode if export_mode in ("required", EXPORT_ALL) else "required"
    ident = build_identity(record)
    record.extra["model_identity"] = ident.to_dict()
    if project_config is not None:
        inputs, policy = filter_inputs(project_config, inputs, mode)
    else:
        policy = []
    source_notes = _source_notes(record, inputs)
    path = Path(path)
    fd, tmp = tempfile.mkstemp(suffix=".xlsx", dir=str(path.parent if path.parent.exists() else None))
    os.close(fd)
    try:
        with pd.ExcelWriter(tmp, engine="openpyxl") as writer:
            if legacy is not None:
                legacy(writer)
            wb = writer.book
            for name in set(LEGACY_DUPLICATES.get(record.module, ())) | set(CONSOLIDATED_SHEETS):
                if name in wb.sheetnames:
                    del wb[name]
            for old, new in LEGACY_RENAMES.items():
                if old in wb.sheetnames:
                    wb[old].title = new
            if "Sheet" in wb.sheetnames and len(wb.sheetnames) > 1 and wb["Sheet"].max_row <= 1:
                del wb["Sheet"]
            _label_constant_scale(wb, ident)
            if record.module == "acid_base":
                _label_species_columns(wb, ident)
            legacy_names = list(wb.sheetnames)
            for name in legacy_names:
                try:
                    polish_legacy_sheet(wb[name], header_row=2 if _has_title_row(wb[name]) else 1)
                except Exception:
                    pass
            _ws_parameters(wb, record, ident)
            _ws_statistics(wb, record)
            _ws_model(wb, record, ident)
            _ws_uncertainty(wb, record)
            res = record.result or {}
            ed = res.get("export_data") or {}
            names = [p["id"] for p in record.parameters if not p.get("derived")]
            free_names = [p["id"] for p in record.parameters if not p.get("derived") and p.get("status") != "Fixed"]
            ea = record.error_analysis or {}
            cov = ea.get("covariance") if ea.get("covariance") is not None else res.get("covariance")
            if cov is None and "Covariance" not in wb.sheetnames:
                cov = ed.get("covariance_matrix")
            corr = ea.get("correlation") if ea.get("correlation") is not None else res.get("correlations")
            if corr is None and "Correlation" not in wb.sheetnames:
                corr = ed.get("correlation_matrix")
            origin = ("from the uncertainty analysis attached to this run" if ea.get("covariance") is not None
                      else "linearized (Jacobian) estimate of the fit, refined scale")
            for title, m in (("Covariance", cov), ("Correlation", corr)):
                if m is None:
                    continue
                if title in wb.sheetnames:          # a historical sheet of the module: keep, labelled
                    wb[title].title = f"Legacy_{title}"
                ids = free_names if len(free_names) == len(m) else names
                _matrix_sheet(wb, title, m, ids, f"{title} of the free parameters; origin: {origin}.")
            _ws_diagnostics(wb, record)
            _ws_optimization(wb, record)
            if record.module == "nmr":
                _nmr_extra_sheets(wb, record, ident)
            files = (inputs or {}).get("files") or []
            missing = list((inputs or {}).get("missing") or [])
            reproducible = project_config is not None and not missing
            if not files and record.module in ("spectroscopy", "nmr") and project_config is not None:
                reproducible = False
                missing = missing or ["the experimental input could not be embedded"]
            plan = _plan_visible_inputs(set(wb.sheetnames), inputs if project_config is not None else None)
            record.extra["visible_input_sheets"] = {name: {"file": f["name"], "sheet": s["name"], "first_row": 1}
                                                    for name, f, s in plan}
            export_info = {"mode": mode, "files": policy}
            record.extra["export"] = export_info
            payload = encoded = None
            if project_config is not None:
                payload = build_payload(record, project_config, inputs, export=export_info)
                encoded = encode_payload(payload)
            _ws_run_info(wb, record, payload, encoded[2] if encoded else None, policy, mode, reproducible,
                         source_notes)
            _ws_visible_inputs(wb, plan)
            front = FRONT_ORDER + [name for name, _f, _s in plan]
            order = [n for n in front if n in wb.sheetnames]
            order += [n for n in wb.sheetnames if n not in order]
            wb._sheets = [wb[n] for n in order]                     # noqa: SLF001 (openpyxl ordering)
            sheets = list(order)
            if project_config is not None:
                sheets.append("HMFit_Project")
            needed = {(p["file"], n) for p in policy if p.get("determined") and p.get("required") is not None
                      for n in p["required"]}
            exp_desc = {}
            for name, f, sh in plan:
                pol = next((p for p in policy if p["file"] == f["name"]), {})
                used_sheet = (f["name"], sh["name"]) in needed or not pol.get("determined") or pol.get("kind") != "xlsx"
                exp_desc[name] = ("Experimental worksheet used by the calculation, as read at run time." if used_sheet
                                  else "Source worksheet NOT used by the calculation (included by the 'All source "
                                       "worksheets' mode), as read at run time.")
            _ws_summary(wb, record, ident, sheets, reproducible, missing, mode, policy, exp_desc)
            if payload is not None:
                write_project_sheet(wb, payload, encoded)
            wb.active = 0
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return {"path": str(path), "sheets": ["Summary"] + sheets, "reproducible": reproducible, "mode": mode,
            "policy": policy, "source_notes": source_notes}


def _label_constant_scale(wb, ident: ModelIdentity) -> None:
    """Historical constants sheets: state the scale of the run's model in the header."""
    symbol = {"Free": "log10 β", "Step by step": "log10 K", "Non-cooperative": "log10 K1",
              "Statistical": "log10 K1"}.get(ident.convention)
    if not symbol:
        return
    for name in ("K_calculated", "Init_guess_K"):
        if name not in wb.sheetnames:
            continue
        ws = wb[name]
        for row in ws.iter_rows(min_row=1, max_row=3):
            for c in row:
                if isinstance(c.value, str) and "(see Model)" in c.value:
                    c.value = c.value.replace("log10 K or log10 β (see Model)", symbol)


def _label_species_columns(wb, ident: ModelIdentity) -> None:
    """Acid–base distributions: species columns read "Sp2 (HL)" (the chemical name kept)."""
    from .identity import _AB_AXIS_COLUMNS, species_header

    for name in ("Species_vs_pH", "Species_vs_Volume"):
        if name not in wb.sheetnames:
            continue
        ws = wb[name]
        row = 2 if _has_title_row(ws) else 1
        names = {sp["name"] for sp in ident.species}
        cells = [c for c in ws[row] if isinstance(c.value, str) and c.value not in _AB_AXIS_COLUMNS
                 and c.value in names]                       # axis columns (pH, pD, volume...) untouched
        for k, c in enumerate(cells):
            c.value = species_header(ident, c.value, k)


def _has_title_row(ws) -> bool:
    """Historical sheets written by ``format_sheet`` have a one-cell title above the header."""
    a1, b1 = ws.cell(row=1, column=1).value, ws.cell(row=1, column=2).value
    return isinstance(a1, str) and b1 is None and (ws.max_row or 0) >= 2 and ws.cell(row=2, column=1).value is not None


__all__ = ["write_report_workbook", "parameter_table", "number_format", "polish_legacy_sheet", "LEGACY_RENAMES",
           "SHEET_DESCRIPTIONS", "OPTIMIZATION_KEYS"]
