# SPDX-License-Identifier: GPL-3.0-or-later
"""Structured, versioned snapshot of one calculation (``RunRecord``).

A ``RunRecord`` is built once, when a calculation ends, from the configuration that was
sent to the core and the result the core returned.  It never refers to GUI widgets: if the
user edits the model, the bounds or the data file afterwards, the record (and everything
derived from it - the Results table, Diagnostics, Full report and the XLSX workbook) still
describes the calculation that was actually run.

The record holds:

* identification: run id, module, technique, time, elapsed time, software versions;
* ``config``: a JSON-safe deep copy of the configuration of the run;
* ``inputs``: the experimental input embedded at run time (see ``project``), so that the
  calculation can be repeated without the original files;
* ``parameters``, ``statistics``, ``diagnostics``: rows extracted from the structured
  result (never parsed from report text);
* ``result``: the core's result dict itself (read only, used by the exporters; not
  serialized into the project);
* ``error_analysis``: uncertainty analyses computed later for *this* run (attached by run
  id, never mixed with another run).
"""
from __future__ import annotations

import copy
import datetime as _dt
import math
import platform
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hmfit_core.utils.svd_reconstruction import (LEGACY_NOTE, METHOD_RECONSTRUCTED, UNCERTAINTY_SCHEMA,
                                                 legacy_reconstruction)

from .formatting import as_float

RUN_RECORD_SCHEMA = "hmfit.run_record"
RUN_RECORD_SCHEMA_VERSION = 1

MODULES = ("spectroscopy", "nmr", "acid_base", "kinetics")
MODULE_TITLES = {"spectroscopy": "Spectroscopy", "nmr": "NMR", "acid_base": "Acid–base", "kinetics": "Kinetics"}

# Diagnostic status vocabulary (never shown as None; never "passed" when not checked).
PASSED = "Passed"
WARNING = "Warning"
FAILED = "Failed"
NOT_ASSESSED = "Not assessed"
NOT_APPLICABLE = "Not applicable"
STATUSES = (PASSED, WARNING, FAILED, NOT_ASSESSED, NOT_APPLICABLE)

DIAGNOSTIC_SECTIONS = (
    "Numerical convergence",
    "Chemical and physical feasibility",
    "Mass balance",
    "Local optimality",
    "Parameter identifiability",
    "Uncertainty reliability",
    "Alternative minima",
    "Inner solver",
    "Numerical conditioning",
    "Computational performance",
)

# Outcome texts (the convergence of an optimizer is not a proof that a model is right).
OUTCOME_CONVERGED = "Optimization converged"
OUTCOME_LIMITATIONS = "Converged with limitations"
OUTCOME_WARNINGS = "Results available with warnings"
OUTCOME_FAILED = "Optimization failed"
OUTCOME_INVALID = "Results rejected by the validation checks"
OUTCOME_CANCELLED = "Calculation cancelled"


# --------------------------------------------------------------------------- helpers
def software_versions() -> dict[str, str]:
    versions = {"python": platform.python_version(), "platform": platform.platform(terse=True)}
    try:
        from hmfit_gui_qt.version import BUILD_COMMIT, VERSION

        versions["hmfit"] = str(VERSION)
        if BUILD_COMMIT:
            versions["commit"] = str(BUILD_COMMIT)
    except Exception:
        versions["hmfit"] = "unknown"
    for name in ("numpy", "scipy", "pandas", "openpyxl", "matplotlib"):
        try:
            module = __import__(name)
            versions[name] = str(getattr(module, "__version__", "unknown"))
        except Exception:
            pass
    return versions


def hmfit_version() -> str:
    return software_versions().get("hmfit", "unknown")


def json_safe(value: Any, *, _depth: int = 0) -> Any:
    """A deep, JSON-serializable copy: numpy -> lists/numbers, tuples -> lists, objects
    without a JSON form are dropped (returned as None) rather than stored by reference."""
    if _depth > 60:
        return None
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return json_safe(value.item(), _depth=_depth + 1)
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "fc":
            arr = np.where(np.isfinite(value), value, np.nan).astype(float)
            return [json_safe(v, _depth=_depth + 1) for v in arr.tolist()] if arr.ndim else json_safe(float(arr))
        return json_safe(value.tolist(), _depth=_depth + 1)
    if isinstance(value, dict):
        return {str(k): json_safe(v, _depth=_depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v, _depth=_depth + 1) for v in value]
    try:  # pandas objects
        import pandas as pd

        if isinstance(value, pd.DataFrame):
            return {"columns": [str(c) for c in value.columns], "data": json_safe(value.to_numpy(), _depth=_depth + 1)}
        if isinstance(value, pd.Series):
            return json_safe(value.to_list(), _depth=_depth + 1)
    except Exception:
        pass
    return None


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _bool_list(value: Any, n: int) -> list[bool]:
    raw = _as_list(value)
    return [bool(raw[i]) if i < len(raw) and raw[i] is not None else False for i in range(n)]


def _float_list(value: Any, n: int) -> list[float | None]:
    raw = _as_list(value)
    out = []
    for i in range(n):
        out.append(as_float(raw[i]) if i < len(raw) else None)
    return out


def noncoop_stages(derived, config, export_data) -> tuple[list[str], list[list[float]]]:
    """(species names, stoichiometry) of the stages 1..N of a non-cooperative series."""
    from .identity import _species_matrix

    cols = (derived or {}).get("species_by_j") if isinstance(derived, dict) else None
    M, labels = _species_matrix(config, export_data)
    if not cols or M is None or max(cols) >= M.shape[0]:
        return [], []
    coeffs = [[float(v) for v in M[int(c)]] for c in cols]
    return [species_formula(labels, c) if labels else "" for c in coeffs], coeffs


def _bound_pair(b: Any) -> tuple[float | None, float | None]:
    if isinstance(b, dict):
        return as_float(b.get("min")), as_float(b.get("max"))
    if isinstance(b, (list, tuple)) and len(b) >= 2:
        return as_float(b[0]), as_float(b[1])
    return None, None


def new_run_id(module: str, when: _dt.datetime | None = None) -> str:
    when = when or _dt.datetime.now()
    code = {"spectroscopy": "SPC", "nmr": "NMR", "acid_base": "AB", "kinetics": "KIN"}.get(module, "RUN")
    return f"{code}-{when:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"


# --------------------------------------------------------------------------- record
@dataclass
class RunRecord:
    module: str
    run_id: str
    status: str                                    # completed | failed | cancelled
    created_at: str
    technique: str = ""
    calculation_type: str = "fit"
    elapsed_s: float | None = None
    fit_number: int | None = None
    data_name: str = ""
    config: dict[str, Any] = field(default_factory=dict)
    inputs: dict[str, Any] | None = None
    parameters: list[dict[str, Any]] = field(default_factory=list)
    statistics: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    outcome: str = ""
    optimizer: str = ""
    n_observations: int | None = None
    n_experiments: int | None = None
    error_message: str = ""
    versions: dict[str, str] = field(default_factory=dict)
    results_text: str = ""
    error_analysis: dict[str, Any] | None = None
    source: str = "computed"                       # computed | stored (opened from a file)
    result: dict[str, Any] | None = field(default=None, repr=False, compare=False)
    extra: dict[str, Any] = field(default_factory=dict)
    # Not serialized: the configuration to restore (input paths -> embedded tokens) and the
    # core's own result object (identity used to match the module's last result).
    project_config: dict[str, Any] | None = field(default=None, repr=False, compare=False)
    core_result: Any = field(default=None, repr=False, compare=False)

    @property
    def ok(self) -> bool:
        return self.status == "completed" and self.outcome not in (OUTCOME_FAILED, OUTCOME_INVALID)

    @property
    def module_title(self) -> str:
        return MODULE_TITLES.get(self.module, self.module)

    def free_parameters(self) -> list[dict[str, Any]]:
        return [p for p in self.parameters if p.get("status") not in ("Fixed",) and not p.get("derived")]

    def attach_error_analysis(self, analysis: dict[str, Any], *, run_id: str | None = None) -> bool:
        """Attach an uncertainty analysis computed for this run (refused for another run)."""
        if run_id is not None and run_id != self.run_id:
            return False
        self.error_analysis = analysis
        self.diagnostics = [d for d in self.diagnostics if d.get("check") not in ANALYSIS_CHECKS]
        self.diagnostics += error_analysis_rows(analysis)
        return True

    def to_dict(self) -> dict[str, Any]:
        """Serializable form (without the core's raw result object)."""
        return {
            "schema": RUN_RECORD_SCHEMA, "schema_version": RUN_RECORD_SCHEMA_VERSION,
            "module": self.module, "run_id": self.run_id, "status": self.status, "created_at": self.created_at,
            "technique": self.technique, "calculation_type": self.calculation_type, "elapsed_s": self.elapsed_s,
            "fit_number": self.fit_number, "data_name": self.data_name, "outcome": self.outcome,
            "optimizer": self.optimizer, "n_observations": self.n_observations, "n_experiments": self.n_experiments,
            "error_message": self.error_message, "versions": dict(self.versions),
            "parameters": json_safe(self.parameters), "statistics": json_safe(self.statistics),
            "diagnostics": json_safe(self.diagnostics), "warnings": list(self.warnings), "notes": list(self.notes),
            "error_analysis": json_safe(self.error_analysis), "results_text": self.results_text,
            "source": self.source, "extra": json_safe(self.extra),
        }

    def _mark_previous_methods(self) -> None:
        """Stored runs of earlier versions are shown as they were written; the statistics that a
        later version defines in another way are pointed out."""
        if self.module != "spectroscopy" or self.versions.get("uncertainty_schema"):
            return
        if not legacy_reconstruction(self.config):
            return
        stat = {s.get("name"): as_float(s.get("value")) for s in self.statistics}
        n_obs, n_spec = stat.get("Number of observations"), stat.get("Spectra")
        if n_obs and n_spec and int(self.config.get("efa_eigenvalues") or 0) >= min(n_spec, n_obs / n_spec):
            return      # every singular value was kept: the data were not changed
        if LEGACY_NOTE not in self.warnings:
            self.warnings.insert(0, LEGACY_NOTE)
            self.diagnostics.append(_diag(DIAGNOSTIC_SECTIONS[5], "Uncertainty method of an earlier version", WARNING,
                                          LEGACY_NOTE))

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, config: dict[str, Any] | None = None,
                  inputs: dict[str, Any] | None = None) -> "RunRecord":
        keys = {f for f in cls.__dataclass_fields__ if f not in ("result", "config", "inputs", "project_config", "core_result")}
        kwargs = {k: copy.deepcopy(v) for k, v in dict(data).items() if k in keys}
        kwargs.setdefault("module", "spectroscopy")
        kwargs.setdefault("run_id", "unknown")
        kwargs.setdefault("status", "completed")
        kwargs.setdefault("created_at", "")
        rec = cls(**kwargs)
        rec.config = copy.deepcopy(config or {})
        rec.inputs = inputs
        rec._mark_previous_methods()
        return rec


# --------------------------------------------------------------------------- species naming
def _clean_component_label(label: str) -> str:
    text = str(label).strip()
    for prefix in ("T_", "t_", "C_", "c_", "Ct_", "CT_", "[", "tot_"):
        if text.startswith(prefix) and len(text) > len(prefix):
            text = text[len(prefix):]
    return text.rstrip("]").strip() or str(label)


def species_formula(labels: list[str], coeffs: list[float]) -> str:
    """Chemical-style name of a species from its stoichiometry (e.g. R + G -> RG, H + 2G -> HG2)."""
    names = [_clean_component_label(l) for l in labels]
    joiner = "" if all(len(n) <= 2 for n in names) else "·"
    parts = []
    for name, c in zip(names, coeffs):
        try:
            n = float(c)
        except (TypeError, ValueError):
            continue
        if n == 0:
            continue
        count = int(n) if float(n).is_integer() else n
        parts.append(f"{name}{'' if count == 1 else count}")
    return joiner.join(parts) or "?"


def _reaction_text(labels: list[str], coeffs: list[float], species: str) -> str:
    """Formation reaction of a complex species, e.g. R + G ⇌ RG."""
    if not labels or not coeffs or len(labels) != len(coeffs):
        return ""
    terms = []
    for label, c in zip(labels, coeffs):
        if not c:
            continue
        n = int(c) if float(c).is_integer() else c
        terms.append(f"{'' if n == 1 else n}{_clean_component_label(label)}")
    return " + ".join(terms) + (f" ⇌ {species}" if species else "")


def _equilibrium_species(config: dict[str, Any], export_data: dict[str, Any], n_params: int):
    """(species names, stoichiometry rows) of the complex species, one per constant."""
    modelo = export_data.get("modelo") if export_data.get("modelo") is not None else config.get("modelo")
    try:
        M = np.asarray(modelo, dtype=float)
    except (TypeError, ValueError):
        return [], []
    if M.ndim != 2 or M.size == 0:
        return [], []
    labels = [str(c) for c in (config.get("column_names") or export_data.get("column_names") or [])]
    # export modelo is components x species; config modelo is species x components
    if labels and M.shape[0] != len(labels) and M.shape[1] == len(labels):
        M = M.T
    n_comp = M.shape[0]
    if not labels or len(labels) != n_comp:
        labels = [f"C{i + 1}" for i in range(n_comp)]
    n_species = M.shape[1]
    first = n_species - n_params if n_params <= n_species else n_comp
    rows = [M[:, j].tolist() for j in range(max(first, 0), n_species)]
    return [species_formula(labels, r) for r in rows], rows


# --------------------------------------------------------------------------- parameters
def _parameter_row(**kw: Any) -> dict[str, Any]:
    row = {
        "id": "", "species": "", "reaction": "", "name": "", "parameterization": "", "units": "",
        "initial": None, "lower": None, "upper": None, "fixed": False, "value": None, "se": None,
        "rel_se_pct": None, "ci_low": None, "ci_high": None, "ci_level": None, "uncertainty_method": "",
        "status": "Free", "derived": False, "linear_value": None, "linear_se": None, "linear_name": "",
        "value_kind": "log", "notes": "",
    }
    row.update(kw)
    return row


def _status_of(fixed: bool, at_bound: bool, derived: bool = False) -> str:
    if derived:
        return "Derived"
    if fixed:
        return "Fixed"
    if at_bound:
        return "At bound"
    return "Free"


_PARAMETERIZATION = {
    "Free": "log10 β (cumulative formation constant)",
    "Step by step": "log10 K (stepwise constant)",
    "Non-cooperative": "log10 K1 (non-cooperative: statistical factors)",
    "Statistical": "log10 K1 (non-cooperative: statistical factors)",
}


def _noncoop_derived_rows(derived, k1, species, stoich, labels) -> list[dict[str, Any]]:
    """Derived constants of a non-cooperative series: K_j (step j) and beta of stage j, j >= 2.
    K1 itself is the refined parameter and is not repeated. Exact propagation: log K_j is
    log K1 plus a constant (same SE); log beta_j is j log K1 plus a constant (j times the SE)."""
    logk = [as_float(v) for v in derived.get("logK_by_j") or []]
    logb = [as_float(v) for v in derived.get("logbeta_by_j") or np.cumsum(logk).tolist()]
    se1 = k1["se"]
    step_rows, cum_rows = [], []
    for j in range(2, len(logk) + 1):
        sp = species[j - 1] if len(species) == len(logk) else ""
        cj = stoich[j - 1] if len(stoich) == len(logk) else []
        step = ""
        if cj:
            delta = [a - b for a, b in zip(cj, stoich[j - 2])]
            step = f"{species[j - 2]} + {_reaction_text(labels, delta, sp)}" if all(d >= 0 for d in delta) else ""
        code = "".join(_int_text(c) for c in cj) or f"1{j}"
        for rows, pid, name, v, m, reaction, what in (
                (step_rows, f"K{j}_derived", f"K{j}", logk[j - 1], 1, step, "stepwise, derived from K1"),
                (cum_rows, f"beta{code}_derived", f"β{code}", logb[j - 1], j, _reaction_text(labels, cj, sp),
                 "cumulative, derived from K1")):
            lin = 10.0 ** v if v is not None and abs(v) < 300 else None
            se = None if se1 is None else m * se1
            lin_se = math.log(10.0) * lin * se if (lin and se) else None
            symbol = name[0]
            rows.append(_parameter_row(
                id=pid, species=sp, name=name, parameterization=f"log10 {symbol} ({what})", units="log10 units", value=v,
                se=se, rel_se_pct=100.0 * lin_se / lin if lin_se else None, reaction=reaction,
                uncertainty_method="" if se is None else
                f"exact propagation: SE(log10 {name}) = {'' if m == 1 else f'{m}·'}SE(log10 K1)",
                status="Derived", derived=True, linear_value=lin, linear_se=lin_se, linear_name=symbol))
    return step_rows + cum_rows


def _int_text(c) -> str:
    return str(int(c)) if float(c).is_integer() else str(c)


def equilibrium_parameters(config: dict[str, Any], result: dict[str, Any]) -> list[dict[str, Any]]:
    """Spectroscopy and NMR: one row per equilibrium constant (+ derived constants)."""
    ed = result.get("export_data") or {}
    constants = list(result.get("constants") or [])
    values = _as_list(ed.get("k"))
    if not values:
        values = [c.get("log10K") for c in constants]
    n = len(values)
    names = [str(x) for x in (_as_list(ed.get("param_names")) or [c.get("name") for c in constants])]
    if len(names) != n:
        names = [f"K{i + 1}" for i in range(n)]
    se = _float_list(ed.get("SE_log10K") if ed.get("SE_log10K") is not None
                     else [c.get("SE_log10K") for c in constants], n)
    perc = _float_list(ed.get("percK") if ed.get("percK") is not None
                       else [c.get("percent_error") for c in constants], n)
    fixed = _bool_list(ed.get("fixed_mask") if ed.get("fixed_mask") is not None else
                       (config.get("fixed_mask") or config.get("k_fixed")), n)
    at_bound = _bool_list(ed.get("active_bound_mask"), n)
    initial = _float_list(ed.get("k_ini") if ed.get("k_ini") is not None else config.get("initial_k"), n)
    bounds = list(config.get("bounds") or [])
    for i in range(n):  # equal bounds fix a constant as well
        lo, hi = _bound_pair(bounds[i]) if i < len(bounds) else (None, None)
        if lo is not None and hi is not None and lo == hi:
            fixed[i] = True
    settings = str(ed.get("solver_model_settings") or config.get("model_settings") or "Free")
    user_settings = str(config.get("model_settings") or settings)
    species, stoich = _equilibrium_species(config, ed, n)
    # Non-cooperative: the constant belongs to the first stage, whatever the order of the species
    stages, stage_coeffs = noncoop_stages(result.get("derived_noncoop") or ed.get("derived_noncoop"), config, ed)
    if stages:
        species, stoich = stages[:1], stage_coeffs[:1]
    rows: list[dict[str, Any]] = []
    method = "Linearized covariance (Jacobian), variable projection"
    if str(result.get("weights_mode") or ed.get("weights_mode") or "") == "irls":
        method += "; conditional on the final IRLS weights"
    efa = ed.get("efa") or (result.get("statistics") or {}).get("efa")
    if efa:
        method = METHOD_RECONSTRUCTED
    for i in range(n):
        v = as_float(values[i])
        s = None if fixed[i] else se[i]
        if s is not None and s == 0.0 and not fixed[i]:
            s = None
        lin = 10.0 ** v if v is not None and abs(v) < 300 else None
        lin_se = (math.log(10.0) * lin * s) if (lin is not None and s is not None) else None
        rel = perc[i] if (s is not None and perc[i] is not None) else (100.0 * lin_se / lin if lin_se and lin else None)
        sp = species[i] if i < len(species) else ""
        coeffs = stoich[i] if i < len(stoich) else []
        is_binary_11 = len([c for c in coeffs if c]) == 2 and all(c in (0, 1) for c in coeffs)
        if user_settings == "Free" and coeffs and not is_binary_11:
            pname = "β" + "".join(str(int(c)) if float(c).is_integer() else str(c) for c in coeffs)
        else:
            pname = names[i]
        lo, hi = _bound_pair(bounds[i]) if i < len(bounds) else (None, None)
        rows.append(_parameter_row(
            id=names[i], species=sp, name=pname, parameterization=_PARAMETERIZATION.get(user_settings, user_settings),
            units="log10 units (K in M^-n)", initial=initial[i], lower=lo, upper=hi, fixed=fixed[i], value=v, se=s,
            rel_se_pct=None if fixed[i] else rel, uncertainty_method="" if fixed[i] or s is None else method,
            status=_status_of(fixed[i], at_bound[i]), linear_value=lin, linear_se=None if fixed[i] else lin_se,
            linear_name="β" if pname.startswith("β") else "K",
            reaction=_reaction_text(config.get("column_names") or [], coeffs, sp),
            notes="SE not reported: EFA keeps fewer singular values than independently absorbing species"
            if efa and not efa.get("rank_sufficient", True) and not fixed[i] else "",
        ))
    derived = result.get("derived_noncoop") or ed.get("derived_noncoop")
    if isinstance(derived, dict) and derived.get("logK_by_j") and rows:
        rows += _noncoop_derived_rows(derived, rows[0], stages, stage_coeffs, config.get("column_names") or [])
    return rows


_AB_UNITS = (("pka", "pKa units"), ("logbeta", "log10 units"), ("log_beta", "log10 units"), ("e0", "mV"),
             ("slope", "mV per pH unit"), ("pkw", "pK units"), ("conc", "M"), ("volume", "mL"))


def _ab_unit(name: str) -> str:
    key = name.lower().replace(" ", "").replace("β", "beta")
    for token, unit in _AB_UNITS:
        if token in key:
            return unit
    return ""


def acid_base_parameters(config: dict[str, Any], result: dict[str, Any]) -> list[dict[str, Any]]:
    ed = result.get("export_data") or {}
    table = list(ed.get("parameter_table") or [])
    eq = {str(r.get("parameter")): str(r.get("equilibrium") or "") for r in (ed.get("pka_table") or [])
          if isinstance(r, dict)}
    for c in result.get("constants") or []:
        if isinstance(c, dict) and c.get("equilibrium"):
            eq.setdefault(str(c.get("parameter")), str(c.get("equilibrium")))
    ctx = result.get("errors_context") or ed.get("errors_context") or {}
    names_ctx = [str(n) for n in ctx.get("parameter_names") or []]
    bounds_ctx = list(ctx.get("bounds") or [])
    init_raw = str(config.get("pka_initial") or "")
    initial = [as_float(x) for x in init_raw.split(",")] if init_raw else []
    rows = []
    for i, r in enumerate(table):
        if not isinstance(r, dict):
            continue
        name = str(r.get("parameter") or f"p{i + 1}")
        fixed = bool(r.get("fixed"))
        v, s = as_float(r.get("value")), as_float(r.get("stderr"))
        if fixed:
            s = None
        j = names_ctx.index(name) if name in names_ctx else None
        lo, hi = _bound_pair(bounds_ctx[j]) if j is not None and j < len(bounds_ctx) else (None, None)
        is_pka = name.lower().startswith("pka")
        core = str(r.get("core_parameter") or "")
        rows.append(_parameter_row(
            id=name, name=name, reaction=eq.get(name, ""), species="", core_name=core if core != name else "",
            parameterization="pKa (deprotonation, HM Fit convention)" if is_pka else "",
            units=_ab_unit(name), initial=initial[i] if is_pka and i < len(initial) else None, lower=lo, upper=hi,
            fixed=fixed, value=v, se=s, rel_se_pct=None,
            uncertainty_method="" if s is None else "Linearized covariance (Jacobian)",
            status=_status_of(fixed, False), value_kind="log" if (is_pka or "log" in name.lower()) else "generic"))
    # the order in which the run lists its constants (the acid-base workspace lists pKa₁, pKa₂...
    # after relabelling); rows not listed keep their place
    listed = [str(c.get("parameter")) for c in result.get("constants") or [] if isinstance(c, dict)]
    if rows and all(r["id"] in listed for r in rows):
        rows.sort(key=lambda r: listed.index(r["id"]))
    for r in ed.get("log_beta_table") or []:
        if not isinstance(r, dict):
            continue
        rows.append(_parameter_row(
            id=str(r.get("parameter")), name=str(r.get("parameter")), parameterization="log10 β (cumulative, derived)",
            units="log10 units", value=as_float(r.get("value")), status="Derived", derived=True,
            uncertainty_method="see Uncertainty (propagated) when an error analysis was run"))
    have = {str(r["id"]) for r in rows}
    for m in ed.get("medium_parameters") or []:       # e.g. a fixed apparent pKw
        if not isinstance(m, dict) or str(m.get("parameter")) in have:
            continue
        fixed = bool(m.get("fixed"))
        rows.append(_parameter_row(
            id=str(m.get("parameter")), name=str(m.get("parameter")), parameterization="medium parameter",
            units="pK units", value=as_float(m.get("value")), fixed=fixed, status=_status_of(fixed, False),
            notes=str(m.get("description") or "")))
    return rows


def kinetics_parameters(config: dict[str, Any], result: dict[str, Any]) -> list[dict[str, Any]]:
    err = result.get("parameter_errors") or {}
    names = [str(n) for n in (result.get("param_names") or err.get("parameter") or [])]
    params = result.get("params") or {}
    n = len(names)
    se = _float_list(err.get("se"), n)
    perc = _float_list(err.get("perc_err"), n)
    lo_ci, hi_ci = _float_list(err.get("ci_low"), n), _float_list(err.get("ci_high"), n)
    fixed = _bool_list(err.get("fixed") if err.get("fixed") is not None else result.get("fixed_mask"), n)
    level = as_float(err.get("ci_level"))
    units: dict[str, str] = {}
    try:
        from hmfit.kinetics.fit.rate_parameters import _rate_parameter_units

        units = _rate_parameter_units(result.get("model"), result.get("datasets") or [])
    except Exception:
        units = {}
    user = (config.get("params") if isinstance(config.get("params"), dict) else {}) or {}
    log_params = set(result.get("log_params") or [])
    reactions = {}
    try:
        for r in result["model"].reactions:
            side = lambda d: " + ".join(f"{n} {s}" if n != 1 else s for s, n in d.items()) or "∅"  # noqa: E731
            reactions.setdefault(r.k_name, f"{side(r.reactants)} → {side(r.products)}")
    except Exception:
        pass
    rows = []
    for i, name in enumerate(names):
        v = as_float(params.get(name))
        s = None if fixed[i] else se[i]
        u = user.get(name) or {}
        rows.append(_parameter_row(
            id=name, name=name, reaction=reactions.get(name, ""), units=units.get(name, ""),
            parameterization="log10 scale in the optimizer" if name in log_params else "linear",
            initial=as_float(u.get("value")), lower=as_float(u.get("min")), upper=as_float(u.get("max")),
            fixed=fixed[i], value=v, se=s, rel_se_pct=None if fixed[i] else perc[i],
            ci_low=None if fixed[i] else lo_ci[i], ci_high=None if fixed[i] else hi_ci[i],
            ci_level=level if not fixed[i] else None,
            uncertainty_method="" if s is None else "Linearized covariance (Jacobian)",
            status=_status_of(fixed[i], False), value_kind="linear",
            linear_value=None, linear_se=None))
        if v is not None and v > 0 and not name.lower().startswith(("ea", "dh", "ds")):
            rows[-1]["log10_value"] = math.log10(v)
    return rows


# --------------------------------------------------------------------------- statistics
def _stat(name: str, value: Any, unit: str = "", kind: str = "main", description: str = "",
          core: str = "") -> dict[str, Any]:
    """``core``: the name the core uses for this statistic (kept for traceability)."""
    return {"name": name, "value": value, "unit": unit, "kind": kind, "description": description, "core": core}


def _count_finite(value: Any) -> int | None:
    try:
        a = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return int(np.count_nonzero(np.isfinite(a))) if a.size else None


def statistics_rows(module: str, config: dict[str, Any], result: dict[str, Any]) -> list[dict[str, Any]]:
    ed = result.get("export_data") or {}
    st = result.get("statistics") or {}
    rows: list[dict[str, Any]] = []
    validation = result.get("optimization_validation") or ed.get("optimization_validation") or {}
    dof = ((validation.get("assessments") or {}).get("local_optimality") or {}).get("residual_dof")
    if module == "spectroscopy":
        unit = "absorbance (a.u.)"
        efa = st.get("efa") or ed.get("efa") or {}
        lof = "Lack of fit, 100·RSS/Σ(y−ȳ)²"
        ref = "Experimental minus calculated spectra" if efa else ""
        what = "experimental spectra, unweighted" if efa else "unweighted residuals"
        rows += [_stat(f"RMS ({what})", st.get("RMS"), unit, description=ref, core="RMS"),
                 _stat(f"MAE ({what})", st.get("MAE"), unit, description=ref, core="MAE"),
                 _stat("RSS (unweighted)", st.get("SSE"), f"{unit}²", description=ref, core="SSE"),
                 _stat("LOF", st.get("lof"), "%", description=lof + ("; experimental spectra" if efa else ""), core="lof")]
        if efa:
            rec, out = efa.get("reconstruction") or {}, efa.get("removed") or {}
            text = "Spectra reconstructed by EFA minus calculated: a measure of the fit, not of the experimental error"
            rows += [_stat("RMS (reconstructed spectra)", rec.get("RMS"), unit, "secondary", text),
                     _stat("RSS (reconstructed spectra)", rec.get("RSS"), f"{unit}²", "secondary", text),
                     _stat("LOF (reconstructed spectra)", rec.get("LOF"), "%", "secondary", text),
                     _stat("RMS discarded by EFA", out.get("RMS"), unit, "secondary",
                           "Experimental minus reconstructed spectra (noise and any signal that was discarded)"),
                     _stat("RSS discarded by EFA", out.get("RSS"), f"{unit}²", "secondary"),
                     _stat("Norm discarded by EFA", out.get("norm"), unit, "technical", "Frobenius norm"),
                     _stat("Sum of squares kept by EFA", 100.0 * float(efa.get("energy_kept_fraction") or 0.0), "%",
                           "technical", "Share of the sum of squares of the spectra, not a measure of chemical signal"),
                     _stat("EFA rank", f"{efa.get('rank')} of {efa.get('rank_max')}", "", "secondary",
                           "Singular values kept by the global truncated SVD; set by the user")]
        if as_float(st.get("RMS_weighted_fit")) is not None and st.get("RMS_weighted_fit") != st.get("RMS"):
            rows.append(_stat("RMS (weighted objective)", st.get("RMS_weighted_fit"), unit, "secondary",
                              "Quantity minimized by the optimizer" + ("; reconstructed spectra" if efa else
                              ": residuals multiplied by the per-wavelength weights")))
        if as_float(st.get("RMS_analytic_unconstrained_weighted")) is not None:
            rows.append(_stat("RMS (unconstrained analytic projection, weighted)",
                              st.get("RMS_analytic_unconstrained_weighted"), unit, "technical",
                              "Weighted residuals with the absorptivities re-projected by unconstrained least "
                              "squares at the final constants (reference for the epsilon constraint)",
                              core="RMS_analytic_unconstrained_weighted"))
        rows.append(_stat("Reduced variance s²", st.get("covfit"), f"{unit}²", "secondary", core="covfit"))
        rows.append(_stat("Number of observations", _count_finite(ed.get("Y")), "", "secondary",
                          "Absorbance values fitted (wavelengths × spectra)"))
        rows.append(_stat("Spectra", _count_finite(np.asarray(ed.get("C_T") or [[np.nan]], float)[:, 0])
                          if ed.get("C_T") else None, "", "secondary"))
        if dof is not None:
            rows.append(_stat("Degrees of freedom", dof, "", "secondary",
                              "Observations minus linear (absorptivities) and free nonlinear parameters"))
        if st.get("eigenvalues") is not None and not efa:
            rows.append(_stat("EFA eigenvalues used", st.get("eigenvalues"), "", "technical"))
        if st.get("dif_en_ct") is not None:
            rows.append(_stat("Legacy C-sum indicator", st.get("dif_en_ct"), "%", "technical",
                              "max over points of 100 − 100·Σ_species C / max(C_T,1): not a mass balance "
                              "(see Mass balance in Diagnostics)", core="dif_en_ct"))
    elif module == "nmr":
        unit = "ppm"
        table = {str(k): v for k, v in (ed.get("stats_table") or [])}
        n_obs = _count_finite(ed.get("Chemical_Shifts"))
        rows += [_stat("RMS (unweighted residuals)", table.get("RMS"), unit, core="RMS"),
                 _stat("MAE (unweighted residuals)", table.get("MAE"), unit, core="MAE")]
        uss = ed.get("unweighted_ssq")
        if as_float(uss) is not None:
            rows.append(_stat("RSS (unweighted)", uss, f"{unit}²"))
        wss = ed.get("weighted_ssq_fit")
        if as_float(wss) is not None and str(ed.get("weights_mode") or "unit") != "unit":
            rows.append(_stat("RSS (weighted objective)", wss, "", "secondary", "With the final per-signal weights"))
        rows.append(_stat("LOF", table.get("LOF"), "%", description="Lack of fit, 100·RSS/Σ(y−ȳ)²", core="LOF"))
        rows.append(_stat("Reduced variance s²", table.get("covfit"), f"{unit}²", "secondary", core="covfit"))
        rows.append(_stat("Number of observations", n_obs, "", "secondary", "Observed shifts (missing values excluded)"))
        rows.append(_stat("Spectra (titration points)", len(ed.get("Chemical_Shifts") or []) or None, "", "secondary"))
        if dof is not None:
            rows.append(_stat("Degrees of freedom", dof, "", "secondary",
                              "Observations minus estimable limiting shifts and free constants"))
        rows.append(_stat("Weights", str(ed.get("weights_mode") or result.get("weights_mode") or "unit"), "", "secondary",
                          core="weights_mode" if "weights_mode" in table else ""))
        if "Legacy C-sum indicator (%)" in table:
            rows.append(_stat("Legacy C-sum indicator", table.get("Legacy C-sum indicator (%)"), "%", "technical",
                              "max over points of 100 − 100·Σ_species C / max(C_T,1): not a mass balance "
                              "(see Mass balance in Diagnostics)", core="Legacy C-sum indicator (%)"))
        # the rest of the core's statistics table (settings are in the Optimization sheet)
        named = {r["core"] for r in rows if r.get("core")} | {"optimizer", "algorithm", "irls_cycles"}
        for key, value in table.items():
            if key in named:
                continue
            if key.startswith("weight "):
                rows.append(_stat(f"Final weight, signal {key[len('weight '):]}", value, "", "technical",
                                  "Weight of this signal in the final fit (1 = unit weights)", core=key))
            elif key == "objective_evaluations":
                rows.append(_stat("Objective evaluations", value, "", "technical",
                                  "Evaluations of the objective by the optimizer", core=key))
            else:
                rows.append(_stat(key, value, "", "technical", core=key))
    elif module == "acid_base":
        kind = str(st.get("analysis_kind") or ed.get("analysis_kind") or "")
        unit = str(st.get("RMS_unit") or {"potentiometry": "pH", "nmr": "ppm", "uvvis": "absorbance (a.u.)",
                                           "spectroscopy": "absorbance (a.u.)"}.get(kind, ""))
        res = np.asarray(ed.get("residuals") or [], float)
        res = res[np.isfinite(res)]
        rms = st.get("RMS") if st.get("RMS") is not None else (float(np.sqrt(np.mean(res ** 2))) if res.size else None)
        rows.append(_stat("RMS (residuals)", rms, unit))
        if res.size:
            rows.append(_stat("MAE (residuals)", float(np.mean(np.abs(res))), unit))
            rows.append(_stat("RSS", float(res @ res), f"{unit}²" if unit else ""))
        rows.append(_stat("χ² (weighted objective)", st.get("chi_square"), "", "secondary"))
        rows.append(_stat("Reduced χ²", st.get("reduced_chi_square"), "", "secondary"))
        n = st.get("N") if st.get("N") is not None else (int(res.size) if res.size else None)
        rows.append(_stat("Number of observations", n, "", "secondary"))
        if st.get("dof") is not None:
            rows.append(_stat("Degrees of freedom", st.get("dof"), "", "secondary"))
        rows.append(_stat("AIC", st.get("aic"), "", "technical"))
        rows.append(_stat("BIC", st.get("bic"), "", "technical"))
        rows.append(_stat("Residual lag-1 autocorrelation", st.get("residual_lag1_autocorrelation"), "", "technical"))
        rows.append(_stat("Analysis", kind, "", "secondary"))
    elif module == "kinetics":
        unit = ""
        try:
            units = {str(getattr(d, "signal_unit", "") or "") for d in result.get("datasets") or []}
            unit = units.pop() if len(units) == 1 else ""
        except Exception:
            unit = ""
        res = np.asarray(result.get("residuals") if result.get("residuals") is not None else [], float).ravel()
        res = res[np.isfinite(res)]
        rows.append(_stat("RMS (residuals)", st.get("RMS"), unit or "signal units"))
        if res.size:
            rows.append(_stat("MAE (residuals)", float(np.mean(np.abs(res))), unit or "signal units"))
        rows.append(_stat("RSS (SSQ)", result.get("ssq"), "", "main"))
        rows.append(_stat("Reduced variance s²", result.get("sigma2"), "", "secondary"))
        rows.append(_stat("Number of observations", int(res.size) if res.size else None, "", "secondary"))
        rows.append(_stat("Degrees of freedom", result.get("dof"), "", "secondary",
                          "Observations minus linear (spectral) and free kinetic parameters"))
        rows.append(_stat("Linear parameters", result.get("n_linear"), "", "technical"))
        rows.append(_stat("Datasets", len(result.get("datasets") or []) or None, "", "secondary"))
        serial = (result.get("diagnostics") or {}).get("residual_serial_correlation") or {}
        if serial:
            rows.append(_stat("Residual lag-1 autocorrelation", serial.get("r1"), "", "technical"))
    return [r for r in rows if r["value"] is not None and r["value"] != ""]


# --------------------------------------------------------------------------- diagnostics
_STATUS_MAP = {
    "passed": PASSED, "ok": PASSED, "verified": PASSED, "valid": PASSED, "identifiable": PASSED,
    "first_order_satisfied": PASSED, "none_found": PASSED, "excellent": PASSED, "good": PASSED,
    "linearized": PASSED, "no_improvement": PASSED, "no_improvement_found": PASSED, "true": PASSED,
    "warning": WARNING, "warn": WARNING, "poorly_conditioned": WARNING, "weakly_identified": WARNING,
    "found": WARNING, "better_found": WARNING, "improvement_found": WARNING, "conditional": WARNING, "limited": WARNING,
    "with_limitations": WARNING, "not_validated": WARNING, "locally_verified_with_limitations": WARNING,
    "failed": FAILED, "invalid": FAILED, "not_identifiable": FAILED, "critical": FAILED,
    "first_order_not_satisfied": FAILED, "not_available": FAILED, "false": FAILED,
    "not_assessed": NOT_ASSESSED, "not_run": NOT_ASSESSED, "unknown": NOT_ASSESSED, "none": NOT_ASSESSED,
    "not_applicable": NOT_APPLICABLE, "no_free_parameters": NOT_APPLICABLE,
}


def map_status(raw: Any) -> str:
    if raw is None:
        return NOT_ASSESSED
    if isinstance(raw, bool):
        return PASSED if raw else FAILED
    key = str(raw).strip().lower().replace(" ", "_").replace("-", "_")
    if key in _STATUS_MAP:
        return _STATUS_MAP[key]
    if key.startswith("analytic_conditional") or key.startswith("conditional"):
        return WARNING
    if key.startswith("not_validated"):
        return WARNING
    if key.startswith("locally_verified"):
        return PASSED if key == "locally_verified" else WARNING
    return NOT_ASSESSED


def _human(value: Any) -> str:
    if value is None:
        return "not reported"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, (list, tuple)):
        return ", ".join(_human(v) for v in value) if value else "none"
    return str(value).replace("_", " ")


def _diag(section: str, check: str, status: str, details: str = "", technical: bool = False,
          data: Any = None) -> dict[str, Any]:
    return {"section": section, "check": check, "status": status if status in STATUSES else NOT_ASSESSED,
            "details": details, "technical": bool(technical), "data": data}


#: rows of Diagnostics that belong to the analysis of the Errors tab (replaced with it)
ANALYSIS_CHECKS = ("Bootstrap of the Errors tab", "Errors tab: limitation")


def error_analysis_rows(analysis: dict[str, Any] | None) -> list[dict[str, Any]]:
    """What the attached uncertainty analysis resampled, and its limitations."""
    a = analysis or {}
    rows: list[dict[str, Any]] = []
    if a.get("resample_by"):
        eff = as_float(a.get("n_effective_units"))
        valid, asked = a.get("n_valid"), a.get("n_requested")
        det = [f"resampled by {a['resample_by']}: {a.get('n_resampling_units')} units"
               + (f", about {eff:.0f} effective" if eff is not None else "")]
        if valid is not None and asked:
            det.append(f"{valid} of {asked} replicates valid")
        det.append("conditional on the model, on the selected minimum and on the concentrations")
        short = valid is not None and asked and int(valid) < int(asked)
        rows.append(_diag(DIAGNOSTIC_SECTIONS[5], ANALYSIS_CHECKS[0],
                          WARNING if a.get("notes") or short else PASSED, "; ".join(det)))
    rows += [_diag(DIAGNOSTIC_SECTIONS[5], ANALYSIS_CHECKS[1], WARNING, str(n)) for n in a.get("notes") or []]
    return rows


def _residual_rows(module: str, ed: dict[str, Any]) -> list[dict[str, Any]]:
    """Correlation of the residuals (Spectroscopy and NMR): the assumption behind every SE."""
    from hmfit_core.utils.residual_diagnostics import WARN_R1, titration_residual_checks

    checks = titration_residual_checks(module, ed)
    rows = []
    for key, note, name in (("serial", "serial_note", "Residuals independent along the titration"),
                            ("channels", "channel_note", "Residuals independent between wavelengths")):
        d = checks.get(key)
        if not d:
            continue
        if d["level"] == "insufficient":
            rows.append(_diag(DIAGNOSTIC_SECTIONS[5], name, NOT_ASSESSED, "Too few points."))
        elif not checks[note] and d["r1"] >= WARN_R1:       # suspicious, but the statistic cannot decide
            rows.append(_diag(DIAGNOSTIC_SECTIONS[5], name, NOT_ASSESSED,
                              f"lag-1 autocorrelation {d['r1']:.2f}, too few points ({d['n_points']}) to decide: look at the "
                              "plot of the residuals"))
        else:
            text = checks[note]
            rows.append(_diag(DIAGNOSTIC_SECTIONS[5], name, WARNING if text else PASSED,
                              text or f"lag-1 autocorrelation {d['r1']:.2f} (about 0 for independent noise)"))
    return rows


def _assumption_rows(module: str, result: dict[str, Any], ed: dict[str, Any]) -> list[dict[str, Any]]:
    """Decisions that shape the fit and must be visible: the multi-start seeds (requested,
    used, origin), the species each kinetic NMR integral follows, and the components of a
    known-pH acid-base fit (docs/SCIENTIFIC_DEVELOPMENT_GUIDE.md, explicit decisions)."""
    S = DIAGNOSTIC_SECTIONS
    rows: list[dict[str, Any]] = []
    ms = ed.get("multistart") or result.get("multistart")
    if module in ("nmr", "spectroscopy", "kinetics") and isinstance(ms, dict):
        seeds = ", ".join(str(s) for s in ms.get("seeds_used") or [])
        det = (f"{ms.get('runs')} run(s); seeds used: {seeds} ({ms.get('seed_source')}"
               + ("; recorded, reused on replay" if ms.get("seed_source") == "generated" else "") + ")"
               + (f"; repeated: {ms.get('duplicate_seeds')}" if ms.get("duplicate_seeds") else "")
               + f"; strategy: {ms.get('strategy')}; {ms.get('selection')}")
        if ms.get("selected_run") and int(ms.get("runs") or 1) > 1:
            det += (f"; selected: run {ms['selected_run']}; equivalent runs: "
                    + ", ".join(str(v) for v in ms.get("equivalent_runs") or []))
        rows.append(_diag(S[6], "Multi-start seeds", WARNING if ms.get("duplicate_seeds") else PASSED, det, data=ms))
        if ms.get("equivalent_runs_differ"):
            rows.append(_diag(S[6], "Equivalent multi-start solutions", WARNING,
                              "Runs with the same objective have different parameters: the data do not tell these "
                              "solutions apart. The reported one is the lowest run index, not a better solution.",
                              data=ms.get("equivalent_runs")))
    for rec in result.get("signal_assignments") or []:
        det = "; ".join(f"{r['signal']}: {r['description']} [{', '.join(r['species_ids'])}]"
                        for r in rec.get("signals") or [])
        if (rec.get("technique") or "nmr_integrals") != "nmr_integrals":  # records without it predate the others
            seen = ", ".join(f"{n} [{i}]" for n, i in zip(rec.get("observed_species") or [],
                                                          rec.get("observed_species_ids") or []))
            silent = ", ".join(f"{n} [{i}]" for n, i in zip(rec.get("silent_species") or [],
                                                            rec.get("silent_species_ids") or []))
            text = "; ".join(t for t in (f"observed: {seen}" if seen else "",
                                         f"silent (contribution fixed at 0): {silent}" if silent else "", det) if t)
            what = "NMR spectra observation model" if rec.get("technique") == "nmr_full" else "Observed species"
            rows.append(_diag(S[4], f"{what} ({rec.get('dataset')})", PASSED if silent or det else NOT_APPLICABLE,
                              (text + ". " if text else "") + str(rec.get("observation_model") or ""), data=rec))
            continue
        neg = rec.get("negative_responses") or []
        if neg:
            det += (". Negative response factors (not physical for an integral; check the assignment, a missing "
                    "species, a baseline or phasing): " + "; ".join(neg))
        rows.append(_diag(S[4], f"NMR integral species ({rec.get('dataset')})", WARNING if neg else PASSED,
                          det + ". " + str(rec.get("observation_model") or ""), data=rec))
    conc = ed.get("sample_concentrations")
    if module == "acid_base" and isinstance(conc, dict) and conc.get("mode"):
        det = str(conc.get("description") or conc["mode"])
        for name, values in (conc.get("totals") or {}).items():
            det += f"; {name}: {min(values):.6g} to {max(values):.6g} M"
        if conc.get("mode") == "volumes":
            det += f"; V0 = {conc.get('initial_volume'):g}, V added up to {max(conc.get('added_volume')):g}"
        if conc.get("path_length") is not None:
            det += "; path length given"
        if conc.get("use"):
            det += f". Totals {conc['use']}"
        rows.append(_diag(S[4], "Sample concentrations", PASSED if conc["mode"] != "constant" else NOT_APPLICABLE,
                          det, data=conc))
    lay = ed.get("known_ph_layout")
    if module == "acid_base" and isinstance(lay, dict):
        held = ", ".join(f"{h['component']} ({h['component_id']}) pKa {h['pKa']}" for h in lay.get("held_components") or [])
        if lay.get("kind") == "nmr":
            what = "; ".join(f"{s['signal']}: {s['component']} ({s['component_id']})" for s in lay.get("signals") or [])
        else:
            what = "absorbing: " + ", ".join(f"{s['species']} ({s['component']})" for s in lay.get("absorbing_species") or [])
        det = (f"fitted: {lay.get('fitted_component')} ({lay.get('fitted_component_id')}); held at model values: "
               f"{held or 'none'}; {what}; design rank {lay.get('design_rank')} of {lay.get('design_columns')}"
               + (f". {lay['identifiability_note']}" if lay.get("identifiability_note") else ""))
        rows.append(_diag(S[4], "Known-pH components", WARNING if lay.get("identifiability_note") else PASSED,
                          det, data=lay))
    return rows


def diagnostics_rows(module: str, config: dict[str, Any], result: dict[str, Any]) -> list[dict[str, Any]]:
    ed = result.get("export_data") or {}
    sci = result.get("scientific_status") or ed.get("scientific_status") or {}
    val = result.get("optimization_validation") or ed.get("optimization_validation") or {}
    asm = val.get("assessments") or {}
    opt = result.get("optimizer_result") or {}
    ind = result.get("stability_indicator") or ed.get("stability_indicator") or {}
    rows: list[dict[str, Any]] = []
    S = DIAGNOSTIC_SECTIONS

    # 1. numerical convergence
    success = opt.get("success", result.get("success"))
    msg = opt.get("message") or result.get("message") or ""
    rows.append(_diag(S[0], "Optimizer reported success", map_status(success),
                      _human(msg) if msg else ("reported" if success is not None else "")))
    nc = asm.get("numerical_convergence") or {}
    if nc:
        det = []
        if nc.get("objective_improved") is not None:
            det.append(f"objective improved: {_human(nc.get('objective_improved'))}")
        if nc.get("returned_start") is not None:
            det.append(f"returned the starting point: {_human(nc.get('returned_start'))}")
        det += [str(r) for r in nc.get("reasons") or []]
        rows.append(_diag(S[0], "Numerical convergence assessment", map_status(nc.get("status")), "; ".join(det)))
    wm = str(result.get("weights_mode") or ed.get("weights_mode") or "")
    if module == "nmr":
        if wm in ("", "unit"):
            rows.append(_diag(S[0], "Weight iteration (IRLS)", NOT_APPLICABLE,
                              "Unit weights: a single optimization, no weight iteration."))
        else:
            diag = result.get("irls_diagnostics") or ed.get("irls_diagnostics") or {}
            stop = (val.get("diagnostics") or {}).get("irls_stop_reason") or diag.get("stop_reason")
            rows.append(_diag(S[0], "Weight iteration (IRLS)", WARNING if stop else NOT_ASSESSED,
                              f"cycles: {_human(result.get('irls_cycles') or ed.get('irls_cycles'))}; stop: "
                              f"{_human(stop)} (a stop criterion is not a proof of IRLS convergence)", data=diag))
    if module == "kinetics":
        diag = result.get("diagnostics") or {}
        for w in diag.get("convergence_warnings") or []:
            rows.append(_diag(S[0], "Convergence warning", WARNING, str(w)))
        for f in diag.get("multi_start_failed") or []:
            rows.append(_diag(S[0], "Multi-start run failed", WARNING, str(f)))

    # 2. feasibility
    fe = asm.get("feasibility") or {}
    if sci:
        rows.append(_diag(S[1], "Physical solution (non-negative, finite concentrations)",
                          map_status(sci.get("physical_solution_valid")),
                          "; ".join(str(r) for r in sci.get("invalid_reasons") or []) or ""))
        rows.append(_diag(S[1], "Speciation converged at every point", map_status(sci.get("speciation_converged"))))
    if fe:
        rows.append(_diag(S[1], "Constants inside the user bounds", map_status(fe.get("inside_user_bounds")),
                          "; ".join(str(r) for r in fe.get("reasons") or [])))
    at_bounds = (sci.get("diagnostics") or {}).get("constants_at_bounds") if sci else None
    if at_bounds:
        rows.append(_diag(S[1], "Constants at a bound", WARNING, _human(at_bounds)))
    if not sci and not fe:
        rows.append(_diag(S[1], "Physical and chemical feasibility", NOT_ASSESSED,
                          "This calculation does not report an independent feasibility check."))

    # 3. mass balance
    if sci:
        d = sci.get("diagnostics") or {}
        detail = ""
        if d.get("max_rel_balance_error") is not None:
            detail = (f"max relative error {float(d['max_rel_balance_error']):.3g} (tolerance "
                      f"{_human(d.get('balance_rtol'))}); component {d.get('worst_balance_component')}, "
                      f"point {d.get('worst_balance_point')}")
        rows.append(_diag(S[2], "Stoichiometric mass balance (independent check)",
                          map_status(sci.get("mass_balance_valid")), detail,
                          data={k: d.get(k) for k in ("max_abs_balance_error", "max_rel_balance_error",
                                                      "worst_balance_component", "worst_balance_point")}))
    elif module == "kinetics":
        rows.append(_diag(S[2], "Stoichiometric mass balance", NOT_APPLICABLE,
                          "Kinetic models conserve mass through the rate equations; no equilibrium balance."))
    else:
        rows.append(_diag(S[2], "Stoichiometric mass balance", NOT_ASSESSED))

    # 4. local optimality
    lo = asm.get("local_optimality") or {}
    if lo:
        det = []
        if lo.get("gauss_newton_dchi2") is not None:
            det.append(f"Gauss–Newton step would lower χ² by {float(lo['gauss_newton_dchi2']):.3g} "
                       f"(tolerance {_human(lo.get('tolerance'))})")
        det.append(str(lo.get("scope") or "local, first order; not a certificate of a global minimum"))
        rows.append(_diag(S[3], "First-order optimality", map_status(lo.get("status")), "; ".join(det)))
    polish = ed.get("local_optimality") or result.get("local_optimality")
    if isinstance(polish, dict) and polish.get("status") not in (None, "not_run"):
        rows.append(_diag(S[3], "Nelder–Mead polish from the final point (diagnostic)",
                          map_status(polish.get("status")),
                          f"status: {_human(polish.get('status'))}; evaluations: {_human(polish.get('evaluations'))}; "
                          "the reported constants are not changed by this check", technical=False, data=polish))
    if not lo and not polish:
        rows.append(_diag(S[3], "First-order optimality", NOT_ASSESSED))

    # 5. identifiability
    idf = asm.get("identifiability") or {}
    if idf:
        det = []
        if idf.get("rank") is not None:
            det.append(f"rank {idf.get('rank')} of {idf.get('n_free', '?')} free")
        if idf.get("scaled_condition") is not None:
            det.append(f"scaled Jacobian condition {float(idf['scaled_condition']):.3g}")
        if idf.get("weak_parameters"):
            det.append("weak: " + _human(idf.get("weak_parameters")))
        if idf.get("undetermined_parameters"):
            det.append("undetermined: " + _human(idf.get("undetermined_parameters")))
        det += [str(r) for r in idf.get("reasons") or []]
        rows.append(_diag(S[4], "Structural and practical identifiability", map_status(idf.get("status")), "; ".join(det)))
        se_lin = idf.get("se_linearized") or {}
        if se_lin:
            rows.append(_diag(S[4], "Screening SE (reduced Jacobian)", NOT_APPLICABLE,
                              "Identifiability screen only, not the reported standard error: "
                              + ", ".join(f"{k} {float(v):.4g}" for k, v in se_lin.items())
                              + ". It uses the Jacobian of the reduced (variable-projection) residual; the reported "
                                "SE uses the joint linearization of all fitted parameters.", technical=True,
                              data=se_lin))
    else:
        rows.append(_diag(S[4], "Structural and practical identifiability", NOT_ASSESSED))

    # 6. uncertainty reliability
    un = asm.get("uncertainty") or {}
    notes = []
    for src in (ed.get("uncertainty_notes"), result.get("uncertainty_notes")):
        notes += [str(n) for n in (src or []) if str(n).strip()]
    ustatus = result.get("uncertainty_status") or ed.get("uncertainty_status") or (sci or {}).get("uncertainty_status")
    if un:
        rows.append(_diag(S[5], "Uncertainty reliability", map_status(un.get("status")),
                          "; ".join([_human(un.get("technique_status"))] + [str(r) for r in un.get("reasons") or []])))
    if ustatus:
        rows.append(_diag(S[5], "Uncertainty status reported by the core", map_status(ustatus), _human(ustatus)))
    for n in dict.fromkeys(notes):
        rows.append(_diag(S[5], "Note", WARNING, n))
    if not un and not ustatus and not notes:
        rows.append(_diag(S[5], "Uncertainty reliability", NOT_ASSESSED))
    rows += _residual_rows(module, ed)

    efa = ed.get("efa") or {}
    if efa:
        ok = efa.get("rank_sufficient", True)
        rows.append(_diag(S[5], "EFA: singular values kept", PASSED if ok else WARNING,
                          f"{efa.get('rank')} of {efa.get('rank_max')}, set by the user; "
                          f"{efa.get('absorbing_profiles')} independently absorbing species or groups. "
                          + ("The SE propagates the experimental noise through the truncated SVD." if ok else
                             "SE not reported: chemical signal may have been removed."), data=efa))
        out = efa.get("removed") or {}
        st7 = out.get("structure_above_noise")
        rows.append(_diag(S[5], "EFA: structure in the discarded part",
                          NOT_ASSESSED if st7 is None else (WARNING if st7 else PASSED),
                          "" if st7 is None else
                          f"first discarded singular value {float(out.get('largest_singular_value') or 0):.3g}; "
                          f"level expected from white noise {float(out.get('white_noise_edge') or 0):.3g}"))

    # 7. alternative minima
    am = asm.get("alternative_minima") or {}
    if am:
        det = f"scope: {_human(am.get('scope'))}" if am.get("scope") else ""
        if am.get("count"):
            det += f"; {am.get('count')} alternative(s) within Δχ² {_human(am.get('threshold_delta_chi2'))}"
        det = "; ".join([det.strip("; ")] + [str(r) for r in am.get("reasons") or []])
        rows.append(_diag(S[6], "Alternative minima search", map_status(am.get("status")), det.strip("; "),
                          data=am.get("alternatives")))
    elif module == "kinetics":
        eq = (result.get("diagnostics") or {}).get("equivalent_solutions") or []
        runs = int(result.get("multi_start_runs") or 1)
        rows.append(_diag(S[6], "Multi-start equivalent solutions",
                          (WARNING if eq else PASSED) if runs > 1 else NOT_ASSESSED,
                          f"{runs} start(s); equivalent solutions: {len(eq)}" if runs > 1 else
                          "A single start: other minima were not searched."))
    else:
        rows.append(_diag(S[6], "Alternative minima search", NOT_ASSESSED))

    # 8. inner solver
    if sci:
        inner = sci.get("inner_solver_converged")
        rows.append(_diag(S[7], "Speciation (inner) solver converged",
                          map_status(inner) if inner is not None else NOT_ASSESSED,
                          "" if inner is not None else "No separate inner-solver flag was reported for this run.",
                          data={"inner_failures_during_optimization":
                                (sci.get("diagnostics") or {}).get("inner_failures_during_optimization")}))
    io = ed.get("inner_optimality") or result.get("inner_optimality")
    if isinstance(io, dict) and io:
        rows.append(_diag(S[7], "Spectral linear subproblem (absorptivities)", map_status(io.get("status")),
                          _human(io.get("reason")), data=io))
    neg = ed.get("negative_absorptivities") or result.get("negative_absorptivities")
    if isinstance(neg, dict) and "any_negative" in neg:
        # informative, never a validity verdict (see negative_absorptivity_report)
        rows.append(_diag(S[7], "Negative absorptivities (informative)",
                          WARNING if neg.get("any_negative") else PASSED,
                          str(neg.get("note") or "No channel with a negative absorptivity beyond rounding."),
                          data=neg))
    if module == "kinetics":
        rows.append(_diag(S[7], "ODE integration", NOT_ASSESSED,
                          "Integrator failures stop the fit with an error; no per-step report is kept."))

    # 9. conditioning
    if ind:
        cond = as_float(ind.get("cond"))
        det = [f"condition number {cond:.3g}" if cond is not None else "condition number not reported"]
        if ind.get("max_abs_corr") is not None:
            det.append(f"max |correlation| {float(ind['max_abs_corr']):.3f}")
        if ind.get("rank_eff") is not None:
            det.append(f"effective rank {ind.get('rank_eff')} of {ind.get('p_free')}")
        if int(ind.get("p_free") or 0) == 1:
            det.append("with one free parameter the condition number is 1 by construction: it says nothing "
                       "about the precision of the constant")
        det += [str(r) for r in ind.get("reasons") or []]
        rows.append(_diag(S[8], "Parameter conditioning (correlation matrix)", map_status(ind.get("status")),
                          "; ".join(det), data={k: ind.get(k) for k in ("cond", "max_abs_corr", "rank_eff", "p_free")}))
    else:
        rows.append(_diag(S[8], "Parameter conditioning", NOT_ASSESSED))

    # 10. performance
    t = result.get("timings") or ed.get("timings") or {}
    nev = opt.get("objective_evaluations") or ed.get("objective_evaluations") or result.get("objective_evaluations")
    det = []
    if as_float(t.get("total_s")) is not None:
        det.append(f"core time {float(t['total_s']):.3g} s")
    if opt.get("iterations") is not None:
        det.append(f"optimizer iterations {opt.get('iterations')}")
    if nev is not None:
        det.append(f"objective evaluations (optimizer) {nev}")
    if opt.get("nfev") is not None and opt.get("nfev") != nev:
        det.append(f"residual calls incl. auxiliary checks {opt.get('nfev')}")
    if module == "kinetics":
        for key, label in (("nfev_total", "function evaluations"), ("njev_total", "Jacobian evaluations"),
                           ("multi_start_runs", "starts")):
            if result.get(key) is not None:
                det.append(f"{label} {result.get(key)}")
    rows.append(_diag(S[9], "Evaluations and time", NOT_APPLICABLE if det else NOT_ASSESSED, "; ".join(det),
                      data={"timings": t, "optimizer_result": opt}))
    rows += _assumption_rows(module, result, ed)
    return rows


def collect_warnings(result: dict[str, Any]) -> tuple[list[str], list[str]]:
    try:
        from hmfit_gui_qt.widgets.fit_status import collect_fit_warnings, collect_uncertainty_notes
    except Exception:  # pragma: no cover - the helpers have no Qt dependency
        return [], []
    warnings = collect_fit_warnings(result)
    sci = result.get("scientific_status") or (result.get("export_data") or {}).get("scientific_status")
    if isinstance(sci, dict):
        warnings += [str(w) for w in sci.get("warnings") or [] if str(w) not in warnings]
    return warnings, collect_uncertainty_notes(result)


def outcome_text(status: str, result: dict[str, Any] | None, warnings: list[str], notes: list[str]) -> str:
    if status == "cancelled":
        return OUTCOME_CANCELLED
    if status != "completed" or not isinstance(result, dict) or not bool(result.get("success", True)):
        return OUTCOME_FAILED
    ed = result.get("export_data") or {}
    sci = result.get("scientific_status") or ed.get("scientific_status")
    if isinstance(sci, dict) and sci.get("scientific_status") == "invalid":
        return OUTCOME_INVALID
    if warnings:
        return OUTCOME_WARNINGS
    val = result.get("optimization_validation") or ed.get("optimization_validation") or {}
    overall = str(val.get("overall_status") or "")
    if notes or overall in ("locally_verified_with_limitations", "not_verified"):
        return OUTCOME_LIMITATIONS
    return OUTCOME_CONVERGED


# --------------------------------------------------------------------------- builder
_TECHNIQUE = {"spectroscopy": "UV-Vis spectroscopy", "nmr": "NMR chemical shifts", "kinetics": "Kinetics"}


def _technique(module: str, config: dict[str, Any], result: dict[str, Any] | None) -> str:
    if module == "acid_base":
        kind = str(((result or {}).get("statistics") or {}).get("analysis_kind") or
                   ((result or {}).get("export_data") or {}).get("analysis_kind") or config.get("data_type") or "")
        return {"potentiometry": "Acid–base · potentiometry", "nmr": "Acid–base · NMR vs pH",
                "uvvis": "Acid–base · UV-Vis vs pH", "spectroscopy": "Acid–base · UV-Vis vs pH",
                "speciation": "Acid–base · speciation"}.get(kind, "Acid–base")
    return _TECHNIQUE.get(module, module)


def _data_name(module: str, config: dict[str, Any]) -> str:
    import os

    path = str(config.get("file_path") or "")
    if path:
        return os.path.basename(path)
    datasets = config.get("datasets")
    if isinstance(datasets, list) and datasets:
        names = [str(d.get("name") if isinstance(d, dict) else getattr(d, "name", "")) for d in datasets]
        return ", ".join(n for n in names if n)[:120]
    titrations = config.get("titrations")
    if isinstance(titrations, list) and titrations:
        t = titrations[0] if isinstance(titrations[0], dict) else {}
        return str(t.get("name") or os.path.basename(str(t.get("source_path") or "")))
    return ""


def build_run_record(module: str, config: dict[str, Any] | None, result: dict[str, Any] | None, *,
                     status: str = "completed", elapsed_s: float | None = None, error_message: str = "",
                     fit_number: int | None = None, inputs: dict[str, Any] | None = None,
                     started_at: _dt.datetime | None = None, run_id: str | None = None) -> RunRecord:
    """Snapshot of one calculation (independent copies; no reference to GUI state)."""
    if module not in MODULES:
        raise ValueError(f"unknown module {module!r}")
    config = config or {}
    when = started_at or _dt.datetime.now()
    res = result if isinstance(result, dict) else None
    if res is not None and not bool(res.get("success", True)) and status == "completed":
        status = "failed"
        error_message = error_message or str(res.get("message") or res.get("error") or "")
    rec = RunRecord(module=module, run_id=run_id or new_run_id(module, when), status=status,
                    created_at=when.astimezone().isoformat(timespec="seconds"), elapsed_s=elapsed_s,
                    fit_number=fit_number, error_message=str(error_message or ""), versions=software_versions())
    if module == "spectroscopy":       # how the statistics and SE of this run are defined
        rec.versions["uncertainty_schema"] = UNCERTAINTY_SCHEMA
    rec.config = json_safe(copy.deepcopy(config)) if isinstance(config, dict) else {}
    rec.inputs = inputs
    rec.technique = _technique(module, config, res)
    rec.data_name = _data_name(module, config)
    rec.result = res
    if res is None:
        rec.outcome = OUTCOME_CANCELLED if status == "cancelled" else OUTCOME_FAILED
        return rec
    rec.results_text = str(res.get("results_text") or "")
    try:
        if module in ("spectroscopy", "nmr"):
            rec.parameters = equilibrium_parameters(config, res)
        elif module == "acid_base":
            rec.parameters = acid_base_parameters(config, res)
        else:
            rec.parameters = kinetics_parameters(config, res)
    except Exception as exc:  # never lose the run because one table could not be built
        rec.notes.append(f"Parameter table unavailable: {exc}")
    try:
        rec.statistics = statistics_rows(module, config, res)
    except Exception as exc:
        rec.notes.append(f"Statistics unavailable: {exc}")
    try:
        rec.diagnostics = diagnostics_rows(module, config, res)
    except Exception as exc:
        rec.notes.append(f"Diagnostics unavailable: {exc}")
    warnings, notes = collect_warnings(res)
    rec.warnings = warnings
    rec.notes = list(dict.fromkeys(rec.notes + notes))
    rec.outcome = outcome_text(status, res, warnings, notes)
    opt = res.get("optimizer_result") or {}
    ed = res.get("export_data") or {}
    rec.optimizer = " · ".join(str(x) for x in (
        config.get("optimizer") or res.get("optimizer_method") or (res.get("statistics") or {}).get("optimizer"),
        config.get("algorithm") if module in ("spectroscopy", "nmr") else None) if x)
    for s in rec.statistics:
        if s["name"] == "Number of observations":
            rec.n_observations = int(s["value"]) if as_float(s["value"]) is not None else None
    if module == "kinetics":
        rec.n_experiments = len(res.get("datasets") or []) or None
    elif module in ("spectroscopy", "nmr"):
        ct = ed.get("C_T")
        rec.n_experiments = len(ct) if ct is not None else None
    _ = opt
    return rec


__all__ = [
    "RunRecord", "build_run_record", "new_run_id", "json_safe", "software_versions", "hmfit_version",
    "species_formula", "map_status", "DIAGNOSTIC_SECTIONS", "STATUSES", "PASSED", "WARNING", "FAILED",
    "NOT_ASSESSED", "NOT_APPLICABLE", "MODULES", "MODULE_TITLES",
    "OUTCOME_CONVERGED", "OUTCOME_LIMITATIONS", "OUTCOME_WARNINGS", "OUTCOME_FAILED", "OUTCOME_INVALID",
]
