# SPDX-License-Identifier: GPL-3.0-or-later
"""Universal identifiers of a run's model, for the presentation layer only.

* components ``C1..Cn``  - the independent components of the model, in the order of the
  model's columns (concentration columns of the data);
* species    ``Sp1..Spm`` - every species of the full model, in the order of the model's
  rows (the core's convention: the free components first, then the complexes);
* reactions  ``Rxn1..Rxnr`` - every elementary reaction of a kinetic mechanism, in the
  order the core expands them (a reversible reaction gives a forward and a reverse entry).

Identifiers are fixed by the full model used in the run and never renumbered: a subset
(observed species, absorbing species, a selection) keeps the identifiers of its members.
The user's names (column headers, species of a mechanism, NMR signals) are kept as
metadata next to the identifiers; nothing is invented (no formulas, charges or protonation
states). Internal NumPy indexing is untouched: this module only translates indices into
labels when a report is written.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# How the equilibrium core uses its constants (hmfit_core.solvers: _prepare_K_numeric).
EQUILIBRIUM_CONVENTIONS = {
    "Free": ("log10 β", "Cumulative formation constant β of the species from its free components"),
    "Step by step": ("log10 K", "Stepwise constant: log10 β of the species is the cumulative sum of the "
                                "log10 K of the complexes up to it, in model order"),
    "Non-cooperative": ("log10 K1", "Non-cooperative (statistical) series: one log10 K1; the other stepwise "
                                    "constants follow from statistical factors (derived)"),
    "Statistical": ("log10 K1", "Non-cooperative (statistical) series: one log10 K1; the other stepwise "
                                "constants follow from statistical factors (derived)"),
}


def component_id(i: int) -> str:
    return f"C{i + 1}"


def species_id(i: int) -> str:
    return f"Sp{i + 1}"


def reaction_id(i: int) -> str:
    return f"Rxn{i + 1}"


def _num(x: float) -> str:
    x = float(x)
    return str(int(x)) if x.is_integer() else repr(x)


def composition_text(coeffs: list[float], comp_ids: list[str]) -> str:
    """Formal composition from the stoichiometry, e.g. "C1 + 2 C2" (negative and
    non-integer coefficients kept as they are)."""
    terms = []
    for c, cid in zip(coeffs, comp_ids):
        c = float(c)
        if c == 0:
            continue
        if c == 1:
            terms.append(cid)
        elif c == -1:
            terms.append(f"-{cid}")
        else:
            terms.append(f"{_num(c)} {cid}")
    text = " + ".join(terms).replace("+ -", "- ")
    return text or "(no component)"


@dataclass
class ModelIdentity:
    module: str
    kind: str                                         # equilibrium | kinetics | acid_base | none
    components: list[dict[str, Any]] = field(default_factory=list)   # id, name
    species: list[dict[str, Any]] = field(default_factory=list)      # id, name, coeffs, role, ...
    reactions: list[dict[str, Any]] = field(default_factory=list)    # id, equation, rate_law, ...
    parameters: dict[str, dict[str, Any]] = field(default_factory=dict)  # parameter id -> links
    signals: list[dict[str, Any]] = field(default_factory=list)      # NMR: name, parent id/name
    convention: str = ""
    convention_text: str = ""
    orientation: str = ""
    notes: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ labels
    def species_labels(self, indices: list[int] | None = None) -> list[str]:
        """Species IDs of the given 0-based indices of the full model (a subset keeps its IDs)."""
        if indices is None:
            indices = list(range(len(self.species)))
        return [species_id(int(i)) for i in indices]

    def component_labels(self) -> list[str]:
        return [c["id"] for c in self.components]

    def species_name(self, sid: str) -> str:
        for s in self.species:
            if s["id"] == sid:
                return s.get("name") or ""
        return ""

    def to_dict(self) -> dict[str, Any]:
        from .run_record import json_safe

        return json_safe({k: getattr(self, k) for k in ("module", "kind", "components", "species", "reactions",
                                                         "parameters", "signals", "convention", "convention_text",
                                                         "orientation", "notes")})


# --------------------------------------------------------------------------- equilibrium
def _species_matrix(config: dict[str, Any], export_data: dict[str, Any]) -> tuple[np.ndarray | None, list[str]]:
    """(species x components matrix, component names) of the full model of the run."""
    labels = [str(c) for c in (config.get("column_names") or export_data.get("column_names") or [])]
    raw = config.get("modelo")
    from_export = False
    if raw is None:
        raw = export_data.get("modelo")
        from_export = True
    try:
        M = np.asarray(raw, dtype=float)
    except (TypeError, ValueError):
        return None, labels
    if M.ndim != 2 or M.size == 0:
        return None, labels
    # The configuration stores species x components; the core's export stores the transpose.
    if from_export or (labels and M.shape[1] != len(labels) and M.shape[0] == len(labels)):
        M = M.T
    return M, labels


def _equilibrium_identity(record) -> ModelIdentity:
    cfg = record.config or {}
    res = record.result or {}
    ed = res.get("export_data") or {}
    ident = ModelIdentity(module=record.module, kind="equilibrium")
    M, labels = _species_matrix(cfg, ed)
    if M is None:
        ident.notes.append("The stoichiometric matrix of the run is not available.")
        return ident
    n_species, n_comp = M.shape
    if len(labels) != n_comp:
        if labels:
            ident.notes.append("Component names do not match the model columns; names left empty.")
        labels = [""] * n_comp
    ident.components = [{"id": component_id(j), "name": labels[j]} for j in range(n_comp)]
    comp_ids = ident.component_labels()
    settings = str(ed.get("solver_model_settings") or cfg.get("model_settings") or "Free")
    ident.convention = settings
    ident.convention_text = EQUILIBRIUM_CONVENTIONS.get(settings, ("", settings))[1]
    ident.orientation = ("Rows: species (Sp IDs); columns: components (C IDs); entry = stoichiometric "
                         "coefficient of the component in the species.")
    nas = {int(x) for x in (cfg.get("non_abs_species") or ed.get("non_absorbent_species") or [])
           if str(x).lstrip("-").isdigit()}
    observed_label = "Not observed (non-absorbing)" if record.module == "spectroscopy" else "Not observed"
    # The core takes the first n_comp species as the free components (log10 β = 0). Which
    # component each one is follows from its own row of the matrix (a unit row e_j is C_j),
    # never from its position: the rows may be in any order.
    free_of = free_component_of_rows(M)
    for i in range(n_species):
        coeffs = [float(v) for v in M[i]]
        reference = i < n_comp
        j = free_of.get(i) if reference else None
        if reference and j is not None:
            name, role = labels[j], f"Free component {comp_ids[j]} (reference, log10 β = 0 by definition)"
        elif reference:
            name, role = "", "Reference species of the core (log10 β = 0) that is not a single free component"
        else:
            name, role = "", "Complex"
        ident.species.append({
            "id": species_id(i), "name": name, "coeffs": coeffs, "component": comp_ids[j] if j is not None else "",
            "composition": composition_text(coeffs, comp_ids), "role": role,
            "observed": observed_label if i in nas else "Observed",
            "parameter": "", "parameter_type": "", "status": "Reference" if reference else "",
        })
    if len(free_of) < n_comp:
        ident.notes.append("The first species of the matrix are not one free component each: their "
                           "correspondence with the components is not stated (not inferred).")
    # Constants -> species: the core prepends zeros for the components and assigns the
    # remaining constants to the complexes in model order.
    params = [p for p in record.parameters if not p.get("derived")]
    n_complex = n_species - n_comp
    symbol = EQUILIBRIUM_CONVENTIONS.get(settings, ("log10 K", ""))[0]
    if len(params) == n_complex:
        prev = None
        for k, p in enumerate(params):
            sp = ident.species[n_comp + k]
            sp["parameter"] = p.get("id") or ""
            sp["parameter_type"] = symbol
            sp["status"] = p.get("status") or ""
            eq, eq_note = _equilibrium_text(settings, sp, prev, comp_ids)
            ident.parameters[str(p.get("id"))] = {"species": sp["id"], "equilibrium": eq, "type": symbol,
                                                  "equilibrium_note": eq_note}
            prev = sp
    elif len(params) == 1 and n_complex >= 1 and settings in ("Non-cooperative", "Statistical"):
        der = res.get("derived_noncoop") or ed.get("derived_noncoop") or {}
        cols = [int(c) for c in der.get("species_by_j") or [] if int(c) < n_species]
        cols = cols if len(cols) == n_complex else list(range(n_comp, n_species))
        sp = ident.species[cols[0]]
        p = params[0]
        sp["parameter"], sp["parameter_type"], sp["status"] = p.get("id") or "", symbol, p.get("status") or ""
        ident.parameters[str(p.get("id"))] = {"species": sp["id"], "type": symbol,
                                              "equilibrium": f"{sp['composition']} ⇌ {sp['id']}", "equilibrium_note":
                                              "K1 of the statistical series; the other constants are derived"}
        derived = [q for q in record.parameters if q.get("derived")]
        steps = [q for q in derived if str(q.get("id")).startswith("K")]
        totals = [q for q in derived if str(q.get("id")).startswith("beta")]
        for m, c in enumerate(cols[1:]):
            s, before = ident.species[c], ident.species[cols[m]]
            s["parameter_type"], s["status"] = "derived (statistical factor)", "Derived"
            s["parameter"] = str(totals[m].get("id")) if m < len(totals) else ""
            for group, prev, kind in ((steps, before, "log10 K (derived)"), (totals, None, "log10 β (derived)")):
                if len(group) == len(cols) - 1:
                    eq, note = _equilibrium_text("Step by step", s, prev, comp_ids)
                    ident.parameters[str(group[m].get("id"))] = {"species": s["id"], "equilibrium": eq, "type": kind,
                                                                 "equilibrium_note": note}
    elif params:
        ident.notes.append(f"{len(params)} constants for {n_complex} complexes: the association of constants with "
                           "species is not stated (not inferred).")
    # NMR signals and their parent components: from the run's own snapshot when it has one
    # (signal_assignment, written by the core with the map actually used)
    for row in ed.get("signal_assignment") or []:
        if not isinstance(row, dict):
            continue
        ident.signals.append({"name": str(row.get("signal") or ""),
                              "parent_id": str(row.get("parent_id") or ""),
                              "parent_name": str(row.get("parent_name") or ""),
                              "contributing": ", ".join(str(x) for x in row.get("contributing_species") or [])})
    if not ident.signals:
        from hmfit_core.nmr_assignment import is_retired_label
        for sd in cfg.get("signal_data") or []:
            if not isinstance(sd, dict):
                continue
            parent = str(sd.get("parent") or "")
            j = labels.index(parent) if parent in labels else None
            if j is None and parent and is_retired_label(parent):
                parent = f"{parent} (retired automatic assignment; reassign before recalculating)"
            ident.signals.append({"name": str(sd.get("col_name") or ""),
                                  "parent_id": comp_ids[j] if j is not None else "",
                                  "parent_name": parent if j is not None else (parent or ""),
                                  "contributing": ""})
    if not ident.signals and record.module == "nmr":
        for name in cfg.get("signal_names") or ed.get("signal_names") or []:
            ident.signals.append({"name": str(name), "parent_id": "", "parent_name": "", "contributing": ""})
    return ident


def free_component_of_rows(M) -> dict[int, int]:
    """{row i: component j} for the reference rows (the first n_comp) that are the unit row
    e_j, each component used once; rows that are not, or a repeated component, are left out."""
    M = np.asarray(M, dtype=float)
    n_species, n_comp = M.shape
    out: dict[int, int] = {}
    for i in range(min(n_comp, n_species)):
        row = M[i]
        nz = np.flatnonzero(np.abs(row) > 0)
        if len(nz) == 1 and row[nz[0]] == 1.0:
            out[i] = int(nz[0])
    if len(set(out.values())) != len(out):
        return {}
    return out


def _equilibrium_text(settings: str, sp: dict[str, Any], prev: dict[str, Any] | None,
                      comp_ids: list[str]) -> tuple[str, str]:
    """Equilibrium of a constant, written only when the model makes it unambiguous."""
    coeffs = sp["coeffs"]
    if any(c < 0 for c in coeffs) or not any(coeffs):
        return "", "Not written: the composition has negative or no coefficients"
    if settings == "Free" or (settings == "Step by step" and prev is None):
        return f"{sp['composition']} ⇌ {sp['id']}", ""
    if settings == "Step by step" and prev is not None:
        delta = [a - b for a, b in zip(coeffs, prev["coeffs"])]
        if all(d >= 0 for d in delta) and any(delta):
            return f"{prev['id']} + {composition_text(delta, comp_ids)} ⇌ {sp['id']}", ""
        return "", f"K = β({sp['id']}) / β({prev['id']}) (core convention); no single stepwise reaction"
    return "", ""


# --------------------------------------------------------------------------- kinetics
def _kinetic_model(record):
    res = record.result or {}
    model = res.get("model")
    if model is not None and getattr(model, "reactions", None) is not None:
        return model
    text = str((record.config or {}).get("mechanism_text") or "")
    if not text.strip():
        return None
    try:
        from hmfit.kinetics.mechanism_editor.parser import parse_mechanism
        from hmfit.kinetics.model.kinetics_model import KineticsModel

        return KineticsModel(parse_mechanism(text))
    except Exception:
        return None


def _kinetics_identity(record) -> ModelIdentity:
    ident = ModelIdentity(module="kinetics", kind="kinetics")
    model = _kinetic_model(record)
    if model is None:
        ident.notes.append("The mechanism of the run is not available.")
        return ident
    mech = getattr(model, "mechanism", None)
    names = list(getattr(mech, "species", None) or [])
    fixed = set(getattr(mech, "fixed", None) or [])
    reactions = list(getattr(model, "reactions", []) or [])
    for r in reactions:   # species that appear only in reactions, in order of appearance
        for s in list(r.reactants) + list(r.products):
            if s not in names:
                names.append(s)
    sid = {name: species_id(i) for i, name in enumerate(names)}
    runs = [r for r in (record.result or {}).get("signal_assignments") or [] if r.get("mode")]
    n_runs = len(runs)
    for i, name in enumerate(names):
        seen = sum(name in (r.get("observed_species") or []) for r in runs)
        observed = ("" if not runs or name in fixed else "Observed" if seen == n_runs else
                    "Silent (contribution fixed at 0)" if seen == 0 else f"Observed in {seen} of {n_runs} runs")
        ident.species.append({"id": species_id(i), "name": name, "coeffs": None, "composition": "",
                              "role": "Fixed concentration (not integrated)" if name in fixed else "Dynamic",
                              "observed": observed, "parameter": "", "parameter_type": "", "status": ""})
    ident.orientation = ("Rows: reactions (Rxn IDs); columns: species (Sp IDs); entry = net stoichiometric "
                         "coefficient (products positive, reactants negative).")
    ident.convention = "mass action (each step treated as elementary)"
    ident.convention_text = ("Every step of the mechanism is modelled as an elementary reaction obeying the law of "
                             "mass action: r = k · Π [reactant]^ν, where ν is the reactant's stoichiometric "
                             "coefficient in that step (fixed-concentration species included). This is the "
                             "assumption of the kinetic model in HM Fit, which supports no other rate law; it is "
                             "not an experimental demonstration that the steps are elementary. A reversible step "
                             "is two reactions, forward and reverse, each with its own constant.")

    def side(d: dict[str, int]) -> str:
        return " + ".join((f"{_num(n)} {sid[s]}" if n != 1 else sid[s]) for s, n in d.items()) or "∅"

    for i, r in enumerate(reactions):
        rid = reaction_id(i)
        net = {s: 0.0 for s in names}
        for s, n in r.reactants.items():
            net[s] -= float(n)
        for s, n in r.products.items():
            net[s] += float(n)
        rate = f"r = {r.k_name}" + "".join(f" · [{sid[s]}]" + (f"^{_num(n)}" if n != 1 else "")
                                           for s, n in r.reactants.items())
        ident.reactions.append({
            "id": rid, "equation": f"{side(r.reactants)} → {side(r.products)}", "k_name": r.k_name,
            "rate_law": rate, "orders": {sid[s]: float(n) for s, n in r.reactants.items()},
            "net": [net[s] for s in names],
        })
        eq = ident.reactions[-1]["equation"]
        if r.k_name in ident.parameters:       # one constant shared by several steps (same order)
            link = ident.parameters[r.k_name]
            link["reaction"] += f", {rid}"
            link["equilibrium"] += f"; {eq}"
        else:
            ident.parameters[r.k_name] = {"reaction": rid, "type": "rate constant", "equilibrium": eq}
        temp = (getattr(mech, "temp_models", None) or {}).get(r.k_name)
        if temp is not None:       # Arrhenius / Eyring parameters of this rate constant
            for role, pname in (getattr(temp, "params", None) or {}).items():
                ident.parameters.setdefault(str(pname), {"reaction": rid, "equilibrium": eq,
                                                         "type": f"{getattr(temp, 'kind', 'temperature')} {role}"})
    return ident


# --------------------------------------------------------------------------- acid-base
# Columns of the core's distribution tables that are not species (exact names only).
_AB_AXIS_COLUMNS = {"pH", "volume_mL"}
_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_SUPERSCRIPTS = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻"


def _plain_species(text: str) -> str:
    """Species name without typographic subscripts and charge superscripts (H₂L⁻ -> H2L)."""
    t = str(text).strip().translate(_SUB)
    return "".join(ch for ch in t if ch not in _SUPERSCRIPTS).strip()


def _acid_base_species_rows(ed: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    table = ed.get("species_table")
    if isinstance(table, list) and table and all(isinstance(r, dict) and "name" in r for r in table):
        return [dict(r) for r in table], "structure"
    dist = ed.get("species_vs_pH")
    names: list[str] = []
    if isinstance(dist, dict):
        names = [str(k) for k in dist]
    elif isinstance(dist, list) and dist and isinstance(dist[0], dict):
        names = [str(k) for k in dist[0]]
    return [{"name": n} for n in names if n not in _AB_AXIS_COLUMNS], "columns"


def _acid_base_identity(record) -> ModelIdentity:
    ident = ModelIdentity(module="acid_base", kind="acid_base")
    ed = (record.result or {}).get("export_data") or {}
    rows, source = _acid_base_species_rows(ed)
    for i, r in enumerate(rows):
        ident.species.append({"id": species_id(i), "name": str(r.get("name") or ""), "coeffs": None,
                              "composition": "", "component": str(r.get("component") or ""),
                              "protons": r.get("protons"), "charge": r.get("charge"),
                              "role": "", "observed": "", "parameter": "", "parameter_type": "", "status": ""})
    if source == "columns" and rows:
        ident.notes.append("Species listed from the distribution table of the run (older result without the "
                           "species structure); protonation numbers are not stated.")
    cfg = record.config or {}
    ident.convention = "pKa (deprotonation)"
    ident.convention_text = str(cfg.get("pka_convention") or "pKa_i = -log10 Ka_i of the i-th deprotonation "
                                "(HM Fit convention); log10 β are cumulative protonation constants")
    # species by plain name (only names that occur once can be linked)
    by_name: dict[str, list[dict[str, Any]]] = {}
    for sp in ident.species:
        by_name.setdefault(_plain_species(sp["name"]), []).append(sp)
    components = {sp["component"] for sp in ident.species}
    for p in record.parameters:
        pid = str(p.get("id"))
        link = {"equilibrium": p.get("reaction") or "", "type": p.get("parameterization") or ""}
        eq = str(p.get("reaction") or "")
        if "⇌" in eq and "+" in eq.split("⇌", 1)[1]:
            acid = _plain_species(eq.split("⇌", 1)[0])
            base = _plain_species(eq.split("⇌", 1)[1].split("+", 1)[0])
            a, b = by_name.get(acid) or [], by_name.get(base) or []
            if len(a) == 1 and len(b) == 1 and (a[0]["protons"] is None or b[0]["protons"] is None
                                                or a[0]["protons"] - b[0]["protons"] == 1):
                link.update(species=a[0]["id"], equilibrium=f"{eq} [{a[0]['id']} ⇌ {b[0]['id']} + H⁺]")
                a[0]["parameter"] = ", ".join(x for x in (a[0]["parameter"], pid) if x)
        elif str(p.get("name") or "").lower().startswith("log_beta") and len(components) == 1:
            digits = "".join(ch for ch in str(p.get("name")) if ch.isdigit())
            n = int(digits) if digits else None
            target = [sp for sp in ident.species if sp["protons"] == n] if n is not None else []
            base = [sp for sp in ident.species if sp["protons"] == 0]
            if len(target) == 1 and len(base) == 1:
                h = f"{'' if n == 1 else f'{n} '}H⁺"
                link.update(species=target[0]["id"],
                            equilibrium=f"{base[0]['name']} + {h} ⇌ {target[0]['name']} "
                                        f"[{base[0]['id']} + {h} ⇌ {target[0]['id']}]")
                target[0]["parameter"] = ", ".join(x for x in (target[0]["parameter"], pid) if x)
        ident.parameters[pid] = link
    if not rows:
        ident.notes.append("Species of the protonation model are not listed by the core for this run.")
    return ident


def species_header(ident: ModelIdentity, name: str, position: int | None = None) -> str:
    """Readable column header "Sp2 (HL)" for a species column of the run."""
    if position is not None and 0 <= position < len(ident.species) and ident.species[position]["name"] == name:
        return f"{ident.species[position]['id']} ({name})"
    hits = [sp for sp in ident.species if sp["name"] == name]
    return f"{hits[0]['id']} ({name})" if len(hits) == 1 else name


def build_identity(record) -> ModelIdentity:
    """Identity of the model of ``record`` (a RunRecord); never raises."""
    try:
        if record.module in ("spectroscopy", "nmr"):
            return _equilibrium_identity(record)
        if record.module == "kinetics":
            return _kinetics_identity(record)
        if record.module == "acid_base":
            return _acid_base_identity(record)
    except Exception as exc:  # a report is still written, with the reason
        ident = ModelIdentity(module=record.module, kind="none")
        ident.notes.append(f"Model identity unavailable: {exc}")
        return ident
    return ModelIdentity(module=record.module, kind="none")


__all__ = ["ModelIdentity", "build_identity", "species_header", "component_id", "species_id", "reaction_id", "composition_text"]
