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
    for i in range(n_species):
        coeffs = [float(v) for v in M[i]]
        free = i < n_comp                                  # core convention: free components first
        ident.species.append({
            "id": species_id(i), "name": labels[i] if free else "", "coeffs": coeffs,
            "composition": composition_text(coeffs, comp_ids),
            "role": f"Free component {comp_ids[i]} (reference, log10 β = 0 by definition)" if free else "Complex",
            "observed": observed_label if i in nas else "Observed",
            "parameter": "", "parameter_type": "", "status": "Reference" if free else "",
        })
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
        sp = ident.species[n_comp]
        p = params[0]
        sp["parameter"], sp["parameter_type"], sp["status"] = p.get("id") or "", symbol, p.get("status") or ""
        ident.parameters[str(p.get("id"))] = {"species": sp["id"], "type": symbol,
                                              "equilibrium": "", "equilibrium_note":
                                              "K1 of the statistical series; see the derived constants"}
        for s in ident.species[n_comp + 1:]:
            s["parameter_type"], s["status"] = "derived (statistical factor)", "Derived"
    elif params:
        ident.notes.append(f"{len(params)} constants for {n_complex} complexes: the association of constants with "
                           "species is not stated (not inferred).")
    # NMR signals and their parent components
    for sd in cfg.get("signal_data") or []:
        if not isinstance(sd, dict):
            continue
        parent = str(sd.get("parent") or "")
        j = labels.index(parent) if parent in labels else None
        ident.signals.append({"name": str(sd.get("col_name") or ""),
                              "parent_id": comp_ids[j] if j is not None else "",
                              "parent_name": parent if j is not None else (parent or "")})
    if not ident.signals and record.module == "nmr":
        for name in cfg.get("signal_names") or ed.get("signal_names") or []:
            ident.signals.append({"name": str(name), "parent_id": "", "parent_name": ""})
    return ident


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
    for i, name in enumerate(names):
        ident.species.append({"id": species_id(i), "name": name, "coeffs": None, "composition": "",
                              "role": "Fixed concentration (not integrated)" if name in fixed else "Dynamic",
                              "observed": "", "parameter": "", "parameter_type": "", "status": ""})
    ident.orientation = ("Rows: reactions (Rxn IDs); columns: species (Sp IDs); entry = net stoichiometric "
                         "coefficient (products positive, reactants negative).")
    ident.convention = "mass action"
    ident.convention_text = ("Mass-action rate laws: r = k · Π [reactant]^order, with each order equal to the "
                             "reactant's stoichiometric coefficient in that elementary reaction.")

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
        ident.parameters.setdefault(r.k_name, {"reaction": rid, "type": "rate constant", "equilibrium": eq})
        temp = (getattr(mech, "temp_models", None) or {}).get(r.k_name)
        if temp is not None:       # Arrhenius / Eyring parameters of this rate constant
            for role, pname in (getattr(temp, "params", None) or {}).items():
                ident.parameters.setdefault(str(pname), {"reaction": rid, "equilibrium": eq,
                                                         "type": f"{getattr(temp, 'kind', 'temperature')} {role}"})
    return ident


# --------------------------------------------------------------------------- acid-base
def _acid_base_identity(record) -> ModelIdentity:
    ident = ModelIdentity(module="acid_base", kind="acid_base")
    ed = (record.result or {}).get("export_data") or {}
    dist = ed.get("species_vs_pH")
    names: list[str] = []
    if isinstance(dist, dict):
        names = [str(k) for k in dist]
    elif isinstance(dist, list) and dist and isinstance(dist[0], dict):
        names = [str(k) for k in dist[0]]
    skip = {"ph", "volume", "v", "point", "index", "titrant_volume", "volume_ml"}
    names = [n for n in names if n.strip().lower() not in skip and not n.lower().startswith(("ph", "volume"))]
    for i, n in enumerate(names):
        ident.species.append({"id": species_id(i), "name": n, "coeffs": None, "composition": "", "role": "",
                              "observed": "", "parameter": "", "parameter_type": "", "status": ""})
    cfg = record.config or {}
    ident.convention = "pKa (deprotonation)"
    ident.convention_text = str(cfg.get("pka_convention") or "pKa_i = -log10 Ka_i of the i-th deprotonation "
                                "(HM Fit convention); log10 β are cumulative protonation constants")
    for p in record.parameters:
        ident.parameters[str(p.get("id"))] = {"equilibrium": p.get("reaction") or "",
                                              "type": p.get("parameterization") or ""}
    if not names:
        ident.notes.append("Species of the protonation model are not listed by the core for this run.")
    return ident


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


__all__ = ["ModelIdentity", "build_identity", "component_id", "species_id", "reaction_id", "composition_text"]
