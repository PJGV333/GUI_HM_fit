"""Correspondence between the components of the equation editor and the experimental
concentration columns (input preparation only; the equations of the engine are untouched).

Rules:
* a name that matches a column (case-insensitive, same leading word) is paired with it;
* when exactly one equation component and one column are left, the pair is *inferred* and
  must be confirmed by the user;
* more than one unmatched name, duplicated names or different counts are never resolved
  silently: an explicit assignment from the user is required;
* an explicit assignment (equation name -> column name) is used when it is still a
  one-to-one map between the current names.

``permute_solver_inputs`` then orders the parsed model like the columns: component j of the
matrix is column j, and the free species are put in the same order, so free species j is
component j (the engine's convention: free components first, then the complexes).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

EXACT, INFERRED, EXPLICIT, UNRESOLVED, INCOMPATIBLE = "exact", "inferred", "explicit", "unresolved", "incompatible"


def component_key(label: object) -> str:
    """Comparison key of a name: its first word, lower case ("[R] (M)" -> "r")."""
    text = str(label or "").strip()
    match = re.search(r"\w+", text, flags=re.UNICODE)
    return (match.group(0) if match else text).strip().lower()


@dataclass
class ComponentMatch:
    status: str                                    # exact | inferred | explicit | unresolved | incompatible
    mapping: dict[str, str] = field(default_factory=dict)   # equation name -> column name (complete or partial)
    issues: list[str] = field(default_factory=list)

    @property
    def resolved(self) -> bool:
        return self.status in (EXACT, EXPLICIT)

    def message(self) -> str:
        if self.status == INFERRED:
            pairs = ", ".join(f"{e} → {c}" for e, c in self.mapping.items())
            return f"Assignment inferred from the remaining names: {pairs}. Confirm it, or change it."
        return " ".join(self.issues)


def _duplicates(names: Sequence[str]) -> list[str]:
    seen: dict[str, str] = {}
    dup = []
    for n in names:
        k = component_key(n)
        if k in seen:
            dup.append(n)
        seen.setdefault(k, n)
    return dup


def match_components(equation_names: Sequence[str], columns: Sequence[str],
                     explicit: Mapping[str, str] | None = None) -> ComponentMatch:
    eq = [str(n) for n in equation_names]
    cols = [str(c) for c in columns]
    if not eq or not cols:
        return ComponentMatch(INCOMPATIBLE, issues=["No components to assign."])
    dup_eq, dup_col = _duplicates(eq), _duplicates(cols)
    if dup_eq or dup_col:
        return ComponentMatch(INCOMPATIBLE, issues=[
            f"Duplicated component names ({', '.join(dup_eq + dup_col)}): rename them so that each "
            "name is unique."])
    if len(eq) != len(cols):
        return ComponentMatch(INCOMPATIBLE, issues=[
            f"The equations have {len(eq)} components ({', '.join(eq)}) and {len(cols)} concentration "
            f"columns are selected ({', '.join(cols)}): select one column per component."])
    if explicit:
        ex = {str(k): str(v) for k, v in explicit.items()}
        if set(ex) == set(eq) and sorted(ex.values()) == sorted(cols):
            return ComponentMatch(EXPLICIT, {e: ex[e] for e in eq})
    by_key = {component_key(c): c for c in cols}
    mapping = {e: by_key[component_key(e)] for e in eq if component_key(e) in by_key}
    rest_eq = [e for e in eq if e not in mapping]
    rest_col = [c for c in cols if c not in mapping.values()]
    if not rest_eq:
        return ComponentMatch(EXACT, mapping)
    if len(rest_eq) == 1:
        mapping[rest_eq[0]] = rest_col[0]
        return ComponentMatch(INFERRED, {e: mapping[e] for e in eq})
    return ComponentMatch(UNRESOLVED, mapping, issues=[
        f"Equation components {', '.join(rest_eq)} do not match the concentration columns "
        f"{', '.join(rest_col)}: assign each one explicitly."])


def column_order(equation_names: Sequence[str], columns: Sequence[str], mapping: Mapping[str, str]) -> list[int]:
    """perm[j] = index of the equation component assigned to column j."""
    eq = [str(n) for n in equation_names]
    inv = {str(v): str(k) for k, v in mapping.items()}
    return [eq.index(inv[str(c)]) for c in columns]


def _names(block: Any) -> list[str] | None:
    if isinstance(block, dict):
        block = block.get("names")
    if isinstance(block, (list, tuple, np.ndarray)):
        return [str(x) for x in list(block)]
    return None


def permute_solver_inputs(solver_inputs: dict[str, Any], perm: Sequence[int]) -> dict[str, Any]:
    """Parsed model with its components (matrix rows) and free species (first columns) put in
    the order ``perm``. Complexes, constants and the engine's equations are unchanged."""
    perm = [int(i) for i in perm]
    n = len(perm)
    if perm == list(range(n)):
        return solver_inputs
    out = dict(solver_inputs)
    block = dict(solver_inputs.get("solver_inputs") or {})
    model = np.asarray(block.get("modelo"), dtype=float)
    if model.ndim != 2 or model.shape[0] != n or model.shape[1] < n:
        raise ValueError("The parsed model does not have one row per component.")
    col_perm = perm + list(range(n, model.shape[1]))
    block["modelo"] = model[perm, :][:, col_perm]
    if block.get("ctot") is not None:
        ctot = np.asarray(block["ctot"], dtype=float)
        if ctot.ndim == 2 and ctot.shape[1] == n:
            block["ctot"] = ctot[:, perm]
    if block.get("nas") is not None:                   # species indices: free species moved
        new_index = {old: new for new, old in enumerate(col_perm)}
        block["nas"] = np.asarray([new_index.get(int(i), int(i)) for i in np.ravel(block["nas"])], dtype=int)
    if isinstance(block.get("components"), (list, tuple, np.ndarray)) and len(block["components"]) == n:
        block["components"] = [list(block["components"])[i] for i in perm]
    out["solver_inputs"] = block
    meta = solver_inputs.get("components_meta")
    if isinstance(meta, dict):
        m = dict(meta)
        for key in ("names", "species", "indices", "total_concentrations"):
            raw = meta.get(key)
            if raw is not None and len(list(raw)) == n:
                m[key] = [list(raw)[i] for i in perm]
        out["components_meta"] = m
    for key in ("species_names", "species"):           # free species first, then complexes
        raw = solver_inputs.get(key)
        if isinstance(raw, (list, tuple)) and len(raw) >= n:
            out[key] = [raw[i] for i in perm] + list(raw[n:])
    comps = solver_inputs.get("components")
    if isinstance(comps, dict):
        c = dict(comps)
        for key in ("names", "species", "indices", "total_concentrations"):
            raw = comps.get(key)
            if raw is not None and len(list(raw)) == n:
                c[key] = [list(raw)[i] for i in perm]
        out["components"] = c
    elif isinstance(comps, (list, tuple, np.ndarray)) and len(comps) == n:
        out["components"] = [list(comps)[i] for i in perm]
    return out


def solver_component_names(solver_inputs: Mapping[str, Any]) -> list[str]:
    names = _names(solver_inputs.get("components"))
    if names is None:
        names = _names((solver_inputs.get("solver_inputs") or {}).get("components")) or []
    return names


__all__ = ["ComponentMatch", "match_components", "column_order", "permute_solver_inputs", "component_key",
           "solver_component_names", "EXACT", "INFERRED", "EXPLICIT", "UNRESOLVED", "INCOMPATIBLE"]
