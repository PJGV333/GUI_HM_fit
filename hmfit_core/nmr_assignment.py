# SPDX-License-Identifier: GPL-3.0-or-later
"""Explicit parent-component assignment of NMR signals.

A signal s observed on a nucleus of component j is calculated as

    delta_s = sum_i (nu_ij * c_i * delta_is) / sum_i (nu_ij * c_i)

where nu_ij is the stoichiometric coefficient of component j in species i. The column of
the stoichiometry map for signal s is therefore column j of the model matrix: species that
do not contain component j (nu_ij = 0) contribute no limiting shift to that signal.

The parent of every signal is a decision of the researcher. Nothing here guesses it: a
missing, unknown or retired assignment ("Auto (1:1)", "Mezcla") raises
:class:`NMRAssignmentError`; there is no fallback to a vector of ones or to a column found
by name. An explicit ``stoichiometry_map`` (scientific scripts) is accepted as given after
its shape and values are checked.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Sequence

import numpy as np

#: placeholder of an unassigned signal in the GUI (never a valid parent)
UNASSIGNED_LABEL = "Select component…"
#: labels of the retired automatic options; a configuration that still holds them must be reassigned
RETIRED_PARENT_LABELS = ("Auto (1:1)", "Mezcla")


class NMRAssignmentError(ValueError):
    """The parent component of one or more NMR signals is missing or invalid."""

    def __init__(self, message: str, pending: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.pending = [str(p) for p in pending]


def _norm(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text if text is not None else "").strip())


def is_retired_label(text: Any) -> bool:
    t = _norm(text).lower()
    return t.startswith("auto") or t in {"mezcla", "mixture", _norm(UNASSIGNED_LABEL).lower()}


def missing_assignment_message(pending: Iterable[str]) -> str:
    names = ", ".join(str(p) for p in pending)
    return f"Assign a parent component to the following NMR signals before fitting: {names}."


def component_index(parent: Any, component_names: Sequence[str]) -> int | None:
    """Index of ``parent`` among ``component_names`` (exact name, surrounding blanks
    ignored); None for an empty, retired, unknown or ambiguous name."""
    p = _norm(parent)
    if not p or is_retired_label(p):
        return None
    hits = [i for i, name in enumerate(component_names) if _norm(name) == p]
    return hits[0] if len(hits) == 1 else None


def signal_parents_from_data(signal_names: Sequence[str], signal_data: Any) -> list[str]:
    """Parent text per signal (empty when absent) from the GUI's ``signal_data`` list."""
    by_name: dict[str, str] = {}
    for sd in signal_data or []:
        if isinstance(sd, dict):
            by_name[str(sd.get("col_name") or "")] = str(sd.get("parent") or "")
    return [by_name.get(str(s), "") for s in signal_names]


def pending_signals(signal_names: Sequence[str], parents: Sequence[Any],
                    component_names: Sequence[str]) -> list[str]:
    """Signals whose parent is not exactly one of ``component_names``."""
    out = []
    for i, s in enumerate(signal_names):
        p = parents[i] if i < len(parents) else ""
        if component_index(p, component_names) is None:
            out.append(str(s))
    return out


def build_stoichiometry_map(model_matrix: Any, component_names: Sequence[str],
                            signal_names: Sequence[str], parents: Sequence[Any]) -> np.ndarray:
    """Stoichiometry map, species x signals, from explicit parent components.

    ``model_matrix`` is species x components (the ``modelo`` of a configuration).
    Column s of the result is the model column of the parent of signal s.
    """
    M = np.asarray(model_matrix, dtype=float)
    if M.ndim != 2 or M.size == 0:
        raise NMRAssignmentError("The model matrix is empty: the signal assignments cannot be applied.")
    if M.shape[1] != len(component_names):
        raise NMRAssignmentError(
            f"The model has {M.shape[1]} components but {len(component_names)} concentration columns "
            "are selected: the signal assignments cannot be applied.")
    pending = pending_signals(signal_names, parents, component_names)
    if pending:
        raise NMRAssignmentError(missing_assignment_message(pending), pending)
    cols = []
    for s, p in zip(signal_names, parents):
        j = component_index(p, component_names)
        col = M[:, j]
        if not np.any(col != 0):
            raise NMRAssignmentError(
                f"Signal {s} is assigned to {component_names[j]}, which is not part of any species "
                "of the model.", [str(s)])
        cols.append(col)
    return np.column_stack(cols)


def check_stoichiometry_map(stoich: Any, n_species: int, n_signals: int) -> np.ndarray:
    """An explicit map as a species x signals array, or NMRAssignmentError.

    Accepted orientations: species x signals, or signals x species when that is not
    ambiguous (square maps must already be species x signals).
    """
    try:
        S = np.asarray(stoich, dtype=float)
    except (TypeError, ValueError) as exc:
        raise NMRAssignmentError(f"The stoichiometry map is not numeric: {exc}") from exc
    if S.ndim != 2 or S.size == 0:
        raise NMRAssignmentError("The stoichiometry map is empty or not a matrix.")
    if S.shape != (n_species, n_signals):
        if S.shape == (n_signals, n_species):
            S = S.T
        else:
            raise NMRAssignmentError(
                f"The stoichiometry map has shape {S.shape}; expected ({n_species} species x "
                f"{n_signals} signals).")
    if not np.all(np.isfinite(S)):
        raise NMRAssignmentError("The stoichiometry map contains non-finite values.")
    if np.any(S < 0):
        raise NMRAssignmentError("The stoichiometry map contains negative coefficients.")
    empty = [j for j in range(S.shape[1]) if not np.any(S[:, j] > 0)]
    if empty:
        raise NMRAssignmentError(
            f"The stoichiometry map gives no contributing species to signal column(s) {empty}.")
    return S


def resolve_nmr_stoichiometry(cfg: dict[str, Any]) -> tuple[list[list[float]], str]:
    """(map species x signals, source) for an NMR configuration, or NMRAssignmentError.

    * ``signal_data`` with parents (the GUI, saved projects): the map is rebuilt from the
      parents; a stored ``stoichiometry_map`` must agree with it (a map generated by the
      retired automatic option is never reused).
    * ``signal_parents`` (list aligned with ``signal_names``): same, for scripts.
    * only ``stoichiometry_map``: an explicit map from a scientific script, used after
      checking its shape and values.
    * none of these: error, nothing is assumed.
    """
    signal_names = [str(s) for s in cfg.get("signal_names") or []]
    component_names = [str(c) for c in cfg.get("column_names") or []]
    model = cfg.get("modelo") or []
    explicit = cfg.get("stoichiometry_map")
    if explicit is None:
        explicit = cfg.get("stoichiometry")
    has_explicit = explicit is not None and np.asarray(explicit, dtype=object).size > 0

    parents = None
    if cfg.get("signal_parents") is not None:
        parents = [str(p or "") for p in cfg.get("signal_parents") or []]
        source = "signal_parents"
    elif isinstance(cfg.get("signal_data"), list) and any(isinstance(d, dict) for d in cfg["signal_data"]):
        parents = signal_parents_from_data(signal_names, cfg.get("signal_data"))
        source = "signal_data"

    if parents is not None:
        S = build_stoichiometry_map(model, component_names, signal_names, parents)
        if has_explicit:
            try:
                E = np.asarray(explicit, dtype=float)
                if E.shape != S.shape and E.shape == S.T.shape:
                    E = E.T
            except (TypeError, ValueError):
                E = None
            if E is None or E.shape != S.shape or not np.array_equal(E, S):
                raise NMRAssignmentError(
                    "The stored stoichiometry map does not follow the explicit signal assignments "
                    "(it may have been generated by the retired automatic assignment). Remove it or "
                    "reassign the signals.")
        return S.tolist(), source
    if has_explicit:
        M = np.asarray(model, dtype=float)
        n_species = M.shape[0] if M.ndim == 2 else 0
        return check_stoichiometry_map(explicit, n_species, len(signal_names)).tolist(), "stoichiometry_map"
    raise NMRAssignmentError(missing_assignment_message(signal_names), signal_names)


def signal_assignment_table(signal_names: Sequence[str], component_names: Sequence[str],
                            stoich: Any, parents: Sequence[Any] | None = None,
                            species_names: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Per-signal traceability rows from the map actually used: parent (when explicit),
    component ID (C1, C2, ...) and contributing species (Sp IDs, with coefficients)."""
    S = np.asarray(stoich, dtype=float) if stoich is not None else np.zeros((0, 0))
    rows = []
    for s, name in enumerate(signal_names):
        p = parents[s] if parents is not None and s < len(parents) else ""
        j = component_index(p, component_names)
        col = S[:, s] if S.ndim == 2 and s < S.shape[1] else np.zeros(0)
        contrib = []
        for i, v in enumerate(col):
            if v != 0:
                sp = species_names[i] if species_names is not None and i < len(species_names) else f"Sp{i + 1}"
                contrib.append(sp if v == 1 else f"{v:g} {sp}")
        rows.append({"signal": str(name),
                     "parent_name": component_names[j] if j is not None else "",
                     "parent_id": f"C{j + 1}" if j is not None else "",
                     "coefficients": [float(v) for v in col],
                     "contributing_species": contrib})
    return rows
