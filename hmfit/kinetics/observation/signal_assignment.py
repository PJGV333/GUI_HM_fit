"""Explicit species of each NMR integral (kinetics, technique ``nmr_integrals``).

Observation model of signal s (integral I_s at time t)::

    I_s(t) = sum_i a_si c_i(t),     a_si = 0 for every species i not assigned to s.

There is no baseline (b_s = 0) and no extra free parameter: the coefficients are linear and
estimated by variable projection, signal by signal, only for the species assigned to it.

* ``single``      - one species; its coefficient a_s is estimated.
* ``independent`` - several species; each coefficient is estimated.
* ``ratio``       - several species with known relative coefficients (e.g. 3:6, from the
  number of nuclei each contributes to the integrated region); one common scale factor
  lambda_s is estimated: a_si = lambda_s r_i.

Nothing is assumed about quantitative NMR, proton counts or mole-fraction normalisation:
the coefficients are response factors in the units of the integrals per concentration unit.
A signal without an explicit assignment cannot be fitted (it is never spread over every
species as the full ``C A`` matrix fit did).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import nnls

from .linear_matrix import RANK_RCOND, prepare_weights

UNASSIGNED_SPECIES_LABEL = "Select species…"
MODES = ("single", "independent", "ratio")


class SignalAssignmentError(ValueError):
    """Signals of an ``nmr_integrals`` data set without a valid species assignment."""

    def __init__(self, message: str, *, pending: Sequence[str] = (), dataset: str = ""):
        super().__init__(message)
        self.pending = list(pending)
        self.dataset = dataset


@dataclass(frozen=True)
class SignalAssignment:
    species: tuple[str, ...]
    mode: str = "single"
    ratios: tuple[float, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"species": list(self.species), "mode": self.mode}
        if self.ratios is not None:
            out["ratios"] = [float(r) for r in self.ratios]
        return out

    @property
    def n_coefficients(self) -> int:
        return 1 if self.mode in ("single", "ratio") else len(self.species)

    def describe(self) -> str:
        if self.mode == "single":
            return f"{self.species[0]} (coefficient refined)"
        if self.mode == "ratio":
            ratio = ":".join(_fmt(r) for r in self.ratios or ())
            return f"{' + '.join(self.species)} (known ratio {ratio}, common scale refined)"
        return f"{' + '.join(self.species)} (independent coefficients refined)"


def _fmt(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def parse_assignment(entry: Any, *, signal: str, species_names: Sequence[str]) -> SignalAssignment | None:
    """One signal's assignment from its stored form, validated against the model species.
    None (or a dict without species) = not assigned. Invalid content raises ValueError naming
    the signal; nothing is completed or guessed."""
    if entry is None:
        return None
    if isinstance(entry, SignalAssignment):
        entry = entry.to_dict()
    if isinstance(entry, str):
        entry = {"species": [entry]} if entry.strip() and entry.strip() != UNASSIGNED_SPECIES_LABEL else {}
    if not isinstance(entry, Mapping):
        raise ValueError(f"Signal {signal}: assignment {entry!r} is not valid.")
    species = [str(s).strip() for s in list(entry.get("species") or []) if str(s).strip()]
    if not species:
        return None
    unknown = [s for s in species if s not in list(species_names)]
    if unknown:
        raise ValueError(f"Signal {signal}: species {', '.join(unknown)} not in the mechanism "
                         f"({', '.join(species_names)}).")
    if len(set(species)) != len(species):
        raise ValueError(f"Signal {signal}: a species is listed twice.")
    mode = str(entry.get("mode") or ("single" if len(species) == 1 else "")).strip().lower()
    if mode not in MODES:
        raise ValueError(f"Signal {signal}: choose how the {len(species)} species contribute "
                         "(independent coefficients or a known ratio).")
    if mode == "single" and len(species) != 1:
        raise ValueError(f"Signal {signal}: 'single' takes exactly one species.")
    if mode in ("independent", "ratio") and len(species) < 2:
        raise ValueError(f"Signal {signal}: '{mode}' needs two or more species.")
    ratios = None
    if mode == "ratio":
        raw = list(entry.get("ratios") or [])
        if len(raw) != len(species):
            raise ValueError(f"Signal {signal}: give one relative coefficient per species "
                             f"({len(species)}), e.g. 3:6.")
        try:
            ratios = tuple(float(r) for r in raw)
        except (TypeError, ValueError):
            raise ValueError(f"Signal {signal}: relative coefficients {raw!r} are not numbers.") from None
        if not all(math.isfinite(r) and r > 0 for r in ratios):
            raise ValueError(f"Signal {signal}: relative coefficients must be positive finite numbers.")
    return SignalAssignment(tuple(species), mode, ratios)


def parse_ratio_text(text: str) -> tuple[float, ...]:
    """'3:6' or '3, 6' -> (3.0, 6.0); anything else raises ValueError."""
    parts = [p.strip() for p in str(text or "").replace(",", ":").split(":")]
    if len(parts) < 2 or any(not p for p in parts):
        raise ValueError(f"Relative coefficients {text!r}: write them as 3:6.")
    try:
        values = tuple(float(p) for p in parts)
    except ValueError:
        raise ValueError(f"Relative coefficients {text!r} are not numbers.") from None
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError(f"Relative coefficients {text!r} must be positive.")
    return values


def dataset_assignments(dataset: Any, species_names: Sequence[str]) -> list[SignalAssignment]:
    """The assignment of every fitted signal of an ``nmr_integrals`` data set, or
    SignalAssignmentError naming the signals still unassigned (or invalid)."""
    labels = [str(c) for c in (getattr(dataset, "channel_labels", None) or [])]
    D = getattr(dataset, "D", None)
    n = int(np.asarray(D).shape[1]) if D is not None and np.asarray(D).ndim == 2 else len(labels)
    if len(labels) != n:
        labels = [f"signal {j + 1}" for j in range(n)]
    raw = list(getattr(dataset, "signal_assignment", None) or [])
    name = str(getattr(dataset, "name", "") or "data set")
    if raw and len(raw) != n:
        raise SignalAssignmentError(
            f"{name}: {len(raw)} signal assignments for {n} fitted signals; assign the species of each "
            "signal again.", pending=labels, dataset=name)
    out: list[SignalAssignment] = []
    pending: list[str] = []
    for j, label in enumerate(labels):
        a = parse_assignment(raw[j] if j < len(raw) else None, signal=label, species_names=species_names)
        if a is None:
            pending.append(label)
        else:
            out.append(a)
    if pending:
        raise SignalAssignmentError(
            f"{name}: assign the species that contribute to each NMR integral before fitting: "
            f"{', '.join(pending)}.", pending=pending, dataset=name)
    return out


def channel_designs(assignments: Sequence[SignalAssignment], species_names: Sequence[str]):
    """Per signal: (species column indices, ratio vector or None)."""
    index = {s: i for i, s in enumerate(species_names)}
    return [([index[s] for s in a.species], None if a.ratios is None else np.asarray(a.ratios, float))
            for a in assignments]


def design_columns(C: np.ndarray, design) -> np.ndarray:
    cols, ratio = design
    X = np.asarray(C, dtype=float)[:, cols]
    return X if ratio is None else (X @ ratio)[:, None]


def solve_assigned(C: np.ndarray, D: np.ndarray, designs, *, weights=None, nonneg: bool = False):
    """A (species x signals, a_si = 0 where not assigned) and D_hat = C A, each signal fitted by
    (weighted) least squares on its own design (NNLS when ``nonneg``)."""
    C = np.asarray(C, dtype=float)
    D = np.asarray(D, dtype=float)
    n_t, n_ch = D.shape
    W = prepare_weights(weights, n_t, n_ch)
    A = np.zeros((C.shape[1], n_ch), dtype=float)
    for j, design in enumerate(designs):
        X = design_columns(C, design)
        w = None if W is None else W[:, 0 if W.shape[1] == 1 else j]
        Xw = X if w is None else X * w[:, None]
        dw = D[:, j] if w is None else D[:, j] * w
        coef = nnls(Xw, dw)[0] if nonneg else np.linalg.lstsq(Xw, dw, rcond=RANK_RCOND)[0]
        cols, ratio = design
        if ratio is None:
            A[cols, j] = coef
        else:
            A[cols, j] = float(coef[0]) * ratio
    return A, C @ A


def n_linear_assigned(C: np.ndarray, designs) -> int:
    """Linear coefficients actually estimated: the rank of each signal's own design."""
    from .linear_matrix import effective_rank

    return int(sum(effective_rank(design_columns(C, d)) for d in designs))


def assignment_table(dataset: Any, species_names: Sequence[str]) -> list[dict[str, Any]]:
    """Report rows: signal, species (Sp ids), mode, known ratios, coefficients refined."""
    try:
        assignments = dataset_assignments(dataset, species_names)
    except ValueError:
        return []
    labels = [str(c) for c in (getattr(dataset, "channel_labels", None) or [])]
    rows = []
    sp_id = {s: f"Sp{i + 1}" for i, s in enumerate(species_names)}
    excluded = [s for s in species_names]
    for j, a in enumerate(assignments):
        rows.append({
            "signal": labels[j] if j < len(labels) else f"signal {j + 1}",
            "species": list(a.species),
            "species_ids": [sp_id[s] for s in a.species],
            "mode": a.mode,
            "known_ratios": None if a.ratios is None else list(a.ratios),
            "coefficients_refined": a.n_coefficients,
            "excluded_species": [s for s in excluded if s not in a.species],
            "description": a.describe(),
        })
    return rows


OBSERVATION_MODEL_TEXT = (
    "NMR integrals: I_s(t) = sum_i a_si c_i(t) over the species assigned to signal s (a_si = 0 for the "
    "others); no baseline; coefficients linear, estimated per signal by variable projection; with a known "
    "ratio a_si = lambda_s r_i and only lambda_s is estimated. No quantitative-NMR, proton-count or "
    "mole-fraction normalisation is assumed.")


__all__ = [
    "UNASSIGNED_SPECIES_LABEL", "MODES", "SignalAssignment", "SignalAssignmentError", "parse_assignment",
    "parse_ratio_text", "dataset_assignments", "channel_designs", "design_columns", "solve_assigned",
    "n_linear_assigned", "assignment_table", "OBSERVATION_MODEL_TEXT",
]
