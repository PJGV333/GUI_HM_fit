"""Which species contribute to each observed signal (kinetics).

Observation model of signal s (absorbance at one wavelength, NMR integral, concentration,
percentage remaining, instrument reading) at time t::

    D_s(t) = sum_i a_si c_i(t),     a_si = 0 for every species i not assigned to s.

A species assigned to no signal is *silent*: it takes part in the mechanism and its
contribution to the data is exactly zero. The *observation mode* of a data set says how the
assignment is given:

* ``all``         - every species contributes to every channel (the full-spectrum model,
  D = C A). Default of UV-Vis and full NMR spectra, where it is recorded as such.
* ``common``      - one set of observed species for every channel (``observed_species``).
* ``per_channel`` - each channel has its own entry in ``signal_assignment``. The only mode of
  ``nmr_integrals``.

``scalar`` data (a concentration, a percentage or an instrument reading) have no default:
the observed species must be chosen. They are not NMR integrals and are not reported as such.

Forms of a per-channel entry:

There is no baseline (b_s = 0) and no extra free parameter: the coefficients are linear and
estimated by variable projection, signal by signal, only for the species assigned to it.

* ``single``      - one species; its coefficient a_s is estimated.
* ``independent`` - several species; each coefficient is estimated.
* ``ratio``       - several species with known relative coefficients (e.g. 3:6, from the
  number of nuclei each contributes to the integrated region); one common scale factor
  lambda_s is estimated: a_si = lambda_s r_i.
* ``known``       - one or more species with known coefficients (e.g. 1 when the signal is the
  concentration itself, 100/c0 for a percentage of the initial concentration). Nothing is
  estimated, so the signal adds no linear parameter.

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

from .linear_matrix import prepare_weights

UNASSIGNED_SPECIES_LABEL = "Select species…"
MODES = ("single", "independent", "ratio", "known")

OBS_ALL, OBS_COMMON, OBS_PER_CHANNEL = "all", "common", "per_channel"
OBSERVATION_MODES = (OBS_ALL, OBS_COMMON, OBS_PER_CHANNEL)
#: techniques whose signals must be assigned explicitly (no default)
EXPLICIT_TECHNIQUES = ("nmr_integrals", "scalar")


class SignalAssignmentError(ValueError):
    """Signals of a data set without a valid species assignment."""

    def __init__(self, message: str, *, pending: Sequence[str] = (), dataset: str = ""):
        super().__init__(message)
        self.pending = list(pending)
        self.dataset = dataset


@dataclass(frozen=True)
class SignalAssignment:
    species: tuple[str, ...]
    mode: str = "single"
    ratios: tuple[float, ...] | None = None
    coefficients: tuple[float, ...] | None = None        # mode "known"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"species": list(self.species), "mode": self.mode}
        if self.ratios is not None:
            out["ratios"] = [float(r) for r in self.ratios]
        if self.coefficients is not None:
            out["coefficients"] = [float(v) for v in self.coefficients]
        return out

    @property
    def n_coefficients(self) -> int:
        if self.mode == "known":
            return 0
        return 1 if self.mode in ("single", "ratio") else len(self.species)

    def describe(self) -> str:
        if self.mode == "known":
            terms = " + ".join(f"{_fmt(v)}·{sp}" for v, sp in zip(self.coefficients or (), self.species))
            return f"{terms} (known coefficients, not refined)"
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
    coefficients = None
    if mode == "known":
        raw = list(entry.get("coefficients") or [])
        if len(raw) != len(species):
            raise ValueError(f"Signal {signal}: give one known coefficient per species ({len(species)}).")
        try:
            coefficients = tuple(float(v) for v in raw)
        except (TypeError, ValueError):
            raise ValueError(f"Signal {signal}: known coefficients {raw!r} are not numbers.") from None
        if not all(math.isfinite(v) and v != 0 for v in coefficients):
            raise ValueError(f"Signal {signal}: known coefficients must be finite and not zero "
                             "(leave out a species that does not contribute).")
    return SignalAssignment(tuple(species), mode, ratios, coefficients)


def parse_coefficient_text(text: str) -> tuple[float, ...]:
    """'100' or '1; 0.5' -> known coefficients, one per species; anything else is an error."""
    parts = [p.strip() for p in str(text or "").split(";")]
    if any(not p for p in parts):
        raise ValueError(f"Known coefficients {text!r}: write one number per species, separated by ';'.")
    try:
        values = tuple(float(p) for p in parts)
    except ValueError:
        raise ValueError(f"Known coefficients {text!r} are not numbers.") from None
    if not all(math.isfinite(v) and v != 0 for v in values):
        raise ValueError(f"Known coefficients {text!r} must be finite and not zero.")
    return values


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


def observation_mode(dataset: Any) -> str:
    """The observation mode of a data set. An absent mode is ``all`` for spectra (the model
    those data always had) and ``per_channel`` where the assignment has no default."""
    technique = str(getattr(dataset, "technique", "") or "")
    mode = str(getattr(dataset, "observation_mode", "") or "").strip().lower()
    if mode and mode not in OBSERVATION_MODES:
        raise ValueError(f"Unknown observation mode {mode!r}; expected one of {', '.join(OBSERVATION_MODES)}.")
    if technique == "nmr_integrals":
        return OBS_PER_CHANNEL                    # integrals never follow every species by default
    if mode:
        return mode
    return OBS_PER_CHANNEL if technique in EXPLICIT_TECHNIQUES else OBS_ALL


def observed_species(dataset: Any, species_names: Sequence[str]) -> list[str]:
    """Species that contribute to at least one channel, in the order of the mechanism.
    Raises SignalAssignmentError while the assignment is incomplete."""
    mode = observation_mode(dataset)
    if mode == OBS_ALL:
        return list(species_names)
    if mode == OBS_COMMON:
        name = str(getattr(dataset, "name", "") or "data set")
        chosen = [str(v) for v in (getattr(dataset, "observed_species", None) or [])]
        unknown = [v for v in chosen if v not in list(species_names)]
        if unknown:
            raise SignalAssignmentError(
                f"{name}: observed species {', '.join(unknown)} not in the mechanism "
                f"({', '.join(species_names)}).", dataset=name)
        if not chosen:
            raise SignalAssignmentError(f"{name}: choose at least one observed species.",
                                        pending=["observed species"], dataset=name)
        return [v for v in species_names if v in chosen]
    used = {v for a in dataset_assignments(dataset, species_names) for v in a.species}
    return [v for v in species_names if v in used]


@dataclass(frozen=True)
class ObservationBlock:
    """Channels that share one design: X = C[:, species] (or its known combination)."""

    channels: np.ndarray
    species: list[int]
    ratio: np.ndarray | None = None
    known: np.ndarray | None = None

    def design(self, C: np.ndarray) -> np.ndarray:
        X = np.asarray(C, dtype=float)[:, self.species]
        if self.known is not None:
            return (X @ self.known)[:, None]
        return X if self.ratio is None else (X @ self.ratio)[:, None]


def observation_blocks(dataset: Any, species_names: Sequence[str], n_channels: int) -> list[ObservationBlock]:
    """The observation model of a data set, channels with the same design grouped."""
    mode = observation_mode(dataset)
    if mode in (OBS_ALL, OBS_COMMON):
        index = {v: i for i, v in enumerate(species_names)}
        return [ObservationBlock(np.arange(int(n_channels)),
                                 [index[v] for v in observed_species(dataset, species_names)])]
    index = {v: i for i, v in enumerate(species_names)}
    groups: dict[tuple, list[int]] = {}
    for j, a in enumerate(dataset_assignments(dataset, species_names)):
        groups.setdefault((a.species, a.ratios, a.coefficients), []).append(j)
    return [ObservationBlock(np.asarray(chans, dtype=int), [index[v] for v in sp],
                             None if r is None else np.asarray(r, float), None if k is None else np.asarray(k, float))
            for (sp, r, k), chans in groups.items()]


def block_weights(W: np.ndarray | None, channels: np.ndarray) -> np.ndarray | None:
    return W if W is None or W.shape[1] == 1 else W[:, channels]


def solve_blocks(C: np.ndarray, D: np.ndarray, blocks: Sequence[ObservationBlock], *, weights=None,
                 nonneg: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """A (species x channels, exactly 0 for the species a channel does not see) and
    D_hat = C A; each block by (weighted) least squares on its own design (NNLS if asked)."""
    from .linear_matrix import solve_linear_matrix

    C = np.asarray(C, dtype=float)
    D = np.asarray(D, dtype=float)
    W = prepare_weights(weights, *D.shape)
    A = np.zeros((C.shape[1], D.shape[1]), dtype=float)
    for b in blocks:
        if b.known is not None:
            A[np.ix_(b.species, b.channels)] = b.known[:, None]
            continue
        coef, _ = solve_linear_matrix(b.design(C), D[:, b.channels], weights=block_weights(W, b.channels),
                                      nnls=nonneg)
        A[np.ix_(b.species, b.channels)] = coef if b.ratio is None else b.ratio[:, None] * coef
    return A, C @ A


def n_linear_blocks(C: np.ndarray, blocks: Sequence[ObservationBlock]) -> int:
    """Linear coefficients estimated: rank of each block's design x its channels."""
    from .linear_matrix import effective_rank

    return int(sum(0 if b.known is not None else effective_rank(b.design(C)) * b.channels.size for b in blocks))


def dataset_assignments(dataset: Any, species_names: Sequence[str]) -> list[SignalAssignment]:
    """The entry of every fitted signal of a data set in per-channel mode, or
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
            f"{name}: assign the species that contribute to each {signal_noun(dataset)} before fitting: "
            f"{', '.join(pending)}.", pending=pending, dataset=name)
    return out


def signal_noun(dataset: Any) -> str:
    return "NMR integral" if str(getattr(dataset, "technique", "") or "") == "nmr_integrals" else "signal"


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
            "known_coefficients": None if a.coefficients is None else list(a.coefficients),
            "coefficients_refined": a.n_coefficients,
            "excluded_species": [s for s in excluded if s not in a.species],
            "description": a.describe(),
        })
    return rows


def observation_record(dataset: Any, species_names: Sequence[str]) -> dict[str, Any]:
    """What the fit used, for the result record, Diagnostics and the reports."""
    mode = observation_mode(dataset)
    seen = observed_species(dataset, species_names)
    sp_id = {v: f"Sp{i + 1}" for i, v in enumerate(species_names)}
    silent = [v for v in species_names if v not in seen]
    technique = str(getattr(dataset, "technique", "") or "")
    explicit = bool(str(getattr(dataset, "observation_mode", "") or "")) or technique in EXPLICIT_TECHNIQUES
    if technique == "nmr_integrals":
        text = OBSERVATION_MODEL_TEXT
    elif mode == OBS_ALL:
        text = "D(t, channel) = sum_i c_i(t) a_i(channel) over every species of the mechanism; no baseline."
    else:
        text = ("D_s(t) = sum_i a_si c_i(t) over the observed species of each channel (a_si = 0 for the "
                "others); no baseline.")
    return {
        "mode": mode, "mode_source": "explicit" if explicit else "default of the data type",
        "observed_species": seen, "observed_species_ids": [sp_id[v] for v in seen],
        "silent_species": silent, "silent_species_ids": [sp_id[v] for v in silent],
        "baseline": "none", "observation_model": text,
        "signals": assignment_table(dataset, species_names) if mode == OBS_PER_CHANNEL else [],
    }


OBSERVATION_MODEL_TEXT = (
    "NMR integrals: I_s(t) = sum_i a_si c_i(t) over the species assigned to signal s (a_si = 0 for the "
    "others); no baseline; coefficients linear, estimated per signal by variable projection; with a known "
    "ratio a_si = lambda_s r_i and only lambda_s is estimated. No quantitative-NMR, proton-count or "
    "mole-fraction normalisation is assumed.")


__all__ = [
    "UNASSIGNED_SPECIES_LABEL", "MODES", "OBS_ALL", "OBS_COMMON", "OBS_PER_CHANNEL", "OBSERVATION_MODES",
    "EXPLICIT_TECHNIQUES", "SignalAssignment", "SignalAssignmentError", "ObservationBlock", "parse_assignment",
    "parse_ratio_text", "parse_coefficient_text", "observation_mode", "observed_species", "observation_blocks",
    "solve_blocks", "n_linear_blocks", "block_weights", "dataset_assignments", "assignment_table",
    "observation_record", "signal_noun", "OBSERVATION_MODEL_TEXT",
]
