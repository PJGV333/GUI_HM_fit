# SPDX-License-Identifier: GPL-3.0-or-later
"""Total (analytical) concentration of every component in every sample measured at known pH.

UV-Vis (Beer-Lambert) follows amounts, not fractions:

    A_jw = l_j * sum_c C_cj * sum_k alpha_ck(pH_j) eps_ckw   [+ baseline_w]

With the same concentrations and path in all samples, l * C_c is absorbed in the responses and
nothing has to be declared (``constant``). When they change (titrant added to the cuvette,
independent solutions), the factor l_j * C_cj multiplies the design columns of component c. The
measured signal is never divided or "corrected": its noise and its weights stay as measured.

NMR in fast exchange at known pH: delta_s = sum_k alpha_ck delta_ck is an average over the
species of one component, so its total cancels. Totals are recorded, not applied. This holds
because the species are mononuclear in the component, each signal has one parent component and
the constants do not change along the samples.

``sample_concentrations`` of a run configuration (one entry per sample, in the order of the pH):

* ``{"mode": "constant"}`` or absent;
* ``{"mode": "corrected"}``: the signals of the file were already corrected for dilution. They
  are fitted as constant concentration, and totals are refused (no double correction);
* ``{"mode": "per_sample", "totals": {component: [C_1, ...]}}``;
* ``{"mode": "volumes", "initial_volume": V0, "added_volume": [V_1, ...],
  "initial": {component: C0}, "titrant": {component: Ct}}``: C_j = (C0 V0 + Ct V_j) / (V0 + V_j),
  additive volumes. ``titrant`` defaults to 0 (pure dilution);
* optional ``path_length``: a number or one value per sample (cm; default 1).

When the data are read from a file, ``columns`` ({component: column}) and ``volume_column`` name
the columns; they are then not signals.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

CONSTANT, CORRECTED, PER_SAMPLE, VOLUMES = "constant", "corrected", "per_sample", "volumes"
MODES = (CONSTANT, CORRECTED, PER_SAMPLE, VOLUMES)
MODE_TEXT = {
    CONSTANT: "Same total concentrations in every sample",
    CORRECTED: "Signals already corrected for dilution (fitted as constant concentration)",
    PER_SAMPLE: "Total concentrations given for each sample",
    VOLUMES: "Total concentrations computed from the volumes added (additive volumes)",
}
NMR_NOTE = ("not applied: at known pH in fast exchange the total of the parent component cancels in the "
            "population-weighted shift (mononuclear species, one parent component per signal, constants "
            "unchanged along the samples)")


class SampleConcentrationError(ValueError):
    pass


def _values(raw: Any, n: int, what: str, *, allow_zero: bool = True) -> np.ndarray:
    try:
        v = np.asarray([np.nan if x is None or x == "" else float(x) for x in np.atleast_1d(np.asarray(raw, object))])
    except (TypeError, ValueError):
        raise SampleConcentrationError(f"{what}: every value must be a number.") from None
    if v.size != n:
        raise SampleConcentrationError(f"{what}: {v.size} values for {n} samples.")
    bad = np.flatnonzero(~np.isfinite(v) | (v < 0) | ((v == 0) if not allow_zero else False))
    if bad.size:
        rows = ", ".join(str(int(i) + 1) for i in bad[:8]) + ("…" if bad.size > 8 else "")
        raise SampleConcentrationError(
            f"{what}: missing or invalid value in sample {rows} (a finite number {'≥' if allow_zero else '>'} 0 is needed).")
    return v


def _number(raw: Any, what: str, *, positive: bool = False) -> float:
    try:
        v = float(raw)
    except (TypeError, ValueError):
        raise SampleConcentrationError(f"{what} is missing.") from None
    if not np.isfinite(v) or v < 0 or (positive and v == 0):
        raise SampleConcentrationError(f"{what} must be a finite number {'>' if positive else '≥'} 0.")
    return v


def mode_of(spec: Mapping[str, Any] | None) -> str:
    mode = str((spec or {}).get("mode") or CONSTANT)
    if mode not in MODES:
        raise SampleConcentrationError(f"Unknown sample concentration mode {mode!r}.")
    return mode


def resolve(spec: Mapping[str, Any] | None, components: Sequence[str], n: int,
            table=None) -> dict[str, Any]:
    """``{"mode", "totals" (samples x components) or None, "path" or None, "record"}``.

    ``table`` (DataFrame of the data file) serves ``columns`` / ``volume_column``."""
    spec = dict(spec or {})
    mode = mode_of(spec)
    names = [str(c) for c in components]
    record: dict[str, Any] = {"mode": mode, "description": MODE_TEXT[mode]}
    path = None
    raw_path = spec.get("path_length")
    if raw_path not in (None, ""):
        scalar = np.ndim(raw_path) == 0
        path = _values([raw_path] * n if scalar else raw_path, n, "Path length", allow_zero=False)
        record["path_length"] = float(path[0]) if scalar else path.tolist()
        if np.all(path == path[0]) and mode in (CONSTANT, CORRECTED):
            path = None                           # a common factor: absorbed in the responses

    def column(name: Any, what: str):
        cols = {str(c): c for c in (table.columns if table is not None else [])}
        if str(name) not in cols:
            raise SampleConcentrationError(f"{what}: the data have no column {name!r}.")
        return list(table[cols[str(name)]])

    totals = None
    if mode in (CONSTANT, CORRECTED):
        if spec.get("totals") or spec.get("columns") or spec.get("added_volume"):
            raise SampleConcentrationError(
                "Concentrations per sample are given, but the data are declared as "
                + ("already corrected for dilution: applying both would correct twice."
                   if mode == CORRECTED else "constant concentration: choose how they are used."))
    elif mode == PER_SAMPLE:
        given = {str(k): v for k, v in dict(spec.get("totals") or {}).items()}
        for comp, col in dict(spec.get("columns") or {}).items():
            given.setdefault(str(comp), column(col, f"Total concentration of {comp}"))
        missing = [c for c in names if c not in given]
        if missing:
            raise SampleConcentrationError(f"Give the total concentration of {', '.join(missing)} in every sample.")
        totals = np.column_stack([_values(given[c], n, f"Total concentration of {c}") for c in names])
    else:
        v0 = _number(spec.get("initial_volume"), "The initial volume", positive=True)
        added = spec.get("added_volume")
        if added is None and spec.get("volume_column"):
            added = column(spec["volume_column"], "Volume added")
        if added is None:
            raise SampleConcentrationError("Give the volume added in every sample.")
        v = _values(added, n, "Volume added")
        c0, ct = dict(spec.get("initial") or {}), dict(spec.get("titrant") or {})
        cols = []
        for c in names:
            a = _number(c0.get(c), f"The initial concentration of {c}")
            b = _number(ct.get(c, 0.0) if ct.get(c, 0.0) not in (None, "") else 0.0,
                        f"The concentration of {c} in the titrant")
            cols.append((a * v0 + b * v) / (v0 + v))
        totals = np.column_stack(cols)
        record.update(initial_volume=v0, added_volume=v.tolist(),
                      initial={c: float(c0[c]) for c in names},
                      titrant={c: float(ct.get(c) or 0.0) for c in names})
    if totals is not None:
        for j, c in enumerate(names):
            if not np.any(totals[:, j] > 0):
                raise SampleConcentrationError(f"The total concentration of {c} is 0 in every sample.")
        record["totals"] = {c: totals[:, j].tolist() for j, c in enumerate(names)}
    return {"mode": mode, "totals": totals, "path": path, "record": record}


def used_columns(spec: Mapping[str, Any] | None) -> set[str]:
    """Columns of the data file that hold conditions, not signals."""
    spec = dict(spec or {})
    out = {str(v) for v in dict(spec.get("columns") or {}).values() if v}
    if spec.get("volume_column"):
        out.add(str(spec["volume_column"]))
    # columns whose values were copied into the declaration (the dialog)
    out |= {str(v) for v in dict(spec.get("source_columns") or {}).values() if v}
    return out


def subset(spec: Mapping[str, Any] | None, rows: Sequence[int]) -> dict[str, Any]:
    """The declaration restricted to some samples."""
    out = dict(spec or {})
    if out.get("totals"):
        out["totals"] = {c: [v[i] for i in rows] for c, v in dict(out["totals"]).items()}
    if out.get("added_volume") is not None:
        out["added_volume"] = [out["added_volume"][i] for i in rows]
    if out.get("path_length") is not None and np.ndim(out["path_length"]) > 0:
        out["path_length"] = [out["path_length"][i] for i in rows]
    return out


__all__ = ["CONSTANT", "CORRECTED", "PER_SAMPLE", "VOLUMES", "MODES", "MODE_TEXT", "NMR_NOTE",
           "SampleConcentrationError", "resolve", "subset", "used_columns", "mode_of"]
