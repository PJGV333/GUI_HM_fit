"""Signals measured at known pH (UV-Vis absorbance or NMR chemical shifts): reading, assignment,
core configuration and the predictions drawn from a fit.

In these analyses pH (or pD, pH*) is a **known input** of every sample, not a response. Each
signal (one wavelength, one resonance) is the fraction-weighted sum of the responses of the
species; the pKa are shared by every signal included in the fit and each signal has its own
limiting responses, which the core solves linearly at every step of the optimisation.

Nothing here computes chemistry by itself: the fit is the core's ``run_acid_base_fit`` (it
calls ``fit_spectroscopy_acid_base`` / ``fit_nmr_acid_base``) and the curves drawn afterwards
come from the core's ``predict_spectroscopy_acid_base`` / ``predict_nmr_acid_base``.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

UVVIS = "uvvis"
NMR = "nmr"
TECHNIQUES = (UVVIS, NMR)

# column roles in the assignment
ROLE_ACIDITY = "acidity"      # pH / pD / pH* of each sample (a known input)
ROLE_SIGNAL = "signal"        # one wavelength / one resonance
ROLE_VOLUME = "volume"        # titrant volume: never a signal unless the user says so
ROLE_UNUSED = "unused"
ROLES = (ROLE_ACIDITY, ROLE_SIGNAL, ROLE_VOLUME, ROLE_UNUSED)
ROLE_LABELS = {ROLE_ACIDITY: "pH / pD of the sample", ROLE_SIGNAL: "Signal (fit)",
               ROLE_VOLUME: "Volume (not a signal)", ROLE_UNUSED: "Not used"}

SCALES = ("pH", "pD", "pH*")
SCALE_NOTES = {
    "pH": "",
    "pD": "Measured in D₂O on the pD scale: the pKa are given on the same scale (pKa in D₂O); "
          "no conversion to H₂O is applied.",
    "pH*": "pH* (electrode calibrated in water, read in another solvent): the pKa are apparent "
           "constants on that scale; no correction is applied.",
}

# layouts of a table
SAMPLES_IN_ROWS = "samples_in_rows"        # one row per sample; signals in columns
CHANNELS_IN_ROWS = "channels_in_rows"      # spectra in columns: first column λ, one column per sample


@dataclass(frozen=True)
class TechniqueText:
    name: str            # "UV-Vis"
    signal: str          # "Absorbance"
    unit: str            # "" or "ppm"
    channel: str         # "wavelength" / "resonance"
    channels: str        # plural
    axis_label: str      # y axis label
    residual_unit: str   # for RMS


TEXT = {
    UVVIS: TechniqueText("UV-Vis", "Absorbance", "", "wavelength", "wavelengths", "Absorbance", "AU"),
    NMR: TechniqueText("NMR", "Chemical shift", "ppm", "resonance", "resonances", "δ (ppm)", "ppm"),
}


# --------------------------------------------------------------------------------- reading
def read_table(path: str | Path, sheet: str | None = None) -> tuple[pd.DataFrame, list[str], str]:
    """Table, sheet names (empty for text files) and the sheet read."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls", ".xlsm"}:
        sheets = [str(s) for s in pd.ExcelFile(path).sheet_names]
        chosen = sheet if sheet in sheets else (sheets[0] if sheets else None)
        return pd.read_excel(path, sheet_name=chosen), sheets, str(chosen or "")
    if suffix in {".csv", ".txt", ".tsv", ".dat"}:
        df = pd.read_csv(path, sep=None, engine="python")
        return df, [], ""
    raise ValueError(f"{path.name}: use a CSV, TXT or Excel table.")


# ----------------------------------------------------------------------- column recognition
_TOKEN = re.compile(r"[A-Za-zµμ]+|\d+(?:[.,]\d+)?|[*#]")
_VOLUME_TOKENS = {"vol", "volume", "ml", "µl", "μl", "ul", "titrant", "vadd", "vt", "vtit", "added"}
_INDEX_TOKENS = {"sample", "samples", "point", "points", "index", "idx", "no", "id", "spectrum", "run", "#", "n"}
_CONDITION_TOKENS = {"conc", "concentration", "temp", "temperature", "ionic", "time", "min", "s", "m", "mm", "um",
                     "µm", "mol", "molar", "total", "tot", "ctot", "weight", "mass", "error", "sd", "std", "sigma",
                     "buffer", "salt", "kcl", "nacl"}
_UV_TOKENS = {"a", "abs", "absorbance", "od", "λ", "lambda", "nm", "wl", "wavelength"}


def _tokens(name: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(str(name))]


def acidity_scale_of(name: str) -> str | None:
    """'pH', 'pD' or 'pH*' when a column name says so (pH, pH_meas, pD (corr.), pH*...)."""
    text = str(name).strip()
    m = re.match(r"^\s*p\s*([HD])\s*(\*)?(?![A-Za-z])", text, flags=re.IGNORECASE)
    if not m:
        m = re.match(r"^\s*p\[\s*([HD])\s*\]", text, flags=re.IGNORECASE)
        if not m:
            return None
    letter = m.group(1).upper()
    star = "*" in text[: m.end() + 2] or "star" in text.lower()
    if letter == "D":
        return "pD"
    return "pH*" if star else "pH"


def is_volume_name(name: str) -> bool:
    toks = _tokens(name)
    if any(t in _VOLUME_TOKENS for t in toks):
        return True
    return bool(toks) and toks[0] == "v" and len(toks) > 1


def wavelength_of(name: str) -> float | None:
    """Wavelength in nm from a column name (450, A450, Abs_450nm, λ 450, 450.5 nm), else None."""
    text = str(name).strip()
    toks = _tokens(text)
    if not toks or acidity_scale_of(text) or is_volume_name(text):
        return None
    nums = [t for t in toks if t[0].isdigit()]
    words = [t for t in toks if not t[0].isdigit()]
    if len(nums) != 1 or any(w not in _UV_TOKENS for w in words):
        return None
    value = float(nums[0].replace(",", "."))
    return value if 100.0 <= value <= 3000.0 else None


def _numeric(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)


def _looks_like_index(values: np.ndarray) -> bool:
    v = values[np.isfinite(values)]
    if v.size < 3:
        return False
    return bool(np.allclose(v, np.round(v)) and np.all(np.diff(v) == 1))


@dataclass
class ColumnInfo:
    name: str
    role: str
    reason: str                 # why that role was proposed
    n_numeric: int
    lo: float | None
    hi: float | None
    channel_value: float | None = None   # wavelength (nm) when the name gives one

    def range_text(self) -> str:
        if self.lo is None:
            return "sample names" if self.reason == "sample names" else "no numbers"
        if self.n_numeric == 1:
            return f"1 value, {self.lo:.4g}"
        return f"{self.n_numeric} values, {self.lo:.4g} – {self.hi:.4g}"


@dataclass
class Detection:
    """What a table contains, as read for one technique."""

    technique: str
    layout: str
    columns: list[ColumnInfo]
    scale: str = "pH"
    n_samples: int = 0
    problems: list[str] = field(default_factory=list)     # what stops the analysis
    notes: list[str] = field(default_factory=list)
    looks_like_titration: bool = False

    def role_of(self, name: str) -> str:
        for c in self.columns:
            if c.name == name:
                return c.role
        return ROLE_UNUSED

    @property
    def acidity_column(self) -> str:
        return next((c.name for c in self.columns if c.role == ROLE_ACIDITY), "")

    @property
    def signal_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.role == ROLE_SIGNAL]

    def found_text(self) -> str:
        """One sentence: what was found in the file, column by column."""
        parts = []
        signals = [c for c in self.columns if c.role == ROLE_SIGNAL]
        what = TEXT[self.technique].signal.lower()
        grouped = len(signals) > 4
        for c in self.columns:
            if c.role == ROLE_ACIDITY:
                parts.append(f"«{c.name}» ({self.scale} of each sample, {c.range_text()})")
            elif c.role == ROLE_VOLUME:
                parts.append(f"«{c.name}» (a titrant volume, {c.range_text()})")
            elif c.role == ROLE_SIGNAL and not grouped:
                parts.append(f"«{c.name}» ({what})")
            elif c.role == ROLE_SIGNAL:
                if c is signals[0]:
                    nm = [s.channel_value for s in signals if s.channel_value is not None]
                    span = f", {min(nm):g}–{max(nm):g} nm" if len(nm) == len(signals) else ""
                    noun = "spectra (one per sample)" if self.layout == CHANNELS_IN_ROWS else f"{what} columns"
                    parts.append(f"{len(signals)} {noun} («{signals[0].name}» … «{signals[-1].name}»{span})")
            else:
                parts.append(f"«{c.name}» (not used: {c.reason})")
        return "Found " + ", ".join(parts) + "." if parts else "The table has no columns."


def detect(df: pd.DataFrame, technique: str) -> Detection:
    """Propose a role for every column; never proposes a volume as a signal."""
    if technique not in TECHNIQUES:
        raise ValueError(f"Unknown technique {technique!r}.")
    t = TEXT[technique]
    cols = [str(c) for c in df.columns]
    # spectra in columns (the Spectroscopy layout): first column is λ, the others are samples
    if technique == UVVIS and len(cols) >= 3 and not any(acidity_scale_of(c) for c in cols):
        first = _numeric(df.iloc[:, 0])
        fin = first[np.isfinite(first)]
        named = bool({"nm", "λ", "lambda", "wl", "wavelength"} & set(_tokens(cols[0])))
        others_numeric = sum(np.isfinite(_numeric(df.iloc[:, j])).sum() >= max(3, 0.8 * fin.size)
                             for j in range(1, len(cols)))
        mono = fin.size >= 5 and (np.all(np.diff(fin) > 0) or np.all(np.diff(fin) < 0))
        if mono and (named or (fin.min() >= 150 and fin.max() <= 3000)) and others_numeric >= 2:
            infos = [ColumnInfo(cols[0], ROLE_UNUSED, "wavelength axis (nm)", int(fin.size),
                                float(fin.min()), float(fin.max()))]
            for c in cols[1:]:
                v = _numeric(df[c])
                f = v[np.isfinite(v)]
                infos.append(ColumnInfo(c, ROLE_SIGNAL, "spectrum of one sample", int(f.size),
                                        float(f.min()) if f.size else None, float(f.max()) if f.size else None))
            det = Detection(technique, CHANNELS_IN_ROWS, infos, n_samples=len(cols) - 1)
            det.notes.append(f"Spectra in columns: {len(cols) - 1} samples measured at {fin.size} wavelengths "
                             f"({fin.min():.4g}–{fin.max():.4g} nm).")
            ph = [sample_ph_from_name(c) for c in cols[1:]]
            if all(v is not None for v in ph):
                det.notes.append("The pH of each sample is read from its column name; check it in the preview.")
            else:
                det.problems.append("the pH of each sample is not in this table: enter it in the preview.")
            return det

    infos: list[ColumnInfo] = []
    scale = "pH"
    have_acidity = False
    for c in cols:
        v = _numeric(df[c])
        f = v[np.isfinite(v)]
        n = int(f.size)
        lo, hi = (float(f.min()), float(f.max())) if n else (None, None)
        sc = acidity_scale_of(c)
        wl = wavelength_of(c) if technique == UVVIS else None
        toks = set(_tokens(c))
        if n == 0:
            texts = [str(x).strip() for x in df[c].tolist() if str(x).strip() and str(x).strip().lower() != "nan"]
            names_like = bool(texts) and len(set(texts)) == len(texts) and len(texts) >= 0.8 * len(df.index)
            infos.append(ColumnInfo(c, ROLE_UNUSED, "sample names" if names_like or toks & _INDEX_TOKENS
                                    else "no numeric values", n, lo, hi))
        elif sc and not have_acidity:
            have_acidity, scale = True, sc
            infos.append(ColumnInfo(c, ROLE_ACIDITY, f"name says {sc}", n, lo, hi))
        elif is_volume_name(c):
            infos.append(ColumnInfo(c, ROLE_VOLUME, "name says volume", n, lo, hi))
        elif toks & _INDEX_TOKENS or _looks_like_index(v):
            infos.append(ColumnInfo(c, ROLE_UNUSED, "sample numbers", n, lo, hi))
        elif toks & _CONDITION_TOKENS:
            infos.append(ColumnInfo(c, ROLE_UNUSED, "a condition, not a signal", n, lo, hi))
        elif n >= 3 and hi == lo:
            infos.append(ColumnInfo(c, ROLE_UNUSED, "same value in every sample", n, lo, hi))
        elif technique == UVVIS:
            if wl is not None:
                infos.append(ColumnInfo(c, ROLE_SIGNAL, f"absorbance at {wl:g} nm", n, lo, hi, wl))
            elif toks and toks <= {"a", "abs", "absorbance", "od"}:
                infos.append(ColumnInfo(c, ROLE_SIGNAL, "absorbance", n, lo, hi))
            else:
                infos.append(ColumnInfo(c, ROLE_UNUSED, "name is not a wavelength", n, lo, hi))
        else:   # NMR: resonances have free names (Ha, H2', CH3, 31P...)
            infos.append(ColumnInfo(c, ROLE_SIGNAL, "chemical shift", n, lo, hi))
    det = Detection(technique, SAMPLES_IN_ROWS, infos, scale=scale, n_samples=len(df.index))
    review(det)
    return det


def review(det: Detection) -> None:
    """Problems and notes of an assignment (after detection or after the user edits roles)."""
    t = TEXT[det.technique]
    det.problems, det.notes = [], [n for n in det.notes if n.startswith("Spectra in columns")]
    if det.layout == CHANNELS_IN_ROWS:
        return
    roles = [c.role for c in det.columns]
    has_ph = ROLE_ACIDITY in roles
    has_signal = ROLE_SIGNAL in roles
    has_volume = ROLE_VOLUME in roles
    if not has_ph:
        det.problems.append("no pH or pD column: assign one, or enter the pH of each sample in the preview.")
    if not has_signal:
        what = "absorbance (a column per wavelength)" if det.technique == UVVIS else \
            "chemical shift (a column per resonance, in ppm)"
        det.problems.append(f"no {what} column.")
    det.looks_like_titration = has_ph and has_volume and not has_signal
    ph = next((c for c in det.columns if c.role == ROLE_ACIDITY), None)
    if ph is not None and ph.lo is not None and (ph.lo < -2 or ph.hi > 16):
        det.notes.append(f"«{ph.name}» goes from {ph.lo:.3g} to {ph.hi:.3g}: check that it is a {det.scale}.")
    if det.technique == NMR:
        for c in det.columns:
            if c.role == ROLE_SIGNAL and c.lo is not None and (c.lo < -50 or c.hi > 300):
                det.notes.append(f"«{c.name}» ({c.lo:.4g}–{c.hi:.4g}) does not look like a shift in ppm.")


def sample_ph_from_name(name: str) -> float | None:
    """pH written in a sample column name ('pH 2.10', 'pH=7', '2.10'); None otherwise."""
    m = re.search(r"p[HD]\*?\s*[=:_ ]?\s*(-?\d+(?:[.,]\d+)?)", str(name), flags=re.IGNORECASE)
    text = m.group(1) if m else str(name).strip()
    try:
        v = float(text.replace(",", "."))
    except ValueError:
        return None
    return v if -2.0 <= v <= 16.0 else None


# ------------------------------------------------------------------------ the measurement
def build_arrays(df: pd.DataFrame, det: Detection, manual_ph: Sequence[float | None] = ()) -> dict[str, Any]:
    """Every sample of an assignment, and the measurement made of those that have a pH.

    ``manual_ph`` (one entry per sample, ``None`` = as in the file) holds what the user typed in
    the preview; it wins over the file. A sample without pH is listed but left out of the
    measurement; a missing signal value stays NaN (the core skips it for that channel only).
    """
    if det.layout == CHANNELS_IN_ROWS:
        axis = _numeric(df.iloc[:, 0])
        keep = np.isfinite(axis)
        sample_cols = [c.name for c in det.columns[1:] if c.role == ROLE_SIGNAL]
        signal = np.column_stack([_numeric(df[c])[keep] for c in sample_cols]).T if sample_cols \
            else np.empty((0, int(keep.sum())))
        file_ph = [sample_ph_from_name(c) for c in sample_cols]
        labels = [f"{v:g} nm" for v in axis[keep]]
        values: list[float | None] = [float(v) for v in axis[keep]]
        names = list(sample_cols)
    else:
        signal_cols = det.signal_columns
        n = len(df.index)
        if det.acidity_column:
            file_ph = [None if not math.isfinite(v) else float(v) for v in _numeric(df[det.acidity_column])]
        else:
            file_ph = [None] * n
        signal = np.column_stack([_numeric(df[c]) for c in signal_cols]) if signal_cols else np.empty((n, 0))
        labels, values = [], []
        for c in signal_cols:
            info = next(i for i in det.columns if i.name == c)
            wl = info.channel_value
            labels.append(f"{wl:g} nm" if det.technique == UVVIS and wl is not None and str(c).strip()[:1].isdigit()
                          else str(c))
            values.append(wl)
        index_col = next((c.name for c in det.columns
                          if c.role == ROLE_UNUSED and c.reason in ("sample names", "sample numbers")), "")
        names = [str(v) for v in df[index_col]] if index_col else [str(i + 1) for i in range(n)]
    manual = list(manual_ph) if len(manual_ph) == len(file_ph) else [None] * len(file_ph)
    row_ph = [m if m is not None else f for m, f in zip(manual, file_ph)]
    ph_arr = np.asarray([np.nan if v is None else float(v) for v in row_ph], float)
    has_signal = np.isfinite(signal).any(axis=1) if signal.size else np.zeros(ph_arr.size, bool)
    rows_ok = np.isfinite(ph_arr) & has_signal
    return {
        "pH": ph_arr[rows_ok].tolist(),
        "signal": signal[rows_ok].tolist() if signal.size else [],
        "channel_labels": labels,
        "channel_values": values,
        "sample_names": [s for s, ok in zip(names, rows_ok) if ok],
        "row_names": names,
        "row_file_pH": file_ph,
        "row_pH": row_ph,
        "row_ok": rows_ok.tolist(),
        "row_signal": signal,
        "dropped": int((~rows_ok).sum()),
        "missing_ph": int((~np.isfinite(ph_arr)).sum()),
    }


def channel_order(labels: Sequence[str], values: Sequence[float | None]) -> list[int]:
    """Indices in display order (by λ when every channel has one, else as in the file)."""
    if values and all(v is not None for v in values):
        return sorted(range(len(labels)), key=lambda i: float(values[i]))
    return list(range(len(labels)))


def default_fit_channels(signal: np.ndarray, technique: str, limit: int = 60) -> list[bool]:
    """Every channel for NMR and short UV-Vis tables; for full spectra the channels that change
    most with pH (at most ``limit``), so the fit is quick and the shared pKa well determined."""
    Y = np.asarray(signal, float)
    if Y.ndim != 2 or Y.shape[1] == 0:
        return []
    n = Y.shape[1]
    if technique == NMR or n <= limit:
        return [True] * n
    spread = np.nanmax(Y, axis=0) - np.nanmin(Y, axis=0)
    spread = np.where(np.isfinite(spread), spread, -np.inf)
    chosen = set(np.argsort(spread)[::-1][:limit].tolist())
    return [i in chosen for i in range(n)]


def most_informative(signal: np.ndarray, mask: Sequence[bool] | None = None) -> int:
    Y = np.asarray(signal, float)
    if Y.ndim != 2 or Y.shape[1] == 0:
        return 0
    spread = np.nanmax(Y, axis=0) - np.nanmin(Y, axis=0)
    spread = np.where(np.isfinite(spread), spread, -np.inf)
    if mask is not None and len(mask) == spread.size and any(mask):
        spread = np.where(np.asarray(mask, bool), spread, -np.inf)
    return int(np.argmax(spread))


# --------------------------------------------------------------------- predictions (core)
def core_log_beta(pka_steps: Sequence[float]) -> list[float]:
    from hmfit_core.acid_base import pka_to_log_beta

    from hmfit_gui_qt.acid_base.chemistry import steps_to_core

    return pka_to_log_beta(steps_to_core(list(pka_steps)))


def predict(technique: str, pH: Sequence[float], signal: np.ndarray, pka_steps: Sequence[float],
            *, name: str = "L", base_charge: int = -1, grid_points: int = 300,
            grid: Sequence[float] | None = None, totals=None, path_length=None) -> dict[str, Any]:
    """Core predictions for the given pKa: limiting responses of each species at each channel
    (solved linearly, as in the fit), calculated values at the measured pH, and model curves on
    a fine pH grid. Species columns are in core order (L first). With ``totals`` (UV-Vis,
    concentration of each sample) the signal is not a function of pH alone: the "curve" is the
    calculated value at each sample, in pH order."""
    from hmfit_core.acid_base import (
        NMRAcidBaseDataset,
        SpectroscopicAcidBaseDataset,
        predict_nmr_acid_base,
        predict_spectroscopy_acid_base,
    )

    from hmfit_gui_qt.acid_base.chemistry import make_system

    pH = np.asarray(pH, float)
    Y = np.asarray(signal, float).reshape(pH.size, -1)
    system = make_system(name, base_charge, list(pka_steps))
    if technique == NMR:
        def run(x, y, opts=None):
            return predict_nmr_acid_base(NMRAcidBaseDataset(pH=x, shifts=y, nuclei_labels=[]), system, opts)
        key = "species_shifts"
    else:
        def run(x, y, opts=None):
            return predict_spectroscopy_acid_base(SpectroscopicAcidBaseDataset(
                pH=x, signal=y, totals=None if totals is None else np.asarray(totals, float).reshape(-1, 1),
                path_length=path_length), system, opts)
        key = "species_signals"
    at = run(pH, Y)
    coeff = np.asarray(at["coefficients"], float).reshape(-1, Y.shape[1])
    if technique != NMR and (totals is not None or path_length is not None):
        order = np.argsort(pH, kind="stable")
        calc = np.asarray(at["calculated"], float).reshape(Y.shape)
        return {"coefficients": coeff, "species_names": list(at["species_names"]), "calculated": calc,
                "residuals": Y - calc, "grid": pH[order], "curves": calc[order],
                "fractions_at_data": np.asarray(at["fractions"], float)}
    if grid is None:
        lo, hi = float(np.nanmin(pH)), float(np.nanmax(pH))
        pad = 0.04 * (hi - lo or 1.0)
        grid = np.linspace(lo - pad, hi + pad, int(grid_points))
    grid = np.asarray(grid, float)
    curve = run(grid, np.zeros((grid.size, Y.shape[1])), {key: coeff})
    calc = np.asarray(at["calculated"], float).reshape(Y.shape)
    return {
        "coefficients": coeff,                          # species (core order) × channels
        "species_names": list(at["species_names"]),
        "calculated": calc,
        "residuals": Y - calc,
        "grid": grid,
        "curves": np.asarray(curve["calculated"], float).reshape(grid.size, Y.shape[1]),
        "fractions_at_data": np.asarray(at["fractions"], float),
    }


__all__ = [
    "UVVIS", "NMR", "TECHNIQUES", "ROLE_ACIDITY", "ROLE_SIGNAL", "ROLE_VOLUME", "ROLE_UNUSED", "ROLES",
    "ROLE_LABELS", "SCALES", "SCALE_NOTES", "SAMPLES_IN_ROWS", "CHANNELS_IN_ROWS", "TEXT", "TechniqueText",
    "ColumnInfo", "Detection", "read_table", "detect", "review", "acidity_scale_of", "is_volume_name",
    "wavelength_of", "sample_ph_from_name", "build_arrays", "channel_order", "default_fit_channels",
    "most_informative", "core_log_beta", "predict",
]
