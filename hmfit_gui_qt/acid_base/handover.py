"""'Determine pKa with these data': hand the data open in Spectroscopy or NMR to Acid–base.

The handover reuses what the module already knows - file, sheets, the channels (wavelengths)
or signals selected and their units - and looks for the acidity of each sample in the
concentration sheet (a column named pH, pD or pH*). When there is none, the Acid–base data
step opens with the samples listed so the user can type their pH.

The result is a table with one row per sample (acidity column when found, one column per
wavelength or resonance, and the other columns of the concentration sheet so any of them can be
assigned as the pH), plus the roles of its columns.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from hmfit_gui_qt.acid_base import known_ph as kp


def _acidity_column(df: pd.DataFrame | None) -> tuple[str, str]:
    if df is None:
        return "", ""
    for c in df.columns:
        scale = kp.acidity_scale_of(str(c))
        if scale:
            return str(c), scale
    return "", ""


def _merge_conditions(table: pd.DataFrame, roles: dict[str, str], conc: pd.DataFrame | None,
                      n_samples: int) -> tuple[pd.DataFrame, str]:
    """Add the concentration-sheet columns (one row per sample) to the table; the acidity
    column becomes the pH of the samples, the others stay available but unused."""
    ph_col, scale = _acidity_column(conc)
    if conc is None or len(conc.index) < n_samples:
        return table, ""
    extra = conc.iloc[:n_samples].reset_index(drop=True)
    front = {}
    for c in extra.columns:
        name = str(c)
        if name in table.columns:
            continue
        front[name] = extra[c].to_numpy()
        roles[name] = kp.ROLE_ACIDITY if name == ph_col else kp.ROLE_UNUSED
    if not front:
        return table, scale
    merged = pd.concat([pd.DataFrame(front), table.reset_index(drop=True)], axis=1)
    if ph_col:   # the acidity first, then the signals
        cols = [ph_col] + [c for c in merged.columns if c != ph_col]
        merged = merged[cols]
    return merged, scale


def from_spectroscopy(path: str, spectra_sheet: str, conc_sheet: str = "",
                      selected_wavelengths: Sequence[float] | None = None) -> dict[str, Any]:
    """Spectra sheet: first column the wavelength (nm), one column per sample."""
    spectra = pd.read_excel(path, sheet_name=spectra_sheet)
    axis = pd.to_numeric(spectra.iloc[:, 0], errors="coerce").to_numpy(float)
    keep = np.isfinite(axis)
    sample_cols = [c for c in spectra.columns[1:]
                   if np.isfinite(pd.to_numeric(spectra[c], errors="coerce").to_numpy(float)).any()]
    if not sample_cols or not keep.any():
        raise ValueError(f"Sheet «{spectra_sheet}» has no spectra (wavelength in the first column, "
                         f"one column per sample).")
    A = np.column_stack([pd.to_numeric(spectra[c], errors="coerce").to_numpy(float)[keep] for c in sample_cols]).T
    labels = [f"{v:g} nm" for v in axis[keep]]
    table = pd.DataFrame(A, columns=labels)
    table.insert(0, "Sample", [str(c) for c in sample_cols])
    roles = {"Sample": kp.ROLE_UNUSED, **{lab: kp.ROLE_SIGNAL for lab in labels}}
    conc = pd.read_excel(path, sheet_name=conc_sheet) if conc_sheet else None
    table, scale = _merge_conditions(table, roles, conc, len(sample_cols))
    if not scale:   # pH written in the sample names?
        ph = [kp.sample_ph_from_name(str(c)) for c in sample_cols]
        if all(v is not None for v in ph):
            table.insert(1, "pH", ph)
            roles["pH"] = kp.ROLE_ACIDITY
            scale = "pH"
    fit = None
    if selected_wavelengths is not None and len(selected_wavelengths) and len(selected_wavelengths) < len(labels):
        chosen = {round(float(v), 6) for v in selected_wavelengths}
        fit = [lab for lab, v in zip(labels, axis[keep]) if round(float(v), 6) in chosen]
    return {
        "technique": kp.UVVIS, "df": table, "source_path": str(path), "sheet": spectra_sheet,
        "roles": roles, "fit_labels": fit, "origin_module": "Spectroscopy", "scale": scale or None,
        "missing_ph": not scale,
    }


def from_nmr(path: str, shift_sheet: str, conc_sheet: str = "",
             selected_signals: Sequence[str] | None = None) -> dict[str, Any]:
    """Shift sheet: one column per resonance (ppm), one row per sample."""
    shifts = pd.read_excel(path, sheet_name=shift_sheet)
    signal_cols = [str(c) for c in shifts.columns
                   if np.isfinite(pd.to_numeric(shifts[c], errors="coerce").to_numpy(float)).any()]
    if not signal_cols:
        raise ValueError(f"Sheet «{shift_sheet}» has no chemical shifts.")
    table = shifts[signal_cols].apply(pd.to_numeric, errors="coerce")
    table.columns = signal_cols
    roles = {c: kp.ROLE_SIGNAL for c in signal_cols}
    conc = pd.read_excel(path, sheet_name=conc_sheet) if conc_sheet else None
    table, scale = _merge_conditions(table, roles, conc, len(table.index))
    fit = [str(s) for s in selected_signals] if selected_signals else None
    return {
        "technique": kp.NMR, "df": table, "source_path": str(path), "sheet": shift_sheet,
        "roles": roles, "fit_labels": fit, "origin_module": "NMR", "scale": scale or None,
        "missing_ph": not scale,
    }


__all__ = ["from_spectroscopy", "from_nmr"]
