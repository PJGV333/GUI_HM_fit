"""'Determine pKa with these data': hand the data open in Spectroscopy or NMR to Acid–base.

The handover reuses what the module already knows - file, sheets, the channels (wavelengths)
or signals selected and their units - and looks for the acidity of each sample (a column named
pH, pD or pH*): in the NMR shifts sheet itself, or in the concentration sheet. When there is
none, the Acid–base data step opens with the samples listed so the user can type their pH.

**Pairing the conditions with the samples.** A concentration sheet lists conditions row by
row; the samples are the spectra (columns of the spectra sheet) or the rows of the shifts sheet.
Every sample keeps its name and its original position, including those dropped because their
spectrum or shifts are empty. The pairing is, in this order:

1. by identifier, when a column of the conditions holds unique values that name every sample
   exactly once (whatever the order of the rows);
2. by position, when the conditions have one row per original sample position (empty samples
   included): a dropped sample never shifts the rows of the others;
3. otherwise ambiguous: the options that fit are offered and the analysis waits until the user
   picks one in the preview.

A column that explicitly names samples (headed Sample, ID, Name, ...; not a plain 1..n row
count) but names none of these samples means the sheet may belong to another experiment: the
pairing by position is then never automatic. The preview lists the names in both sheets and
offers another conditions sheet, typing each pH, or the row order chosen explicitly.

The result is a table with one row per sample (its name, the acidity when found, one column per
wavelength or resonance, and the other condition columns so any of them can be assigned as the
pH), the roles of its columns, and the pairing used with its alternatives.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

from hmfit_gui_qt.acid_base import known_ph as kp

SAMPLE_COLUMN = "Sample"
ROW_COLUMN = "Sample (row)"      # NMR sheet without sample names: the row of each sample


def _acidity_column(df: pd.DataFrame | None) -> tuple[str, str]:
    if df is None:
        return "", ""
    for c in df.columns:
        scale = kp.acidity_scale_of(str(c))
        if scale:
            return str(c), scale
    return "", ""


def _ident(value: Any) -> str:
    """Comparable form of a sample identifier ('B', 'b ', 2, 2.0 and '2' compare as equal)."""
    if value is None:
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return ""
        return str(int(value)) if float(value).is_integer() else repr(float(value))
    text = str(value).strip()
    try:
        f = float(text.replace(",", "."))
        if math.isfinite(f) and f.is_integer() and text.replace(".0", "").lstrip("-").isdigit():
            return str(int(f))
    except ValueError:
        pass
    return text.casefold()


# --------------------------------------------------------------------------- pairing
@dataclass
class Pairing:
    key: str                     # "id:<column>" | "position" | "position_kept" | "manual"
    label: str                   # shown in the preview
    rows: list[int | None]       # for each sample: the row of the conditions sheet (None: no row)
    detail: str = ""
    conflicts: dict[str, list[int]] = field(default_factory=dict)   # sample -> its candidate rows
    missing: list[str] = field(default_factory=list)                # samples no row names
    unmatched: dict[str, list[str]] = field(default_factory=dict)   # id column -> its names (none match)


_NAME_TOKENS = kp._INDEX_TOKENS | {"name", "names", "label", "code"}


def _explicit_identifier(conc: pd.DataFrame, col: Any) -> bool:
    """A column headed as sample names (Sample, ID, Name...) whose values are not just the row
    numbers 1..n (or 0..n-1): it says which sample each row is."""
    if not set(kp._tokens(str(col))) & _NAME_TOKENS:
        return False
    values = pd.to_numeric(conc[col], errors="coerce")
    if values.notna().all():
        v = values.to_numpy(float)
        n = len(v)
        if np.allclose(v, np.arange(1, n + 1)) or np.allclose(v, np.arange(n)):
            return False
    return bool(conc[col].notna().any())


def _identifier_like(conc: pd.DataFrame, col: Any) -> bool:
    """A column that can name samples: text values, or a name such as Sample, ID, No."""
    if set(kp._tokens(str(col))) & kp._INDEX_TOKENS:
        return True
    values = [v for v in conc[col].tolist() if not (isinstance(v, float) and math.isnan(v))]
    numeric = pd.to_numeric(pd.Series(values, dtype=object), errors="coerce").notna().sum()
    return bool(values) and numeric < len(values)


def _row_label(conc: pd.DataFrame, r: int) -> str:
    ph_col, scale = _acidity_column(conc)
    text = f"row {r + 1} of the conditions"
    if ph_col:
        v = pd.to_numeric(pd.Series([conc[ph_col].iloc[r]]), errors="coerce").iloc[0]
        text += f": {scale} {v:g}" if pd.notna(v) else f": no {scale}"
    return text


def pair_samples(names: Sequence[str], positions: Sequence[int], n_slots: int,
                 conc: pd.DataFrame | None, exclude: Sequence[str] = ()) -> tuple[list[Pairing], bool, str]:
    """Ways of pairing the rows of ``conc`` with the samples, the first being the one proposed.

    ``names`` and ``positions`` describe the samples kept (non-empty), ``positions`` being their
    0-based position among all ``n_slots`` samples of the source sheet. Returns the options,
    whether the choice is ambiguous (the user has to confirm it) and a sentence explaining it.
    """
    if conc is None or not len(conc.index):
        return [], False, ""
    n_rows, n_kept = len(conc.index), len(names)
    keys = [_ident(n) for n in names]
    full: list[Pairing] = []
    partial: list[Pairing] = []
    unmatched: dict[str, list[str]] = {}
    for col in conc.columns:
        if str(col) in exclude or kp.acidity_scale_of(str(col)) or not _identifier_like(conc, col):
            continue
        ids = [_ident(v) for v in conc[col].tolist()]
        matches = [[r for r, i in enumerate(ids) if i and i == k] for k in keys]
        if not any(matches):      # names nothing in the data: not an identifier of these samples,
            if _explicit_identifier(conc, col):   # but if it is headed as one, these are other samples
                unmatched[str(col)] = [str(v) for v in conc[col].tolist()
                                       if not (isinstance(v, float) and math.isnan(v))]
            continue
        rows = [m[0] if len(m) == 1 else None for m in matches]
        conflicts = {str(n): m for n, m in zip(names, matches) if len(m) > 1}
        missing = [str(n) for n, m in zip(names, matches) if not m]
        if not conflicts and not missing:
            full.append(Pairing(f"id:{col}", f"By name («{col}»)", rows,
                                f"each sample takes the row whose «{col}» is its name"))
        else:
            unique = sum(r is not None for r in rows)
            partial.append(Pairing(f"id:{col}", f"By name («{col}»), {unique} of {n_kept} certain", rows,
                                   f"the samples named once in «{col}» take that row", conflicts, missing))
    positional: list[Pairing] = []
    if n_rows == n_slots:
        dropped = n_slots - n_kept
        detail = "row i of the conditions = sample i of the data sheet"
        if dropped:
            detail += (f" (counting the {dropped} empty samples, which keep their rows)" if dropped > 1
                       else " (counting the empty sample, which keeps its row)")
        positional.append(Pairing("position", "By position, every sample",
                                  [int(p) for p in positions], detail))
    if n_rows == n_kept and n_kept != n_slots:
        positional.append(Pairing("position_kept", "By position, non-empty samples",
                                  list(range(n_kept)), "row i of the conditions = i-th non-empty sample"))
    manual = Pairing("manual", "None: type each pH", [None] * n_kept,
                     "the conditions are not used for the pH")

    def _same(a: Pairing, b: Pairing) -> bool:
        return a.rows == b.rows

    if len(full) >= 1 and all(_same(full[0], f) for f in full[1:]):
        chosen = full[0]
        disagree = [p for p in positional if not _same(p, chosen)]
        note = f"Conditions paired with the samples by name: {chosen.detail}."
        if disagree:
            note += " The rows are in another order than the samples; the names decide."
        return [chosen], False, note
    if len(full) > 1:
        options = full + positional + [manual]
        return options, True, ("Several columns of the conditions name the samples and they disagree: "
                               "choose how to pair them before fitting.")
    if partial:   # a column names the samples, but not every one exactly once: never fall back silently
        best = max(partial, key=lambda p: sum(r is not None for r in p.rows))
        col = best.key[3:]
        sure = [f"{n} → {_row_label(conc, r).replace(' of the conditions', '')}"
                for n, r in zip(names, best.rows) if r is not None]
        parts = [f"Paired by «{col}»" + (f": {', '.join(sure)}." if sure else ": no sample is certain.")]
        for n, rows in best.conflicts.items():
            listed = " and ".join(str(r + 1) for r in rows)
            parts.append(f"{n} matches rows {listed} of «{col}»: choose its row, type its pH, or choose "
                         f"another pairing.")
        if best.missing:
            parts.append(f"No row of «{col}» names {', '.join(best.missing)}: type the pH or choose another "
                         f"pairing.")
        others = [p for p in partial if p is not best]
        return [best] + others + positional + [manual], True, " ".join(parts)
    if unmatched:     # the sheet names other samples: maybe another experiment; never by row order silently
        col, theirs = next(iter(unmatched.items()))
        for p in positional:
            p.label += f" (ignoring «{col}»)"
        manual = Pairing("manual", "None: type each pH", [None] * n_kept,
                         "the conditions are not used for the pH", missing=[str(n) for n in names],
                         unmatched=dict(unmatched))
        ours = ", ".join(str(n) for n in names)
        why = (f"No sample is named in «{col}» of the conditions: they name {', '.join(theirs)}; "
               f"the samples with data are {ours}. The conditions may belong to another experiment: "
               f"choose another conditions sheet, type each pH, or choose the pairing by row order.")
        return [manual] + positional, True, why
    if len(positional) == 1 and positional[0].key == "position":
        return positional, False, f"Conditions paired with the samples by position: {positional[0].detail}."
    options = positional + [manual]
    if positional:
        what = " or ".join(p.detail for p in positional)
        why = (f"The conditions have {n_rows} rows for {n_kept} samples with data "
               f"({n_slots - n_kept} empty) and no column naming the samples: they may pair as {what}.")
    else:
        why = (f"The conditions have {n_rows} rows for {n_kept} samples with data "
               f"({n_slots} in the sheet) and no column naming them.")
    return options, True, why + " Choose how to pair them before fitting."


def _merge(table: pd.DataFrame, roles: dict[str, str], conc: pd.DataFrame | None, pairing: Pairing | None,
           *, use_acidity: bool = True, skip: Sequence[str] = (),
           sample_col: str = SAMPLE_COLUMN) -> tuple[pd.DataFrame, str, dict[str, str]]:
    """The table with the condition columns of the paired rows added; the acidity column (when
    ``use_acidity``) becomes the pH of the samples, the others stay available but unused."""
    if conc is None or pairing is None:
        return table, "", {}
    ph_col, scale = _acidity_column(conc) if use_acidity else ("", "")
    if pairing.key == "manual":
        ph_col, scale = "", ""
    front: dict[str, Any] = {}
    colmap: dict[str, str] = {}
    for c in conc.columns:
        name = str(c)
        if name in skip:
            continue
        values = conc[c].tolist()
        col = [values[r] if r is not None else np.nan for r in pairing.rows]
        out = name if name not in table.columns else f"{name} (conditions)"
        front[out] = col
        colmap[name] = out
        roles[out] = kp.ROLE_ACIDITY if name == ph_col else kp.ROLE_UNUSED
    if not front:
        return table, scale, colmap
    first = [sample_col] if sample_col in table.columns else []
    acid = [ph_col] if ph_col and ph_col in front else []
    rest_front = [c for c in front if c not in acid]
    merged = pd.concat([table[first].reset_index(drop=True), pd.DataFrame(front)[acid + rest_front],
                        table.drop(columns=first).reset_index(drop=True)], axis=1)
    return merged, scale if ph_col else "", colmap


def _payload(technique: str, tables: dict[str, tuple[pd.DataFrame, dict[str, str], str, dict[str, str]]],
             options: list[Pairing], ambiguous: bool, note: str, *, path: str, sheet: str, fit: list[str] | None,
             origin: str, dropped: list[str], conc: pd.DataFrame | None = None,
             names: Sequence[str] = ()) -> dict[str, Any]:
    """``pairing`` holds what the preview needs to let the user decide: every option with its
    table, and for a pairing by name the samples left open (several rows, or none) with their
    candidate rows; ``conditions`` and ``column_map`` let the preview copy a chosen row in."""
    key = options[0].key if options else ""
    df, roles, scale, _colmap = tables[key]
    pairing = None
    if options or note:
        pairing = {
            "options": [{"key": o.key, "label": o.label, "detail": o.detail,
                         "conflicts": {n: [{"row": r, "label": _row_label(conc, r)} for r in rows]
                                       for n, rows in o.conflicts.items()} if conc is not None else {},
                         "missing": list(o.missing), "unmatched": dict(o.unmatched)} for o in options],
            "chosen": key, "ambiguous": ambiguous, "note": note, "dropped": list(dropped),
            "samples": [str(n) for n in names], "conditions": conc, "resolved": {},
            "alternatives": {k: {"df": t[0], "roles": t[1], "scale": t[2] or None, "column_map": t[3]}
                             for k, t in tables.items()}}
    return {
        "technique": technique, "df": df, "source_path": str(path), "sheet": sheet,
        "roles": roles, "fit_labels": fit, "origin_module": origin, "scale": scale or None,
        "missing_ph": not scale, "pairing": pairing,
    }


def _other_sheets(path: str, data_sheet: str) -> list[str]:
    try:
        return [s for s in pd.ExcelFile(path).sheet_names if s != data_sheet]
    except Exception:
        return []


def _read_conditions(path: str, conc_sheet: str, data_sheet: str) -> pd.DataFrame | None:
    if not conc_sheet or conc_sheet == data_sheet:
        return None         # no separate conditions sheet
    conc = pd.read_excel(path, sheet_name=conc_sheet)
    conc = conc.dropna(how="all")
    return conc.reset_index(drop=True) if len(conc.index) else None


# ---------------------------------------------------------------------------- UV-Vis
def from_spectroscopy(path: str, spectra_sheet: str, conc_sheet: str = "",
                      selected_wavelengths: Sequence[float] | None = None) -> dict[str, Any]:
    """Spectra sheet: first column the wavelength (nm), one column per sample."""
    spectra = pd.read_excel(path, sheet_name=spectra_sheet)
    axis = pd.to_numeric(spectra.iloc[:, 0], errors="coerce").to_numpy(float)
    keep = np.isfinite(axis)
    all_cols = list(spectra.columns[1:])
    kept = [(i, c) for i, c in enumerate(all_cols)
            if np.isfinite(pd.to_numeric(spectra[c], errors="coerce").to_numpy(float)[keep]).any()]
    if not kept or not keep.any():
        raise ValueError(f"Sheet «{spectra_sheet}» has no spectra (wavelength in the first column, "
                         f"one column per sample).")
    positions = [i for i, _c in kept]
    sample_cols = [c for _i, c in kept]
    names = [str(c) for c in sample_cols]
    dropped = [str(c) for i, c in enumerate(all_cols) if i not in positions]
    A = np.column_stack([pd.to_numeric(spectra[c], errors="coerce").to_numpy(float)[keep] for c in sample_cols]).T
    labels = [f"{v:g} nm" for v in axis[keep]]
    base = pd.DataFrame(A, columns=labels)
    base.insert(0, SAMPLE_COLUMN, names)
    base_roles = {SAMPLE_COLUMN: kp.ROLE_UNUSED, **{lab: kp.ROLE_SIGNAL for lab in labels}}
    conc = _read_conditions(path, conc_sheet, spectra_sheet)
    options, ambiguous, note = pair_samples(names, positions, len(all_cols), conc)
    tables: dict[str, tuple[pd.DataFrame, dict[str, str], str]] = {}
    for opt in options or [None]:
        roles = dict(base_roles)
        skip = [opt.key[3:]] if opt is not None and opt.key.startswith("id:") else []
        table, scale, colmap = _merge(base.copy(), roles, conc, opt, skip=skip)
        if not scale and (opt is None or opt.key == "manual"):   # pH written in the sample names?
            ph = [kp.sample_ph_from_name(n) for n in names]
            if all(v is not None for v in ph):
                table.insert(1, "pH", ph)
                roles["pH"] = kp.ROLE_ACIDITY
                scale = "pH"
        tables[opt.key if opt is not None else ""] = (table, roles, scale, colmap)
    fit = None
    if selected_wavelengths is not None and len(selected_wavelengths) and len(selected_wavelengths) < len(labels):
        chosen = {round(float(v), 6) for v in selected_wavelengths}
        fit = [lab for lab, v in zip(labels, axis[keep]) if round(float(v), 6) in chosen]
    if dropped:
        note = (note + " " if note else "") + (f"Empty spectrum, not used: {', '.join(dropped)}.")
    payload = _payload(kp.UVVIS, tables, options, ambiguous, note, path=path, sheet=spectra_sheet, fit=fit,
                       origin="Spectroscopy", dropped=dropped, conc=conc, names=names)
    _remember_source(payload, "spectroscopy", path, spectra_sheet, conc_sheet, selected_wavelengths,
                     [str(c) for c in all_cols], dropped)
    return payload


def _remember_source(payload: dict[str, Any], kind: str, path: str, data_sheet: str, conc_sheet: str,
                     selected: Sequence[Any] | None, all_names: Sequence[str], dropped: Sequence[str]) -> None:
    """What the preview needs to show both sheets and to redo the handover with another
    conditions sheet (``redo``)."""
    pr = payload.get("pairing")
    if pr is None:
        return
    pr["data_sheet"], pr["conditions_sheet"] = data_sheet, conc_sheet
    pr["data_names"] = [f"{n} (empty)" if n in dropped else str(n) for n in all_names]
    pr["condition_sheets"] = _other_sheets(path, data_sheet)
    pr["redo"] = {"kind": kind, "path": str(path), "data_sheet": data_sheet,
                  "selected": None if selected is None else list(selected)}


def redo(spec: dict[str, Any], conc_sheet: str) -> dict[str, Any]:
    """The same handover with another conditions sheet."""
    fn = from_spectroscopy if spec["kind"] == "spectroscopy" else from_nmr
    return fn(spec["path"], spec["data_sheet"], conc_sheet, spec.get("selected"))


# ------------------------------------------------------------------------------- NMR
def from_nmr(path: str, shift_sheet: str, conc_sheet: str = "",
             selected_signals: Sequence[str] | None = None) -> dict[str, Any]:
    """Shift sheet: one row per sample, one column per resonance (ppm). It may also hold the
    acidity of each sample (pH, pD or pH*) and other columns: they are recognised like in an
    import, so pD is never offered as a resonance."""
    shifts = pd.read_excel(path, sheet_name=shift_sheet)
    det = kp.detect(shifts, kp.NMR)
    own_acidity = det.acidity_column
    role_of = {c.name: c.role for c in det.columns}
    signal_cols = [c for c in det.signal_columns]
    if selected_signals:      # what the NMR tab has ticked, minus what cannot be a resonance
        picked = [str(s) for s in selected_signals
                  if str(s) in role_of and role_of[str(s)] not in (kp.ROLE_ACIDITY, kp.ROLE_VOLUME)]
        for s in picked:
            if s not in signal_cols:
                signal_cols.append(s)
    if not signal_cols:
        raise ValueError(f"Sheet «{shift_sheet}» has no chemical shifts.")
    numeric = shifts[signal_cols].apply(pd.to_numeric, errors="coerce")
    has_data = np.isfinite(numeric.to_numpy(float)).any(axis=1)
    positions = [int(i) for i in np.flatnonzero(has_data)]
    id_col = next((c.name for c in det.columns
                   if c.role == kp.ROLE_UNUSED and c.reason in ("sample numbers", "sample names")), "")
    all_names = [str(v) for v in shifts[id_col].tolist()] if id_col else [str(i + 1) for i in range(len(shifts.index))]
    names = [all_names[i] for i in positions]
    dropped = [all_names[i] for i in range(len(all_names)) if i not in positions]
    base = shifts.iloc[positions].reset_index(drop=True).copy()
    base_roles: dict[str, str] = {}
    for c in base.columns:
        name = str(c)
        if name in signal_cols:
            base_roles[name] = kp.ROLE_SIGNAL
        else:
            base_roles[name] = role_of.get(name, kp.ROLE_UNUSED)
            if base_roles[name] == kp.ROLE_SIGNAL:
                base_roles[name] = kp.ROLE_UNUSED      # not chosen in the NMR tab
    base.columns = [str(c) for c in base.columns]
    if id_col:
        base = base.rename(columns={id_col: SAMPLE_COLUMN}) if id_col != SAMPLE_COLUMN else base
        base_roles[SAMPLE_COLUMN] = base_roles.pop(id_col, kp.ROLE_UNUSED)
        cols = [SAMPLE_COLUMN] + [c for c in base.columns if c != SAMPLE_COLUMN]
        base = base[cols]
    else:                              # no names in the sheet: the row numbers name the samples
        base.insert(0, ROW_COLUMN, names)
        base_roles[ROW_COLUMN] = kp.ROLE_UNUSED
    sample_col = SAMPLE_COLUMN if id_col else ROW_COLUMN
    if own_acidity:                    # acidity first, then the resonances
        cols = [sample_col, own_acidity] + [c for c in base.columns if c not in (sample_col, own_acidity)]
        base = base[cols]
    conc = _read_conditions(path, conc_sheet, shift_sheet)
    note_extra = ""
    if own_acidity:
        options, ambiguous, note = [], False, ""
        note_extra = f"«{own_acidity}» read from the sheet «{shift_sheet}», on the same rows as the shifts."
        tables = {"": (base, base_roles, det.scale, {})}
        if conc is not None:
            other, _s = _acidity_column(conc)
            if other:
                note_extra += f" «{other}» of «{conc_sheet}» is not used for the acidity."
            opts, amb, note = pair_samples(names, positions, len(all_names), conc,
                                           exclude=[id_col] if id_col else [])
            if opts and not amb:
                roles = dict(base_roles)
                skip = [opts[0].key[3:]] if opts[0].key.startswith("id:") else []
                table, _sc, colmap = _merge(base.copy(), roles, conc, opts[0], use_acidity=False, skip=skip,
                                            sample_col=sample_col)
                tables = {"": (table, roles, det.scale, colmap)}
            note = ""
    else:
        options, ambiguous, note = pair_samples(names, positions, len(all_names), conc)
        tables = {}
        for opt in options or [None]:
            roles = dict(base_roles)
            skip = [opt.key[3:]] if opt is not None and opt.key.startswith("id:") else []
            table, scale, colmap = _merge(base.copy(), roles, conc, opt, skip=skip, sample_col=sample_col)
            tables[opt.key if opt is not None else ""] = (table, roles, scale, colmap)
    fit = [s for s in (selected_signals or []) if str(s) in signal_cols] or None
    if fit is not None:
        fit = [str(s) for s in fit]
    notes = " ".join(n for n in (note_extra, note) if n)
    if dropped:
        notes = (notes + " " if notes else "") + f"Rows without shifts, not used: {', '.join(dropped)}."
    payload = _payload(kp.NMR, tables, options, ambiguous, notes, path=path, sheet=shift_sheet, fit=fit,
                       origin="NMR", dropped=dropped, conc=conc, names=names)
    if own_acidity:
        payload["scale"], payload["missing_ph"] = det.scale, False
    _remember_source(payload, "nmr", path, shift_sheet, conc_sheet, selected_signals, all_names, dropped)
    return payload


__all__ = ["from_spectroscopy", "from_nmr", "pair_samples", "Pairing", "redo"]
