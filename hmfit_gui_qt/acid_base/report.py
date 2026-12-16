"""Names of the acidity constants in what the workspace shows and exports.

The core numbers its stepwise constants from L upward (core ``pKa1`` = HL ⇌ L + H⁺). The
workspace and its exports use the usual chemical numbering instead: pKa₁ is the first
deprotonation of the fully protonated form, pKa₂ the second, each written next to its reaction.
The core identifier and the cumulative log β stay in the technical detail (a column of the pKa
table and the pKa_convention sheet).

Only labels and row order change here; every number is passed through as the core produced it,
so export precision is unchanged. The core result itself is never modified (the workspace keeps
reading it with the core's names).
"""
from __future__ import annotations

import copy
import re
from typing import Any

import pandas as pd

from hmfit_gui_qt.acid_base import chemistry as chem

_WITH_REACTION = re.compile(r"\bpKa(\d+) \(([^()]*)\)")
_BARE = re.compile(r"\bpKa(\d+)\b")


def _rows(chemistry, pka_steps=None) -> dict[str, chem.ConstantRow]:
    steps = list(pka_steps) if pka_steps is not None else list(chemistry.pka_steps)
    return {r.core_name: r for r in chem.constant_rows(chemistry.name, chemistry.base_charge, steps)}


def convention_lines(chemistry, pka_steps=None) -> list[str]:
    rows = list(_rows(chemistry, pka_steps).values())
    rows.sort(key=lambda r: r.step)
    names = ", ".join(f"{r.label}: {r.reaction}" for r in rows)
    lines = [
        f"Acidity constants in deprotonation order ({names}). They are macroscopic constants: the "
        "model distinguishes protonation states, not sites, so each pKa belongs to a protonation step.",
        "Technical detail - HM fit core numbering: core pKa_n = log beta_n - log beta_(n-1) with cumulative "
        "protonation constants (L + n H+ <=> HnL). Correspondence: "
        + "; ".join(f"{r.label} = core {r.core_name} = {r.relation}" for r in rows) + ".",
    ]
    return lines


def relabel_text(text: str, chemistry, pka_steps=None) -> str:
    """Core report text with pKa₁, pKa₂... and charged reactions; the core's convention
    sentence is replaced by the correspondence above."""
    rows = _rows(chemistry, pka_steps)

    def with_reaction(m: re.Match) -> str:
        r = rows.get(f"pKa{m.group(1)}")
        return f"{r.label} ({r.reaction})" if r else m.group(0)

    def bare(m: re.Match) -> str:
        r = rows.get(m.group(0))
        return f"{r.label} ({r.reaction})" if r else m.group(0)

    out = []
    for line in str(text or "").splitlines():
        if line.strip().lower().startswith("pka convention:"):
            out.extend(convention_lines(chemistry, pka_steps))
            continue
        line = _WITH_REACTION.sub(with_reaction, line)
        line = _BARE.sub(bare, line)
        out.append(line)
    # consecutive "pKaₙ (...) = ..." lines (the core writes them in its own order) in pKa₁, pKa₂... order
    order = {r.label: r.step for r in rows.values()}
    i = 0
    while i < len(out):
        j = i
        while j < len(out) and out[j].split(" (", 1)[0] in order:
            j += 1
        if j - i > 1:
            out[i:j] = sorted(out[i:j], key=lambda ln: order[ln.split(" (", 1)[0]])
        i = max(j, i + 1)
    return "\n".join(out)


def _rename(value: Any, rows) -> Any:
    r = rows.get(str(value))
    return r.label if r else value


def _relabel_frame(df: pd.DataFrame, rows, *, pka_table: bool = False) -> pd.DataFrame:
    df = df.copy()
    if pka_table and "Parameter" in df.columns:
        order = [rows[p].step if p in rows else 10_000 + i for i, p in enumerate(df["Parameter"].astype(str))]
        core = df["Parameter"].astype(str).tolist()
        df.insert(df.columns.get_loc("Parameter") + 1, "Core parameter", core)
        df.insert(df.columns.get_loc("Core parameter") + 1, "pKa from cumulative constants",
                  [f"{rows[p].label} = {rows[p].relation}" if p in rows else "" for p in core])
        if "Equilibrium" in df.columns:
            df["Equilibrium"] = [rows[p].reaction if p in rows else e for p, e in zip(core, df["Equilibrium"])]
        df["Parameter"] = [_rename(p, rows) for p in core]
        df = df.assign(_order=order).sort_values("_order", kind="stable").drop(columns="_order").reset_index(drop=True)
        return df
    for col in ("Parameter", "parameter", "Constant"):
        if col in df.columns:
            df[col] = [_rename(v, rows) for v in df[col]]
    df.index = [_rename(v, rows) for v in df.index]
    df.columns = [_rename(v, rows) for v in df.columns]
    return df


def relabel_export(result: dict[str, Any], chemistry) -> tuple[list[dict], dict[str, Any], str]:
    """(constants, export_data, results_text) for ``write_results_xlsx``, in workspace names."""
    from hmfit_gui_qt.acid_base.chemistry import core_to_steps

    pka_core = [c.get("value") for c in result.get("constants") or [] if str(c.get("parameter", "")).startswith("pKa")]
    steps = core_to_steps(pka_core) if len(pka_core) == chemistry.n_protons else None
    rows = _rows(chemistry, steps)

    constants = []
    pka_rows = []
    for c in result.get("constants") or []:
        c = dict(c)
        r = rows.get(str(c.get("parameter")))
        if r is not None:
            c["core_parameter"] = c["parameter"]
            c["parameter"] = r.label
            c["equilibrium"] = r.reaction
            pka_rows.append((r.step, c))
        else:
            constants.append(c)
    constants = [c for _s, c in sorted(pka_rows, key=lambda t: t[0])] + constants

    export_data = dict(result.get("export_data") or {})
    for key, value in list(export_data.items()):
        if isinstance(value, pd.DataFrame):
            export_data[key] = _relabel_frame(value, rows, pka_table=key in ("error_pka_table",))
        elif key in ("pka_table", "parameter_table") and isinstance(value, list):
            new = []
            for item in value:
                item = dict(item) if isinstance(item, dict) else item
                if isinstance(item, dict) and str(item.get("parameter")) in rows:
                    r = rows[str(item["parameter"])]
                    item["core_parameter"] = item["parameter"]
                    item["parameter"] = r.label
                    if "equilibrium" in item:
                        item["equilibrium"] = r.reaction
                new.append(item)
            export_data[key] = new
        elif key == "fit_summary" and isinstance(value, dict):
            summary = copy.deepcopy(value)
            if isinstance(summary.get("line"), list):
                summary["line"] = relabel_text("\n".join(map(str, summary["line"])), chemistry, steps).splitlines()
            export_data[key] = summary
    export_data["pka_convention"] = convention_lines(chemistry, steps)
    text = relabel_text(str(result.get("results_text") or ""), chemistry, steps)
    return constants, export_data, text


def known_ph_tables(result: dict[str, Any], chemistry, measurement, export_data: dict[str, Any],
                    text: str) -> tuple[dict[str, Any], dict[str, pd.DataFrame], str]:
    """Every signal of a UV-Vis/NMR fit in the export, from the core's own arrays.

    ``Experimental_vs_Calc`` gets one observed/calculated/residual column per signal fitted (the
    core's payload holds the first signal only) and ``Signal_responses`` the response of each
    species at each signal (the core's linear coefficients). The acidity column is named after
    the declared scale (pH, pD or pH*). Values are the core's, unrounded.
    """
    import numpy as np

    ctx = result.get("errors_context") or {}
    ds = ctx.get("dataset") or {}
    nmr = measurement.technique == "nmr"
    obs = ds.get("shifts_observed" if nmr else "signal_observed")
    calc = ds.get("shifts_calculated" if nmr else "signal_calculated")
    ph = np.asarray(ds.get("pH") or [], float)
    labels = [measurement.channel_labels[j] for j in measurement.fitted_indices()]
    export_data = dict(export_data)
    extra: dict[str, pd.DataFrame] = {}
    scale = measurement.scale
    if obs is not None and calc is not None and ph.size:
        Y = np.asarray(obs, float).reshape(ph.size, -1)
        C = np.asarray(calc, float).reshape(ph.size, -1)
        names = [n for n, u in zip(measurement.sample_names, measurement.included) if u]
        frame: dict[str, Any] = {"Sample": names if len(names) == ph.size else list(range(1, ph.size + 1)), scale: ph}
        for j, lab in enumerate(labels[: Y.shape[1]]):
            frame[f"{lab} observed"] = Y[:, j]
            frame[f"{lab} calculated"] = C[:, j]
            frame[f"{lab} residual"] = Y[:, j] - C[:, j]
        export_data["experimental_vs_calculated"] = pd.DataFrame(frame).to_dict(orient="list")
    coeff = export_data.get("limiting_shifts" if nmr else "pure_signals")
    if coeff is not None:
        B = np.asarray(coeff, float)
        if B.ndim == 1:
            B = B.reshape(-1, 1)
        species = chem.species_labels(chemistry.name, chemistry.base_charge, chemistry.n_protons)  # core order
        unit = " (ppm)" if nmr else " (absorbance)"
        rows = []
        for j, lab in enumerate(labels[: B.shape[1]]):
            row = {"Signal": lab}
            for i in reversed(range(min(len(species), B.shape[0]))):     # most protonated first
                row[f"{species[i]}{unit}"] = B[i, j]
            rows.append(row)
        extra["Signal_responses"] = pd.DataFrame(rows)
    sp = export_data.get("species_vs_pH")
    if isinstance(sp, dict) and "pH" in sp and scale != "pH":
        sp = dict(sp)
        sp[scale] = sp.pop("pH")
        export_data["species_vs_pH"] = {scale: sp[scale], **{k: v for k, v in sp.items() if k != scale}}
    head = [f"{'NMR' if nmr else 'UV-Vis'} at known {scale}: {len(labels)} signal(s) fitted together; the pKa "
            f"are shared, each signal has its own species responses (Signal_responses sheet).",
            f"Signals fitted: {', '.join(labels)}."]
    if scale != "pH":
        from hmfit_gui_qt.acid_base.known_ph import SCALE_NOTES

        head.append(SCALE_NOTES[scale])
    export_data["pka_convention"] = head + list(export_data.get("pka_convention") or [])
    text = "\n".join(head) + "\n\n" + text
    return export_data, extra, text


__all__ = ["convention_lines", "relabel_text", "relabel_export", "known_ph_tables"]
