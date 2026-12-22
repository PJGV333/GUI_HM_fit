# SPDX-License-Identifier: GPL-3.0-or-later
"""Full report of one run, built only from its RunRecord (the calculation is not repeated).

``report_sections(record)`` returns the applicable sections as (title, blocks); a block is
("text", str), ("kv", [(key, value)]) or ("table", header, rows). ``to_text`` and
``to_html`` render them; the HTML is self-contained (inline CSS, no scripts, no links out).
"""
from __future__ import annotations

import html
import json
from typing import Any

from .formatting import format_number
from .run_record import DIAGNOSTIC_SECTIONS, RunRecord

Block = tuple


def _fmt(value: Any, kind: str = "generic") -> str:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)[:2000]
    if value is None:
        return "—"
    return format_number(value, kind)


def _param_rows(record: RunRecord, which: str) -> list[list[str]]:
    rows = []
    kind = "generic" if record.module == "kinetics" else "log"
    for p in record.parameters:
        if which == "initial":
            if p.get("derived"):
                continue
            rows.append([p.get("id", ""), p.get("species") or p.get("reaction") or "", p.get("name", ""),
                         _fmt(p.get("initial"), kind), p.get("status") if p.get("status") == "Fixed" else "free"])
        elif which == "bounds":
            if p.get("derived"):
                continue
            rows.append([p.get("id", ""), _fmt(p.get("lower"), kind), _fmt(p.get("upper"), kind),
                         "fixed" if p.get("fixed") else "free"])
        else:
            se = "Fixed" if p.get("status") == "Fixed" else _fmt(p.get("se"), "se_log" if kind == "log" else kind)
            rows.append([p.get("species") or p.get("reaction") or "", p.get("name", ""), _fmt(p.get("value"), kind), se,
                         _fmt(p.get("rel_se_pct"), "percent"), _fmt(p.get("linear_value"), "linear"),
                         p.get("units", ""), p.get("status", "")])
    return rows


def report_sections(record: RunRecord) -> list[tuple[str, list[Block]]]:
    cfg = record.config or {}
    res = record.result or {}
    S: list[tuple[str, list[Block]]] = []
    S.append(("Run information", [("kv", [
        ("Run ID", record.run_id), ("Module", record.module_title), ("Technique", record.technique),
        ("Calculation", record.calculation_type), ("Started", record.created_at),
        ("Elapsed", f"{record.elapsed_s:.2f} s" if record.elapsed_s is not None else "—"),
        ("Status", record.status), ("Outcome", record.outcome),
        ("Results", "stored results opened from a file" if record.source == "stored" else "computed in this session"),
    ])]))
    exp = [("Data", record.data_name or "—"), ("Observations", record.n_observations),
           ("Experiments / points", record.n_experiments)]
    for f in (record.inputs or {}).get("files") or []:
        exp.append((f"Input file {f['name']}", f"SHA-256 {f.get('sha256_source')}"))
    S.append(("Experimental information", [("kv", exp)]))
    model: list[Block] = []
    if record.module == "kinetics":
        model.append(("text", str(cfg.get("mechanism_text") or "—")))
    else:
        from .project import model_subset

        model.append(("kv", [(k, v) for k, v in model_subset(cfg).items()]))
    S.append(("Chemical model", model))
    if record.parameters:
        S.append(("Initial parameters", [("table", ["ID", "Species / reaction", "Parameter", "Initial", "Fixed"],
                                          _param_rows(record, "initial"))]))
        S.append(("Final parameters", [("table", ["Species / reaction", "Parameter", "Value", "SE", "Rel. SE (%)",
                                                  "Linear value", "Units", "Status"], _param_rows(record, "final"))]))
        S.append(("Constraints and bounds", [("table", ["ID", "Lower", "Upper", "Fixed/free"],
                                              _param_rows(record, "bounds"))]))
    from .xlsx_report import OPTIMIZATION_KEYS

    S.append(("Optimization settings", [("kv", [(k, cfg[k]) for k in OPTIMIZATION_KEYS if k in cfg]
                                         + [("Optimizer (as run)", record.optimizer)])]))
    if record.statistics:
        S.append(("Statistical results", [("table", ["Statistic", "Value", "Unit", "Level", "Description"],
                                           [[s["name"], _fmt(s["value"]), s.get("unit", ""), s.get("kind", ""),
                                             s.get("description", "")] for s in record.statistics])]))
    unc: list[Block] = []
    methods = sorted({p.get("uncertainty_method") for p in record.parameters if p.get("uncertainty_method")})
    unc.append(("kv", [("Standard errors", "; ".join(methods) or "not available")]))
    if record.error_analysis:
        ea = record.error_analysis
        unc.append(("kv", [(k, ea[k]) for k in ("method", "strategy", "bootstrap_type", "resample_by",
                                                 "n_resampling_units", "n_effective_units", "interval", "seed",
                                                 "B", "n_requested", "n_valid", "n_failed", "computed_at")
                           if ea.get(k) is not None]))
        table = ea.get("parameters") or []
        if table and isinstance(table[0], dict):
            head = list(table[0])
            unc.append(("table", head, [["" if row.get(h) is None else _fmt(row.get(h)) for h in head] for row in table]))
        if ea.get("notes"):
            unc.append(("text", "\n".join(f"• {n}" for n in ea["notes"])))
    else:
        unc.append(("text", "No separate uncertainty analysis (bootstrap / Monte Carlo) was run for this calculation."))
    S.append(("Uncertainty estimates", unc))
    cov = (record.error_analysis or {}).get("correlation") if record.error_analysis else res.get("correlations")
    if cov is None:
        cov = (res.get("export_data") or {}).get("correlation_matrix")
    if cov is not None:
        try:
            import numpy as np

            m = np.asarray(cov, float)
            names = [p["id"] for p in record.parameters if not p.get("derived") and p.get("status") != "Fixed"]
            names = names if len(names) == m.shape[0] else [f"p{i + 1}" for i in range(m.shape[0])]
            S.append(("Covariance and correlation", [("table", ["Correlation"] + names,
                                                      [[names[i]] + [f"{v:.4f}" for v in m[i]]
                                                       for i in range(m.shape[0])])]))
        except Exception:
            pass
    order = {s: i for i, s in enumerate(DIAGNOSTIC_SECTIONS)}
    diags = sorted(record.diagnostics, key=lambda d: order.get(d["section"], 99))
    validation = [d for d in diags if d["section"] in DIAGNOSTIC_SECTIONS[:7]]
    numeric = [d for d in diags if d["section"] in DIAGNOSTIC_SECTIONS[7:9]]
    perf = [d for d in diags if d["section"] == DIAGNOSTIC_SECTIONS[9]]
    S.append(("Scientific validation", [("table", ["Section", "Check", "Status", "Details"],
                                         [[d["section"], d["check"], d["status"], d["details"]] for d in validation])]))
    alt = [d for d in diags if d["section"] == "Alternative minima"]
    S.append(("Alternative solutions", [("table", ["Check", "Status", "Details"],
                                         [[d["check"], d["status"], d["details"]] for d in alt])]))
    S.append(("Numerical diagnostics", [("table", ["Section", "Check", "Status", "Details"],
                                         [[d["section"], d["check"], d["status"], d["details"]] for d in numeric])]))
    if record.error_analysis and any(k in record.error_analysis for k in ("B", "seed", "bootstrap_type")):
        ea = record.error_analysis
        S.append(("Bootstrap or Monte Carlo settings", [("kv", [(k, v) for k, v in ea.items()
                                                                 if isinstance(v, (str, int, float, bool))])]))
    S.append(("Computational performance", [("table", ["Check", "Details"], [[d["check"], d["details"]] for d in perf])]))
    S.append(("Warnings and limitations", [("text", "\n".join(f"• {w}" for w in record.warnings + record.notes)
                                            or "No warnings were reported by the available checks. Convergence of "
                                               "the optimizer does not by itself show that the chemical model is "
                                               "adequate.")]))
    S.append(("Reproducibility information", [("kv", [
        ("Run ID", record.run_id), ("Seeds", (record.error_analysis or {}).get("seed") or cfg.get("multi_start_seeds")
                                    or "none used by the fit"),
        ("Embedded inputs", ", ".join(f["name"] for f in (record.inputs or {}).get("files") or []) or
         ("inline in the configuration" if record.module in ("kinetics", "acid_base") else "none")),
    ] + [(f"Version: {k}", v) for k, v in sorted(record.versions.items())])]))
    if record.results_text.strip():
        S.append(("Core text report (verbatim)", [("text", record.results_text.rstrip())]))
    return S


def to_text(record: RunRecord) -> str:
    out = [f"HM Fit — Full report · {record.module_title} · {record.run_id}", "=" * 78, ""]
    for i, (title, blocks) in enumerate(report_sections(record), start=1):
        out += [f"{i}. {title}", "-" * (len(title) + 4)]
        for block in blocks:
            if block[0] == "text":
                out.append(block[1])
            elif block[0] == "kv":
                width = max([len(str(k)) for k, _ in block[1]] + [4])
                out += [f"{str(k).ljust(width)}  {_fmt(v) if not isinstance(v, str) else v}" for k, v in block[1]]
            elif block[0] == "table":
                header, rows = block[1], block[2]
                cols = list(zip(*([header] + [[str(c) for c in r] for r in rows]))) if rows else [[h] for h in header]
                widths = [min(max(len(str(c)) for c in col), 60) for col in cols]
                out.append("  ".join(str(h).ljust(w) for h, w in zip(header, widths)))
                out.append("  ".join("-" * w for w in widths))
                out += ["  ".join(str(c).ljust(w) for c, w in zip(r, widths)) for r in rows]
        out.append("")
    return "\n".join(out)


_CSS = """
body{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;color:#1f2937;margin:24px;max-width:1200px}
h1{color:#2a62a8;font-size:20px;margin-bottom:4px} h2{font-size:15px;border-bottom:1px solid #cdd2da;
padding-bottom:3px;margin-top:22px} table{border-collapse:collapse;margin:6px 0;font-size:13px}
th,td{border:1px solid #cdd2da;padding:3px 8px;text-align:left;vertical-align:top}
th{background:#e6eff9} tr:nth-child(even) td{background:#f5f7fa} td.k{font-weight:600;white-space:nowrap}
pre{background:#f5f7fa;border:1px solid #cdd2da;padding:8px;white-space:pre-wrap;font-size:12px}
nav a{margin-right:10px;color:#2a62a8;font-size:13px} .muted{color:#5a6371;font-size:12px}
.Passed{color:#1e6b3a}.Warning{color:#8a5a00}.Failed{color:#a12b2b}
"""


def to_html(record: RunRecord) -> str:
    e = html.escape
    sections = report_sections(record)
    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>HM Fit report {e(record.run_id)}"
             f"</title><style>{_CSS}</style></head><body>",
             f"<h1>HM Fit — Full report</h1><p class='muted'>{e(record.module_title)} · {e(record.technique)} · "
             f"run {e(record.run_id)} · {e(record.created_at)}</p><nav>"]
    parts += [f"<a href='#s{i}'>{i}. {e(t)}</a>" for i, (t, _) in enumerate(sections, start=1)]
    parts.append("</nav>")
    for i, (title, blocks) in enumerate(sections, start=1):
        parts.append(f"<h2 id='s{i}'>{i}. {e(title)}</h2>")
        for block in blocks:
            if block[0] == "text":
                parts.append(f"<pre>{e(block[1])}</pre>")
            elif block[0] == "kv":
                parts.append("<table>" + "".join(
                    f"<tr><td class='k'>{e(str(k))}</td><td>{e(v if isinstance(v, str) else _fmt(v))}</td></tr>"
                    for k, v in block[1]) + "</table>")
            elif block[0] == "table":
                head = "".join(f"<th>{e(str(h))}</th>" for h in block[1])
                body = "".join("<tr>" + "".join(
                    f"<td class='{e(str(c))}'>{e(str(c))}</td>" if str(c) in ("Passed", "Warning", "Failed")
                    else f"<td>{e(str(c))}</td>" for c in r) + "</tr>" for r in block[2])
                parts.append(f"<table><tr>{head}</tr>{body}</table>")
    parts.append("</body></html>")
    return "".join(parts)


__all__ = ["report_sections", "to_text", "to_html"]
