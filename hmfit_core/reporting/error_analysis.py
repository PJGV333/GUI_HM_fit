# SPDX-License-Identifier: GPL-3.0-or-later
"""The uncertainty analysis of a run as it is stored: the same content for the project, the
workbook and the full report, whatever module computed it."""
from __future__ import annotations

import datetime as _dt
from typing import Any

from .run_record import json_safe

#: options that mean nothing for the analytic covariance: not stored with it
_BOOTSTRAP_ONLY = {"B", "seed", "wild", "wild_block", "lam", "max_iter", "tol", "fail_policy", "bootstrap_strategy",
                   "bootstrap_kind", "execution_policy", "workers", "n_success", "n_fail"}
_COLUMNS = (("Estimate", "k_hat"), ("Median", "median"), ("SE", "se_log10"), ("CI 2.5", "ci_2p5"),
            ("CI 97.5", "ci_97p5"), ("CI 16", "ci_16"), ("CI 84", "ci_84"), ("Relative SE (%)", "perc_err"))


def _parameter_table(output: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per constant: the numbers of the Errors tab (undefined ones are None, with the reason)."""
    if output.get("results_columns") and output.get("results_rows") is not None:
        cols = [str(c) for c in output["results_columns"]]
        return [dict(zip(cols, json_safe(list(r)))) for r in output["results_rows"]]
    from hmfit_core.utils.errors import PARAM_STATUS_NOTES

    names = [str(n) for n in (output.get("param_names") if output.get("param_names") is not None else [])]
    status = list(output.get("param_status") or [])
    table = []
    for i, name in enumerate(names):
        row: dict[str, Any] = {"Parameter": name}
        for label, key in _COLUMNS:
            values = output.get(key)
            if values is None and key == "se_log10":
                values = output.get("se")
            if values is not None and len(values) == len(names):
                row[label] = json_safe(values[i])
        code = status[i] if i < len(status) else ""
        row["Note"] = PARAM_STATUS_NOTES.get(code, "parameter at a bound" if code == "bound" else "")
        table.append(row)
    return table


def _notes(output: dict[str, Any]) -> list[str]:
    lines = [ln.strip() for ln in str(output.get("summary") or "").splitlines()]
    found = [ln.split(":", 1)[1].strip() for ln in lines if ln.startswith(("WARNING:", "NOTE:"))]
    found += [str(n) for n in ((output.get("core_metrics") or {}).get("notes") or [])]
    return list(dict.fromkeys(n for n in found if n))


def analysis_from_output(output: dict[str, Any], run_id: str | None) -> dict[str, Any]:
    """Serializable analysis from the output of an Errors tab."""
    analysis: dict[str, Any] = {"run_id": run_id,
                                "computed_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds")}
    analytic = str(output.get("method") or (output.get("options") or {}).get("method") or "") == "analytic"
    scalar = (str, int, float, bool)
    for k, v in output.items():
        if isinstance(v, scalar) and k != "summary" and not (analytic and k in _BOOTSTRAP_ONLY):
            analysis[k] = v
    options = output.get("options") or output.get("settings")
    if isinstance(options, dict):
        for k, v in options.items():
            if (isinstance(v, scalar) or v is None) and not (analytic and k in _BOOTSTRAP_ONLY):
                analysis.setdefault(k, v)
    if not analytic:
        acc = output.get("bootstrap_accounting") or {}
        kind = {"wild": "wild", "residual": "residuals drawn with replacement"}.get(str(output.get("bootstrap_kind") or "wild"))
        multipliers = f", {output.get('wild')} multipliers" if kind == "wild" and output.get("wild") else ""
        derived = {"bootstrap_type": f"{kind}{multipliers}", "n_requested": acc.get("n_requested"),
                   "n_valid": acc.get("n_valid", output.get("n_success")),
                   "n_failed": acc.get("n_discarded", output.get("n_fail")),
                   "strategy": output.get("bootstrap_strategy") if acc else None,
                   "refit_strategy": acc.get("refit_strategy"), "interval": "percentiles of the replicates"}
        if not acc:                       # nothing was refitted: these options were not used
            for k in ("fail_policy", "bootstrap_strategy", "execution_policy", "workers", "max_iter", "tol"):
                analysis.pop(k, None)
        analysis.update({k: v for k, v in derived.items() if v is not None})
    else:
        analysis["interval"] = "Student-t, symmetric in the refined scale"
    table = _parameter_table(output)
    if table:
        analysis["parameters"] = table
    notes = _notes(output)
    if notes:
        analysis["notes"] = notes
    for key, name in (("corr", "correlation"), ("cov", "covariance")):
        if output.get(key) is not None:
            analysis[name] = json_safe(output.get(key))
    if output.get("summary"):
        analysis["summary"] = str(output.get("summary"))
    frames = output.get("export_frames")
    if isinstance(frames, dict):
        analysis["tables"] = {str(k): json_safe(v) for k, v in frames.items()}
    return analysis
