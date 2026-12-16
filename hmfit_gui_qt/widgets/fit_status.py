"""Summary of a fit result for the status line shared by every module.

It reads only structured fields the cores already return; it never parses the report
text and never adds criteria of its own.  Three outcomes are distinguished:

* ``failed``      - the core reports ``success = False`` (or no result);
* ``warnings``    - the fit finished and at least one available check raised a warning;
* ``finished``    - the fit finished and none of the available checks raised a warning.

``finished`` is deliberately not called "converged" or "valid": an optimizer that
reports success has only finished, and the checks that exist are not exhaustive.
Uncertainty notes (conditional or not validated uncertainties) are kept apart from
warnings: they qualify the standard errors, not the fit.
"""
from __future__ import annotations

from typing import Any

FAILED = "failed"
WARNINGS = "warnings"
FINISHED = "finished"


def _texts(values: Any) -> list[str]:
    if isinstance(values, str):
        return [values] if values.strip() else []
    if isinstance(values, (list, tuple)):
        return [str(v) for v in values if str(v).strip()]
    return []


def collect_fit_warnings(result: dict[str, Any]) -> list[str]:
    """Warnings the core reported in structured form, without duplicates, in order."""
    found: list[str] = []
    found += _texts(result.get("warnings"))
    diagnostics = result.get("diagnostics")
    if isinstance(diagnostics, dict):
        for key in ("convergence_warnings", "warnings", "residual_warnings"):
            found += _texts(diagnostics.get(key))
    export_data = result.get("export_data") if isinstance(result.get("export_data"), dict) else {}
    local = export_data.get("local_optimality") or result.get("local_optimality")
    if isinstance(local, dict) and local.get("status") == "improvement_found":
        found.append("Local optimality check: a nearby solution lowered the objective; the constants may not be at a minimum.")
    indicator = result.get("stability_indicator")
    if (isinstance(indicator, dict) and str(indicator.get("status") or "") in {"warn", "critical"}
            and not any(t.lstrip("- ").startswith("Stability") for t in found)):
        found.append(f"Stability: {indicator.get('label') or indicator.get('status')}")
    unique: list[str] = []
    for text in found:
        if text not in unique:
            unique.append(text)
    return unique


def collect_uncertainty_notes(result: dict[str, Any]) -> list[str]:
    export_data = result.get("export_data") if isinstance(result.get("export_data"), dict) else {}
    notes = _texts(export_data.get("uncertainty_notes")) or _texts(result.get("uncertainty_notes"))
    status = str(result.get("uncertainty_status") or export_data.get("uncertainty_status") or "")
    if status and status not in {"not_assessed", "ok", "validated"}:
        notes.append(f"Uncertainty status: {status}")
    return notes


def summarize_fit(result: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(result, dict):
        return {"status": FAILED, "warnings": [], "notes": [], "label": "Fit: failed"}
    if not bool(result.get("success", True)):
        message = str(result.get("message") or result.get("error") or "").strip()
        return {"status": FAILED, "warnings": [message] if message else [], "notes": [],
                "label": "Fit: failed"}
    warnings = collect_fit_warnings(result)
    notes = collect_uncertainty_notes(result)
    sci = result.get("scientific_status")
    if isinstance(sci, dict) and sci.get("scientific_status") == "invalid":
        # The processing finished, but the independent checks reject the result:
        # never shown as a finished fit (P0.3, no false success).
        reasons = [str(r) for r in sci.get("invalid_reasons") or []]
        return {"status": FAILED, "warnings": reasons + warnings, "notes": notes,
                "label": "Fit: INVALID result (see log)"}
    if isinstance(sci, dict):
        warnings = warnings + [str(w) for w in sci.get("warnings") or [] if str(w) not in warnings]
    if warnings:
        label = f"Fit: finished with {len(warnings)} warning{'s' if len(warnings) != 1 else ''} (see log)"
        status = WARNINGS
    else:
        label = "Fit: finished, no warnings from the available checks"
        status = FINISHED
    if notes:
        label += " · uncertainty: see notes"
    return {"status": status, "warnings": warnings, "notes": notes, "label": label}


__all__ = ["FAILED", "FINISHED", "WARNINGS", "collect_fit_warnings", "collect_uncertainty_notes", "summarize_fit"]
