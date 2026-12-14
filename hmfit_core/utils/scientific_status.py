# SPDX-License-Identifier: GPL-3.0-or-later
"""Separate status fields for a fitted result (no false success).

An optimizer that reports success says nothing about whether the speciation
behind its objective satisfied the mass balances, whether the inner linear or
penalized problem converged, or whether conventional uncertainties are
meaningful. Each of these is reported on its own, and the overall
``scientific_status`` is the conjunction:

    optimizer_success       the outer optimizer's own claim
    speciation_converged    the final speciation was obtained from the solver
    mass_balance_valid      independent recomputation of every balance of the
                            final speciation, per component, within rtol
    inner_solver_converged  inner (absorptivity / shift) problem verified;
                            None when the technique has no inner verification
    physical_solution_valid every concentration finite and non-negative
    scientific_status       "valid" | "valid_with_warnings" | "not_verified" | "invalid"
    uncertainty_status      passed through from the technique; forced to
                            "not_available" when the result is invalid

The balance check does not trust any solver flag: it recomputes
T - M c from the returned species (see speciation_core.balance_report).
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as onp

from ..solvers.speciation_core import balance_report

SCHEMA = "scientific_status_v1"
#: acceptance of the independent balance check: the solver converges each
#: component to rtol relative; the check allows the rounding of the exported
#: species on top of that.
BALANCE_RTOL = 1e-8


def build_scientific_status(
    *,
    optimizer_success: bool | None,
    model: Any = None,
    totals: Any = None,
    species: Any = None,
    speciation_error: str | None = None,
    inner_solver_converged: bool | None = None,
    inner_failures: int = 0,
    objective_evaluations: int | None = None,
    constants_at_bounds: Iterable[str] = (),
    uncertainty_status: str | None = None,
    balance_rtol: float = BALANCE_RTOL,
) -> dict[str, Any]:
    """Status block shared by the techniques that solve mass balances.

    ``model`` is components x species, ``totals`` points x components and
    ``species`` points x species (all species, including free components).
    """
    reasons: list[str] = []
    warnings: list[str] = []
    diagnostics: dict[str, Any] = {
        "balance_rtol": float(balance_rtol),
        "inner_failures_during_optimization": int(inner_failures),
        "objective_evaluations": None if objective_evaluations is None else int(objective_evaluations),
        "constants_at_bounds": [str(c) for c in constants_at_bounds],
    }
    speciation_converged = speciation_error is None and species is not None
    mass_ok = False
    physical_ok = False
    if speciation_converged and model is not None and totals is not None:
        M = onp.asarray(model, dtype=float)
        T = onp.asarray(totals, dtype=float)
        C = onp.asarray(species, dtype=float)
        rep = balance_report(M, T, C, rtol=balance_rtol)
        diagnostics.update(
            max_abs_balance_error=rep["max_abs_error"],
            max_rel_balance_error=rep["max_rel_error"],
            worst_balance_component=rep.get("worst_component"),
            worst_balance_point=rep.get("worst_point"),
            n_points=rep["n_points"],
            n_invalid_points=rep["n_invalid_points"],
            n_nonfinite_points=rep["n_nonfinite_points"],
            n_negative_points=rep["n_negative_points"],
        )
        mass_ok = bool(rep["valid"])
        physical_ok = rep["n_nonfinite_points"] == 0 and rep["n_negative_points"] == 0
        if not mass_ok:
            reasons.append(
                "mass balance not satisfied: max relative error "
                f"{rep['max_rel_error']:.3g} (component {rep.get('worst_component')}, "
                f"point {rep.get('worst_point')}) > {balance_rtol:g}")
        if not physical_ok:
            reasons.append("non-finite or negative concentrations in the final speciation")
    elif speciation_error is not None:
        reasons.append("final speciation did not converge: " + str(speciation_error))
    elif species is None:
        reasons.append("final speciation not available")

    if optimizer_success is False:
        warnings.append("the optimizer did not report convergence")
    if inner_solver_converged is False:
        warnings.append("the inner solution was not verified as optimal")
    if inner_failures:
        warnings.append(f"{int(inner_failures)} objective evaluations failed (speciation or inner solve) "
                        "during the optimization and were rejected")
    if diagnostics["constants_at_bounds"]:
        warnings.append("constants on a bound: " + ", ".join(diagnostics["constants_at_bounds"]))

    unverified = speciation_converged and (model is None or totals is None)
    if unverified:
        warnings.append("the solver does not expose its model and totals: mass balances not verified")
    if reasons:
        status = "invalid"
    elif unverified:
        status = "not_verified"
    elif optimizer_success is False or inner_solver_converged is False or diagnostics["constants_at_bounds"]:
        status = "valid_with_warnings"
    else:
        status = "valid"
    unc = uncertainty_status
    if status == "invalid":
        unc = "not_available"
    return {
        "schema": SCHEMA,
        "optimizer_success": None if optimizer_success is None else bool(optimizer_success),
        "speciation_converged": bool(speciation_converged),
        "mass_balance_valid": None if unverified else bool(mass_ok),
        "inner_solver_converged": inner_solver_converged,
        "physical_solution_valid": None if unverified else bool(physical_ok),
        "scientific_status": status,
        "uncertainty_status": unc,
        "invalid_reasons": reasons,
        "warnings": warnings,
        "diagnostics": diagnostics,
    }


def status_text(status: dict[str, Any]) -> str:
    """Console / GUI block (plain text)."""
    d = status.get("diagnostics", {})
    lines = [
        f"Scientific status: {status['scientific_status'].upper()}",
        f"  optimizer success: {status['optimizer_success']}",
        f"  speciation converged: {status['speciation_converged']}",
        f"  mass balance valid: {status['mass_balance_valid']}"
        + (f" (max relative error {d['max_rel_balance_error']:.2e}, component "
           f"{d.get('worst_balance_component')}, point {d.get('worst_balance_point')})"
           if d.get("max_rel_balance_error") is not None else ""),
        f"  inner solver converged: {status['inner_solver_converged']}",
        f"  physical solution valid: {status['physical_solution_valid']}",
        f"  uncertainty status: {status['uncertainty_status']}",
    ]
    lines += ["  INVALID: " + r for r in status["invalid_reasons"]]
    lines += ["  warning: " + w for w in status["warnings"]]
    return "\n".join(lines)


def status_rows(status: dict[str, Any]) -> list[tuple[str, Any]]:
    """Flat (metric, value) rows for XLSX."""
    rows = [(k, status[k]) for k in ("schema", "scientific_status", "optimizer_success", "speciation_converged",
                                     "mass_balance_valid", "inner_solver_converged", "physical_solution_valid",
                                     "uncertainty_status")]
    rows += [(f"diagnostics.{k}", v if not isinstance(v, list) else "; ".join(map(str, v)))
             for k, v in status.get("diagnostics", {}).items()]
    rows += [("invalid_reason", r) for r in status["invalid_reasons"]]
    rows += [("warning", w) for w in status["warnings"]]
    return rows


def solver_balance_inputs(solver) -> tuple[Any, Any]:
    """(model components x species, totals points x components) of an equilibrium solver."""
    model = getattr(solver, "modelo", None)
    totals = getattr(solver, "ctot", None)
    if totals is None:
        totals = getattr(solver, "C_T", None)
    if model is None or totals is None:
        return None, None
    model = onp.asarray(model, dtype=float)
    return model, onp.asarray(totals, dtype=float)[:, :model.shape[0]]
