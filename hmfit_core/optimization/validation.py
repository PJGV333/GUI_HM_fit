# SPDX-License-Identifier: GPL-3.0-or-later
"""Result-validation fields of an optimization (no false success).

Each field answers one question about the returned constants, and none is
inferred from another:

    optimizer_success          the optimizer's own claim
    speciation_converged       } from the scientific status block
    mass_balance_valid         } (independent balance recomputation)
    inner_solver_converged     }
    objective_improved         final objective < objective at the user's start
    returned_start             the constants returned are the start, unchanged
    inside_user_bounds         every constant within the user's bounds
    local_optimality_verified  first-order test at the returned point: the
                               Gauss-Newton step from it (free constants not held
                               by an active bound) would lower chi^2 by at most
                               GN_DCHI2_TOL (s^2 = rss / dof); None when not
                               assessed. Not a global certificate.
    alternative_solution_found another distinct minimum within delta chi^2 < 1;
                               None when the strategy explored a single start
    search_strategy            local | multistart | global | profile | auto
    actual_optimizer           the optimizer that produced the returned point
    jacobian_source            analytic | finite-difference | mixed | none
    fallback_used              a different method replaced the requested one
    identifiability_status     from the scaled Jacobian at the returned point
    uncertainty_status         passed through from the technique

``validation_status`` summarizes: "verified" only when every assessed field is
favourable and local optimality was assessed; otherwise "not_verified" or
"failed" (optimizer, speciation or balances failed, or a constant left the
bounds).
"""
from __future__ import annotations

from typing import Any

import numpy as np

SCHEMA = "optimization_validation_v1"
#: largest chi^2 decrease a further Gauss-Newton step may promise, in units of
#: s^2 = rss / dof: a point that passes is first-order stationary to a small
#: fraction of its own statistical resolution, whatever the data scale.
GN_DCHI2_TOL = 1e-3
#: reported only: MINPACK's scale-free gradient cosine max_j |J_j^T r| / (||J_j|| ||r||)
FIRST_ORDER_TOL = GN_DCHI2_TOL
#: scaled-Jacobian condition above which constants are reported as poorly identified.
IDENTIFIABILITY_COND = 1e8
ALTERNATIVE_DCHI2 = 1.0


def _interior_columns(J, r, theta, lo, hi, free, bound_tol=1e-8):
    """Free columns not held by an active bound (a bound whose outward direction is descent)."""
    g = J.T @ r                                  # gradient of ||r||^2 / 2
    cols = []
    for j in np.flatnonzero(free):
        at_lo = np.isfinite(lo[j]) and theta[j] - lo[j] <= bound_tol * max(1.0, abs(lo[j]))
        at_hi = np.isfinite(hi[j]) and hi[j] - theta[j] <= bound_tol * max(1.0, abs(hi[j]))
        if (at_lo and g[j] > 0) or (at_hi and g[j] < 0):
            continue                            # KKT-consistent: the descent direction leaves the box
        cols.append(j)
    return np.asarray(cols, int), g


def first_order_measure(J, r, theta, lo, hi, free, *, bound_tol=1e-8):
    """MINPACK-style gradient cosine over the interior free columns (reported only)."""
    J = np.asarray(J, float)
    r = np.asarray(r, float)
    rn = float(np.linalg.norm(r))
    if rn == 0.0:
        return 0.0
    cols, g = _interior_columns(J, r, theta, lo, hi, free, bound_tol)
    cn = np.linalg.norm(J, axis=0)
    vals = [abs(g[j]) / (cn[j] * rn) for j in cols if cn[j] > 0]
    return float(max(vals)) if vals else 0.0


def gauss_newton_dchi2(J, r, theta, lo, hi, free, dof, *, bound_tol=1e-8):
    """chi^2 decrease promised by one Gauss-Newton step on the interior free columns,
    in units of s^2 = ||r||^2 / dof: dof * ||P_J r||^2 / ||r||^2 (scale-free)."""
    J = np.asarray(J, float)
    r = np.asarray(r, float)
    rss = float(r @ r)
    if rss == 0.0:
        return 0.0
    cols, _ = _interior_columns(J, r, theta, lo, hi, free, bound_tol)
    if cols.size == 0:
        return 0.0
    Jc = J[:, cols]
    cn = np.linalg.norm(Jc, axis=0)
    Jc = Jc[:, cn > 0] / cn[cn > 0]
    if Jc.size == 0:
        return 0.0
    U, sv, _ = np.linalg.svd(Jc, full_matrices=False)
    keep = sv > sv[0] * max(Jc.shape) * np.finfo(float).eps
    proj = U[:, keep].T @ r
    return float(max(int(dof), 1) * (proj @ proj) / rss)


def identifiability(J, free):
    """Condition number of the column-scaled Jacobian of the free constants."""
    Jf = np.asarray(J, float)[:, np.asarray(free, bool)]
    if Jf.size == 0:
        return {"status": "no_free_parameters", "scaled_condition": None, "rank": 0}
    cn = np.linalg.norm(Jf, axis=0)
    if np.any(cn == 0):
        return {"status": "not_identifiable", "scaled_condition": float("inf"),
                "rank": int(np.count_nonzero(cn)), "reason": "a constant has no effect on the residual"}
    sv = np.linalg.svd(Jf / cn, compute_uv=False)
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
    rank = int(np.sum(sv > sv[0] * max(Jf.shape) * np.finfo(float).eps))
    if rank < Jf.shape[1]:
        status = "not_identifiable"
    elif cond > IDENTIFIABILITY_COND:
        status = "poorly_identified"
    else:
        status = "identifiable"
    return {"status": status, "scaled_condition": cond, "rank": rank}


def assess_point(model, theta, bounds, fixed_mask, *, dof=None):
    """First-order and identifiability checks with the residual model's Jacobian.
    dof: residual degrees of freedom of the estimator (observations minus linear
    and nonlinear parameters); defaults to len(r) - number of free constants."""
    theta = np.asarray(theta, float).ravel()
    lo = np.array([-np.inf if b[0] is None else float(b[0]) for b in bounds], float)
    hi = np.array([np.inf if b[1] is None else float(b[1]) for b in bounds], float)
    free = ~(np.asarray(fixed_mask, bool) | (lo == hi))
    try:
        r, J, info = model.residual_jacobian(theta)
    except Exception as exc:
        return {"local_optimality_verified": None, "local_optimality_reason": f"Jacobian unavailable: {exc}",
                "identifiability": {"status": "not_assessed"}, "jacobian_source": "none"}
    meas = first_order_measure(J, r, theta, lo, hi, free)
    if dof is None or dof <= 0:
        dof = max(int(np.size(r)) - int(free.sum()), 1)
    dchi2 = gauss_newton_dchi2(J, r, theta, lo, hi, free, dof)
    return {
        "local_optimality_verified": bool(dchi2 <= GN_DCHI2_TOL),
        "gauss_newton_dchi2": dchi2,
        "gauss_newton_dchi2_tolerance": GN_DCHI2_TOL,
        "residual_dof": int(dof),
        "first_order_measure": meas,
        "local_optimality_reason": "first-order test (Gauss-Newton chi^2 decrease, active bounds excluded) "
                                   "with the " + str(info.get("jacobian_source", "analytic")) + " Jacobian",
        "identifiability": identifiability(J, free),
        "check_jacobian_source": info.get("jacobian_source", "analytic"),
    }


def build_optimization_validation(
    *,
    scientific_status: dict | None,
    optimizer_success: bool | None,
    rms_start: float | None,
    rms_final: float | None,
    theta_start,
    theta_final,
    bounds,
    fixed_mask,
    search_strategy: str,
    requested_optimizer: str,
    actual_optimizer: str,
    jacobian_source: str,
    fallback_used: bool = False,
    point_check: dict | None = None,
    alternatives: list | None = None,
    explored_multiple_starts: bool = False,
    uncertainty_status: str | None = None,
    search_log: list | None = None,
    extra: dict | None = None,
) -> dict[str, Any]:
    th0 = np.asarray(theta_start, float).ravel()
    th = np.asarray(theta_final, float).ravel()
    lo = np.array([-np.inf if b[0] is None else float(b[0]) for b in bounds], float)[:th.size]
    hi = np.array([np.inf if b[1] is None else float(b[1]) for b in bounds], float)[:th.size]
    fixed = np.asarray(fixed_mask, bool).ravel() if fixed_mask is not None and len(fixed_mask) == th.size \
        else np.zeros(th.size, bool)
    free = ~(fixed | (lo == hi))
    sci = scientific_status or {}
    improved = None
    if rms_start is not None and rms_final is not None and np.isfinite(rms_final):
        improved = bool(rms_final < rms_start) if np.isfinite(rms_start) else True
    returned_start = bool(free.any() and th0.size == th.size and np.array_equal(th0[free], th[free]))
    inside = bool(np.all(th >= lo - 1e-12 * np.maximum(1, np.abs(lo)))
                  and np.all(th <= hi + 1e-12 * np.maximum(1, np.abs(hi)))) if th.size else True
    pc = point_check or {}
    alt_found = None
    alt = []
    if explored_multiple_starts:
        alt = [a for a in (alternatives or []) if a.get("delta_chi2") is not None
               and np.isfinite(a["delta_chi2"]) and a["delta_chi2"] < ALTERNATIVE_DCHI2]
        alt_found = bool(alt)
    ident = pc.get("identifiability") or {"status": "not_assessed"}
    out = {
        "schema": SCHEMA,
        "optimizer_success": None if optimizer_success is None else bool(optimizer_success),
        "speciation_converged": sci.get("speciation_converged"),
        "mass_balance_valid": sci.get("mass_balance_valid"),
        "inner_solver_converged": sci.get("inner_solver_converged"),
        "objective_improved": improved,
        "returned_start": returned_start if free.any() else None,
        "inside_user_bounds": inside,
        "local_optimality_verified": pc.get("local_optimality_verified"),
        "alternative_solution_found": alt_found,
        "search_strategy": str(search_strategy),
        "requested_optimizer": str(requested_optimizer),
        "actual_optimizer": str(actual_optimizer),
        "jacobian_source": str(jacobian_source),
        "fallback_used": bool(fallback_used),
        "identifiability_status": ident.get("status", "not_assessed"),
        "uncertainty_status": uncertainty_status if uncertainty_status is not None else sci.get("uncertainty_status"),
        "diagnostics": {
            "rms_start": rms_start, "rms_final": rms_final,
            "gauss_newton_dchi2": pc.get("gauss_newton_dchi2"),
            "gauss_newton_dchi2_tolerance": pc.get("gauss_newton_dchi2_tolerance"),
            "residual_dof": pc.get("residual_dof"),
            "gradient_cosine": pc.get("first_order_measure"),
            "local_optimality_method": pc.get("local_optimality_reason"),
            "scaled_jacobian_condition": ident.get("scaled_condition"),
            "alternatives": alt,
        },
        "search_log": list(search_log or []),
    }
    if extra:
        out["diagnostics"].update(extra)
    failed = (out["optimizer_success"] is False and not (improved and pc.get("local_optimality_verified"))) \
        or out["speciation_converged"] is False or out["mass_balance_valid"] is False or not inside
    favourable = (out["optimizer_success"] is not False and out["speciation_converged"] is not False
                  and out["mass_balance_valid"] is True and out["inner_solver_converged"] is not False
                  and out["local_optimality_verified"] is True and not alt_found and not out["fallback_used"])
    out["validation_status"] = "failed" if failed else ("verified" if favourable else "not_verified")
    return out


_FIELDS = ("validation_status", "optimizer_success", "speciation_converged", "mass_balance_valid",
           "inner_solver_converged", "objective_improved", "returned_start", "inside_user_bounds",
           "local_optimality_verified", "alternative_solution_found", "search_strategy", "requested_optimizer",
           "actual_optimizer", "jacobian_source", "fallback_used", "identifiability_status", "uncertainty_status")


def validation_text(v: dict[str, Any]) -> str:
    d = v.get("diagnostics", {})
    lines = [f"Optimization validation: {str(v['validation_status']).upper()}"]
    for k in _FIELDS[1:]:
        lines.append(f"  {k.replace('_', ' ')}: {v.get(k)}")
    if d.get("gauss_newton_dchi2") is not None:
        lines.append(f"  first-order test: a Gauss-Newton step would lower chi^2 by {d['gauss_newton_dchi2']:.2e} s^2 "
                     f"(tolerance {d['gauss_newton_dchi2_tolerance']:g}; not a proof of global optimality)")
    if d.get("scaled_jacobian_condition") is not None:
        lines.append(f"  scaled Jacobian condition: {d['scaled_jacobian_condition']:.3g}")
    for a in d.get("alternatives") or []:
        lines.append(f"  alternative minimum: theta={np.round(a['theta'], 4).tolist()} delta chi^2={a['delta_chi2']:.3g}")
    lines += ["  search: " + s for s in v.get("search_log", [])]
    return "\n".join(lines)


def validation_rows(v: dict[str, Any]) -> list[tuple[str, Any]]:
    rows = [("schema", v.get("schema"))] + [(k, v.get(k)) for k in _FIELDS]
    for k, val in v.get("diagnostics", {}).items():
        if k == "alternatives":
            for a in val or []:
                rows.append(("alternative_minimum", f"theta={a['theta']} delta_chi2={a['delta_chi2']:.4g}"))
            continue
        rows.append((f"diagnostics.{k}", val))
    # one type per column: Excel readers coerce mixed bool / number columns
    rows = [(k, val if isinstance(val, str) or val is None else repr(val)) for k, val in rows]
    rows += [("search_log", s) for s in v.get("search_log", [])]
    return rows
