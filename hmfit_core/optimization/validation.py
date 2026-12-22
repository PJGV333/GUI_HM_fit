# SPDX-License-Identifier: GPL-3.0-or-later
"""Result validation of an optimization: six separate assessments (schema v2).

A returned set of constants is judged on six questions that are answered
independently; none is inferred from another and a check that was not made is
``not_assessed`` (``None`` is never read as favourable):

1. ``numerical_convergence``   did the optimization finish properly?
       optimizer_success, inner_solver_converged, objective_improved, returned_start
2. ``feasibility``             is the returned point physically and chemically valid?
       speciation_converged, mass_balance_valid, inside_user_bounds
3. ``local_optimality``        first-order test at the returned point: a Gauss-Newton
       step on the free constants not held by an active bound would lower chi^2 by
       at most ``GN_DCHI2_TOL`` s^2 (s^2 = RSS / dof).  Local and first order only:
       it never certifies a global minimum.
4. ``identifiability``         are the free constants determined by the data?
       structural (rank of the column-scaled Jacobian), conditioning, and practical
       (linearized standard error of each free log constant).
5. ``uncertainty``             can the reported standard errors be used?
6. ``alternative_minima``      another distinct minimum within delta chi^2 < 1?
       ``not_assessed`` when a single start was explored.

``overall_status`` (also kept as ``validation_status``):

* ``failed``          numerical failure or infeasible result (speciation, balances,
                      bounds); the constants should not be used;
* ``not_verified``    feasible but the first-order test failed or was not made;
* ``locally_verified_with_limitations``  feasible and first-order stationary, but
                      a constant is not (or poorly) identifiable, the uncertainty
                      cannot be used, or an equally good alternative minimum exists:
                      the *fit* is converged, the *constants* are not all determined;
* ``locally_verified`` everything assessed is favourable.  Still a local result.

The flat fields of schema v1 are kept for compatibility; ``upgrade_validation``
converts a v1 dictionary.
"""
from __future__ import annotations

from typing import Any

import numpy as np

SCHEMA = "optimization_validation_v2"
SCHEMA_VERSION = 2
#: largest chi^2 decrease a further Gauss-Newton step may promise, in units of
#: s^2 = RSS / dof.  Calibrated in docs/LOCAL_OPTIMALITY_CALIBRATION.md.
GN_DCHI2_TOL = 1e-3
#: reported only: MINPACK's scale-free gradient cosine max_j |J_j^T r| / (||J_j|| ||r||)
FIRST_ORDER_TOL = GN_DCHI2_TOL
#: scaled-Jacobian condition above which the free constants are reported as poorly conditioned.
IDENTIFIABILITY_COND = 1e8
#: linearized standard error (log10 units) above which a free constant is reported as
#: weakly determined: its approximate 95 % interval spans more than +-2 orders of magnitude.
WEAK_SE_LOG10 = 1.0
ALTERNATIVE_DCHI2 = 1.0
#: residual norms below this fraction of the data norm are an exact fit (noise-free data):
#: the ratio test then measures the precision of the speciation solve (~1e-11 relative),
#: not stationarity. 1e9 eps (~2.2e-7) is the factor selected by the registered rule on both
#: the calibration and the confirmation set (docs/LOCAL_OPTIMALITY_CALIBRATION.md section 2):
#: noise-free false negatives 0 %, false positives 0 %; 1e3 eps rejected ~85 % of converged
#: noise-free fits. Measured data never come within 2e-7 of an exact fit.
ROUNDOFF_RMS = 1e9 * np.finfo(float).eps

NOT_ASSESSED = "not_assessed"


def _bounds_arrays(bounds, n):
    lo = np.full(n, -np.inf)
    hi = np.full(n, np.inf)
    for i, b in enumerate(list(bounds or [])[:n]):
        if b is None:
            continue
        lo[i] = -np.inf if b[0] is None else float(b[0])
        hi[i] = np.inf if b[1] is None else float(b[1])
    return lo, hi


def _interior_columns(J, r, theta, lo, hi, free, bound_tol=1e-8):
    """Free columns not held by an active bound (a bound whose outward direction is descent)."""
    g = J.T @ r                                  # gradient of ||r||^2 / 2
    cols, held = [], []
    for j in np.flatnonzero(free):
        at_lo = np.isfinite(lo[j]) and theta[j] - lo[j] <= bound_tol * max(1.0, abs(lo[j]))
        at_hi = np.isfinite(hi[j]) and hi[j] - theta[j] <= bound_tol * max(1.0, abs(hi[j]))
        if (at_lo and g[j] > 0) or (at_hi and g[j] < 0):
            held.append(j)                       # KKT-consistent: the descent direction leaves the box
            continue
        cols.append(j)
    return np.asarray(cols, int), g, np.asarray(held, int)


def first_order_measure(J, r, theta, lo, hi, free, *, bound_tol=1e-8):
    """MINPACK-style gradient cosine over the interior free columns (reported only)."""
    J = np.asarray(J, float)
    r = np.asarray(r, float)
    rn = float(np.linalg.norm(r))
    if rn == 0.0:
        return 0.0
    cols, g, _ = _interior_columns(J, r, theta, lo, hi, free, bound_tol)
    cn = np.linalg.norm(J, axis=0)
    vals = [abs(g[j]) / (cn[j] * rn) for j in cols if cn[j] > 0]
    return float(max(vals)) if vals else 0.0


def gauss_newton_dchi2(J, r, theta, lo, hi, free, dof, *, bound_tol=1e-8):
    """chi^2 decrease promised by one Gauss-Newton step on the interior free columns,
    in units of s^2 = ||r||^2 / dof: dof * ||P_J r||^2 / ||r||^2 (scale-free).
    Columns without effect on the residual are skipped (they cannot lower chi^2)."""
    J = np.asarray(J, float)
    r = np.asarray(r, float)
    rss = float(r @ r)
    if rss == 0.0:
        return 0.0
    cols, _, _ = _interior_columns(J, r, theta, lo, hi, free, bound_tol)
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
    return float(int(dof) * (proj @ proj) / rss)


def gauss_newton_dchi2_bounded(J, r, theta, lo, hi, free, dof):
    """chi^2 decrease (units of s^2) of the best Gauss-Newton step that keeps the free
    constants inside their bounds: min ||r + J d|| s.t. lo <= theta + d <= hi (bounded
    linear least squares on the column-scaled J). Zero exactly at a KKT point of the
    linearized problem; equal to ``gauss_newton_dchi2`` when no bound is active."""
    from scipy.optimize import lsq_linear
    J = np.asarray(J, float)
    r = np.asarray(r, float)
    rss = float(r @ r)
    if rss == 0.0:
        return 0.0
    cols = np.flatnonzero(np.asarray(free, bool))
    if cols.size == 0:
        return 0.0
    Jc = J[:, cols]
    cn = np.linalg.norm(Jc, axis=0)
    keep = cn > 0
    if not keep.any():
        return 0.0
    cols, Jc, cn = cols[keep], Jc[:, keep], cn[keep]
    Js = Jc / cn
    th = np.asarray(theta, float)
    lb = (np.asarray(lo, float)[cols] - th[cols]) * cn
    ub = (np.asarray(hi, float)[cols] - th[cols]) * cn
    lb = np.minimum(lb, 0.0)
    ub = np.maximum(ub, 0.0)
    try:
        sol = lsq_linear(Js, -r, bounds=(lb, ub), method="bvls", tol=1e-14, lsmr_tol=None)
        res = r + Js @ sol.x
        dec = rss - float(res @ res)
    except Exception:
        return float("nan")
    return float(int(dof) * max(dec, 0.0) / rss)


def identifiability(J, free, *, r=None, dof=None, names=None, held=None):
    """Structural, conditioning and practical identifiability of the free constants.

    structural: rank of the column-scaled Jacobian (a constant without effect, or a
        combination of constants without effect, cannot be estimated at all);
    conditioning: condition number of the column-scaled Jacobian;
    practical: linearized SE of each free constant, s^2 (J^T J)^-1 with s^2 = RSS/dof,
        when ``r`` and ``dof > 0`` are given (constants held by an active bound excluded).
    The condition number alone does not establish practical identifiability."""
    J = np.asarray(J, float)
    free = np.asarray(free, bool)
    idx = np.flatnonzero(free)
    nm = [str(names[i]) if names is not None and i < len(names) else f"theta[{i}]" for i in range(free.size)]
    if idx.size == 0:
        return {"status": "no_free_parameters", "structural": NOT_ASSESSED, "scaled_condition": None, "rank": 0,
                "undetermined_parameters": [], "weak_parameters": [], "se_linearized": {}, "reasons": []}
    Jf = J[:, idx]
    cn = np.linalg.norm(Jf, axis=0)
    zero = [int(idx[k]) for k in np.flatnonzero(cn == 0)]
    safe = np.where(cn > 0, cn, 1.0)
    Js = Jf / safe
    Js[:, cn == 0] = 0.0
    U, sv, Vt = np.linalg.svd(Js, full_matrices=False)
    tol = (sv[0] if sv.size and sv[0] > 0 else 1.0) * max(Js.shape) * np.finfo(float).eps
    rank = int(np.sum(sv > tol))
    cond = float(sv[0] / sv[-1]) if sv.size and sv[-1] > 0 else float("inf")
    reasons: list[str] = []
    undetermined: set[int] = set(zero)
    if zero:
        reasons.append("no effect on the residual: " + ", ".join(nm[j] for j in zero))
    null = Vt[rank:] if rank < idx.size else np.zeros((0, idx.size))
    if null.shape[0]:
        involved = sorted({int(idx[k]) for v in null for k in np.flatnonzero(np.abs(v) > 0.1)} - set(zero))
        if involved:
            reasons.append("linearly dependent effects: " + ", ".join(nm[j] for j in involved))
        undetermined |= set(involved)
    structural = "identifiable" if rank == idx.size else "not_identifiable"
    weak: list[int] = []
    se: dict[str, float] = {}
    if structural == "identifiable" and r is not None and dof is not None and int(dof) > 0:
        rr = np.asarray(r, float)
        s2 = float(rr @ rr) / int(dof)
        held_set = set(int(h) for h in (held if held is not None else []))
        try:
            cov_s = (Vt.T / sv ** 2) @ Vt          # (Js^T Js)^-1
            var = np.diag(cov_s) / safe ** 2 * s2
            for k, j in enumerate(idx):
                if j in held_set:
                    continue
                se[nm[j]] = float(np.sqrt(var[k]))
                if np.sqrt(var[k]) > WEAK_SE_LOG10:
                    weak.append(int(j))
        except (FloatingPointError, np.linalg.LinAlgError):
            pass
        if weak:
            reasons.append(f"linearized SE > {WEAK_SE_LOG10:g} log units: " + ", ".join(nm[j] for j in weak))
    if structural == "not_identifiable":
        status = "not_identifiable"
    elif cond > IDENTIFIABILITY_COND:
        status = "poorly_conditioned"
        reasons.append(f"scaled Jacobian condition {cond:.3g} > {IDENTIFIABILITY_COND:g}")
    elif weak:
        status = "weakly_identified"
    else:
        status = "identifiable"
    practical = ("assessed" if se else (NOT_ASSESSED if structural == "identifiable" else "not_applicable"))
    return {"status": status, "structural": structural, "scaled_condition": cond, "rank": rank,
            "n_free": int(idx.size), "practical": practical,
            "undetermined_parameters": [nm[j] for j in sorted(undetermined)],
            "weak_parameters": [nm[j] for j in weak], "se_linearized": se, "reasons": reasons}


def assess_point(model, theta, bounds, fixed_mask, *, dof=None, names=None, noise_ratio=None):
    """First-order and identifiability checks with the residual model's Jacobian.

    dof: residual degrees of freedom of the estimator (observations minus linear and
    nonlinear parameters).  ``None`` means unknown: len(r) - free constants is used and
    flagged.  dof <= 0 leaves the first-order test and the practical identifiability
    ``not_assessed`` (s^2 is undefined).
    noise_ratio: residual sum of squares against the experimental data divided by the objective's
    own, when the objective is computed with preprocessed data (EFA): s^2 is that of the
    experimental data."""
    theta = np.asarray(theta, float).ravel()
    lo, hi = _bounds_arrays(bounds, theta.size)
    free = ~(np.asarray(fixed_mask, bool).ravel()[:theta.size] if fixed_mask is not None and len(fixed_mask)
             else np.zeros(theta.size, bool)) & ~(lo == hi)
    try:
        r, J, info = model.residual_jacobian(theta)
    except Exception as exc:
        return {"local_optimality_status": NOT_ASSESSED, "local_optimality_verified": None,
                "local_optimality_reason": f"Jacobian unavailable: {exc}",
                "identifiability": {"status": NOT_ASSESSED, "reasons": [f"Jacobian unavailable: {exc}"]},
                "jacobian_source": "none"}
    r = np.asarray(r, float)
    J = np.asarray(J, float)
    dof_source = "estimator"
    if dof is None:
        dof = int(r.size) - int(free.sum())
        dof_source = "observations minus free constants (linear parameters not counted)"
    dof = int(dof)
    _, _, held = _interior_columns(J, r, theta, lo, hi, free)
    src = str(info.get("jacobian_source", "analytic"))
    out = {"residual_dof": dof, "residual_dof_source": dof_source, "check_jacobian_source": src,
           "first_order_measure": first_order_measure(J, r, theta, lo, hi, free),
           "gauss_newton_dchi2_tolerance": GN_DCHI2_TOL,
           "held_by_active_bound": [int(h) for h in held]}
    rnorm = float(np.linalg.norm(r))
    ratio = 1.0 if not noise_ratio or not np.isfinite(noise_ratio) else 1.0 / float(noise_ratio)
    scale = getattr(model, "data_norm", None)       # norm of the data in the residual's units
    if dof <= 0:
        out.update(local_optimality_status=NOT_ASSESSED, local_optimality_verified=None, gauss_newton_dchi2=None,
                   local_optimality_reason="no residual degrees of freedom: s^2 is undefined")
    elif scale is not None and np.isfinite(scale) and scale > 0 and rnorm <= ROUNDOFF_RMS * scale:
        out.update(local_optimality_status="first_order_satisfied", local_optimality_verified=True,
                   gauss_newton_dchi2=ratio * gauss_newton_dchi2(J, r, theta, lo, hi, free, dof),
                   local_optimality_reason="residual at round-off level of the data (exact fit)")
    else:
        dchi2 = ratio * gauss_newton_dchi2(J, r, theta, lo, hi, free, dof)
        ok = bool(dchi2 <= GN_DCHI2_TOL)
        out.update(local_optimality_status="first_order_satisfied" if ok else "first_order_not_satisfied",
                   local_optimality_verified=ok, gauss_newton_dchi2=dchi2,
                   local_optimality_reason="first-order test (Gauss-Newton chi^2 decrease, active bounds "
                                           f"excluded) with the {src} Jacobian")
    out["identifiability"] = identifiability(J, free, r=r if ratio == 1.0 else r / np.sqrt(ratio),
                                             dof=dof if dof > 0 else None, names=names, held=held)
    return out


def _assess_uncertainty(*, technique_status, ident_status, dof, held, alt_status, feasible):
    reasons = []
    if feasible is False:
        return "not_available", ["the result is not feasible"]
    if dof is not None and dof <= 0:
        return "not_available", ["no residual degrees of freedom"]
    if str(technique_status or "").startswith("not_available"):
        return "not_available", [str(technique_status).partition(": ")[2] or str(technique_status)]
    if ident_status == "not_identifiable":
        return "not_available", ["a free constant is not identifiable (infinite standard error)"]
    if ident_status in (NOT_ASSESSED, None):
        return NOT_ASSESSED, ["identifiability not assessed"]
    if ident_status in ("poorly_conditioned", "weakly_identified"):
        reasons.append("weakly determined constants: the linearized interval is not reliable")
    if held:
        reasons.append("a constant is held by an active bound: its standard error is not valid")
    if alt_status == "found":
        reasons.append("an alternative minimum fits equally well")
    if alt_status == "better_found":
        reasons.append("a better minimum exists: the standard error describes the reported local minimum only")
    if technique_status and str(technique_status).startswith("not_validated"):
        reasons.append(f"technique: {technique_status}")
        return ("unreliable" if len(reasons) > 1 else "not_validated"), reasons
    if reasons:
        return "unreliable", reasons
    return "linearized", ["linearized (Jacobian) standard errors; conditional on the selected minimum"]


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
    scan: dict | None = None,
) -> dict[str, Any]:
    th0 = np.asarray(theta_start, float).ravel()
    th = np.asarray(theta_final, float).ravel()
    lo, hi = _bounds_arrays(bounds, th.size)
    fixed = np.asarray(fixed_mask, bool).ravel() if fixed_mask is not None and len(fixed_mask) == th.size \
        else np.zeros(th.size, bool)
    free = ~(fixed | (lo == hi))
    sci = scientific_status or {}
    pc = point_check or {}

    # 1. numerical convergence -------------------------------------------------
    improved = None
    if rms_start is not None and rms_final is not None and np.isfinite(rms_final):
        improved = bool(rms_final <= rms_start) if np.isfinite(rms_start) else True
    returned_start = bool(th0.size == th.size and np.array_equal(th0[free], th[free])) if free.any() else None
    opt_ok = None if optimizer_success is None else bool(optimizer_success)
    inner = sci.get("inner_solver_converged")
    lo_status = pc.get("local_optimality_status") or (
        NOT_ASSESSED if pc.get("local_optimality_verified") is None
        else ("first_order_satisfied" if pc.get("local_optimality_verified") else "first_order_not_satisfied"))
    nreasons = []
    if opt_ok is False:
        nreasons.append("the optimizer did not report convergence")
    if inner is False:
        nreasons.append("the inner (linear) solution was not verified")
    if rms_final is not None and not np.isfinite(rms_final):
        nreasons.append("non-finite objective")
    numerical_failed = (rms_final is not None and not np.isfinite(rms_final)) or inner is False or (
        opt_ok is False and not (improved and lo_status == "first_order_satisfied"))
    if numerical_failed:
        num_status = "failed"
    elif opt_ok is None and improved is None:
        num_status = NOT_ASSESSED
    else:
        num_status = "passed" if opt_ok is not False else "passed_with_warnings"
        if opt_ok is False:
            nreasons.append("accepted: the objective improved and the point is first-order stationary")
    numerical = {"status": num_status, "optimizer_success": opt_ok, "inner_solver_converged": inner,
                 "objective_improved": improved, "returned_start": returned_start, "reasons": nreasons}

    # 2. physical / chemical feasibility --------------------------------------
    inside = bool(np.all(th >= lo - 1e-12 * np.maximum(1, np.abs(lo)))
                  and np.all(th <= hi + 1e-12 * np.maximum(1, np.abs(hi)))) if th.size else True
    spec = sci.get("speciation_converged")
    bal = sci.get("mass_balance_valid")
    freasons = []
    if spec is False:
        freasons.append("final speciation did not converge")
    if bal is False:
        freasons.append("mass balances not satisfied")
    if not inside:
        freasons.append("a constant is outside the user's bounds")
    if sci.get("physical_solution_valid") is False:
        freasons.append("non-finite or negative concentrations")
    if freasons:
        feas_status = "failed"
    elif spec is None or bal is None:
        feas_status = NOT_ASSESSED
        freasons.append("speciation or mass balances not assessed")
    else:
        feas_status = "passed"
    feasibility = {"status": feas_status, "speciation_converged": spec, "mass_balance_valid": bal,
                   "inside_user_bounds": inside, "reasons": freasons}

    # 3. local first-order optimality -----------------------------------------
    local = {"status": lo_status, "scope": "local, first order; not a certificate of a global minimum",
             "gauss_newton_dchi2": pc.get("gauss_newton_dchi2"),
             "tolerance": pc.get("gauss_newton_dchi2_tolerance", GN_DCHI2_TOL),
             "residual_dof": pc.get("residual_dof"), "residual_dof_source": pc.get("residual_dof_source"),
             "held_by_active_bound": pc.get("held_by_active_bound", []),
             "method": pc.get("local_optimality_reason")}

    # 4. identifiability ---------------------------------------------------------
    ident = dict(pc.get("identifiability") or {"status": NOT_ASSESSED, "reasons": ["not assessed"]})

    # 6. alternative minima (before uncertainty, which depends on it) ----------
    alt = []
    if explored_multiple_starts:
        alt = [a for a in (alternatives or []) if a.get("delta_chi2") is not None
               and np.isfinite(a["delta_chi2"]) and a["delta_chi2"] < ALTERNATIVE_DCHI2]
        alt_status = "found" if alt else "none_found"
    else:
        alt_status = NOT_ASSESSED
    scope = "among the minima the search strategy explored"
    areasons = []
    if scan is not None:
        # one free constant: the deterministic scan of its interval (search.scan_one_constant)
        near = [m for m in scan["minima"] if m.get("delta_chi2") is not None
                and abs(m["delta_chi2"]) < ALTERNATIVE_DCHI2]
        alt += [m for m in near if all(abs(m["value"] - a["theta"][scan["parameter_index"]]) > 0.05 for a in alt)]
        alt_status = "better_found" if scan["better"] else ("found" if alt else "none_found")
        lo_s, hi_s = scan["interval"]
        scope = (f"scan of the only free constant from {lo_s:g} to {hi_s:g} in steps of {scan['step']:g} log units; "
                 "not a proof of a global minimum")
        for m in scan["minima"]:
            kind = ("better" if scan["better"] and m["rms"] < scan["fitted_rms"] * (1 - 1e-6) else
                    "equivalent" if m in near else "worse")
            areasons.append(f"{kind} minimum at {m['value']:.4f}: objective RMS {m['rms']:.4g} against "
                            f"{scan['fitted_rms']:.4g}" + ("" if m.get("delta_chi2") is None else
                                                           f" (delta chi^2 = {m['delta_chi2']:+.3g})")
                            + (", at the limit of the interval" if m["at_limit"] else ""))
        if not scan["minima"]:
            areasons.append("no other minimum in the scanned interval")
    alternatives_block = {"status": alt_status, "threshold_delta_chi2": ALTERNATIVE_DCHI2,
                          "count": len(alt), "alternatives": alt, "scope": scope}
    if scan is not None:
        alternatives_block["reasons"] = areasons
        alternatives_block["better"] = scan["better"]

    # 5. uncertainty ------------------------------------------------------------
    technique = uncertainty_status if uncertainty_status is not None else sci.get("uncertainty_status")
    unc_status, ureasons = _assess_uncertainty(
        technique_status=technique, ident_status=ident.get("status"), dof=pc.get("residual_dof"),
        held=pc.get("held_by_active_bound"), alt_status=alt_status,
        feasible=False if feas_status == "failed" else None)
    uncertainty = {"status": unc_status, "technique_status": technique, "reasons": ureasons}

    # overall ------------------------------------------------------------------
    limitations: list[str] = []
    if num_status == "failed" or feas_status == "failed":
        overall = "failed"
    elif lo_status != "first_order_satisfied" or feas_status == NOT_ASSESSED or num_status == NOT_ASSESSED:
        overall = "not_verified"
    else:
        if ident.get("status") not in ("identifiable", "no_free_parameters"):
            limitations.append(f"identifiability: {ident.get('status')}")
        if unc_status not in ("linearized",):
            limitations.append(f"uncertainty: {unc_status}")
        if alt_status == "found":
            limitations.append("alternative minimum within delta chi^2 < 1")
        if alt_status == "better_found":
            limitations.append(f"a better minimum exists at {scan['better']['value']:.4f}")
        if fallback_used:
            limitations.append("a fallback optimizer was used")
        overall = "locally_verified_with_limitations" if limitations else "locally_verified"

    out = {
        "schema": SCHEMA, "schema_version": SCHEMA_VERSION,
        "overall_status": overall, "validation_status": overall, "limitations": limitations,
        "assessments": {"numerical_convergence": numerical, "feasibility": feasibility,
                        "local_optimality": local, "identifiability": ident, "uncertainty": uncertainty,
                        "alternative_minima": alternatives_block},
        # flat fields (schema v1 names)
        "optimizer_success": opt_ok,
        "speciation_converged": spec,
        "mass_balance_valid": bal,
        "inner_solver_converged": inner,
        "objective_improved": improved,
        "returned_start": returned_start,
        "inside_user_bounds": inside,
        "local_optimality_verified": None if lo_status == NOT_ASSESSED else lo_status == "first_order_satisfied",
        "alternative_solution_found": None if alt_status == NOT_ASSESSED else alt_status in ("found", "better_found"),
        "search_strategy": str(search_strategy),
        "requested_optimizer": str(requested_optimizer),
        "actual_optimizer": str(actual_optimizer),
        "jacobian_source": str(jacobian_source),
        "fallback_used": bool(fallback_used),
        "identifiability_status": ident.get("status", NOT_ASSESSED),
        "uncertainty_status": unc_status,
        "diagnostics": {
            "rms_start": rms_start, "rms_final": rms_final,
            "gauss_newton_dchi2": pc.get("gauss_newton_dchi2"),
            "gauss_newton_dchi2_tolerance": pc.get("gauss_newton_dchi2_tolerance", GN_DCHI2_TOL),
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
    if scan is not None:
        out["one_constant_scan"] = scan
    return out


_V1_STATUS = {"verified": "locally_verified", "not_verified": "not_verified", "failed": "failed"}


def upgrade_validation(v: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return a schema-v2 view of a validation dictionary (v1 dictionaries of earlier
    results are converted; their v1 "verified" did not assess identifiability, so it
    becomes ``locally_verified_with_limitations`` unless identifiability was favourable)."""
    if not isinstance(v, dict) or v.get("schema_version") == SCHEMA_VERSION:
        return v
    out = dict(v)
    old = str(v.get("validation_status"))
    ident = v.get("identifiability_status") or NOT_ASSESSED
    status = _V1_STATUS.get(old, "not_verified")
    lim = []
    if status == "locally_verified" and ident != "identifiable":
        status = "locally_verified_with_limitations"
        lim.append(f"identifiability: {ident}")
    lo = v.get("local_optimality_verified")
    alt = v.get("alternative_solution_found")
    d = v.get("diagnostics") or {}
    out.update(schema=SCHEMA, schema_version=SCHEMA_VERSION, upgraded_from=v.get("schema", "v1"),
               overall_status=status, validation_status=status, limitations=lim,
               assessments={
                   "numerical_convergence": {"status": NOT_ASSESSED, "optimizer_success": v.get("optimizer_success"),
                                             "reasons": ["converted from schema v1"]},
                   "feasibility": {"status": NOT_ASSESSED, "speciation_converged": v.get("speciation_converged"),
                                   "mass_balance_valid": v.get("mass_balance_valid"),
                                   "inside_user_bounds": v.get("inside_user_bounds"),
                                   "reasons": ["converted from schema v1"]},
                   "local_optimality": {"status": NOT_ASSESSED if lo is None else (
                       "first_order_satisfied" if lo else "first_order_not_satisfied"),
                       "gauss_newton_dchi2": d.get("gauss_newton_dchi2")},
                   "identifiability": {"status": ident, "scaled_condition": d.get("scaled_jacobian_condition")},
                   "uncertainty": {"status": NOT_ASSESSED, "technique_status": v.get("uncertainty_status")},
                   "alternative_minima": {"status": NOT_ASSESSED if alt is None else ("found" if alt else "none_found")},
               })
    return out


_FIELDS = ("overall_status", "optimizer_success", "speciation_converged", "mass_balance_valid",
           "inner_solver_converged", "objective_improved", "returned_start", "inside_user_bounds",
           "local_optimality_verified", "alternative_solution_found", "search_strategy", "requested_optimizer",
           "actual_optimizer", "jacobian_source", "fallback_used", "identifiability_status", "uncertainty_status")
_ASSESSMENT_LABELS = (("numerical_convergence", "Numerical convergence"),
                      ("feasibility", "Physical/chemical feasibility"),
                      ("local_optimality", "Local first-order optimality"),
                      ("identifiability", "Parameter identifiability"),
                      ("uncertainty", "Uncertainty reliability"),
                      ("alternative_minima", "Alternative minima"))
_OVERALL_TEXT = {
    "locally_verified": "LOCALLY VERIFIED",
    "locally_verified_with_limitations": "LOCALLY VERIFIED WITH LIMITATIONS",
    "not_verified": "NOT VERIFIED",
    "failed": "FAILED",
}


def validation_text(v: dict[str, Any]) -> str:
    v = upgrade_validation(v) or {}
    d = v.get("diagnostics", {})
    a = v.get("assessments", {})
    lines = [f"Optimization validation: {_OVERALL_TEXT.get(v.get('overall_status'), str(v.get('overall_status')).upper())}"]
    for lim in v.get("limitations", []):
        lines.append(f"  limitation: {lim}")
    for key, label in _ASSESSMENT_LABELS:
        blk = a.get(key) or {}
        lines.append(f"  {label}: {blk.get('status', NOT_ASSESSED)}")
        for reason in blk.get("reasons") or []:
            lines.append(f"    - {reason}")
    ident = a.get("identifiability") or {}
    if ident.get("se_linearized"):
        lines.append("    linearized SE (log units): " + ", ".join(
            f"{k} {val:.3g}" for k, val in ident["se_linearized"].items()))
    for k in _FIELDS[1:]:
        lines.append(f"  {k.replace('_', ' ')}: {v.get(k)}")
    if d.get("gauss_newton_dchi2") is not None:
        lines.append(f"  first-order test: a Gauss-Newton step would lower chi^2 by {d['gauss_newton_dchi2']:.2e} s^2 "
                     f"(tolerance {d.get('gauss_newton_dchi2_tolerance') or GN_DCHI2_TOL:g}; "
                     "not a proof of global optimality)")
    if d.get("scaled_jacobian_condition") is not None:
        lines.append(f"  scaled Jacobian condition: {d['scaled_jacobian_condition']:.3g}")
    for alt in d.get("alternatives") or []:
        lines.append(f"  alternative minimum: theta={np.round(alt['theta'], 4).tolist()} "
                     f"delta chi^2={alt['delta_chi2']:.3g}")
    lines += ["  search: " + s for s in v.get("search_log", [])]
    return "\n".join(lines)


def validation_rows(v: dict[str, Any]) -> list[tuple[str, Any]]:
    v = upgrade_validation(v) or {}
    rows = [("schema", v.get("schema")), ("schema_version", v.get("schema_version"))]
    rows += [("overall_status", v.get("overall_status")), ("validation_status", v.get("validation_status"))]
    rows += [(k, v.get(k)) for k in _FIELDS[1:]]
    rows += [("limitation", lim) for lim in v.get("limitations", [])]
    for key, _ in _ASSESSMENT_LABELS:
        blk = (v.get("assessments") or {}).get(key) or {}
        for field, val in blk.items():
            if field in ("alternatives",):
                continue
            rows.append((f"{key}.{field}", val if not isinstance(val, (list, dict)) else str(val)))
    for k, val in v.get("diagnostics", {}).items():
        if k == "alternatives":
            for alt in val or []:
                rows.append(("alternative_minimum", f"theta={alt['theta']} delta_chi2={alt['delta_chi2']:.4g}"))
            continue
        rows.append((f"diagnostics.{k}", val))
    # one type per column: Excel readers coerce mixed bool / number columns
    rows = [(k, val if isinstance(val, str) or val is None else repr(val)) for k, val in rows]
    rows += [("search_log", s) for s in v.get("search_log", [])]
    return rows
