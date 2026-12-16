"""Levenberg--Marquardt laboratory for the outer (equilibrium-constant) fit.

* ``historical_lm_traced``: statement-for-statement copy of
  ``validation/explicit_lm.explicit_lm`` (the retired HM Fit optimizer, kept
  intact as the reference) that additionally records every iteration. Its
  results are tested to be identical (tests/test_analytical_varpro_optimization.py).
* ``improved_lm``: the same augmented-system step

      [ J_F              ] delta = [ -r ]
      [ sqrt(lambda) D_F ]         [  0 ]

  (solved by SVD least squares, never by forming J^T J), with independent
  switches so that every change can be ablated:

  ``update``   'historical' (accept: /3, reject: x10) or 'gain' (Nielsen 1999:
               lambda *= max(1/3, 1 - (2 rho - 1)^3) on acceptance, lambda *= nu,
               nu *= 2 on rejection; rho = actual / predicted reduction);
  ``scaling``  'current' (column norms of this J; historical), 'max' (running
               maximum of column norms, MINPACK) ;
  ``bounds``   'clip' (historical: clip the trial point) or 'projected' (after
               clipping, variables that hit a bound join the active set and
               the step is re-solved on the remaining free set);
  ``stop``     'historical' (relative step < xtol, relative actual decrease <
               ftol, scaled gradient < gtol) or 'projected' (projected scaled
               gradient < gtol; step and decrease tests applied to the
               undamped Gauss--Newton step and its predicted decrease, so a
               short step caused only by heavy damping never stops the fit;
               consecutive rejections at maximum damping = stagnation, not
               success unless optimal);
  ``lazy_jac`` evaluate only the residual at trial points and the Jacobian
               after acceptance (historical: both at every trial).

  The best feasible evaluated point is always returned (the iteration is
  monotone, so it is the final point).

``fun`` returns the residual; ``fun_jac`` returns (residual, Jacobian).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class LMRun:
    x: np.ndarray
    fun: np.ndarray
    cost: float
    success: bool
    reason: str
    nit: int
    nfev: int
    njev: int
    rejected: int
    scaled_gradient: float
    active_bounds: np.ndarray
    trace: list = field(default_factory=list)


def _bounds_arrays(bounds, n):
    if bounds is None:
        bounds = [(None, None)] * n
    lower = np.array([-np.inf if b[0] is None else b[0] for b in bounds], float)
    upper = np.array([np.inf if b[1] is None else b[1] for b in bounds], float)
    return lower, upper


def _scaled_gradient(r, j, x, lower, upper):
    g = j.T @ r
    active = (lower == upper) | ((x <= lower) & (g > 0)) | ((x >= upper) & (g < 0))
    denom = np.linalg.norm(j, axis=0) * np.linalg.norm(r)
    scaled = np.divide(np.abs(g), denom, out=np.zeros_like(g), where=denom > 0)
    scaled[active] = 0
    return g, active, float(np.max(scaled, initial=0.0))


def _svals(j):
    try:
        return np.linalg.svd(j, compute_uv=False)
    except np.linalg.LinAlgError:
        return np.full(min(j.shape), np.nan)


# ---------------------------------------------------------------------------
# historical (copy of validation/explicit_lm.py with a trace)
# ---------------------------------------------------------------------------
def historical_lm_traced(fun_jac, x0, bounds=None, *, ftol=1e-10, xtol=1e-10, gtol=1e-8, maxiter=200,
                         damping=1e-3, residual_scale=0.0, max_damping=1e30, trace=True):
    x = np.asarray(x0, dtype=float).ravel().copy()
    lower, upper = _bounds_arrays(bounds, x.size)
    x = np.clip(x, lower, upper)
    counts = {"nfev": 0}

    def evaluate(v):
        counts["nfev"] += 1
        r, j = fun_jac(v)
        r = np.asarray(r, float).ravel()
        j = np.asarray(j, float)
        if j.shape != (r.size, x.size) or not np.all(np.isfinite(r)) or not np.all(np.isfinite(j)):
            raise ValueError("invalid residual or Jacobian")
        return r, j

    r, j = evaluate(x)
    cost = float(r @ r / 2)
    reason, success, nit, rejected, total_rej = 'maxiter', False, 0, 0, 0
    zero_threshold = 10 * np.finfo(float).eps * residual_scale
    log = []
    for nit in range(1, maxiter + 1):
        g, active, scaled = _scaled_gradient(r, j, x, lower, upper)
        rec = {"it": nit, "x": x.tolist(), "cost": cost, "rnorm": float(np.linalg.norm(r)),
               "gnorm": float(np.linalg.norm(g)), "pgnorm": float(np.linalg.norm(np.where(active, 0, g))),
               "scaled_gradient": scaled, "lambda": float(damping), "active": active.tolist()} if trace else None
        if trace:
            sv = _svals(j)
            rec["svals"] = sv.tolist()
            rec["cond"] = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
        if np.linalg.norm(r) <= zero_threshold:
            reason, success = 'zero_residual', True
            break
        if scaled < gtol:
            reason, success = 'gtol', True
            break
        free = ~active & (lower < upper)
        if not np.any(free):
            reason, success = 'active_bounds', True
            break
        jf = j[:, free]
        diag = np.linalg.norm(jf, axis=0)
        diag = np.maximum(diag, np.finfo(float).tiny ** 0.5)
        aug = np.vstack((jf, np.sqrt(damping) * np.diag(diag)))
        rhs = np.concatenate((-r, np.zeros(diag.size)))
        step = np.zeros_like(x)
        step[free] = np.linalg.lstsq(aug, rhs, rcond=None)[0]
        raw_step = step.copy()
        trial = np.clip(x + step, lower, upper)
        step = trial - x
        if trace:
            rec.update(step_raw=raw_step.tolist(), step=step.tolist(), step_norm=float(np.linalg.norm(step)),
                       clipped=bool(np.any(raw_step != step)),
                       predicted=float(0.5 * (r @ r - np.sum((r + j @ step) ** 2))))
        if np.linalg.norm(step) / (np.linalg.norm(x) + xtol) < xtol:
            if rejected:
                if damping >= max_damping:
                    reason, success = 'no_progress', bool(scaled < gtol)
                    if trace:
                        rec["decision"] = "stop"
                        log.append(rec)
                    break
                damping = min(damping * 10, max_damping)
                if trace:
                    rec["decision"] = "tiny-step-after-rejection"
                    log.append(rec)
                continue
            reason, success = 'xtol', True
            if trace:
                rec["decision"] = "stop"
                log.append(rec)
            break
        rt, jt = evaluate(trial)
        trial_cost = float(rt @ rt / 2)
        if trace:
            rec["actual"] = cost - trial_cost
            rec["ratio"] = rec["actual"] / rec["predicted"] if rec["predicted"] else float("nan")
        if trial_cost < cost:
            relative = (cost - trial_cost) / max(cost, np.finfo(float).tiny)
            x, r, j, cost = trial, rt, jt, trial_cost
            rejected = 0
            damping = max(damping / 3, 1e-15)
            if trace:
                rec["decision"] = "accept"
                log.append(rec)
            if relative < ftol:
                reason, success = 'ftol', True
                break
        else:
            rejected += 1
            total_rej += 1
            if trace:
                rec["decision"] = "reject"
                log.append(rec)
            if damping >= max_damping:
                reason, success = 'no_progress', bool(scaled < gtol)
                break
            damping = min(damping * 10, max_damping)
    _, _, scaled = _scaled_gradient(r, j, x, lower, upper)
    if not success and np.linalg.norm(r) <= zero_threshold:
        reason, success = 'zero_residual', True
    elif not success and scaled < gtol:
        reason, success = 'gtol', True
    return LMRun(x, r, cost, success, reason, nit, counts["nfev"], counts["nfev"], total_rej, scaled,
                 (x <= lower) | (x >= upper), log)


# ---------------------------------------------------------------------------
# improved LM with ablation switches
# ---------------------------------------------------------------------------
IMPROVED_DEFAULTS = dict(update="gain", scaling="max", bounds="projected", stop="projected", lazy_jac=True)


def improved_lm(fun, fun_jac, x0, bounds=None, *, update="gain", scaling="max", bounds_mode=None,
                stop="projected", lazy_jac=True, ftol=1e-10, xtol=1e-10, gtol=1e-8, maxiter=200,
                damping=1e-3, max_damping=1e16, max_rejections=40, residual_scale=0.0, trace=False,
                bounds_strategy="projected"):
    bmode = bounds_mode or bounds_strategy
    x = np.asarray(x0, dtype=float).ravel().copy()
    lower, upper = _bounds_arrays(bounds, x.size)
    x = np.clip(x, lower, upper)
    cnt = {"nfev": 0, "njev": 0}
    tiny = np.finfo(float).tiny

    def ev_r(v):
        cnt["nfev"] += 1
        try:
            r = np.asarray(fun(v), float).ravel()
        except Exception:
            return None
        return r if np.all(np.isfinite(r)) else None

    def ev_rj(v):
        cnt["nfev"] += 1
        cnt["njev"] += 1
        r, j = fun_jac(v)
        return np.asarray(r, float).ravel(), np.asarray(j, float)

    r, j = ev_rj(x)
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(j))):
        raise ValueError("invalid residual or Jacobian at the start")
    cost = float(r @ r / 2)
    lam, nu = float(damping), 2.0
    D = np.zeros(x.size)
    reason, success, nit, rej_run, total_rej = "maxiter", False, 0, 0, 0
    zero_threshold = 10 * np.finfo(float).eps * residual_scale
    log = []
    jac_fresh = True
    for nit in range(1, maxiter + 1):
        if not jac_fresh:
            r_, j = ev_rj(x)
            jac_fresh = True
        g, active, scaled = _scaled_gradient(r, j, x, lower, upper)
        rec = {"it": nit, "x": x.tolist(), "cost": cost, "scaled_gradient": scaled, "lambda": lam,
               "gnorm": float(np.linalg.norm(g)), "pgnorm": float(np.linalg.norm(np.where(active, 0, g))),
               "active": active.tolist()} if trace else None
        if np.linalg.norm(r) <= zero_threshold:
            reason, success = "zero_residual", True
            break
        if scaled < gtol:
            reason, success = "gtol", True
            break
        free = ~active & (lower < upper)
        if not np.any(free):
            reason, success = "active_bounds", True
            break
        col = np.linalg.norm(j, axis=0)
        D = np.maximum(D, col) if scaling == "max" else col
        Dsafe = np.maximum(D, np.sqrt(tiny))
        if stop == "projected":
            # undamped Gauss-Newton step on the free set (convergence tests only)
            gn = np.zeros_like(x)
            gn[free] = np.linalg.lstsq(j[:, free], -r, rcond=None)[0]
            gn_t = np.clip(x + gn, lower, upper) - x
            pred_gn = 0.5 * (r @ r - np.sum((r + j @ gn_t) ** 2))
            if trace:
                rec.update(gn_step=float(np.linalg.norm(gn_t)), pred_gn=float(pred_gn))
            if pred_gn <= ftol * cost and np.linalg.norm(gn_t) <= np.sqrt(xtol) * (np.linalg.norm(x) + np.sqrt(xtol)):
                reason, success = "converged", True
                break
            if pred_gn <= 0.0 and np.linalg.norm(gn_t) <= xtol * (np.linalg.norm(x) + xtol):
                reason, success = "xtol", True
                break

        def solve(fr):
            jf = j[:, fr]
            aug = np.vstack((jf, np.sqrt(lam) * np.diag(Dsafe[fr])))
            rhs = np.concatenate((-r, np.zeros(int(fr.sum()))))
            st = np.zeros_like(x)
            st[fr] = np.linalg.lstsq(aug, rhs, rcond=None)[0]
            return st

        step = solve(free)
        trial = np.clip(x + step, lower, upper)
        if bmode == "projected" and np.any(trial != x + step):
            hit = free & ((x + step <= lower) | (x + step >= upper))
            fr2 = free & ~hit
            if np.any(fr2):
                s2 = solve(fr2)
                trial2 = np.clip(x + s2, lower, upper)
                # keep the bound-hitting variables at their bound
                trial2[hit] = np.clip(x + step, lower, upper)[hit]
                trial = trial2
        step = trial - x
        pred = 0.5 * (r @ r - np.sum((r + j @ step) ** 2))
        if trace:
            sv = _svals(j[:, free])
            rec.update(svals=sv.tolist(), cond=float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf"),
                       step=step.tolist(), step_norm=float(np.linalg.norm(step)), predicted=float(pred))
        if stop == "historical" and np.linalg.norm(step) / (np.linalg.norm(x) + xtol) < xtol:
            if rej_run and lam < max_damping:
                lam = min(lam * 10, max_damping)
                continue
            reason, success = ("xtol", True) if not rej_run else ("no_progress", bool(scaled < gtol))
            break
        if lazy_jac:
            rt = ev_r(trial)
            jt = None
        else:
            try:
                rt, jt = ev_rj(trial)
                if not (np.all(np.isfinite(rt)) and np.all(np.isfinite(jt))):
                    rt = None
            except Exception:
                rt = None
        tcost = float(rt @ rt / 2) if rt is not None else np.inf
        actual = cost - tcost
        rho = actual / pred if pred > 0 else (-np.inf if actual <= 0 else np.inf)
        if trace:
            rec.update(actual=float(actual) if np.isfinite(actual) else None, ratio=float(rho) if np.isfinite(rho) else None)
        accept = tcost < cost and (update == "historical" or rho > 1e-4)
        if accept:
            relative = actual / max(cost, tiny)
            x, r, cost = trial, rt, tcost
            if jt is not None:
                j = jt
                jac_fresh = True
            else:
                jac_fresh = False
            rej_run = 0
            if update == "gain":
                lam = max(lam * max(1.0 / 3.0, 1.0 - (2.0 * min(rho, 1.0) - 1.0) ** 3), 1e-15)
                nu = 2.0
            else:
                lam = max(lam / 3, 1e-15)
            if trace:
                rec["decision"] = "accept"
                log.append(rec)
            if stop == "historical" and relative < ftol:
                reason, success = "ftol", True
                break
        else:
            rej_run += 1
            total_rej += 1
            if trace:
                rec["decision"] = "reject"
                log.append(rec)
            if lam >= max_damping or rej_run >= max_rejections:
                reason = "stagnation"
                success = False
                break
            if update == "gain":
                lam = min(lam * nu, max_damping)
                nu *= 2.0
            else:
                lam = min(lam * 10, max_damping)
    if not jac_fresh:
        r, j = ev_rj(x)
    _, _, scaled = _scaled_gradient(r, j, x, lower, upper)
    if not success and np.linalg.norm(r) <= zero_threshold:
        reason, success = "zero_residual", True
    elif not success and scaled < gtol:
        reason, success = "gtol", True
    return LMRun(x, r, cost, success, reason, nit, cnt["nfev"], cnt["njev"], total_rej, scaled,
                 (x <= lower) | (x >= upper), log)
