"""Bounded least-squares local refinement (SciPy trust-region reflective).

``trf_fit`` minimizes ||r(theta)||^2 of a residual model (for example
``SpectroscopyResidualModel``) on the *free* parameters only:

* parameters fixed by the user (``fixed_mask``) or by equal bounds are removed
  from the vector passed to SciPy and restored afterwards (SciPy requires
  lower < upper);
* infinite bounds are passed as such; a start outside the box is clipped and
  reported (never silently moved inside without a record);
* a residual evaluation that fails chemically (speciation error, non-finite
  values) returns a non-finite vector: TRF then rejects the step and shrinks
  the trust region; at the start it is an error;
* the best evaluated point is tracked and returned if it beats SciPy's
  result (TRF is monotone, so this is a guard, not a heuristic);
* ``jac`` = 'analytic' uses the model's Jacobian provider (analytic where
  verified, finite differences where the model says so); '2-point' or
  '3-point' let SciPy difference the residual vector.

Defaults (``TRF_DEFAULTS``) were selected on the development set only
(docs/TRF_CONFIRMATORY_VALIDATION.md, section "Hyperparameters").
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

TRF_DEFAULTS = dict(x_scale=1.0, ftol=1e-12, xtol=1e-12, gtol=1e-10, max_nfev=None)


@dataclass
class LocalFitResult:
    x: np.ndarray
    x0: np.ndarray
    rms: float
    rms_start: float
    success: bool
    status: int
    message: str
    nfev: int
    njev: int
    optimizer: str
    jacobian_source: str
    active_mask: np.ndarray
    free_mask: np.ndarray
    start_clipped: bool
    returned_start: bool
    seconds: float
    projected_gradient: float = float("nan")
    jacobian: np.ndarray | None = None
    residual: np.ndarray | None = None
    stats: dict = field(default_factory=dict)


def _bounds_arrays(bounds, n):
    lo = np.full(n, -np.inf)
    hi = np.full(n, np.inf)
    for i, b in enumerate(list(bounds or [])[:n]):
        if b is None:
            continue
        a, c = b
        lo[i] = -np.inf if a is None or not np.isfinite(float(a)) else float(a)
        hi[i] = np.inf if c is None or not np.isfinite(float(c)) else float(c)
    if np.any(lo > hi):
        raise ValueError("lower bound above upper bound")
    return lo, hi


def projected_gradient_norm(J, r, x, lo, hi):
    """Inf-norm of the projected gradient of 1/2||r||^2, scaled per column as
    |g_i| / (||J_i|| ||r||) (scale invariant, the cosine between the residual
    and the sensitivity column)."""
    g = J.T @ r
    at_lo = (x <= lo) & (g > 0)
    at_hi = (x >= hi) & (g < 0)
    denom = np.linalg.norm(J, axis=0) * np.linalg.norm(r)
    s = np.divide(np.abs(g), denom, out=np.zeros_like(g), where=denom > 0)
    s[at_lo | at_hi] = 0.0
    return float(np.max(s, initial=0.0))


def trf_fit(model, x0, bounds=None, *, fixed_mask=None, jac="analytic", x_scale=None, ftol=None, xtol=None,
            gtol=None, max_nfev=None, keep_jacobian=False):
    from scipy.optimize import least_squares

    opts = dict(TRF_DEFAULTS)
    for k, v in dict(x_scale=x_scale, ftol=ftol, xtol=xtol, gtol=gtol, max_nfev=max_nfev).items():
        if v is not None:
            opts[k] = v
    x0 = np.asarray(x0, dtype=float).ravel().copy()
    n = x0.size
    lo, hi = _bounds_arrays(bounds, n)
    fixed = np.zeros(n, bool) if fixed_mask is None else np.asarray(fixed_mask, bool).copy()
    fixed |= (lo == hi)
    xs = np.clip(x0, lo, hi)
    start_clipped = bool(np.any(xs != x0))
    free = ~fixed
    best = {"cost": np.inf, "x": xs.copy()}
    t0 = time.perf_counter()

    def full(z):
        v = xs.copy()
        v[free] = z
        return v

    def fun(z):
        v = full(z)
        try:
            r = np.asarray(model.residual(v), dtype=float)
        except Exception as exc:          # chemically invalid point: reject the step
            if getattr(exc, "__class__", None).__name__ == "FitCancelled":
                raise
            return np.full(fun.size, np.nan) if fun.size else np.array([np.nan])
        fun.size = r.size
        if np.all(np.isfinite(r)):
            c = float(r @ r)
            if c < best["cost"]:
                best["cost"], best["x"] = c, v.copy()
        return r
    fun.size = 0

    jac_source = {"analytic": 0, "finite-difference": 0}

    def jacobian(z, *_):
        r, J, info = model.residual_jacobian(full(z))
        jac_source[info.get("jacobian_source", "analytic")] = jac_source.get(info.get("jacobian_source"), 0) + 1
        return J[:, free]

    r0 = fun(xs[free]) if free.any() else np.asarray(model.residual(xs), float)
    if not np.all(np.isfinite(r0)):
        raise ValueError("the objective is not finite at the start")
    rms0 = float(np.linalg.norm(r0))
    if not free.any():
        return LocalFitResult(xs, x0, rms0, rms0, True, 0, "no free parameters", 1, 0, "trf", "none",
                              np.zeros(n, bool), free, start_clipped, True, time.perf_counter() - t0)
    kw = {k: opts[k] for k in ("ftol", "xtol", "gtol")}
    if opts["max_nfev"] is not None:
        kw["max_nfev"] = int(opts["max_nfev"])
    res = least_squares(fun, xs[free], jac=jacobian if jac == "analytic" else jac, bounds=(lo[free], hi[free]),
                        method="trf", x_scale=opts["x_scale"], **kw)
    x = full(res.x)
    rms = float(np.linalg.norm(res.fun))
    if best["cost"] < rms ** 2:
        x, rms = best["x"], float(np.sqrt(best["cost"]))
    src = "finite-difference" if jac != "analytic" else (
        "analytic" if jac_source["finite-difference"] == 0 else
        ("finite-difference" if jac_source["analytic"] == 0 else "mixed"))
    active = np.zeros(n, bool)
    active[free] = res.active_mask != 0
    J = res.jac if res.jac is not None else None
    pg = projected_gradient_norm(J, res.fun, res.x, lo[free], hi[free]) if J is not None else float("nan")
    out = LocalFitResult(x, x0, rms, rms0, bool(res.status > 0), int(res.status), str(res.message), int(res.nfev),
                         int(res.njev or 0), "trf", src, active, free, start_clipped,
                         bool(np.array_equal(x, xs)), time.perf_counter() - t0, pg)
    if keep_jacobian:
        out.jacobian, out.residual = J, res.fun
    out.stats = {"jacobian_calls": jac_source, "options": {k: (v if not isinstance(v, np.ndarray) else v.tolist())
                                                           for k, v in opts.items()}}
    return out


def trf_local(model, bounds, *, fixed_mask=None, jac="analytic", **trf_options):
    """Adapter for the search layer: x0, label -> search.Candidate (one TRF run)."""
    from .search import Candidate

    def run(x0, label):
        n0 = model.stats["residual_evaluations"]
        try:
            r = trf_fit(model, x0, bounds, fixed_mask=fixed_mask, jac=jac, keep_jacobian=True, **trf_options)
        except Exception as exc:
            return Candidate(np.asarray(x0, float), float("inf"), label,
                             {"error": f"{type(exc).__name__}: {exc}", "success": False,
                              "objective_evaluations": model.stats["residual_evaluations"] - n0})
        cond = float("nan")
        if r.jacobian is not None and r.jacobian.size:
            sv = np.linalg.svd(r.jacobian, compute_uv=False)
            cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
        return Candidate(r.x, r.rms, label, {
            "optimizer": "trf", "success": r.success, "message": r.message, "returned_start": r.returned_start,
            "nfev": r.nfev, "njev": r.njev, "jacobian_source": r.jacobian_source,
            "projected_gradient": r.projected_gradient, "jacobian_condition": cond,
            "objective_evaluations": model.stats["residual_evaluations"] - n0, "rms_start": r.rms_start,
            "seconds": r.seconds, "start": np.asarray(x0, float).tolist()})
    return run
