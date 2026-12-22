"""Optimizer-independent initialization and search strategies.

Guided initialization (a *suggestion*, never imposed):

    log10 beta_ref(s) = -(sum_i nu_is - 1) log10 C_ref(s)

where nu_is are the stoichiometric coefficients of species s (signed; a
negative coefficient, e.g. a released proton, lowers the order) and C_ref(s)
is the geometric mean of the positive totals of the components that form s.
With every component near C_ref, beta_ref gives the complex a concentration
of the order of C_ref: half-formation scale, the region where titration data
are informative. It is a scale argument, not a thermodynamic prediction, and
it does not receive (and cannot use) the true constants.

The suggestion is expressed in the user's parameterization (Free: overall
log beta; Step by step: stepwise log K; Non-cooperative: log K1; reaction
transforms: least-squares preimage). User-fixed parameters and bounds are
never changed: suggestions are clipped to the bounds and fixed entries keep
the user's value.
"""
from __future__ import annotations

import math

import numpy as np

from hmfit_core.optimization.multistart_seeds import select_run, valid_run


def reference_scales(M, totals):
    """C_ref per complex (geometric mean of the positive totals of its components)."""
    M = np.asarray(M, dtype=float)
    T = np.asarray(totals, dtype=float)
    n = M.shape[0]
    out = []
    for j in range(n, M.shape[1]):
        comps = np.flatnonzero(M[:, j] != 0)
        vals = np.concatenate([T[:, i][T[:, i] > 0] for i in comps]) if len(comps) else np.array([])
        out.append(float(np.exp(np.mean(np.log(vals)))) if vals.size else 1.0)
    return np.asarray(out)


def guided_log_beta(M, totals):
    """Suggested overall log10 beta of every complex (components x species model)."""
    M = np.asarray(M, dtype=float)
    n = M.shape[0]
    cref = reference_scales(M, totals)
    nu = M[:, n:].sum(axis=0)
    return np.array([-(v - 1.0) * math.log10(c) for v, c in zip(nu, cref)])


def guided_parameters(M, totals, *, model_settings="Free", transform=None, n_params=None):
    """Guided start in the solver's parameterization (see module docstring)."""
    from hmfit_core.utils.noncoop_utils import infer_noncoop_series

    lb = guided_log_beta(M, totals)
    mode = str(model_settings or "Free").strip()
    if transform is not None:
        T = np.asarray(transform, dtype=float)
        theta, *_ = np.linalg.lstsq(T, lb[: T.shape[0]], rcond=None)
        return theta
    if mode == "Step by step":
        return np.diff(np.concatenate([[0.0], lb]))
    if mode in ("Non-cooperative", "Statistical") and (n_params is None or n_params == 1):
        _, orders, cols = infer_noncoop_series(np.asarray(M, float))
        n = np.asarray(M).shape[0]
        k = np.asarray(orders, float)
        b = lb[np.asarray(cols, int) - n]
        return np.array([float(np.sum(k * b) / np.sum(k * k))])
    return lb


SUGGESTION_PROCEDURE = (
    "concentration-guided start (hmfit_core.optimization.search.guided_parameters): every overall "
    "log10 beta is set so that the complex would reach the scale of the total concentrations, then "
    "mapped to the parameterization (Free, Step by step, Non-cooperative, reaction transform); fixed "
    "constants keep their values and the suggestion is clipped to the bounds. Deterministic: no "
    "random numbers are used (seed: none).")


def suggest_initial_values(M, totals, *, model_settings="Free", transform=None, n_params=None, bounds=None,
                           fixed_mask=None, current=None):
    """Suggested initial values for a fit; a suggestion only (never applied by itself).

    Returns values, the unconstrained guided values, the indices kept fixed or clipped to a
    bound, and the procedure text (recorded with the suggestion)."""
    guided = np.asarray(guided_parameters(M, totals, model_settings=model_settings, transform=transform,
                                          n_params=n_params), dtype=float).ravel()
    n = guided.size if n_params is None else int(n_params)
    if guided.size != n:
        raise ValueError(f"the guided start has {guided.size} values, the fit expects {n}")
    values = guided.copy()
    cur = None if current is None else np.asarray(list(current) + [np.nan] * (n - len(current)), float)[:n]
    fixed = np.zeros(n, bool) if fixed_mask is None else np.asarray(list(fixed_mask) + [False] * n, bool)[:n]
    lo = np.full(n, -np.inf)
    hi = np.full(n, np.inf)
    for i, b in enumerate(list(bounds or [])[:n]):
        if b is None:
            continue
        if isinstance(b, dict):
            b = (b.get("min"), b.get("max"))
        lo[i] = -np.inf if b[0] in (None, "") else float(b[0])
        hi[i] = np.inf if b[1] in (None, "") else float(b[1])
    kept, clipped = [], []
    for i in range(n):
        if fixed[i] or (np.isfinite(lo[i]) and lo[i] == hi[i]):
            if cur is not None and np.isfinite(cur[i]):
                values[i] = cur[i]
            elif np.isfinite(lo[i]) and lo[i] == hi[i]:
                values[i] = lo[i]
            kept.append(i)
            continue
        v = min(max(values[i], lo[i]), hi[i])
        if v != values[i]:
            clipped.append(i)
            values[i] = v
    return {"values": values.tolist(), "guided": guided.tolist(), "kept_fixed": kept, "clipped_to_bounds": clipped,
            "model_settings": str(model_settings or "Free"), "reaction_transform": transform is not None,
            "procedure": SUGGESTION_PROCEDURE, "seed": None}


# ---------------------------------------------------------------------------
# search strategies (independent of the local optimizer)
# ---------------------------------------------------------------------------
import time  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402

STRATEGIES = ("local", "multistart", "global", "profile", "auto")


@dataclass
class Candidate:
    theta: np.ndarray
    rms: float
    label: str
    info: dict = field(default_factory=dict)


@dataclass
class SearchResult:
    best: Candidate
    candidates: list
    alternatives: list
    strategy: str
    log: list
    objective_evaluations: int
    local_runs: int
    seconds: float
    profile: dict | None = None
    flags: dict = field(default_factory=dict)


class SearchProblem:
    """What a search strategy needs, and nothing about the optimizer.

    objective(theta) -> production objective (rms); local(x0, label) -> Candidate
    (one run of the chosen local optimizer, best evaluated point); bounds as
    (lo, hi) pairs; fixed_mask marks user-fixed parameters (never moved);
    n_obs / n_linear give the degrees of freedom used to express differences
    between minima as delta chi^2 (s^2 from the best fit). removed_rss: weighted sum of
    squares that a preprocessing (EFA) removed from the experimental data; it is noise that the
    objective does not see and belongs in s^2.
    """

    def __init__(self, objective, local, bounds, x_manual, *, fixed_mask=None, guided=None, seed=None,
                 n_obs=None, n_linear=0, removed_rss=0.0):
        self._objective = objective
        self._local = local
        x_manual = np.asarray(x_manual, dtype=float).ravel()
        self.n = x_manual.size
        self.lo = np.array([-np.inf if b[0] is None else float(b[0]) for b in bounds], float)
        self.hi = np.array([np.inf if b[1] is None else float(b[1]) for b in bounds], float)
        fixed = np.zeros(self.n, bool) if fixed_mask is None else np.asarray(fixed_mask, bool).copy()
        self.fixed = fixed | (self.lo == self.hi)
        self.x_manual = x_manual
        g = None if guided is None else np.asarray(guided, dtype=float).ravel()
        if g is not None:
            g = np.where(self.fixed, x_manual, np.clip(g, self.lo, self.hi))
        self.guided = g
        self.seed = seed
        self.n_obs = n_obs
        self.n_linear = int(n_linear)
        self.removed_rss = float(removed_rss)
        self.evals = 0
        self.local_runs = 0
        self.log = []

    @property
    def free(self):
        return ~self.fixed

    @property
    def finite_box(self):
        return bool(np.all(np.isfinite(self.lo[self.free])) and np.all(np.isfinite(self.hi[self.free])))

    def objective(self, theta):
        self.evals += 1
        try:
            v = float(self._objective(np.asarray(theta, dtype=float)))
        except Exception:
            return float("inf")
        return v if np.isfinite(v) else float("inf")

    def local(self, x0, label):
        self.local_runs += 1
        x0 = np.where(self.fixed, self.x_manual, np.clip(np.asarray(x0, float), self.lo, self.hi))
        c = self._local(x0, label)
        self.evals += int(c.info.get("objective_evaluations", 0))
        return c

    def rng(self, *words):
        return np.random.default_rng(np.random.SeedSequence([0 if self.seed is None else int(self.seed), *words]))

    def delta_chi2(self, rms, rms_best):
        if self.n_obs is None:
            return float("nan")
        dof = max(self.n_obs - self.n_linear - int(self.free.sum()), 1)
        s2 = (rms_best ** 2 * self.n_obs + self.removed_rss) / dof
        return float((rms ** 2 - rms_best ** 2) * self.n_obs / s2) if s2 > 0 else float("inf")


def sobol_starts(problem, k, seed_word=1):
    from scipy.stats import qmc
    if not problem.finite_box:
        raise ValueError("Sobol starts require finite bounds on every free parameter")
    free = problem.free
    m = int(math.ceil(math.log2(max(k, 2))))
    pts = qmc.Sobol(int(free.sum()), scramble=True, seed=problem.rng(seed_word)).random_base2(m)[:k]
    out = []
    for u in pts:
        x = problem.x_manual.copy()
        x[free] = problem.lo[free] + u * (problem.hi[free] - problem.lo[free])
        out.append(x)
    return out


def guided_perturbed_starts(problem, k, scale=1.0, seed_word=2):
    """The guided start and k-1 perturbations of +-scale (log units) around it."""
    if problem.guided is None:
        raise ValueError("no guided start available")
    rng = problem.rng(seed_word)
    out = [problem.guided.copy()]
    for _ in range(k - 1):
        x = problem.guided + np.where(problem.free, rng.uniform(-scale, scale, problem.n), 0.0)
        out.append(np.clip(x, problem.lo, problem.hi))
    return out


def random_starts(problem, k, seed_word=3):
    rng = problem.rng(seed_word)
    out = []
    for _ in range(k):
        x = problem.x_manual.copy()
        for i in np.flatnonzero(problem.free):
            if np.isfinite(problem.lo[i]) and np.isfinite(problem.hi[i]):
                x[i] = rng.uniform(problem.lo[i], problem.hi[i])
            else:
                x[i] = problem.x_manual[i] + rng.uniform(-2.0, 2.0)
        out.append(np.clip(x, problem.lo, problem.hi))
    return out


def distinct_minima(problem, cands, theta_tol=0.05, dchi2_max=None):
    """Cluster candidates (max |d theta| <= theta_tol = same minimum); best first."""
    ok = sorted([c for c in cands if np.isfinite(c.rms)], key=lambda c: c.rms)
    reps = []
    for c in ok:
        if all(np.max(np.abs(c.theta - r.theta)) > theta_tol for r in reps):
            reps.append(c)
    if not reps:
        return []
    out = []
    for c in reps[1:]:
        d = problem.delta_chi2(c.rms, reps[0].rms)
        if dchi2_max is None or (np.isfinite(d) and d <= dchi2_max):
            out.append({"theta": c.theta.tolist(), "rms": c.rms, "delta_chi2": d, "label": c.label})
    return out


def _finish(problem, strategy, cands, t0, profile=None, flags=None):
    ok = [c for c in cands if valid_run(c.rms, c.theta)]
    if not ok:
        raise RuntimeError("no feasible candidate was found")
    # the same rule as the multi-start fits: the first candidate equivalent to the minimum
    best = ok[select_run({i: (c.rms, c.theta) for i, c in enumerate(ok)})["index"]]
    alts = distinct_minima(problem, ok)
    return SearchResult(best=best, candidates=cands, alternatives=alts, strategy=strategy, log=list(problem.log),
                        objective_evaluations=problem.evals, local_runs=problem.local_runs,
                        seconds=time.perf_counter() - t0, profile=profile, flags=dict(flags or {}))


def run_local(problem, start="manual"):
    t0 = time.perf_counter()
    x0 = problem.guided if start == "guided" and problem.guided is not None else problem.x_manual
    c = problem.local(x0, start)
    problem.log.append(f"local refinement from the {start} start: rms {c.rms:.6g}")
    return _finish(problem, "local", [c], t0)


def run_multistart(problem, starts, labels=None, include_manual=True, strategy="multistart"):
    t0 = time.perf_counter()
    labels = labels or [f"start{i}" for i in range(len(starts))]
    cands = []
    if include_manual:
        cands.append(problem.local(problem.x_manual, "manual"))
    for x0, lab in zip(starts, labels):
        cands.append(problem.local(x0, lab))
    problem.log.append(f"multi-start: {len(cands)} local runs ({', '.join(c.label for c in cands[:6])}"
                       f"{'...' if len(cands) > 6 else ''})")
    return _finish(problem, strategy, cands, t0)


def run_global(problem, *, maxiter=200, popsize=10, tol=0.05):
    """Differential evolution on the free parameters (production settings of 'global_local',
    polish disabled), then a local refinement from its best point."""
    from scipy.optimize import differential_evolution
    if not problem.finite_box:
        raise ValueError("global search requires finite bounds on every free parameter")
    t0 = time.perf_counter()
    free = problem.free

    def f(z):
        x = problem.x_manual.copy()
        x[free] = z
        return problem.objective(x)
    res = differential_evolution(f, list(zip(problem.lo[free], problem.hi[free])), maxiter=maxiter,
                                 popsize=popsize, tol=tol, seed=problem.rng(4), polish=False)
    x = problem.x_manual.copy()
    x[free] = res.x
    cands = [Candidate(x, float(res.fun), "global (DE)", {"nfev": int(res.nfev)})]
    cands.append(problem.local(x, "global+local"))
    problem.log.append(f"global search: differential evolution ({int(res.nfev)} evaluations), then local")
    return _finish(problem, "global", cands, t0)


def run_profile(problem, *, h=0.5, include_manual=True, refine="brent"):
    """Exactly one free parameter with finite bounds: scan the whole interval with step h
    (grid offset drawn from the seed, so it never aligns with a simulated truth), take
    every sampled local minimum (bounds included), refine each bracket independently,
    evaluate the user's start, keep the best feasible point and report the others and
    the profile. A finite scan is evidence, not a proof of global optimality."""
    from scipy.optimize import minimize_scalar
    t0 = time.perf_counter()
    free = np.flatnonzero(problem.free)
    if free.size != 1:
        raise ValueError("profile search needs exactly one free parameter")
    i = int(free[0])
    lo, hi = problem.lo[i], problem.hi[i]
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise ValueError("profile search needs finite bounds on the free parameter")

    def at(v):
        x = problem.x_manual.copy()
        x[i] = v
        return x
    offset = float(problem.rng(5).uniform(0.0, h))
    grid = np.unique(np.concatenate([[lo], np.arange(lo + offset, hi, h), [hi]]))
    vals = np.array([problem.objective(at(v)) for v in grid])
    idx = [k for k in range(grid.size) if np.isfinite(vals[k])
           and (k == 0 or vals[k] <= vals[k - 1]) and (k == grid.size - 1 or vals[k] <= vals[k + 1])]
    cands = []
    for k in idx:
        a, b = grid[max(k - 1, 0)], grid[min(k + 1, grid.size - 1)]
        xs, fs = float(grid[k]), float(vals[k])
        if b > a:
            r = minimize_scalar(lambda v: problem.objective(at(v)), bounds=(a, b), method="bounded",
                                options={"xatol": 1e-10})
            if np.isfinite(r.fun) and float(r.fun) < fs:
                xs, fs = float(r.x), float(r.fun)
        cands.append(Candidate(at(xs), fs, f"profile minimum near {grid[k]:.3g}"))
    if include_manual:
        cands.append(problem.local(problem.x_manual, "manual"))
    problem.log.append(f"profile search: {grid.size} grid points (h={h:g}), {len(idx)} candidate minima refined")
    prof = {"parameter_index": i, "grid": grid.tolist(), "objective": vals.tolist(), "h": h, "offset": offset}
    return _finish(problem, "profile", cands, t0, profile=prof)


SCAN_STEP = 0.1              # log10 units
SCAN_HALF_WIDTH = 6.0        # around the fitted value and the start, when a bound is infinite
SAME_MINIMUM = 0.05          # log10 units: closer points are one minimum
BETTER_RELATIVE_RMS = 1e-6   # a lower objective counts only beyond this relative difference


def scan_one_constant(objective, theta, start, bounds, fixed_mask=None, *, dof=None, n_obs=None, noise_rss=None,
                      step=SCAN_STEP, cancel_check=None):
    """Deterministic scan of the objective of a fit with exactly one free constant.

    The user's interval (or +-SCAN_HALF_WIDTH around the start and the fitted value where a bound
    is infinite) is evaluated every ``step``; every sampled local minimum is refined inside its
    bracket and compared with the fitted value by the same objective. Nothing is changed in the
    fit. Returns None when the number of free constants is not one. A finite scan shows the minima
    it finds; it does not prove that no other exists between its points or outside its interval."""
    from scipy.optimize import minimize_scalar
    theta = np.asarray(theta, dtype=float).ravel()
    start = np.asarray(start, dtype=float).ravel()
    lo = np.array([-np.inf if b[0] is None else float(b[0]) for b in bounds], float)
    hi = np.array([np.inf if b[1] is None else float(b[1]) for b in bounds], float)
    fixed = np.zeros(theta.size, bool) if fixed_mask is None or len(fixed_mask) != theta.size else np.asarray(
        fixed_mask, bool)
    free = np.flatnonzero(~(fixed | (lo == hi)))
    if free.size != 1 or not np.all(np.isfinite(theta)):
        return None
    i = int(free[0])
    a = lo[i] if np.isfinite(lo[i]) else min(theta[i], start[i]) - SCAN_HALF_WIDTH
    b = hi[i] if np.isfinite(hi[i]) else max(theta[i], start[i]) + SCAN_HALF_WIDTH
    evals = {"n": 0}

    def f(v):
        if cancel_check is not None:
            cancel_check()
        x = theta.copy()
        x[i] = v
        evals["n"] += 1
        try:
            val = float(objective(x))
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            if type(exc).__name__ == "FitCancelled":
                raise
            return float("inf")
        return val if np.isfinite(val) and val < 1e8 else float("inf")
    fitted = f(theta[i])
    grid = np.linspace(a, b, max(int(round((b - a) / step)), 1) + 1)
    vals = np.array([f(v) for v in grid])
    ref = float(np.min(vals[np.isfinite(vals)])) if np.isfinite(vals).any() else float("nan")
    found = []
    for k in range(grid.size):
        left = vals[k - 1] if k else np.inf
        right = vals[k + 1] if k + 1 < grid.size else np.inf
        if not np.isfinite(vals[k]) or not (vals[k] < left and vals[k] <= right):
            continue                                       # flat tails give no candidate
        x, v = float(grid[k]), float(vals[k])
        edge = k in (0, grid.size - 1)
        r = minimize_scalar(f, bounds=(grid[max(k - 1, 0)], grid[min(k + 1, grid.size - 1)]), method="bounded",
                            options={"xatol": 1e-7})
        if np.isfinite(r.fun) and float(r.fun) < v:
            x, v = float(r.x), float(r.fun)
            edge = edge and min(x - a, b - x) < 1e-3
        found.append({"value": x, "rms": v, "at_limit": bool(edge)})
    minima = [m for m in found if abs(m["value"] - theta[i]) > SAME_MINIMUM]
    best = min([fitted] + [m["rms"] for m in found])
    s2 = None
    if n_obs and dof and dof > 0:
        extra = max(float(noise_rss) - fitted ** 2 * n_obs, 0.0) if noise_rss is not None else 0.0
        s2 = (best ** 2 * n_obs + extra) / dof
    for m in minima:
        m["delta_chi2"] = float((m["rms"] ** 2 - fitted ** 2) * n_obs / s2) if s2 else None
        th = theta.copy()
        th[i] = m["value"]
        m["theta"] = th.tolist()
        m["label"] = "one-constant scan"
    minima.sort(key=lambda m: m["rms"])
    better = [m for m in minima if m["rms"] < fitted * (1.0 - BETTER_RELATIVE_RMS)]
    return {"parameter_index": i, "interval": [float(a), float(b)], "interval_source": (
                "user bounds" if np.isfinite(lo[i]) and np.isfinite(hi[i]) else "around the start and the fitted value"),
            "step": float(step), "evaluations": evals["n"], "fitted_value": float(theta[i]), "fitted_rms": fitted,
            "lowest_sampled_rms": ref, "minima": minima, "better": better[0] if better else None,
            "grid": grid.tolist(), "objective": [v if np.isfinite(v) else None for v in vals.tolist()]}


def scan_note(scan, name="log10 K"):
    """Warning text when the scan found a lower minimum than the fitted value, or None."""
    if not scan or not scan.get("better"):
        return None
    m = scan["better"]
    return (f"A better minimum exists: {name} = {m['value']:.4f} gives an objective RMS of {m['rms']:.4g}, lower than "
            f"{scan['fitted_rms']:.4g} at the reported {scan['fitted_value']:.4f}. The optimizer converged to a local "
            f"minimum near its start and the result was not changed. Run the fit again from {m['value']:.2f}, or with "
            "the Profile search or Multi-start strategy.")


def run_auto(problem, *, cond_limit=1e8, dchi2_disagree=1.0):
    """Experimental staged strategy; every decision is logged.

    0 free parameters  -> direct evaluation;
    1 free, finite box -> profile search (h = 0.5, adaptive refinement);
    otherwise          -> local refinement from the guided and the manual starts;
                          if they disagree, a start is returned unchanged, a
                          parameter ends on a bound, the optimizer reports failure
                          or the Jacobian is ill-conditioned: Sobol multi-start
                          (2p + 2) when the box is finite, then a global search
                          if the best two minima still differ.
    """
    t0 = time.perf_counter()
    nfree = int(problem.free.sum())
    if nfree == 0:
        rms = problem.objective(problem.x_manual)
        problem.log.append("auto: no free parameter, direct evaluation")
        return _finish(problem, "auto", [Candidate(problem.x_manual.copy(), rms, "direct")], t0)
    if nfree == 1 and problem.finite_box:
        problem.log.append("auto: one free constant with finite bounds -> profile search")
        r = run_profile(problem, h=0.5)
        r.strategy = "auto"
        r.flags["auto_path"] = "profile"
        return r
    cands = []
    if problem.guided is not None:
        cands.append(problem.local(problem.guided, "guided"))
    cands.append(problem.local(problem.x_manual, "manual"))
    best = min(cands, key=lambda c: c.rms)
    reasons = []
    if len(cands) > 1:
        a, b = sorted(cands, key=lambda c: c.rms)[:2]
        if np.max(np.abs(a.theta - b.theta)) > 0.05 and problem.delta_chi2(b.rms, a.rms) > dchi2_disagree:
            reasons.append("guided and manual starts reach different minima")
    if not best.info.get("success", True):
        reasons.append("local optimizer reported failure")
    if best.info.get("returned_start"):
        reasons.append("start returned unchanged")
    at_bound = (np.abs(best.theta - problem.lo) < 1e-6) | (np.abs(best.theta - problem.hi) < 1e-6)
    if np.any(at_bound & problem.free):
        reasons.append("a parameter ends on a bound")
    cond = best.info.get("jacobian_condition")
    if cond is not None and np.isfinite(cond) and cond > cond_limit:
        reasons.append(f"ill-conditioned Jacobian (cond {cond:.2g})")
    path = "local"
    if reasons:
        problem.log.append("auto: further exploration because " + "; ".join(reasons))
        if problem.finite_box:
            k = 2 * nfree + 2
            for j, x0 in enumerate(sobol_starts(problem, k, seed_word=6)):
                cands.append(problem.local(x0, f"sobol{j}"))
            path = "local+sobol"
            ok = sorted([c for c in cands if np.isfinite(c.rms)], key=lambda c: c.rms)
            if len(ok) > 1:
                d = problem.delta_chi2(ok[1].rms, ok[0].rms)
                if np.max(np.abs(ok[0].theta - ok[1].theta)) > 0.05 and d < dchi2_disagree:
                    problem.log.append("auto: two distinct minima within delta chi^2 < 1 -> global search")
                    g = run_global(problem)
                    cands += g.candidates
                    path = "local+sobol+global"
        else:
            problem.log.append("auto: bounds not finite, Sobol and global search skipped")
    else:
        problem.log.append("auto: guided and manual local refinements agree; no further exploration")
    r = _finish(problem, "auto", cands, t0, flags={"auto_path": path, "auto_reasons": reasons})
    return r
