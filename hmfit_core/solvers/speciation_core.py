# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared numerical core for mass-action speciation (one titration point).

Problem. Components i = 1..n with analytical totals T_i, species j = 1..s with
stoichiometry M (n x s) and formation constants K_j (K_j = 1 and M[:, j] = e_j
for the free components). With u = ln(free concentrations),

    c_j(u) = K_j exp(M[:, j] . u),         r_i(u) = T_i - sum_j M_ij c_j(u).

r = 0 is the stationarity condition of the strictly convex potential

    F(u) = sum_j c_j(u) - T . u,   grad F = -r,   Hess F = M diag(c) M^T,

so a positive solution, when it exists, is unique, and Newton's direction
du = (M diag(c) M^T)^-1 r is a descent direction for F and for every
(fixed) weighted norm of r (d r / d alpha = -r along the step).

Convergence, per component and dimensionless:

    eta_i = |r_i| / (rtol * S_i),   S_i = max(|T_i|, sum_j |M_ij| c_j),

and the point is accepted only when max_i eta_i <= 1. S_i is the size of
balance i: equal to T_i at the solution when row i has no negative
coefficient (so eta_i <= 1 means a relative balance error <= rtol), and the
gross sum of its terms on signed rows (protons), whose net total can be
zero. The test is invariant to the concentration unit and a major component
cannot hide the error of a trace one. The initial guess is
tested like any other iterate.

Exact zeros. When T_i == 0 exactly and row i of M has no negative entry, the
balance sum_j M_ij c_j = 0 with c >= 0 forces every species containing i to
vanish. Those components and species are removed, the reduced system is
solved, and the full vectors are rebuilt with exact zeros. The rule is not
applied to rows with negative coefficients (protons, hydroxide, signed
balances), where a zero net total does not imply absence; and a negative
total on a row without negative coefficients is infeasible and rejected.
A positive but tiny total is never treated as zero.

Step control is separate from convergence: Newton steps are taken in u
(natural-log units) on the symmetrically scaled system and accepted by
backtracking on the S-normalized residual, or failing that on the convex
potential F. Far from the solution the Newton direction in u can be
dominated by one component (|du| of order 1e9 was observed), and a capped
step then barely moves the others. Whenever the step would exceed
``max_step`` or neither line search accepts it, the iteration performs a
coordinate sweep instead: for each component in turn, its own balance
g_i(u_i) = sum_j M_ij c_j = T_i is solved exactly in u_i with the others
fixed. g_i is strictly increasing (g_i' = sum_j M_ij^2 c_j > 0), so each
1-D solve is an exact coordinate minimization of the convex F, and the
sweeps decrease F monotonically (block coordinate descent: global
convergence for a strictly convex F with bounded level sets). Newton gives
the local quadratic rate; the sweeps give global progress.
"""
from __future__ import annotations


import math

import numpy as onp
from numpy.linalg import LinAlgError

#: identifies the algorithm and convergence criterion (cache keys, provenance)
SPECIATION_ALGORITHM = "log_balance_newton_trust_v1"
ARMIJO = 1e-4
#: largest trust radius in ln units (a factor e^64 per step)
MAX_RADIUS = 64.0
#: first-order estimate of the relative species error accepted at convergence
SPECIES_RTOL = 1e-10
POTENTIAL_BACKTRACK = 40


class SpeciationError(ValueError):
    """A titration point without a valid solution (message kept for callers)."""

    def __init__(self, reason, *, info=None):
        super().__init__("Non-convergent model" + (f": {reason}" if reason else ""))
        self.reason = reason
        self.info = info or {}


def reduce_point(M, totals):
    """Components and species that remain after removing provable absences.

    Returns (keep_components, keep_species) boolean masks. Raises
    SpeciationError for totals that are non-finite or infeasible.
    """
    M = onp.asarray(M, dtype=float)
    T = onp.asarray(totals, dtype=float)
    if not onp.all(onp.isfinite(T)):
        raise SpeciationError("non-finite total concentration")
    nonneg_row = onp.all(M >= 0.0, axis=1)
    if onp.any(nonneg_row & (T < 0.0)):
        raise SpeciationError("negative total for a component that only appears with positive stoichiometry")
    absent = nonneg_row & (T == 0.0)
    keep_species = ~onp.any(M[absent, :] > 0.0, axis=0) if absent.any() else onp.ones(M.shape[1], dtype=bool)
    keep_components = ~absent
    return keep_components, keep_species


def rounding_floor(n_species):
    """Smallest attainable relative balance tolerance: 4 (s + 1) eps."""
    return 4.0 * (int(n_species) + 1) * float(onp.finfo(float).eps)


def balance_scale(M, totals, species):
    """S_i = max(|T_i|, sum_j |M_ij| c_j) (size of balance i)."""
    return onp.maximum(onp.abs(totals), onp.abs(M) @ species)


BALANCING_PASSES = 12
#: a warm start whose largest relative balance error is below this is used
#: directly (Newton's basin in u = ln c); otherwise it competes with the default
HINT_ACCEPT = 0.5


def _initial_log_free(T_r, M_r, logK):
    """Initial ln(free concentrations).

    Start from ln(T) (signed rows from the largest |T|), then apply a few
    multiplicative balancing passes on the rows without negative
    coefficients, u_i += (ln T_i - ln sum_j M_ij c_j) / max_j M_ij, until every
    such balance is within a factor e^0.5. Newton converges in a handful of
    steps from there; started from an overshooting point it gains only about
    one ln unit per step on exponential terms. This only sets the start: the
    convergence test is the same for every iterate, the start included.
    """
    T = onp.asarray(T_r, dtype=float)
    M = onp.asarray(M_r, dtype=float)
    ref = float(onp.max(onp.abs(T), initial=0.0))
    if ref <= 0.0:
        ref = 1.0
    c0 = onp.where(T > 0.0, T, onp.where(T < 0.0, -T, ref))
    u = onp.log(c0)
    rows = onp.all(M >= 0.0, axis=1) & (T > 0.0)
    if not rows.any():
        return u
    nu_max = onp.max(M[rows], axis=1)
    lnT = onp.log(T[rows])
    MT = M.T
    Mrows = M[rows]
    for _ in range(BALANCING_PASSES):
        with onp.errstate(over="ignore", invalid="ignore", divide="ignore"):
            c = onp.exp(logK + MT @ u)
            gap = lnT - onp.log(Mrows @ c)
        if not _all_finite(gap):
            break
        if _amax_abs(gap) < 0.5:
            break
        u[rows] += gap / nu_max
    return u


def _robust_solve(A, b):
    try:
        return onp.linalg.solve(A, b)
    except LinAlgError:
        return onp.linalg.pinv(A, rcond=1e-14) @ b


def newton_log(M, logK, T, *, rtol, max_iter, max_step, max_backtrack, solve=_robust_solve, damping=0.0,
               u_hint=None):
    """Solve the reduced system r(u) = 0 (every row kept, every species kept).

    ``damping`` > 0 adds a Marquardt term damping * diag(H) to the Newton
    matrix (Levenberg-Marquardt variant); it changes the path, not the solution
    or the convergence test. ``u_hint`` (e.g. the solution of the previous
    titration point) competes with the default start: the one with the smaller
    normalized residual is used. Returns (u, c, info) or raises SpeciationError.
    """
    MT = M.T
    absM = onp.abs(M)
    absT = onp.abs(T)
    # r_i = T_i - sum_j M_ij c_j cannot be evaluated more accurately than about
    # (s + 1) eps S_i in floating point; a tolerance below that floor could only
    # be met by chance. Values of rtol above the floor (the default 1e-10) are
    # used unchanged.
    rtol = max(float(rtol), rounding_floor(M.shape[1]))
    with onp.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return _newton_loop(M, MT, absM, absT, logK, T, rtol, max_iter, max_step, max_backtrack,
                            solve, float(damping), u_hint)


def _solve_row(i, u, M, logK, T, nz_cols):
    """Exact 1-D solve of balance i for u_i (others fixed); returns the new u_i."""
    m = M[i, nz_cols]
    b = logK[nz_cols] + M[:, nz_cols].T @ u - m * u[i]
    Ti = T[i]
    if (m > 0.0).all():
        # h(x) = log(sum_j m_j exp(b_j + m_j x)) - log T_i: convex and increasing,
        # so Newton overshoots at most once and then decreases monotonically.
        lm = onp.log(m) + b
        lT = math.log(Ti)
        x = u[i]
        for _ in range(100):
            z = lm + m * x
            zmax = z.max()
            e = onp.exp(z - zmax)
            se = e.sum()
            h = zmax + math.log(se) - lT
            dh = float(e @ m) / se
            step = h / dh
            x -= step
            if abs(step) <= 1e-15 * max(1.0, abs(x)):
                break
        return x
    # signed row: g(x) - T_i is increasing; safeguarded Newton inside a bracket
    def g(x):
        return float((m * onp.exp(b + m * x)).sum()) - Ti, float((m * m * onp.exp(b + m * x)).sum())
    x = u[i]
    fx, dfx = g(x)
    if fx == 0.0:
        return x
    lo = hi = x
    d = 1.0
    if fx < 0.0:
        for _ in range(80):
            hi = x + d
            if g(hi)[0] >= 0.0:
                break
            lo, d = hi, 2.0 * d
    else:
        for _ in range(80):
            lo = x - d
            if g(lo)[0] <= 0.0:
                break
            hi, d = lo, 2.0 * d
    x = 0.5 * (lo + hi)
    for _ in range(200):
        fx, dfx = g(x)
        if fx == 0.0:
            break
        if fx < 0.0:
            lo = x
        else:
            hi = x
        xn = x - fx / dfx if dfx > 0.0 and math.isfinite(dfx) else 0.5 * (lo + hi)
        if not (lo < xn < hi):
            xn = 0.5 * (lo + hi)
        if abs(xn - x) <= 1e-15 * max(1.0, abs(x)) or hi - lo <= 1e-15 * max(1.0, abs(x)):
            x = xn
            break
        x = xn
    return x


def _coordinate_sweep(u, M, logK, T, nz):
    u = u.copy()
    for i in range(M.shape[0]):
        u[i] = _solve_row(i, u, M, logK, T, nz[i])
    return u


_SMALL = 32  # below this size, reductions over Python floats are cheaper than NumPy calls


def _amax_abs(x):
    """max |x_i| (0 for empty); NaN if any entry is NaN, like onp.abs(x).max()."""
    if x.size > _SMALL:
        return float(onp.abs(x).max())
    m = 0.0
    for t in x.tolist():
        a = abs(t)
        if not a <= m:
            if a != a:
                return math.nan
            m = a
    return m


def _all_finite(x):
    if x.size > _SMALL:
        return bool(onp.isfinite(x).all())
    isf = math.isfinite
    return all(isf(t) for t in x.tolist())


def _all_positive(x):
    if x.size > _SMALL:
        return bool((x > 0.0).all())
    return all(t > 0.0 for t in x.tolist())


def _rel_merit(c, r, absM, absT):
    S = onp.maximum(absT, absM @ c)
    return _amax_abs(r / S)


def _newton_loop(M, MT, absM, absT, logK, T, rtol, max_iter, max_step, max_backtrack, solve, lam, u_hint):
    exp = onp.exp
    isfinite = onp.isfinite
    sqrt = math.sqrt

    m_h = float("nan")
    # u_hint: one candidate or a sequence of candidates tried in order; the
    # first within HINT_ACCEPT is used
    hints = [] if u_hint is None else (list(u_hint) if isinstance(u_hint, (list, tuple)) else [u_hint])
    for cand in hints:
        if cand is None or cand.shape != T.shape or not _all_finite(cand):
            continue
        c_h = exp(logK + MT @ cand)
        r_h = T - M @ c_h
        if _all_finite(c_h):
            m_h = _rel_merit(c_h, r_h, absM, absT)
            if m_h <= HINT_ACCEPT:
                u_hint = cand
                break
    if m_h <= HINT_ACCEPT:  # False for NaN
        u, c, r = u_hint.copy(), c_h, r_h
    else:  # a poor hint is never preferred to the default start
        u = _initial_log_free(T, M, logK)
        c = exp(logK + MT @ u)
        r = T - M @ c
    nz = None
    sweeps = 0
    tr_mu = 1.0
    # rows solved in log form: no negative coefficient and a positive total
    lg = (M >= 0.0).all(axis=1) & (T > 0.0)
    any_lg = bool(lg.any())
    all_lg = bool(lg.all())
    lnT = onp.log(onp.where(lg, T, 1.0))

    def merit_vec(r_v, w_v):
        """log(g/T) on log-form rows, r/S elsewhere (both ~ -r/T near the solution)."""
        if not any_lg:
            return r_v * w_v
        lgv = onp.log(T - r_v) - lnT  # errstate set once by newton_log
        return lgv if all_lg else onp.where(lg, lgv, r_v * w_v)
    radius = float(max_step)  # adaptive trust radius in ln units, starts at max_step
    it = 0
    inf = math.inf
    while True:
        S = absM @ c
        onp.maximum(S, absT, out=S)
        w = 1.0 / S
        rw = r * w
        max_rel = _amax_abs(rw)
        # NaN or inf here covers a non-finite c or r and a zero balance scale
        if not max_rel < inf:
            raise SpeciationError("non-finite or degenerate state", info={"iterations": it})
        if max_rel <= rtol:
            # Balances hold. The species error is not bounded by the balance error
            # alone (strong binding amplifies it through H^-1); the next Newton
            # step du = H^-1 r is its first-order estimate. If that exceeds
            # SPECIES_RTOL, take the step (quadratic convergence) and keep it when
            # the balances still hold.
            H = (M * c) @ MT
            d = H.diagonal()
            polished = False
            if _all_positive(d):
                inv = 1.0 / onp.sqrt(d)
                try:
                    du = solve(H * inv * inv[:, None], r * inv) * inv
                except (LinAlgError, FloatingPointError, ValueError):
                    du = None
                if du is not None and _all_finite(du) and _amax_abs(du) > SPECIES_RTOL:
                    u_t = u + du
                    c_t = exp(logK + MT @ u_t)
                    r_t = T - M @ c_t
                    S_t = onp.maximum(absM @ c_t, absT)
                    rel_t = _amax_abs(r_t / S_t)
                    if rel_t <= rtol:
                        u, c, max_rel, polished = u_t, c_t, rel_t, True
            return u, c, {"iterations": it, "max_eta": max_rel / rtol, "max_rel_residual": max_rel,
                          "coordinate_sweeps": sweeps, "polished": polished}
        if it >= max_iter:
            raise SpeciationError("iteration limit reached",
                                  info={"iterations": it, "max_eta": max_rel / rtol})
        H = (M * c) @ MT
        d = H.diagonal().copy()
        if lam > 0.0:
            H[onp.diag_indices_from(H)] += lam * d
            d = H.diagonal().copy()
        # diag(H)_i = sum_j M_ij^2 c_j > 0; a zero or non-finite entry makes the
        # step non-finite and is rejected below
        inv = 1.0 / onp.sqrt(d)
        Hs = H * inv * inv[:, None]
        mv = merit_vec(r, w)
        if any_lg:
            # Newton on ln(sum_j M_ij c_j) = ln T_i for these rows: right-hand side
            # g_i ln(T_i / g_i) instead of T_i - g_i (identical to first order near
            # the solution, but a full-size step when a balance is overshot)
            gsum = T - r
            rhs = onp.where(lg, -gsum * mv, r) if not all_lg else -gsum * mv
        else:
            rhs = r
        g = rhs * inv
        try:
            du = solve(Hs, g) * inv
        except (LinAlgError, FloatingPointError, ValueError) as exc:
            raise SpeciationError("singular equilibrium Jacobian", info={"iterations": it}) from exc
        big = _amax_abs(du)
        if not big < inf:
            raise SpeciationError("non-finite Newton step", info={"iterations": it})
        accepted = False
        max_backtrack_now = max_backtrack
        if big > radius:
            # Trust region on the scaled system: (Hs + mu I) dv = g with mu raised
            # until |du|_inf <= max_step. mu -> 0 is Newton; large mu is a
            # per-component (Jacobi) balancing step, the useful direction far from
            # the solution. A capped Newton step is not used: dominated by one
            # component, it barely moves the others.
            eye = onp.eye(Hs.shape[0])
            mu = tr_mu
            for _ in range(60):
                du = solve(Hs + mu * eye, g) * inv
                big = _amax_abs(du)
                if big <= radius:
                    break
                mu *= 4.0
            tr_mu = mu * 0.25
            if not big <= radius:
                max_backtrack_now = 0  # go to the coordinate sweep
        # 1) backtracking on the merit vector (S fixed in this iteration)
        merit = sqrt(float(mv @ mv))
        alpha = 1.0
        for _ in range(max_backtrack_now):
            u_t = u + alpha * du if alpha != 1.0 else u + du
            c_t = exp(logK + MT @ u_t)
            r_t = T - M @ c_t
            rw_t = merit_vec(r_t, w)
            m_t = float(rw_t @ rw_t)
            # m_t is a squared norm; NaN or inf (a non-finite c_t) fails the test
            if m_t <= ((1.0 - ARMIJO * alpha) * merit) ** 2:
                accepted = True
                break
            alpha *= 0.5
        if not accepted and max_backtrack_now:
            # 2) the same direction on the convex potential F (always a descent direction)
            F0 = float(c.sum() - T @ u)
            slope = float(-r @ du)
            alpha = 1.0
            for _ in range(POTENTIAL_BACKTRACK):
                u_t = u + alpha * du
                c_t = exp(logK + MT @ u_t)
                r_t = T - M @ c_t
                if _all_finite(c_t):
                    F_t = float(c_t.sum() - T @ u_t)
                    if F_t <= F0 + ARMIJO * alpha * slope:
                        accepted = True
                        break
                alpha *= 0.5
        if accepted:
            # radius update: grow after a full step that reached the radius,
            # shrink after backtracking (never below max_step)
            if alpha == 1.0 and big >= 0.5 * radius:
                radius = min(2.0 * radius, MAX_RADIUS)
            elif alpha < 1.0:
                radius = max(0.5 * radius, float(max_step))
            u, c, r = u_t, c_t, r_t
        else:
            # 3) coordinate sweep: exact 1-D minimization of F along each component
            if nz is None:
                nz = [onp.flatnonzero(M[i] != 0.0) for i in range(M.shape[0])]
            F0 = float(c.sum() - T @ u)
            u_t = _coordinate_sweep(u, M, logK, T, nz)
            c_t = exp(logK + MT @ u_t)
            r_t = T - M @ c_t
            F_t = float(c_t.sum() - T @ u_t)
            sweeps += 1
            # exact coordinate minimization cannot increase F (beyond rounding)
            if not (F_t <= F0 + 1e-12 * (abs(F0) + float(c.sum()))) or not _all_finite(c_t):
                raise SpeciationError("line search failed", info={"iterations": it, "max_eta": max_rel / rtol})
            u, c, r = u_t, c_t, r_t
            alpha = 0.0
        it += 1
        if lam > 0.0:
            lam = max(lam * 0.2, 1e-12) if alpha == 1.0 else min(lam * 10.0, 1e12)


def warm_start_hints(free_prev, free_prev2):
    """Warm-start candidates along a titration: the secant extrapolation of the
    two previous solutions in ln c (when both are positive), then the previous
    solution itself. Either may be rejected by the solver's acceptance test."""
    if free_prev is None:
        return None
    if free_prev2 is not None and _all_positive(free_prev) and _all_positive(free_prev2):
        return [free_prev * (free_prev / free_prev2), free_prev]
    return free_prev


def solve_point(M, K_num, totals, *, rtol=1e-10, max_iter=200, max_step=2.0, max_backtrack=8,
                solve=_robust_solve, damping=0.0, free_hint=None, log_k=None):
    """Free-component and species concentrations of one titration point.

    Returns (free, species, info); ``free`` and ``species`` have the full
    model dimensions, with exact zeros where an absence was proven.
    """
    M = onp.asarray(M, dtype=float)
    K_num = onp.asarray(K_num, dtype=float).ravel()
    T = onp.asarray(totals, dtype=float).ravel()[:M.shape[0]]
    if log_k is None:
        if not (onp.isfinite(K_num).all() and (K_num > 0.0).all()):
            raise SpeciationError("non-finite or non-positive formation constant")
        log_k = onp.log(K_num)
    n, s = M.shape
    if _all_positive(T):  # nothing to reduce or reject (False for NaN)
        keep_c = onp.ones(n, dtype=bool)
        keep_s = onp.ones(s, dtype=bool)
        info = {"reduced_components": [], "reduced_species": []}
    else:
        keep_c, keep_s = reduce_point(M, T)
        info = {"reduced_components": [int(i) for i in onp.flatnonzero(~keep_c)],
                "reduced_species": [int(j) for j in onp.flatnonzero(~keep_s)]}
    free = onp.zeros(n, dtype=float)
    species = onp.zeros(s, dtype=float)
    if not keep_c.any():
        info.update(iterations=0, max_eta=0.0, max_rel_residual=0.0)
        return free, species, info
    reduced = bool(info["reduced_components"]) or bool(info["reduced_species"])
    Mr = M[onp.ix_(keep_c, keep_s)] if reduced else M
    # after a reduction, every kept component must still have a species of its own
    if reduced and onp.linalg.matrix_rank(Mr) < Mr.shape[0]:
        raise SpeciationError("reduced stoichiometry is rank deficient")
    u_hint = None
    if free_hint is not None:
        cands = free_hint if isinstance(free_hint, (list, tuple)) else [free_hint]
        u_hint = []
        for fh in cands:
            if fh is None:
                continue
            h = onp.asarray(fh, dtype=float)[keep_c]
            if _all_positive(h):
                u_hint.append(onp.log(h))
        u_hint = u_hint or None
    u, c, sub = newton_log(Mr, log_k[keep_s] if reduced else log_k, T[keep_c] if reduced else T, rtol=rtol, max_iter=max_iter,
                           max_step=max_step, max_backtrack=max_backtrack, solve=solve, damping=damping,
                           u_hint=u_hint)
    free[keep_c] = onp.exp(u)
    species[keep_s] = c
    info.update(sub)
    return free, species, info


def balance_report(M, totals, species, *, rtol=1e-10):
    """Independent check of a computed speciation (rows = titration points).

    Recomputes every balance from the returned species, with the same
    per-component normalization as the solver, and reports the worst
    component and point. Does not trust any solver flag.
    """
    M = onp.asarray(M, dtype=float)
    T = onp.asarray(totals, dtype=float)[:, :M.shape[0]]
    C = onp.asarray(species, dtype=float)
    out = {"n_points": int(T.shape[0]), "rtol": float(rtol)}
    finite = onp.isfinite(C).all(axis=1)
    negative = (C < 0.0).any(axis=1)
    R = T - C @ M.T
    S = onp.maximum(onp.abs(T), onp.abs(C) @ onp.abs(M).T)
    with onp.errstate(divide="ignore", invalid="ignore"):
        rel = onp.where(S > 0.0, onp.abs(R) / S, onp.where(R == 0.0, 0.0, onp.inf))
    rel = onp.where(onp.isfinite(rel), rel, onp.inf)
    bad = (~finite) | negative | (rel > rtol * (1.0 + 1e-6)).any(axis=1)
    out.update(
        max_abs_error=float(onp.nanmax(onp.abs(R))) if R.size else 0.0,
        max_rel_error=float(onp.max(rel)) if rel.size else 0.0,
        n_invalid_points=int(bad.sum()),
        n_nonfinite_points=int((~finite).sum()),
        n_negative_points=int(negative.sum()),
        valid=bool(not bad.any()),
    )
    if rel.size:
        p, i = onp.unravel_index(int(onp.argmax(rel)), rel.shape)
        out.update(worst_point=int(p), worst_component=int(i))
    return out
