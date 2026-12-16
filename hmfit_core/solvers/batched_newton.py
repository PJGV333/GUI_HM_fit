# SPDX-License-Identifier: GPL-3.0-or-later
"""Batched log-concentration Newton for many titration points (docs/BATCHED_NEWTON_RAPHSON.md).

Solves, for every point p of one model (M: components x species, log K) the balances

    r_p(u) = T_p - M exp(log K + M^T u) = 0,   u = ln(free concentrations),

with the *same* Newton step, merit, Armijo backtracking, convergence test and species polishing
as the per-point reference solver (``speciation_core.newton_log``), vectorized over points:
F is (m, n), the Newton matrices (m, n, n) and the steps are one batched ``numpy.linalg.solve``
of the diagonally scaled systems. Converged points leave the active set.

The batch handles only the common path. A point is handed back to the reference solver
(``needs_reference``), from its own default start, when any of these occurs:

* a total is not positive (component reduction, zero totals, signed balances);
* the trust-region step cannot be brought inside the radius (60 increases of mu);
* no Armijo step is accepted (the reference then uses its potential line search / coordinate
  sweeps);
* a singular or non-finite Newton system, a non-finite state, or the iteration limit.

No concentration is floored or invented: points the batch cannot finish are solved exactly as
before. The start is the reference default (``_initial_log_free``, vectorized); within-call warm
starts are not used, so the result of a point does not depend on the other points. Both paths
meet the same relative balance tolerance and species polishing test, so they agree to that
tolerance, not bitwise.
"""
from __future__ import annotations

import math

import numpy as onp

from .speciation_core import ARMIJO, BALANCING_PASSES, MAX_RADIUS, SPECIES_RTOL, rounding_floor

#: smallest number of points for which the batched path is used (pilot in
#: docs/BATCHED_NEWTON_RAPHSON.md: at 10 points large constants run 0.7x, cold batch start vs per-point warm starts; at 30, every case measured gains >= 1.1x)
MIN_BATCH_POINTS = 20


def _initial_log_free_batch(T, M, logK):
    """Vectorized ``speciation_core._initial_log_free`` for points with all totals > 0."""
    u = onp.log(T)                                     # (m, n): every T > 0 here
    rows = onp.all(M >= 0.0, axis=1)                   # log-form rows (T > 0 for all of them)
    if not rows.any():
        return u
    Mr = M[rows]
    nu_max = onp.max(Mr, axis=1)
    lnT = onp.log(T[:, rows])
    todo = onp.ones(T.shape[0], dtype=bool)
    for _ in range(BALANCING_PASSES):
        idx = onp.flatnonzero(todo)
        if idx.size == 0:
            break
        with onp.errstate(over="ignore", invalid="ignore", divide="ignore"):
            c = onp.exp(logK[None, :] + u[idx] @ M)
            gap = lnT[idx] - onp.log(c @ Mr.T)
        finite = onp.isfinite(gap).all(axis=1)
        small = onp.abs(gap).max(axis=1) < 0.5
        go = finite & ~small
        upd = idx[go]
        if upd.size:
            uu = u[upd]
            uu[:, rows] += gap[go] / nu_max
            u[upd] = uu
        todo[idx[~go]] = False
    return u


def solve_batch(M, logK, T, *, rtol, max_iter, max_step, max_backtrack):
    """Batched solve of the points with all totals > 0.

    Returns (free (m, n), species (m, s), done (m,) bool, iterations (m,) int, reasons dict
    index -> reason for the points left to the reference solver).
    """
    M = onp.asarray(M, dtype=float)
    T = onp.asarray(T, dtype=float)
    logK = onp.asarray(logK, dtype=float).ravel()
    m, n = T.shape
    s = M.shape[1]
    rtol = max(float(rtol), rounding_floor(s))
    MT = M.T
    absM = onp.abs(M)
    free = onp.zeros((m, n))
    species = onp.zeros((m, s))
    done = onp.zeros(m, dtype=bool)
    iters = onp.zeros(m, dtype=int)
    reasons = {}
    lg_all = bool(onp.all(M >= 0.0))           # every row in log form (T > 0 everywhere here)
    lg = onp.all(M >= 0.0, axis=1)
    lnT = onp.log(T)
    radius = onp.full(m, float(max_step))         # adaptive trust radius per point (ln units)
    tr_mu = onp.ones(m)
    eye = onp.eye(n)

    with onp.errstate(over="ignore", invalid="ignore", divide="ignore"):
        u = _initial_log_free_batch(T, M, logK)
        c = onp.exp(logK[None, :] + u @ M)
        r = T - c @ MT
        active = onp.arange(m)
        for it in range(max_iter + 1):
            if active.size == 0:
                break
            ua, ca, ra, Ta = u[active], c[active], r[active], T[active]
            S = onp.maximum(ca @ absM.T, Ta)
            w = 1.0 / S
            rel = onp.abs(ra * w).max(axis=1)
            bad = ~(rel < math.inf)
            for p in active[bad]:
                reasons[int(p)] = "non-finite or degenerate state"
            conv = (rel <= rtol) & ~bad
            if conv.any():
                _polish(active[conv], u, c, r, T, M, MT, absM, logK, rtol)
                for p in active[conv]:
                    free[p] = onp.exp(u[p])
                    species[p] = c[p]
                    done[p] = True
                    iters[p] = it
            keep = ~conv & ~bad
            active = active[keep]
            if active.size == 0:
                break
            if it >= max_iter:
                for p in active:
                    reasons[int(p)] = "iteration limit reached"
                break
            ua, ca, ra, Ta, wa = u[active], c[active], r[active], T[active], w[keep]
            # H_p = M diag(c_p) M^T, diagonally scaled
            H = onp.einsum("is,ps,js->pij", M, ca, M)
            d = onp.einsum("pii->pi", H)
            inv = 1.0 / onp.sqrt(d)
            Hs = H * inv[:, :, None] * inv[:, None, :]
            gsum = Ta - ra
            mv = (onp.log(gsum) - lnT[active]) if lg_all else onp.where(lg, onp.log(gsum) - lnT[active], ra * wa)
            rhs = (-gsum * mv) if lg_all else onp.where(lg, -gsum * mv, ra)
            g = rhs * inv
            ok = onp.isfinite(Hs).all(axis=(1, 2)) & onp.isfinite(g).all(axis=1)
            du = onp.full_like(g, onp.nan)
            if ok.any():
                try:
                    du[ok] = onp.linalg.solve(Hs[ok], g[ok][..., None])[..., 0] * inv[ok]
                except onp.linalg.LinAlgError:
                    for q in onp.flatnonzero(ok):   # isolate the singular systems
                        try:
                            du[q] = onp.linalg.solve(Hs[q], g[q]) * inv[q]
                        except onp.linalg.LinAlgError:
                            du[q] = onp.nan
            big = onp.abs(du).max(axis=1)
            rad = radius[active]
            # trust region on the scaled system, as in the reference: (Hs + mu I) dv = g with
            # mu raised (x4) until |du|_inf <= radius; mu starts from the point's last value
            far = onp.flatnonzero(onp.isfinite(big) & (big > rad))
            if far.size:
                mu = tr_mu[active[far]].copy()
                pend = onp.ones(far.size, dtype=bool)
                for _ in range(60):
                    q = onp.flatnonzero(pend)
                    if q.size == 0:
                        break
                    f = far[q]
                    try:
                        d_t = onp.linalg.solve(Hs[f] + mu[q, None, None] * eye, g[f][..., None])[..., 0] * inv[f]
                    except onp.linalg.LinAlgError:
                        d_t = onp.full((q.size, n), onp.nan)
                    b_t = onp.abs(d_t).max(axis=1)
                    du[f], big[f] = d_t, b_t
                    inside = b_t <= rad[f]
                    pend[q[inside]] = False
                    pend[q[~onp.isfinite(b_t)]] = False
                    mu[q[~inside]] *= 4.0
                tr_mu[active[far]] = mu * 0.25
            step_ok = onp.isfinite(big) & (big <= rad)
            # Armijo backtracking on the merit vector (S fixed in this iteration)
            merit = onp.sqrt(onp.einsum("pi,pi->p", mv, mv))
            accepted = onp.zeros(active.size, dtype=bool)
            u_new, c_new, r_new = ua.copy(), ca.copy(), ra.copy()
            alpha = 1.0
            alpha_used = onp.zeros(active.size)
            trying = step_ok.copy()
            for _ in range(max_backtrack):
                if not trying.any():
                    break
                q = onp.flatnonzero(trying)
                u_t = ua[q] + alpha * du[q]
                c_t = onp.exp(logK[None, :] + u_t @ M)
                r_t = Ta[q] - c_t @ MT
                if lg_all:
                    rw_t = onp.log(Ta[q] - r_t) - lnT[active[q]]
                else:
                    rw_t = onp.where(lg, onp.log(Ta[q] - r_t) - lnT[active[q]], r_t * wa[q])
                m_t = onp.einsum("pi,pi->p", rw_t, rw_t)
                acc = m_t <= ((1.0 - ARMIJO * alpha) * merit[q]) ** 2
                if acc.any():
                    qa = q[acc]
                    u_new[qa], c_new[qa], r_new[qa] = u_t[acc], c_t[acc], r_t[acc]
                    accepted[qa] = True
                    alpha_used[qa] = alpha
                    trying[qa] = False
                alpha *= 0.5
            for j in onp.flatnonzero(~accepted):
                reasons[int(active[j])] = ("trust region not reached" if not step_ok[j]
                                           else "line search not accepted")
            # radius update (reference rule): grow after a full step that reached half the
            # radius, shrink after backtracking, never below max_step
            acc_idx = onp.flatnonzero(accepted)
            if acc_idx.size:
                full = alpha_used[acc_idx] == 1.0
                grow = full & (big[acc_idx] >= 0.5 * rad[acc_idx])
                pa = active[acc_idx]
                radius[pa[grow]] = onp.minimum(2.0 * rad[acc_idx][grow], MAX_RADIUS)
                shrink = ~full
                radius[pa[shrink]] = onp.maximum(0.5 * rad[acc_idx][shrink], float(max_step))
            u[active], c[active], r[active] = u_new, c_new, r_new
            active = active[accepted]
    return free, species, done, iters, reasons


def _polish(idx, u, c, r, T, M, MT, absM, logK, rtol):
    """Species polishing of converged points (same test as the reference solver)."""
    ca = c[idx]
    H = onp.einsum("is,ps,js->pij", M, ca, M)
    d = onp.einsum("pii->pi", H)
    if not (d > 0).all():
        return
    inv = 1.0 / onp.sqrt(d)
    Hs = H * inv[:, :, None] * inv[:, None, :]
    try:
        du = onp.linalg.solve(Hs, (r[idx] * inv)[..., None])[..., 0] * inv
    except onp.linalg.LinAlgError:
        return
    need = onp.isfinite(du).all(axis=1) & (onp.abs(du).max(axis=1) > SPECIES_RTOL)
    if not need.any():
        return
    q = idx[need]
    u_t = u[q] + du[need]
    c_t = onp.exp(logK[None, :] + u_t @ M)
    r_t = T[q] - c_t @ MT
    rel_t = onp.abs(r_t / onp.maximum(c_t @ absM.T, T[q])).max(axis=1)
    ok = rel_t <= rtol
    u[q[ok]], c[q[ok]], r[q[ok]] = u_t[ok], c_t[ok], r_t[ok]
