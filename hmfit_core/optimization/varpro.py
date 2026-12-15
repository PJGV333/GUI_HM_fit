"""Derivatives of variable-projection (profiled) residuals.

Separable model Y ~ C(theta) E. For ordinary least squares

    E(theta) = C^+ Y,    P = C C^+,    R0 = Y - C E = (I - P) Y

and, for constant rank of C (Golub & Pereyra 1973, eq. for dP),

    dR0/dtheta_j = -(I - P) dC_j E  -  (C^+)^T dC_j^T R0          (full)
    dR0/dtheta_j ~ -(I - P) dC_j E                                 (Kaufman 1975)

The second term vanishes at a zero residual and is small near a good fit,
but not far from the minimum, so the full form is the default. Everything
is computed from a thin SVD of C (same rank cut-off as ``numpy.linalg.lstsq``
with ``rcond=None``); no dense projector is formed.

Columns are wavelengths, rows titration points; vectorization is row-major
(index = point * n_wavelengths + wavelength), the order of
``_spectral_profile_residual`` in the spectroscopy processor.

``column_profile_jacobian`` handles one wavelength of a fixed-active-set
inner problem (per-point weights, the soft non-negativity penalty, the NNLS
free set): the inner solution is a linear least-squares solution of an
augmented system, differentiated the same way.
"""
from __future__ import annotations

import numpy as np

from .sensitivities import SensitivityUnavailable

FORMS = ("golub-pereyra", "kaufman")


def _svd_pinv_parts(C, rcond=None):
    C = np.asarray(C, dtype=float)
    U, s, Vt = np.linalg.svd(C, full_matrices=False)
    if s.size == 0 or s[0] == 0.0:
        return U[:, :0], s[:0], Vt[:0], 0
    tol = (np.finfo(float).eps * max(C.shape) if rcond is None else float(rcond)) * s[0]
    r = int(np.sum(s > tol))
    return U[:, :r], s[:r], Vt[:r], r


def ols_varpro_jacobian(C, dC, Y, *, form="golub-pereyra", rcond=None):
    """Residual R0 = Y - C E (E = C^+ Y) and d vec(R0) / d theta.

    C: points x n; dC: params x points x n; Y: points x wavelengths.
    Returns (R0, E, J, info) with J of shape (points*wavelengths) x params.
    """
    if form not in FORMS:
        raise ValueError(f"unknown Jacobian form {form!r}")
    C = np.asarray(C, dtype=float)
    dC = np.asarray(dC, dtype=float)
    Y = np.asarray(Y, dtype=float)
    m, n = C.shape
    p = dC.shape[0]
    if dC.shape[1:] != (m, n) or Y.shape[0] != m:
        raise ValueError("incompatible dimensions")
    # Column equilibration: C = Cs diag(d) leaves P, R0 and the Jacobian unchanged
    # (C^+ = diag(d)^-1 Cs^+ at full rank) but removes the condition number due to
    # species of very different concentration (a complex at 1e-9 M beside free
    # components at 1e-3 M), which otherwise dominates the rounding error.
    d = np.linalg.norm(C, axis=0)
    d = np.where(d > 0, d, 1.0)
    Cs = C / d
    dC = dC / d
    U, s, Vt, r = _svd_pinv_parts(Cs, rcond)
    UtY = U.T @ Y
    E = Vt.T @ (UtY / s[:, None]) if r else np.zeros((n, Y.shape[1]))     # coefficients of Cs
    R0 = Y - U @ UtY
    dCE = dC @ E                                            # p x m x nw
    J1 = dCE - U[None] @ (U.T[None] @ dCE)                  # (I - P) dC E
    J = -J1
    if form == "golub-pereyra" and r:
        dCtR = np.swapaxes(dC, 1, 2) @ R0                   # p x n x nw
        J2 = U[None] @ ((Vt[None] @ dCtR) / s[None, :, None])   # (C^+)^T dC^T R0
        J = J - J2
    J = J.reshape(p, -1).T
    return R0, E / d[:, None], J, {"rank": r, "n_columns": n, "rank_deficient": bool(r < n),
                                   "condition": float(s[0] / s[-1]) if r else float("inf"),
                                   "condition_unscaled": float(np.linalg.cond(C)) if r == n else float("inf")}


def column_profile_jacobian(C, dC, y, a, *, inner_weights=None, mu_inner=0.0, penalty_mask=None,
                            free_mask=None, form="golub-pereyra", rank_rtol=1e-13):
    """One wavelength of a fixed-active-set inner problem.

    Inner problem on the free coefficients f:
        min_a || [diag(w) C_f ; sqrt(mu) diag(pen_f)] a_f - [diag(w) y ; 0] ||^2
    (``penalty_mask`` marks the coefficients in the active negative set of the
    soft penalty; ``free_mask`` the NNLS free set, the others stay at 0).

    Returns (dmodel, da): dmodel = d(C a)/d theta (points x params) and
    da = d a / d theta (n x params). Raises SensitivityUnavailable when the
    active system is rank deficient (finite differences are then required).
    """
    C = np.asarray(C, dtype=float)
    dC = np.asarray(dC, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    a = np.asarray(a, dtype=float).ravel()
    m, n = C.shape
    p = dC.shape[0]
    w = np.ones(m) if inner_weights is None else np.asarray(inner_weights, dtype=float).ravel()
    free = np.ones(n, bool) if free_mask is None else np.asarray(free_mask, bool)
    pen = np.zeros(n, bool) if penalty_mask is None else np.asarray(penalty_mask, bool)
    dmodel = dC @ a                                          # p x m
    da = np.zeros((n, p))
    if not free.any():
        return dmodel.T, da
    nf = int(free.sum())
    Cf = C[:, free]
    pen_f = pen[free].astype(float)
    Mf = np.vstack((w[:, None] * Cf, np.diag(np.sqrt(max(float(mu_inner), 0.0)) * pen_f)))
    # column equilibration (see ols_varpro_jacobian): Mf = Ms diag(cs), a_f = diag(cs)^-1 a_s
    cs = np.linalg.norm(Mf, axis=0)
    cs = np.where(cs > 0, cs, 1.0)
    Ms = Mf / cs
    Q, R = np.linalg.qr(Ms, mode="reduced")
    dg = np.abs(np.diag(R))
    if dg.size == 0 or dg.min() <= rank_rtol * max(dg.max(), np.finfo(float).tiny):
        raise SensitivityUnavailable("inner active system is rank deficient")
    af = a[free]
    b = np.concatenate((w * y, np.zeros(nf)))
    res = b - Mf @ af
    for j in range(p):
        dMf = np.vstack((w[:, None] * dC[j][:, free], np.zeros((nf, nf)))) / cs
        t1 = -np.linalg.solve(R, Q.T @ (dMf @ (af * cs)))
        if form == "golub-pereyra":
            z = np.linalg.solve(R.T, dMf.T @ res)
            t1 = t1 + np.linalg.solve(R, z)
        da[free, j] = t1 / cs
    dmodel = dmodel + (C @ da).T
    return dmodel.T, da
