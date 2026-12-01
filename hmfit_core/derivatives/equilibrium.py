"""Small, experimental implicit sensitivities for chemical equilibria."""
from __future__ import annotations

import numpy as np


def stoichiometric_log_sensitivity(model, concentrations, totals, log_beta_jacobian, *, fixed_mask=None):
    """Differentiate a balanced mass-action system; experimental, not a fit Jacobian.

    ``model`` is components × species as in NewtonRaphson. ``concentrations``
    is the full species vector, ``totals`` the component totals, and the
    species × parameter matrix is d(log10 beta)/d(theta), including any model
    transformation. The caller must establish that this transformation and the
    mass-action formulation apply. Fixed parameter columns are returned as zero.
    """
    M = np.asarray(model, dtype=float)
    c = np.asarray(concentrations, dtype=float)
    total = np.asarray(totals, dtype=float)
    B = np.asarray(log_beta_jacobian, dtype=float)
    if (M.ndim != 2 or not M.size or c.shape != (M.shape[1],)
            or total.shape != (M.shape[0],) or B.ndim != 2
            or B.shape[0] != M.shape[1] or B.shape[1] == 0):
        raise ValueError('incompatible stoichiometry, concentrations or parameter transform')
    if not all(np.isfinite(v).all() for v in (M, c, total, B)) or np.any(c < 0):
        raise ValueError('inputs must be finite and concentrations nonnegative')
    balance_error = float(np.max(np.abs(M @ c - total) / np.maximum(np.abs(total), np.finfo(float).tiny)))
    if not np.isfinite(balance_error) or balance_error > 1e-9:
        raise ValueError('supplied concentrations do not satisfy mass balance')
    if fixed_mask is not None:
        fixed = np.asarray(fixed_mask, dtype=bool)
        if fixed.shape != (B.shape[1],):
            raise ValueError('fixed mask must match the parameter count')
        B = B.copy()
        B[:, fixed] = 0.
    weighted = M * c[None, :]
    jac = weighted @ M.T
    condition = float(np.linalg.cond(jac))
    if not np.isfinite(condition) or condition > 1e12:
        raise ValueError('ill-conditioned equilibrium sensitivity system')
    log_free_derivative = np.linalg.solve(jac, -np.log(10.) * (weighted @ B))
    derivative = c[:, None] * (M.T @ log_free_derivative + np.log(10.) * B)
    if not np.isfinite(derivative).all():
        raise ValueError('nonfinite equilibrium sensitivity')
    return derivative, {'condition_number': condition, 'relative_balance_error': balance_error}


def association_11_logk_sensitivity(total, free, log10_k):
    """Differentiate H + G ⇌ HG at a supplied, balanced equilibrium.

    ``total`` and ``free`` are length-two vectors in the same concentration
    units, ordered H then G; log10_k is log10(K), where K has inverse
    concentration units. Return d[H, G, HG]/dlog10(K) and diagnostics.
    The totals and all other physical quantities are held fixed. This is an
    experimental validation utility, not a solver or a production fit path.
    """
    total = np.asarray(total, dtype=float)
    free = np.asarray(free, dtype=float)
    if total.shape != (2,) or free.shape != (2,):
        raise ValueError("total and free concentrations must be length-two vectors")
    if not np.all(np.isfinite(total)) or not np.all(np.isfinite(free)):
        raise ValueError("concentrations must be finite")
    if np.any(total < 0) or np.any(free < 0):
        raise ValueError("concentrations must be nonnegative")
    log10_k = float(log10_k)
    if not np.isfinite(log10_k):
        raise ValueError("log10_k must be finite")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        K = np.power(10.0, log10_k)
        bound = K * free[0] * free[1]
    if not np.isfinite(K) or K <= 0 or not np.isfinite(bound):
        raise ValueError("equilibrium constant or concentration is outside numerical range")
    balances = free + bound - total
    scale = np.maximum(total, np.finfo(float).tiny)
    balance_error = float(np.max(np.abs(balances) / scale))
    if not np.isfinite(balance_error) or balance_error > 1e-9:
        raise ValueError("supplied concentrations do not satisfy the 1:1 mass balance")

    h, g = free
    jac = np.array([[1 + K*g, K*h], [K*g, 1 + K*h]], dtype=float)
    condition = float(np.linalg.cond(jac))
    if not np.isfinite(condition) or condition > 1e12:
        raise ValueError("ill-conditioned equilibrium sensitivity system")
    d_free = np.linalg.solve(jac, -np.log(10.0) * bound * np.ones(2))
    # Differentiate H_total = H_free + HG; avoids cancellation in the
    # equivalent derivative of K*H_free*G_free for tight binding.
    d_bound = -d_free[0]
    derivative = np.array([d_free[0], d_free[1], d_bound])
    if not np.all(np.isfinite(derivative)):
        raise ValueError("nonfinite equilibrium sensitivity")
    return derivative, {"condition_number": condition, "relative_balance_error": balance_error}
