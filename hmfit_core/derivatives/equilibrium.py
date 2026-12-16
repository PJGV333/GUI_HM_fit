"""Small, experimental implicit sensitivities for chemical equilibria."""
from __future__ import annotations

import numpy as np


def newton_stoichiometric_sensitivity(solver, parameters, *, fixed_mask=None):
    """Experimental mass-action sensitivities using NewtonRaphson's conventions.

    The model, transformations and concentrations come from the supplied solver;
    incompatible conventions and clipped zero free concentrations are rejected.
    This is not a projected experimental-residual Jacobian.
    """
    from hmfit_core.solvers import NewtonRaphson

    if type(solver) is not NewtonRaphson or not solver.k_is_log10:
        raise ValueError('unsupported solver or parameter convention; use finite differences')
    theta = np.asarray(parameters, float).ravel()
    if not np.isfinite(theta).all():
        raise ValueError('parameters must be finite')
    _, concentrations = solver.concentraciones(theta)
    M = np.asarray(solver.modelo, float)
    n_comp, n_species = M.shape
    n_complex = n_species - n_comp
    if n_complex <= 0 or not np.array_equal(M[:, :n_comp], np.eye(n_comp)):
        raise ValueError('unsupported component representation; use finite differences')
    from hmfit_core.utils.errors import model_settings_log_beta_jacobian

    mode = solver.model_sett
    B = np.zeros((n_species, theta.size))
    try:
        chain = model_settings_log_beta_jacobian(solver, n_complex, theta.size)
    except ValueError:
        chain = None
        mode = 'unsupported'
    if chain is None and mode == 'Free' and theta.size == n_complex:
        chain = np.eye(n_complex)
    if chain is None or chain.shape != (n_complex, theta.size):
        raise ValueError('unsupported model transformation; use finite differences')
    B[n_comp:, :] = chain
    beta = np.asarray(solver._prepare_K_numeric(theta), float)
    c = np.asarray(concentrations, float)
    if c.shape != (solver.ctot.shape[0], n_species) or not np.isfinite(c).all():
        raise ValueError('invalid species concentrations')
    results, reports = [], []
    for row, total in zip(c, np.asarray(solver.ctot, float), strict=True):
        free = row[:n_comp]
        from hmfit_core.solvers.speciation_core import reduce_point
        keep_c, keep_s = reduce_point(M, total[:n_comp])
        # exact zeros are allowed only where the totals prove absence
        if np.any(free[keep_c] <= 0.0) or np.any(row[~keep_s] != 0.0):
            raise ValueError('zero free concentration without a zero total; use finite differences')
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            expected = np.zeros_like(row)
            expected[keep_s] = beta[keep_s] * np.exp(M[np.ix_(keep_c, keep_s)].T @ np.log(free[keep_c]))
        if not np.isfinite(expected).all() or not np.allclose(row, expected, rtol=1e-9, atol=1e-300):
            raise ValueError('concentrations fail mass-action consistency')
        derivative, report = stoichiometric_log_sensitivity(M, row, total[:n_comp], B, fixed_mask=fixed_mask)
        results.append(derivative)
        reports.append(report)
    return np.stack(results), reports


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
    # Components absent by a zero total have a zero row/column: their species are
    # zero for every beta, so the derivative is that of the reduced system and is
    # exactly zero for the absent species (no one-sided derivative in the totals
    # is implied).
    active = np.diag(jac) > 0.0
    jac_a = jac[np.ix_(active, active)]
    condition = float(np.linalg.cond(jac_a)) if active.any() else 1.0
    if not np.isfinite(condition) or condition > 1e12:
        raise ValueError('ill-conditioned equilibrium sensitivity system')
    log_free_derivative = np.zeros((M.shape[0], B.shape[1]))
    if active.any():
        log_free_derivative[active] = np.linalg.solve(jac_a, -np.log(10.) * (weighted @ B)[active])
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
