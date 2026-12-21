"""Forward sensitivities for global kinetics fits (docs/KINETIC_SENSITIVITIES.md).

For mass-action mechanisms dc/dt = f(c, k) = N v(c, k), the sensitivities S = dc/dtheta obey

    dS/dt = (df/dc) S + df/dtheta,      S(t0) = dc0/dtheta = 0,

(initial concentrations come from the data, not from the parameter vector), with
df/dc = N dv/dc and df/dtheta = N (v / k) dk/dtheta, dk/dtheta = 1 for a linear rate parameter
and ln10 k for a log10 one; a parameter shared by several reactions sums their columns;
reversible reactions are two mass-action terms. c and S are integrated together by the same
integrator (BDF, same rtol/atol), with the block-diagonal Newton matrix [df/dc, I (x) df/dc]
(the simultaneous-corrector approximation; error control is unchanged).

The residual of the fit is r = W (D - C A), A = argmin ||W (D - C A)|| (variable projection),
so dr/dtheta_i = -[P_perp dC_i A + (C_w^+)^T dC_i^T r] (exact Golub-Pereyra derivative), per
weight column.

Not covered, with finite differences as before (reason recorded): NNLS absorptivities
(active-set derivative), temperature models (Arrhenius/Eyring parameters), a weighted C with a
singular value near the lstsq cutoff (rank may change), and any integration failure.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from scipy.integrate import solve_ivp

from ..observation.linear_matrix import RANK_RCOND

LN10 = float(np.log(10.0))
#: fewest free parameters for which the automatic mode uses sensitivities: one augmented
#: integration costs about two to three plain ones, so with one parameter the two-point
#: difference (one extra integration) is cheaper (validation/kinetic_sensitivity_benchmark.py)
MIN_SENSITIVITY_PARAMETERS = 2


def sensitivity_support(objective) -> str | None:
    """None when forward sensitivities apply to this objective, else the reason they do not."""
    if objective.nnls:
        return "NNLS absorptivities (active-set derivative not used)"
    if objective.model.mechanism.temp_models:
        return "temperature-dependent rate models"
    return None


def _rate_structure(model, fixed_conc):
    """Reaction orders O (R, n) in the dynamic species and constant factors (fixed species)."""
    n = len(model.dynamic_species)
    O = np.zeros((len(model.reactions), n))
    const = np.ones(len(model.reactions))
    for r, reaction in enumerate(model.reactions):
        for species, coeff in reaction.reactants.items():
            if species in model.species_index:
                O[r, model.species_index[species]] += coeff
            else:
                if species not in fixed_conc:
                    raise ValueError(f"Missing fixed concentration for '{species}'.")
                const[r] *= float(fixed_conc[species]) ** coeff
    return O, const


def _rates_and_derivatives(y, structure, k):
    """v (R,), dv/dc (R, n), v/k (R,) for mass action (no division by a concentration)."""
    O, const = structure
    P = np.where(O > 0, y[None, :] ** O, 1.0)                 # y_s^o, 1 where absent
    n = y.size
    # product of the other factors, from left and right cumulative products
    left = np.ones_like(P)
    right = np.ones_like(P)
    if n > 1:
        left[:, 1:] = np.cumprod(P[:, :-1], axis=1)
        right[:, :-1] = np.cumprod(P[:, :0:-1], axis=1)[:, ::-1]
    others = left * right
    v0 = const * P.prod(axis=1)
    dP = np.where(O > 0, O * y[None, :] ** np.maximum(O - 1, 0), 0.0)
    dv = (k * const)[:, None] * dP * others
    return k * v0, dv, v0


def concentration_sensitivities(objective, dataset, params: Mapping[str, float], names: Sequence[str], *,
                                 rtol=1e-8, atol=1e-12):
    """(C, S) with S[t, species, parameter] = dC/dtheta (parameter as optimized, log10 or linear)."""
    model = objective.model
    names = list(names)
    fixed_conc = getattr(dataset, "fixed_conc", None) or {}
    structure = _rate_structure(model, fixed_conc)
    k = np.asarray([float(params[r.k_name]) for r in model.reactions])
    # dk_r/dtheta_i
    dk = np.zeros((len(model.reactions), len(names)))
    for i, name in enumerate(names):
        for r, reaction in enumerate(model.reactions):
            if reaction.k_name == name:
                dk[r, i] = LN10 * k[r] if name in objective.log_params else 1.0
    N = np.asarray(model.S, dtype=float)
    n, p = N.shape[0], len(names)
    from ..model.kinetics_model import _coerce_y0, _validate_time_grid

    t = _validate_time_grid(dataset.t)
    y0 = _coerce_y0(dataset.y0, model.dynamic_species)

    def rhs(_t, z):
        y = z[:n]
        Sm = z[n:].reshape(n, p)
        v, dv, v0 = _rates_and_derivatives(y, structure, k)
        Jc = N @ dv
        dS = Jc @ Sm + N @ (v0[:, None] * dk)
        return np.concatenate([N @ v, dS.ravel()])

    def jac(_t, z):
        _, dv, _ = _rates_and_derivatives(z[:n], structure, k)
        Jc = N @ dv
        J = np.zeros((n * (p + 1), n * (p + 1)))
        J[:n, :n] = Jc
        # S block: I_n (x) ... in row-major vec(S) with S (n, p): d(Jc S)/dS = kron(Jc, I_p)
        J[n:, n:] = np.kron(Jc, np.eye(p))
        return J

    z0 = np.concatenate([y0, np.zeros(n * p)])
    sol = solve_ivp(rhs, (float(t[0]), float(t[-1])), z0, t_eval=t, method="BDF", rtol=rtol, atol=atol, jac=jac)
    if not sol.success:
        raise RuntimeError(f"sensitivity integration failed: {sol.message}")
    Z = sol.y.T
    return Z[:, :n], Z[:, n:].reshape(t.size, n, p)


def _varpro_jacobian_block(C, S, D, w):
    """d r / d theta for r = w (D - C A), A = (wC)^+ (wD); w (n_t,) or None. Returns (rows, p)."""
    if w is None:
        w = np.ones(C.shape[0])
    Cw = C * w[:, None]
    Dw = D * w[:, None] if D.ndim == 2 else D * w
    U, s, Vt = np.linalg.svd(Cw, full_matrices=False)
    if s.size == 0 or not s[0] > 0.0:
        return None
    # same truncation as the fit's lstsq (rcond = RANK_RCOND); the derivative of the projector
    # holds for a locally constant rank (e.g. A + B -> C, where [A] - [B] is constant)
    keep = s > RANK_RCOND * s[0]
    if np.any((s > 1e-3 * RANK_RCOND * s[0]) & ~keep) or np.any(keep & (s < 1e3 * RANK_RCOND * s[0])):
        return None                             # singular value near the cutoff: rank may change
    U, s, Vt = U[:, keep], s[keep], Vt[keep]
    Cpinv = (Vt.T / s) @ U.T                    # (ns, nt)
    A = Cpinv @ Dw
    r = Dw - Cw @ A
    p = S.shape[2]
    cols = []
    for i in range(p):
        dC = S[:, :, i] * w[:, None]
        X = dC @ A
        Pperp_X = X - U @ (U.T @ X)
        cols.append(-(Pperp_X + Cpinv.T @ (dC.T @ r)).reshape(-1))
    return np.column_stack(cols) if cols else np.zeros((r.size, 0))


def kinetics_jacobian(objective, params, names: Sequence[str] | None = None) -> tuple[np.ndarray | None, str | None]:
    """d residual / d theta (all parameters, optimizer space) or (None, reason)."""
    why = sensitivity_support(objective)
    if why is not None:
        return None, why
    from .objective import _dataset_weights

    names = list(names if names is not None else objective.param_names)
    x = np.asarray(params, dtype=float).reshape(-1)
    params_dict = {n: (float(10.0 ** v) if n in objective.log_params else float(v)) for n, v in zip(names, x)}
    blocks = []
    for dataset in objective.datasets:
        C, S = concentration_sensitivities(objective, dataset, params_dict, names)
        D = np.asarray(dataset.D, dtype=float)
        W = _dataset_weights(dataset)
        designs = objective.signal_designs(dataset)
        if designs is not None:
            # NMR integrals: each signal is projected on its own design X_j (assigned species,
            # or their known-ratio combination); dX_j/dtheta follows from dC/dtheta
            Jc = np.zeros((D.size, S.shape[2]))
            for j, (cols, ratio) in enumerate(designs):
                Xj = C[:, cols] if ratio is None else (C[:, cols] @ ratio)[:, None]
                Sj = S[:, cols, :] if ratio is None else np.einsum("tip,i->tp", S[:, cols, :], ratio)[:, None, :]
                wj = None if W is None else W[:, 0 if W.shape[1] == 1 else j]
                Jj = _varpro_jacobian_block(Xj, Sj, D[:, j:j + 1], wj)
                if Jj is None:
                    return None, "concentration matrix rank changes near this point"
                Jc[j::D.shape[1], :] = Jj
            blocks.append(Jc)
            continue
        if W is None or W.shape[1] == 1:
            J = _varpro_jacobian_block(C, S, D, None if W is None else W[:, 0])
            if J is None:
                return None, "concentration matrix rank changes near this point"
        else:
            Jc = np.zeros((D.size, S.shape[2]))
            for j in range(D.shape[1]):
                Jj = _varpro_jacobian_block(C, S, D[:, j:j + 1], W[:, j])
                if Jj is None:
                    return None, "concentration matrix rank changes near this point"
                Jc[j::D.shape[1], :] = Jj
            J = Jc
        blocks.append(J)
    if not blocks:
        return None, "no datasets"
    return np.vstack(blocks), None


def kinetics_jacobian_fn(objective, expand, free: Sequence[int], stats: dict, names: Sequence[str], bounds=None):
    """Jacobian callable over the free parameters for least_squares; None if not applicable."""
    why = sensitivity_support(objective)
    if why is None and len(free) < MIN_SENSITIVITY_PARAMETERS:
        why = "one free parameter: finite differences are cheaper"
    if why is not None:
        stats["reasons"] = {why: 1}
        return None
    from scipy.optimize._numdiff import approx_derivative

    free = np.asarray(free, dtype=int)

    def jac(x_free):
        x = expand(np.asarray(x_free, dtype=float))
        try:
            J, why = kinetics_jacobian(objective, x, names)
        except Exception as exc:     # integration failure etc.: never break the fit
            J, why = None, f"error: {exc}"
        if J is not None and np.all(np.isfinite(J)):
            stats["sensitivity"] = stats.get("sensitivity", 0) + 1
            return J[:, free]
        why = why or "non-finite sensitivities"
        stats["finite_difference"] = stats.get("finite_difference", 0) + 1
        reasons = stats.setdefault("reasons", {})
        reasons[why] = reasons.get(why, 0) + 1
        return approx_derivative(lambda xf: objective.residuals(expand(xf)), np.asarray(x_free, dtype=float),
                                 method="2-point", bounds=bounds if bounds is not None else (-np.inf, np.inf))
    return jac


__all__ = ["concentration_sensitivities", "kinetics_jacobian", "kinetics_jacobian_fn", "sensitivity_support"]
