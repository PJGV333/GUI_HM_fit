"""Implicit sensitivities of equilibrium concentrations (batched).

Conventions (verified against the solvers, see docs/ANALYTICAL_JACOBIAN_VALIDATION.md):

* ``M`` is the solver's ``modelo``: components x species. Every solver pads
  the first ``n_comp`` species with log10 beta = 0 (free components) and
  maps the user parameters ``theta`` to log10 beta of the complexes through
  ``model_sett`` (Free: identity; Step by step: cumulative sum; Non-cooperative
  with one parameter: stage order times log10 K1 plus constants) and, if the
  model uses reaction equations, a linear parameter transform
  (``SolverParamTransformWrapper``): log10 beta_solver = T theta.
* Species obey mass action in natural-log free concentrations ``u``:
  c_s = beta_s exp(sum_i M_is u_i); balances: M c = c_tot.

Differentiating the balances at a converged point (totals fixed):

    H du/dtheta = -ln(10) M diag(c) B,      H = M diag(c) M^T
    dc/dtheta   = diag(c) (M^T du/dtheta + ln(10) B)

with B = d(log10 beta)/d(theta) (species x parameters). ``H`` is evaluated
fresh at the returned concentrations: never the damped, scaled or pre-polish
matrix of the last Newton iteration (that would not be the Jacobian of the
converged solution). Components with a zero total (no species carrying them
is present) have a zero row and column in H; they are decoupled (identity
row) so their species keep concentration and derivative exactly zero.

The cost is one batched (points x n_comp x n_comp) solve per evaluation, with
no extra equilibrium solve per parameter; finite differences need 2p (central)
or p (forward) extra full speciations.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

LN10 = float(np.log(10.0))

#: Largest accepted condition number of the diagonally scaled balance Jacobian.
MAX_SENSITIVITY_CONDITION = 1e12


class SensitivityUnavailable(ValueError):
    """The analytic sensitivities do not apply; use finite differences."""


@dataclass
class EquilibriumEvaluation:
    """One equilibrium evaluation and (optionally) its parameter sensitivities."""

    theta: np.ndarray
    concentrations: np.ndarray            # points x absorbing species (solver output 0)
    full_concentrations: np.ndarray       # points x species (solver output 1)
    absorbing_index: np.ndarray           # species columns kept in ``concentrations``
    sensitivity_matrix: np.ndarray | None = None       # points x species x params
    active_components: np.ndarray | None = None        # points x components (bool)
    parameter_transform: np.ndarray | None = None      # species x params: d log10 beta / d theta
    condition_number: float = float("nan")             # max over points, scaled H
    balance_diagnostics: dict = field(default_factory=dict)
    #: The shared Newton core does not retain a factorization of H at the
    #: converged point (only n_comp x n_comp per point); it is cheaper to form
    #: and factor it once, batched, here. Kept for the interface; always None.
    reusable_factorization: object = None
    seconds: dict = field(default_factory=dict)

    @property
    def absorbing_sensitivities(self) -> np.ndarray | None:
        if self.sensitivity_matrix is None:
            return None
        return self.sensitivity_matrix[:, self.absorbing_index, :]


def unwrap_solver(solver):
    """(inner equilibrium solver, linear parameter transform or None)."""
    transform = getattr(solver, "transform", None)
    inner = getattr(solver, "solver", None)
    if inner is not None and transform is not None and hasattr(solver, "solver_params"):
        return inner, np.asarray(transform, dtype=float)
    return solver, None


def log_beta_jacobian(solver, n_params: int) -> np.ndarray:
    """d(log10 beta of every species)/d(theta), species x n_params.

    Raises SensitivityUnavailable for a parameterization the solvers do not
    define (instead of guessing).
    """
    from hmfit_core.utils.errors import model_settings_log_beta_jacobian

    inner, transform = unwrap_solver(solver)
    M = np.asarray(inner.modelo, dtype=float)
    n_comp, n_species = M.shape
    n_complex = n_species - n_comp
    if n_complex <= 0:
        raise SensitivityUnavailable("model without complexes")
    # the transform (solver parameters x theta) maps theta to the solver's parameters
    n_solver = n_params if transform is None else int(transform.shape[0])
    if transform is not None and (transform.ndim != 2 or transform.shape[1] != n_params):
        raise SensitivityUnavailable("parameter transform does not match the parameter count")
    try:
        chain = model_settings_log_beta_jacobian(inner, n_complex, n_solver)
    except ValueError as exc:
        raise SensitivityUnavailable(str(exc)) from exc
    if chain is None:
        mode = str(getattr(inner, "model_sett", "Free") or "Free").strip()
        if n_solver != n_complex:
            raise SensitivityUnavailable(f"model setting {mode!r} with {n_solver} parameters is not supported")
        chain = np.eye(n_complex)
    if transform is not None:
        chain = chain @ transform
    if chain.shape != (n_complex, n_params):
        raise SensitivityUnavailable("unsupported parameter transformation")
    B = np.zeros((n_species, n_params))
    B[n_comp:, :] = chain
    return B


def batched_log_sensitivity(M, C, B, *, max_condition=MAX_SENSITIVITY_CONDITION):
    """dC/dtheta for every point at once.

    M: components x species; C: points x species (converged, nonnegative);
    B: species x params. Returns (dC points x species x params,
    active components points x components, max scaled condition number).
    """
    M = np.asarray(M, dtype=float)
    C = np.asarray(C, dtype=float)
    B = np.asarray(B, dtype=float)
    P, S = C.shape
    n = M.shape[0]
    if M.shape[1] != S or B.shape[0] != S:
        raise ValueError("incompatible stoichiometry, concentrations or parameter transform")
    if not (np.isfinite(C).all() and np.isfinite(B).all()) or np.any(C < 0):
        raise SensitivityUnavailable("non-finite or negative concentrations")
    MC = M[None, :, :] * C[:, None, :]                       # P x n x S
    H = MC @ M.T                                              # P x n x n
    rhs = -LN10 * (MC @ B)                                    # P x n x p
    d = np.einsum("pii->pi", H)
    active = d > 0.0
    scale = 1.0 / np.sqrt(np.where(active, d, 1.0))
    Hs = H * scale[:, :, None] * scale[:, None, :]
    if not active.all():
        # decouple components absent by a zero total: identity row and column
        idx = np.nonzero(~active)
        Hs[idx[0], idx[1], :] = 0.0
        Hs[idx[0], :, idx[1]] = 0.0
        Hs[idx[0], idx[1], idx[1]] = 1.0
        rhs = np.where(active[:, :, None], rhs, 0.0)
    try:
        cond = float(np.max(np.linalg.cond(Hs))) if P else 1.0
    except np.linalg.LinAlgError:
        cond = float("inf")
    if not np.isfinite(cond) or cond > max_condition:
        raise SensitivityUnavailable(f"ill-conditioned equilibrium sensitivity system (cond={cond:.3g})")
    du = np.linalg.solve(Hs, rhs * scale[:, :, None]) * scale[:, :, None]
    dC = C[:, :, None] * (np.einsum("is,piq->psq", M, du) + LN10 * B[None, :, :])
    if not np.isfinite(dC).all():
        raise SensitivityUnavailable("non-finite equilibrium sensitivity")
    return dC, active, cond


def evaluate_equilibrium(solver, theta, *, sensitivities=True, check_balances=True, concentrations=None):
    """Solve the equilibrium with the production solver and, optionally, return
    the implicit sensitivities of the same converged concentrations.

    ``concentrations`` = (C_abs, C_full) already returned by ``solver`` at this
    exact ``theta`` (the residual evaluation of the same point) are reused
    instead of solving again; nothing else is cached.
    """
    from hmfit_core.solvers.speciation_core import balance_report

    theta = np.asarray(theta, dtype=float).ravel()
    t0 = time.perf_counter()
    if concentrations is None:
        C_abs, C_full = solver.concentraciones(theta)
    else:
        C_abs, C_full = concentrations
    t1 = time.perf_counter()
    C_abs = np.asarray(C_abs, dtype=float)
    C_full = np.asarray(C_full, dtype=float)
    inner, _ = unwrap_solver(solver)
    M = np.asarray(inner.modelo, dtype=float)
    nas = np.asarray(getattr(inner, "nas", []), dtype=int).ravel()
    keep = np.setdiff1d(np.arange(C_full.shape[1]), nas)
    ev = EquilibriumEvaluation(theta=theta, concentrations=C_abs, full_concentrations=C_full,
                               absorbing_index=keep)
    if check_balances:
        totals = np.asarray(getattr(inner, "ctot", getattr(inner, "C_T", None)), dtype=float)
        ev.balance_diagnostics = balance_report(M, totals, C_full,
                                                rtol=max(float(getattr(inner, "tol", 1e-10)), 1e-10))
    if sensitivities:
        B = log_beta_jacobian(solver, theta.size)
        ev.parameter_transform = B
        dC, active, cond = batched_log_sensitivity(M, C_full, B)
        ev.sensitivity_matrix = dC
        ev.active_components = active
        ev.condition_number = cond
    t2 = time.perf_counter()
    ev.seconds = {"speciation": t1 - t0, "sensitivities": t2 - t1}
    return ev
