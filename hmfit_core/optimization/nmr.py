"""Residual model and analytic Jacobian of the NMR chemical-shift estimator.

The production objective (``_run_nmr_single_start``) is, per signal j,

    F_j = C[m_j] / D_j[m_j]                (mole-fraction transform), or
    F_j = (C ⊙ s_j) / (C s_j)              (explicit stoichiometry s_j)
    delta_j = lstsq(F_j, dq_j[m_j], rcond=1e-10)
    rms = sqrt( sum_j w_j ||dq_j - F_j delta_j||^2 / N_valid )

with fixed per-signal weights w_j (unit weights or the IRLS weights of the
current cycle: they are held fixed inside each outer subproblem, as in
production; this module never changes their definition). ``residual`` returns
sqrt(w_j) (F_j delta_j - dq_j) / sqrt(N_valid) in the processor's row-major
order, so ||r|| is the production objective. The Jacobian is the
Golub--Pereyra derivative of each signal's projection with dF_j from the
implicit equilibrium sensitivities (quotient rule for the stoichiometric
transform; D_j from the totals is independent of theta).
"""
from __future__ import annotations

import time

import numpy as np

from .sensitivities import SensitivityUnavailable, evaluate_equilibrium
from .varpro import ols_varpro_jacobian


class NMRResidualModel:
    def __init__(self, *, solver, dq, d_cols, mask, weights_per_signal, stoichiometry=None, jacobian="auto",
                 form="golub-pereyra", rcond=1e-10, cancel_check=None):
        self.solver = solver
        self.dq = np.asarray(dq, dtype=float)
        self.D = np.asarray(d_cols, dtype=float)
        self.mask = np.asarray(mask, dtype=bool)
        self.w = np.asarray(weights_per_signal, dtype=float).ravel()
        self.S = None if stoichiometry is None else np.asarray(stoichiometry, dtype=float)
        self.jacobian = jacobian
        self.form = form
        self.rcond = rcond
        self.cancel_check = cancel_check
        self._last = None
        self.regime = "finite-difference" if jacobian == "finite-difference" else "analytic"
        self.regime_reason = "requested" if jacobian == "finite-difference" else "implicit sensitivities + projection"
        self.stats = {"residual_evaluations": 0, "jacobian_evaluations": 0, "speciations": 0,
                      "analytic_jacobians": 0, "fd_jacobians": 0, "fd_fallbacks": 0, "fallback_reasons": {},
                      "seconds": {"speciation": 0.0, "sensitivities": 0.0, "projection": 0.0, "jacobian": 0.0}}

    @property
    def data_norm(self):
        """Norm of the data in the residual's units (residual of a zero model)."""
        valid = self.mask & np.isfinite(self.dq)
        n = int(valid.sum())
        if n == 0:
            return None
        sw = np.sqrt(np.broadcast_to(self.w[None, :], self.dq.shape))
        return float(np.linalg.norm((sw * np.nan_to_num(self.dq))[valid]) / np.sqrt(n))

    # ------------------------------------------------------------------
    def _signal_design(self, C, j, dC=None):
        """(rows, F, dF or None) for signal j; dC is params x points x species."""
        if self.S is not None:
            if self.S.shape != (C.shape[1], self.dq.shape[1]):
                raise ValueError(f"Stoichiometry map shape {self.S.shape} does not match "
                                 f"({C.shape[1]} species x {self.dq.shape[1]} signals).")
            s = self.S[:, j]
            D = C @ s
            valid_D = np.abs(D) > 1e-12
        else:
            s = None
            D = self.D[:, j]
            valid_D = np.isfinite(D) & (np.abs(D) > 1e-12)
        rows = self.mask[:, j] & np.isfinite(C).all(axis=1) & valid_D & np.isfinite(D)
        if rows.sum() < 2:
            return rows, None, None
        Cr, Dr = C[rows], D[rows]
        if s is None:
            F = Cr / Dr[:, None]
            dF = None if dC is None else dC[:, rows, :] / Dr[None, :, None]
        else:
            F = (Cr * s[None, :]) / Dr[:, None]
            dF = None
            if dC is not None:
                dCr = dC[:, rows, :]
                dD = dCr @ s                                    # p x rows
                dF = (dCr * s[None, None, :]) / Dr[None, :, None] - F[None, :, :] * (dD / Dr[None, :])[:, :, None]
        return rows, F, dF

    def linear_parameter_count(self, C):
        """Limiting shifts that can actually be estimated: the sum over signals of the rank of
        each signal's design matrix (as compute_errors_nmr_varpro counts them). Species absent
        from a signal's stoichiometry give structurally null columns and are not counted."""
        C = np.asarray(C, dtype=float)
        total = 0
        for j in range(self.dq.shape[1]):
            rows, F, _ = self._signal_design(C, j)
            if F is None or not np.isfinite(F).all():
                continue
            total += int(np.linalg.lstsq(F, self.dq[rows, j], rcond=self.rcond)[2])
        return total

    def _residual_from_C(self, C, dC=None):
        m, nP = self.dq.shape
        r_mat = np.full((m, nP), np.nan)
        J_blocks = {} if dC is not None else None
        for j in range(nP):
            rows, F, dF = self._signal_design(C, j, dC)
            if F is None or not np.isfinite(F).all():
                continue
            y = self.dq[rows, j]
            if dF is None:
                delta = np.linalg.lstsq(F, y, rcond=self.rcond)[0]
                r_mat[rows, j] = F @ delta - y
            else:
                R0, E, J0, info = ols_varpro_jacobian(F, dF, y[:, None], form=self.form, rcond=self.rcond)
                r_mat[rows, j] = -R0[:, 0]
                J_blocks[j] = (rows, -J0)                       # d(F delta - y) = -dR0
        valid = self.mask & np.isfinite(r_mat)
        n = int(valid.sum())
        if n == 0:
            raise ValueError("no valid NMR residuals")
        sw = np.sqrt(np.broadcast_to(self.w[None, :], r_mat.shape))
        r = (sw * np.nan_to_num(r_mat))[valid] / np.sqrt(n)
        if dC is None:
            return r, None
        p = dC.shape[0]
        Jfull = np.zeros((self.dq.shape[0], nP, p))
        for j, (rows, Jj) in J_blocks.items():
            Jfull[rows, j, :] = Jj
        Jfull = Jfull * sw[:, :, None]
        return r, Jfull[valid] / np.sqrt(n)

    def residual(self, theta):
        if self.cancel_check is not None:
            self.cancel_check()
        theta = np.asarray(theta, dtype=float).ravel()
        t0 = time.perf_counter()
        C_abs, C_full = self.solver.concentraciones(theta)
        self._last = (theta.tobytes(), np.asarray(C_abs, float), np.asarray(C_full, float))
        self.stats["seconds"]["speciation"] += time.perf_counter() - t0
        self.stats["speciations"] += 1
        self.stats["residual_evaluations"] += 1
        t1 = time.perf_counter()
        r, _ = self._residual_from_C(np.asarray(C_abs, float))
        self.stats["seconds"]["projection"] += time.perf_counter() - t1
        return r

    def objective(self, theta):
        return float(np.linalg.norm(self.residual(theta)))

    def _fd_jacobian(self, theta):
        theta = np.asarray(theta, dtype=float).ravel()
        r0 = self.residual(theta)
        h = np.cbrt(np.finfo(float).eps) * np.maximum(np.abs(theta), 1.0)
        J = np.empty((r0.size, theta.size))
        for j in range(theta.size):
            e = np.zeros_like(theta)
            e[j] = h[j]
            rp, rm = self.residual(theta + e), self.residual(theta - e)
            if rp.size != r0.size or rm.size != r0.size:
                raise ValueError("the set of valid NMR residuals changes within the difference step")
            J[:, j] = (rp - rm) / (2 * h[j])
        self.stats["fd_jacobians"] += 1
        return r0, J

    def residual_jacobian(self, theta):
        theta = np.asarray(theta, dtype=float).ravel()
        self.stats["jacobian_evaluations"] += 1
        t0 = time.perf_counter()
        if self.regime != "analytic":
            r, J = self._fd_jacobian(theta)
            self.stats["seconds"]["jacobian"] += time.perf_counter() - t0
            return r, J, {"jacobian_source": "finite-difference", "reason": self.regime_reason}
        try:
            reuse = self._last[1:] if self._last is not None and self._last[0] == theta.tobytes() else None
            ev = evaluate_equilibrium(self.solver, theta, sensitivities=True, check_balances=False,
                                      concentrations=reuse)
            if reuse is None:
                self.stats["speciations"] += 1
            self.stats["residual_evaluations"] += 1
            self.stats["seconds"]["sensitivities"] += ev.seconds["sensitivities"]
            dC = np.moveaxis(ev.absorbing_sensitivities, 2, 0)
            r, J = self._residual_from_C(ev.concentrations, dC)
            self.stats["analytic_jacobians"] += 1
            info = {"jacobian_source": "analytic", "path": "nmr-projection"}
        except SensitivityUnavailable as exc:
            if self.jacobian == "analytic":
                raise
            self.stats["fd_fallbacks"] += 1
            reason = str(exc).split(" (")[0]
            self.stats["fallback_reasons"][reason] = self.stats["fallback_reasons"].get(reason, 0) + 1
            r, J = self._fd_jacobian(theta)
            info = {"jacobian_source": "finite-difference", "reason": str(exc)}
        self.stats["seconds"]["jacobian"] += time.perf_counter() - t0
        return r, J, info
