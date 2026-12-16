"""Residual model and Jacobian provider for the spectroscopy estimator.

The residual vector is built by the processor's own functions
(``_solve_spectral_model`` and ``_spectral_profile_residual``), so its squared
norm *is* the production objective (rms^2) for every estimator setting:
weights, groups, penalties, NNLS, smoothing and regularization conventions.
Only the Jacobian depends on the regime:

analytic (verified, docs/ANALYTICAL_JACOBIAN_VALIDATION.md)
    implicit equilibrium sensitivities + variable projection, for
    * unconstrained OLS / WLS absorptivities, and the soft penalty without negative
      coefficients, wavelength weights,
      groups and non-absorbing species (vectorized Golub--Pereyra);
    * per-observation weights, the soft non-negativity penalty (legacy and
      absolute) and the NNLS free set, wavelength by wavelength with the
      inner active set held fixed;
finite differences (central, relative step)
    * spectral smoothing (wavelengths coupled), the relative lower bound
      (soft_bound / delta_mode) whose bound itself depends on C, and any
      evaluation where the analytic form is not applicable (rank-deficient
      active system, coefficient at a penalty kink, ill-conditioned
      equilibrium sensitivity).

The estimator requested by the user is never altered to obtain an analytic
Jacobian; the regime actually used is reported per evaluation.

Exact row reduction (docs/EXACT_QR_REDUCTION.md). For the unconstrained estimator without
per-point weights or smoothing, every wavelength column shares the projector P = C C^+, so
with the reduced QR factorization (Y diag(w))^T = Q R and B = R^T (points x points),

    || (I - P) Y diag(w) ||_F = || (I - P) B ||_F      and      J_Y = (I (x) Q) J_B,

i.e. the objective, J^T J and J^T r are identical. With ``row_reduction='auto'`` the model
returns the reduced residual and Jacobian (fewer rows, same normalization) when the spectra
have more channels than points. The reduction is not a truncation: no singular value is
dropped. Everything reported (absorptivities, residual spectra, diagnostics) is computed
by the processor from the original data.
"""
from __future__ import annotations

import time

import numpy as np

from .sensitivities import SensitivityUnavailable, evaluate_equilibrium
from .varpro import column_profile_jacobian, ols_varpro_jacobian

#: relative size below which a soft-penalty coefficient is treated as sitting on the kink
KINK_RTOL = 1e-9


def _fd_step(x):
    return np.cbrt(np.finfo(float).eps) * np.maximum(np.abs(x), 1.0)


class SpectroscopyResidualModel:
    """r(theta) with ||r||^2 = production objective^2, and dr/dtheta."""

    def __init__(self, *, solver, y_transposed, weights_row, eps_solver_mode="soft_penalty", eps_mu=0.0,
                 delta_mode="off", delta_rel=0.01, alpha_smooth=0.0, smooth_matrix=None, abs_group_map=None,
                 weight_regularization_mode="legacy", jacobian="auto", form="golub-pereyra",
                 cancel_check=None, row_reduction="off"):
        from hmfit_core.processors import spectroscopy_processor as sp

        self._sp = sp
        self.solver = solver
        self.YT = np.asarray(y_transposed, dtype=float)
        self.weights_row = None if weights_row is None else np.asarray(weights_row, dtype=float)
        self.opts = dict(group_map=abs_group_map, eps_solver_mode=eps_solver_mode, mu=float(eps_mu),
                         delta_mode=delta_mode, delta_rel=float(delta_rel), alpha_smooth=float(alpha_smooth),
                         smooth_matrix=smooth_matrix, max_iters=300, weights_row=self.weights_row,
                         weight_regularization_mode=weight_regularization_mode)
        self.eps_solver_mode = sp.normalize_eps_solver_mode(eps_solver_mode, missing=sp.LEGACY_EPS_SOLVER_MODE)
        if self.eps_solver_mode == "unconstrained":
            eps_mu, delta_mode = 0.0, "off"
            self.opts.update(mu=0.0, delta_mode="off")
        self.mu = float(eps_mu)
        self.alpha_smooth = float(alpha_smooth)
        self.smooth_matrix = smooth_matrix
        self.mode = weight_regularization_mode
        self.delta_mode = delta_mode
        if jacobian not in ("auto", "analytic", "finite-difference"):
            raise ValueError("jacobian must be 'auto', 'analytic' or 'finite-difference'")
        self.jacobian = jacobian
        self.form = form
        self.cancel_check = cancel_check
        self._last = None          # (theta bytes, C_abs, C_full) of the last residual evaluation
        m, nw = self.YT.shape
        self.n_data = m * nw
        self.W, self.per_point = sp._resolve_weights_matrix(self.weights_row, m, nw)
        if self.W is None:
            self.W = np.ones((m, nw))
        self.regime, self.regime_reason = self._static_regime()
        self.row_reduction = None
        self._B = None
        if row_reduction not in ("off", "auto"):
            raise ValueError("row_reduction must be 'off' or 'auto'")
        if row_reduction == "auto":
            self._setup_row_reduction()
        self.stats = {"residual_evaluations": 0, "jacobian_evaluations": 0, "speciations": 0,
                      "analytic_jacobians": 0, "fd_jacobians": 0, "fd_fallbacks": 0, "fallback_reasons": {},
                      "seconds": {"speciation": 0.0, "sensitivities": 0.0, "projection": 0.0,
                                  "jacobian": 0.0}}

    @property
    def data_norm(self):
        """Norm of the data in the residual's units (residual of a zero model)."""
        w = 1.0 if self.weights_row is None else self.weights_row
        try:
            return float(np.linalg.norm(np.nan_to_num(self.YT * w)) / np.sqrt(self.YT.size))
        except ValueError:
            return None

    # --------------------------------------------------------- row reduction
    def _setup_row_reduction(self):
        """B with ||(I-P) Y diag(w)||_F = ||(I-P) B||_F (module docstring); only where exact."""
        m, nw = self.YT.shape
        why = None
        if self.eps_solver_mode != "unconstrained":
            why = "constrained or penalized absorptivities"
        elif self.alpha_smooth > 0.0 and self.smooth_matrix is not None:
            why = "spectral smoothing couples the wavelengths"
        elif self.per_point:
            why = "per-point weights"
        elif self.mode not in ("legacy", "absolute"):
            why = f"regularization mode {self.mode!r}"
        elif not np.all(np.isfinite(self.YT)):
            why = "non-finite data"
        elif nw <= m:
            why = "no more channels than points"
        if why is not None:
            self.row_reduction = {"active": False, "reason": why}
            return
        Yw = self.YT * self.W[0][None, :]          # per-wavelength weights (constant along points)
        R = np.linalg.qr(Yw.T, mode="r")            # m x m (reduced QR; Q is never formed)
        self._B = np.ascontiguousarray(R.T)
        self.row_reduction = {"active": True, "rows_original": int(m * nw), "rows_reduced": int(m * m),
                              "factor": float(nw / m)}

    # ------------------------------------------------------------------ regime
    def _static_regime(self):
        if self.jacobian == "finite-difference":
            return "finite-difference", "requested"
        if self.alpha_smooth > 0.0 and self.smooth_matrix is not None:
            return "finite-difference", "spectral smoothing couples the wavelengths"
        if self.eps_solver_mode == "soft_bound" or str(self.delta_mode).lower() not in ("off", ""):
            return "finite-difference", "relative lower bound depends on the concentrations"
        if self.mode not in ("legacy", "absolute"):
            return "finite-difference", f"regularization mode {self.mode!r}"
        return "analytic", "implicit sensitivities + variable projection"

    # -------------------------------------------------------------- residuals
    def _fit(self, C_abs):
        t0 = time.perf_counter()
        fit = self._sp._solve_spectral_model(C_abs, self.YT, **self.opts)
        r = self._sp._spectral_profile_residual(fit, self.YT, self.weights_row if self.weights_row is not None
                                                else 1.0, self.mu, self.alpha_smooth, self.smooth_matrix, self.mode)
        self.stats["seconds"]["projection"] += time.perf_counter() - t0
        return fit, np.asarray(r, dtype=float)

    def _reduced_residual(self, C_abs):
        t0 = time.perf_counter()
        C, _ = self._sp._apply_abs_group_map(C_abs, group_map=self.opts["group_map"])
        C = np.asarray(C, dtype=float)
        E = np.linalg.lstsq(C, self._B, rcond=None)[0]
        r = (C @ E - self._B).ravel() / np.sqrt(self.n_data)
        self.stats["seconds"]["projection"] += time.perf_counter() - t0
        return r

    def residual(self, theta):
        if self.cancel_check is not None:
            self.cancel_check()
        theta = np.asarray(theta, dtype=float).ravel()
        t0 = time.perf_counter()
        C_abs, C_full = self.solver.concentraciones(theta)
        C_abs = np.asarray(C_abs, dtype=float)
        self._last = (theta.tobytes(), C_abs, np.asarray(C_full, dtype=float))
        self.stats["seconds"]["speciation"] += time.perf_counter() - t0
        self.stats["speciations"] += 1
        self.stats["residual_evaluations"] += 1
        if self._B is not None:
            return self._reduced_residual(C_abs)
        _, r = self._fit(C_abs)
        return r

    def objective(self, theta):
        """The production objective value (weighted rms, penalties included)."""
        return float(np.linalg.norm(self.residual(theta)))

    # --------------------------------------------------------------- jacobian
    def _fd_jacobian(self, theta, r0=None):
        theta = np.asarray(theta, dtype=float).ravel()
        if r0 is None:
            r0 = self.residual(theta)
        h = _fd_step(theta)
        J = np.empty((r0.size, theta.size))
        for j in range(theta.size):
            e = np.zeros_like(theta)
            e[j] = h[j]
            J[:, j] = (self.residual(theta + e) - self.residual(theta - e)) / (2.0 * h[j])
        self.stats["fd_jacobians"] += 1
        return r0, J

    def _fallback(self, reason):
        self.stats["fd_fallbacks"] += 1
        self.stats["fallback_reasons"][reason] = self.stats["fallback_reasons"].get(reason, 0) + 1

    def residual_jacobian(self, theta):
        """(r, J, info). ``info['jacobian_source']`` is 'analytic' or 'finite-difference'."""
        theta = np.asarray(theta, dtype=float).ravel()
        self.stats["jacobian_evaluations"] += 1
        t0 = time.perf_counter()
        if self.regime != "analytic":
            r, J = self._fd_jacobian(theta)
            self.stats["seconds"]["jacobian"] += time.perf_counter() - t0
            return r, J, {"jacobian_source": "finite-difference", "reason": self.regime_reason}
        try:
            r, J, info = self._analytic(theta)
            self.stats["analytic_jacobians"] += 1
        except SensitivityUnavailable as exc:
            if self.jacobian == "analytic":
                raise
            self._fallback(str(exc).split(" (")[0])
            r, J = self._fd_jacobian(theta)
            info = {"jacobian_source": "finite-difference", "reason": str(exc)}
        self.stats["seconds"]["jacobian"] += time.perf_counter() - t0
        return r, J, info

    def _analytic(self, theta):
        if self.cancel_check is not None:
            self.cancel_check()
        reuse = None
        if self._last is not None and self._last[0] == theta.tobytes():
            reuse = self._last[1:]            # same theta: the residual's own speciation
        ev = evaluate_equilibrium(self.solver, theta, sensitivities=True, check_balances=False,
                                  concentrations=reuse)
        if reuse is None:
            self.stats["speciations"] += 1
        self.stats["residual_evaluations"] += 1
        self.stats["speciations_reused"] = self.stats.get("speciations_reused", 0) + (reuse is not None)
        self.stats["seconds"]["speciation"] += ev.seconds["speciation"]
        self.stats["seconds"]["sensitivities"] += ev.seconds["sensitivities"]
        C_abs = ev.concentrations
        dC_abs = np.moveaxis(ev.absorbing_sensitivities, 2, 0)          # p x m x A
        if self._B is not None:
            t0 = time.perf_counter()
            C, G = self._sp._apply_abs_group_map(C_abs, group_map=self.opts["group_map"])
            C = np.asarray(C, dtype=float)
            R0, _, J0, vinfo = ols_varpro_jacobian(C, dC_abs @ np.asarray(G, dtype=float), self._B, form=self.form)
            self.stats["seconds"]["projection"] += time.perf_counter() - t0
            sq = np.sqrt(self.n_data)
            return (-R0.ravel() / sq, -J0 / sq,
                    {"jacobian_source": "analytic", "condition_equilibrium": ev.condition_number,
                     "path": "ols-qr-reduced", "rank": vinfo["rank"], "rank_deficient": vinfo["rank_deficient"],
                     "spectral_condition": vinfo["condition"], "reliable": bool(vinfo["condition"] < 1e12)})
        fit, r = self._fit(C_abs)
        G = np.asarray(fit["group_map"], dtype=float)
        C = np.asarray(fit["C_eff"], dtype=float)
        dC = dC_abs @ G
        A = np.asarray(fit["E_group"], dtype=float)
        Y = self.YT
        m, nw = Y.shape
        p = theta.size
        sq = np.sqrt(self.n_data)
        scale_a = max(float(np.max(np.abs(A), initial=0.0)), np.finfo(float).tiny)
        info = {"jacobian_source": "analytic", "condition_equilibrium": ev.condition_number}
        soft = self.eps_solver_mode == "soft_penalty"
        unconstrained = self.eps_solver_mode == "unconstrained"
        if soft and self.mu > 0.0 and np.any((A != 0.0) & (np.abs(A) <= KINK_RTOL * scale_a)):
            raise SensitivityUnavailable("absorptivity on the soft-penalty kink")
        negatives = soft and self.mu > 0.0 and bool(np.any(A < 0.0))
        ols_path = (soft and not negatives and not self.per_point and self.mode == "legacy") or (
            soft and self.mu == 0.0 and not self.per_point and self.mode == "legacy") or (
            unconstrained and not self.per_point)
        if ols_path:
            R0, _, J0, vinfo = ols_varpro_jacobian(C, dC, Y, form=self.form)
            w = self.W[0]                                                  # constant along points
            J = -(J0.reshape(m, nw, p) * w[None, :, None]).reshape(m * nw, p) / sq
            if unconstrained and r.size > J.shape[0]:
                # absolute convention: the negativity-penalty rows exist but are identically 0
                J = np.vstack((J, np.zeros((r.size - J.shape[0], p))))
            info.update(path="ols", rank=vinfo["rank"], rank_deficient=vinfo["rank_deficient"],
                        spectral_condition=vinfo["condition"],
                        # beyond ~1e12 (equilibrated) the float64 projected derivative is not
                        # determined (docs/ANALYTICAL_JACOBIAN_VALIDATION.md, 50-digit checks)
                        reliable=bool(vinfo["condition"] < 1e12))
            if r.size != J.shape[0]:
                raise SensitivityUnavailable("residual layout mismatch")
            return r, J, info
        # wavelength by wavelength, inner active set fixed
        data = np.empty((m, nw, p))
        pen = np.zeros((A.shape[0], nw, p))
        absolute = self.mode == "absolute"
        for k in range(nw):
            wk = self.W[:, k]
            a = A[:, k]
            if absolute or self.per_point:
                iw = wk
            else:
                iw = np.ones(m)
            if unconstrained:
                mu_k, pmask, fmask = 0.0, None, None
            elif soft:
                if absolute:
                    mu_k = self.mu
                elif self.per_point:
                    nz = wk > 0
                    mu_k = self.mu * float(np.mean(wk[nz] ** 2)) if np.any(nz) else 0.0
                else:
                    mu_k = self.mu
                pmask = (a < 0.0) if mu_k > 0 else np.zeros(a.size, bool)
                fmask = None
            else:                                                          # nnls_hard
                mu_k, pmask, fmask = 0.0, None, a > 0.0
            dmodel, da = column_profile_jacobian(C, dC, Y[:, k], a, inner_weights=iw, mu_inner=mu_k,
                                                 penalty_mask=pmask, free_mask=fmask, form=self.form)
            data[:, k, :] = wk[:, None] * dmodel
            if absolute and soft and self.mu > 0:
                pen[:, k, :] = np.sqrt(self.mu) * (a < 0.0)[:, None] * da
        J = data.reshape(m * nw, p)
        if absolute:          # production appends sqrt(mu) min(A, 0) in absolute mode (zero for NNLS)
            J = np.vstack((J, pen.reshape(-1, p)))
        J = J / sq
        if J.shape[0] != r.size:
            raise SensitivityUnavailable("residual layout mismatch")
        info.update(path="active-set")
        return r, J, info
