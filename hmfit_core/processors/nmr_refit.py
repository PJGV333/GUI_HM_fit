# SPDX-License-Identifier: GPL-3.0-or-later
"""Full-refit bootstrap refit of an NMR binding fit (unit weights), as a picklable callable.

``NMRRefit(context)(data_star, theta0, max_iter, tol)`` refits the constants to one bootstrap
data set with the optimizer of the original fit. Formerly ``NMRTab._refit_from_data``; the
estimator is unchanged. Limits: ``max_iter``/``tol`` None = the optimizer's validated
defaults (TRF: TRF_DEFAULTS; minimize-based: 30 iterations, 1e-8); see
hmfit_core.optimization.local.REFIT_LIMITS_SEMANTICS. The effective settings and the
acceptance checks (optimizer, speciation, mass balance, finite objective) are recorded.
"""
from __future__ import annotations

import numpy as np


class NMRRefit:
    """Refit function of an NMR errors context (callables in the context are dropped)."""

    def __init__(self, context):
        self.context = {k: v for k, v in dict(context or {}).items() if not callable(v)}

    def __call__(self, data_star, theta0, max_iter=None, tol=None):
        from hmfit_core.optimization.local import minimize_refit_options, trf_refit_options

        optimizer = str(self.context.get("optimizer") or "powell")
        try:
            if optimizer == "trf":
                trf_opts, src = trf_refit_options(max_iter, tol)
                settings = dict(trf_opts, optimizer="trf", source=src)
            else:
                trf_opts = None
                max_iter, tol, src = minimize_refit_options(max_iter, tol)
                settings = {"optimizer": optimizer, "maxiter": max_iter, "tol": tol, "source": src}
        except ValueError as exc:
            return np.asarray(theta0, dtype=float), False, {"error": str(exc), "failure_reason": "invalid_settings"}
        theta, ok, info = self._refit(data_star, theta0, max_iter, tol, trf_opts)
        info = dict(info or {})
        info["refit_settings"] = settings
        return theta, ok, info

    def _refit(self, data_star, theta0, max_iter, tol, trf_opts):
        try:
            ctx = self.context
            if not ctx:
                return np.asarray(theta0, dtype=float), False, {"error": "Missing fit context."}
            if str(ctx.get("optimizer") or "").strip().lower() == "explicit_lm":
                return np.asarray(theta0, dtype=float), False, {
                    "error": "explicit_lm is retired; select an optimizer such as powell explicitly.",
                    "failure_reason": "unsupported_optimizer",
                    "optimizer_requested": "explicit_lm", "optimizer_used": None,
                    "fallback_used": False,
                }
            if ctx.get("weights_mode") != "unit":
                return np.asarray(theta0, dtype=float), False, {
                    "error": "IRLS or unknown-weight NMR full refit is unavailable: this refit does not repeat IRLS.",
                    "failure_reason": "unsupported_weights",
                }

            from scipy import optimize
            from scipy.optimize import differential_evolution, dual_annealing, basinhopping

            from hmfit_core.processors.nmr_processor import project_coeffs_block_onp_frac
            from hmfit_core.processors.spectroscopy_processor import _build_bounds_list
            from hmfit_core.solvers import NewtonRaphson, LevenbergMarquardt

            dq_star = np.asarray(data_star, dtype=float)
            dq_obs_raw = ctx.get("dq")
            dq_obs = np.asarray(dq_obs_raw if dq_obs_raw is not None else [], dtype=float)
            c_t_raw = ctx.get("C_T")
            C_T = np.asarray(c_t_raw if c_t_raw is not None else [], dtype=float)
            modelo_raw = ctx.get("modelo_solver")
            modelo = np.asarray(modelo_raw if modelo_raw is not None else [], dtype=float)
            nas_raw = ctx.get("non_abs_species")
            nas = list(nas_raw) if nas_raw is not None else []
            algorithm = str(ctx.get("algorithm") or "Newton-Raphson")
            model_settings = str(ctx.get("model_settings") or "Free")
            optimizer = str(ctx.get("optimizer") or "powell")
            bounds_raw = ctx.get("bounds")
            bounds_raw = list(bounds_raw) if bounds_raw is not None else []
            column_names_raw = ctx.get("column_names")
            column_names = list(column_names_raw) if column_names_raw is not None else []
            signal_names_raw = ctx.get("signal_names")
            signal_names = list(signal_names_raw) if signal_names_raw is not None else []
            stoich_raw = ctx.get("stoichiometry_map")
            stoichiometry = None
            if stoich_raw is not None:
                try:
                    stoichiometry = np.asarray(stoich_raw, dtype=float)
                except (TypeError, ValueError):
                    stoichiometry = None
            if stoichiometry is None or stoichiometry.ndim != 2 or stoichiometry.size == 0:
                # never refit with a guessed parent: the fit's explicit map is required
                return np.asarray(theta0, dtype=float), False, {
                    "error": "The fit context has no explicit per-signal stoichiometry map; "
                             "reassign the NMR signals and run the fit again.",
                    "failure_reason": "missing_signal_assignment"}

            if algorithm == "Newton-Raphson":
                res = NewtonRaphson(C_T, modelo, nas, model_settings)
            elif algorithm == "Levenberg-Marquardt":
                res = LevenbergMarquardt(C_T, modelo, nas, model_settings)
            else:
                return np.asarray(theta0, dtype=float), False, {"error": f"Unknown algorithm: {algorithm}"}

            D_cols = ctx.get("D_cols")
            if D_cols is None or len(np.asarray(D_cols).shape) == 0:
                # unused by the projector with an explicit map; marks the finite points only
                n_sig = int(stoichiometry.shape[1])
                finite_rows = np.isfinite(C_T).all(axis=1) if C_T.ndim == 2 else np.zeros(0, bool)
                D_cols = np.where(finite_rows[:, None], 1.0, np.nan) * np.ones((1, n_sig))
            D_cols = np.asarray(D_cols, dtype=float)

            mask = ctx.get("mask")
            if mask is None:
                base = dq_obs if dq_obs.size else dq_star
                # Match the fit: the projector filters each actual denominator
                # (C @ S_j when stoichiometry is supplied).
                mask = np.isfinite(base) & np.isfinite(D_cols)
            mask = np.asarray(mask, dtype=bool)

            theta0 = np.asarray(theta0, dtype=float).ravel()
            p0_full = theta0.copy()
            fixed_mask_raw = ctx.get("fixed_mask")
            fixed_mask = np.zeros(p0_full.size, dtype=bool)
            if fixed_mask_raw is not None:
                _fm = np.asarray(fixed_mask_raw, dtype=bool).ravel()
                if _fm.size == p0_full.size:  # empty/mismatched mask == nothing fixed
                    fixed_mask = _fm.copy()
            bnds = _build_bounds_list(bounds_raw)
            if len(bnds) < p0_full.size:
                bnds.extend([(-np.inf, np.inf)] * (p0_full.size - len(bnds)))
            if len(bnds) > p0_full.size:
                bnds = bnds[: p0_full.size]
            for i, (lb, ub) in enumerate(bnds):
                if np.isfinite(lb) and np.isfinite(ub) and lb == ub:
                    fixed_mask[i] = True
            free_idx = np.where(~fixed_mask)[0]

            def pack(theta_free: np.ndarray) -> np.ndarray:
                k_full = p0_full.copy()
                if free_idx.size:
                    k_full[free_idx] = np.asarray(theta_free, dtype=float).ravel()
                return k_full

            def f_m(theta_free: np.ndarray) -> float:
                try:
                    k_curr_full = pack(theta_free)
                    C = res.concentraciones(k_curr_full)[0]
                    dq_cal = project_coeffs_block_onp_frac(
                        dq_star, C, D_cols, mask, stoichiometry=stoichiometry, rcond=1e-10, ridge=1e-8
                    )
                    diff = dq_star - dq_cal
                    valid_residuals = mask & np.isfinite(dq_cal)
                    r = diff[valid_residuals].ravel()
                    if (r.size <= np.asarray(theta_free).ravel().size) or (not np.isfinite(r).all()):
                        return 1e9
                    return float(np.sqrt(np.mean(r * r)))
                except Exception:
                    return 1e9

            def _trf_refit(start_free):
                # same residual, Jacobian and TRF settings as the main fit (unit weights)
                from hmfit_core.processors.nmr_processor import _nmr_trf
                return _nmr_trf(solver=res, dq=dq_star, d_cols=D_cols, mask=mask, stoich_mat=stoichiometry,
                                weights_per_signal=np.ones(dq_star.shape[1]), p0_full=p0_full,
                                free_idx=free_idx, bounds_free=[bnds[i] for i in free_idx],
                                start_free=start_free, trf_options=trf_opts)

            n_iter = 0
            success = True
            if free_idx.size == 0:
                theta_star = p0_full.copy()
            else:
                k_free0 = p0_full[free_idx]
                bounds_free = [bnds[i] for i in free_idx]
                def _bounds_finite(bounds_list: list[tuple[float | None, float | None]]) -> bool:
                    for lb, ub in bounds_list:
                        if lb is None or ub is None:
                            return False
                        if not np.isfinite(lb) or not np.isfinite(ub):
                            return False
                    return True

                def _run_optimizer(method_name: str):
                    options = {"maxiter": int(max_iter)}
                    if tol is not None:
                        options.update(
                            {
                                "xtol": float(tol),
                                "ftol": float(tol),
                                "gtol": float(tol),
                                "xatol": float(tol),
                                "fatol": float(tol),
                            }
                        )
                    if method_name == "differential_evolution":
                        return differential_evolution(
                            f_m,
                            bounds_free,
                            x0=k_free0,
                            strategy="best1bin",
                            maxiter=int(max_iter),
                            popsize=15,
                            tol=float(tol),
                            mutation=(0.5, 1),
                            recombination=0.7,
                            init="latinhypercube",
                        )
                    if method_name == "dual_annealing":
                        if not _bounds_finite(bounds_free):
                            raise ValueError("Dual annealing requires all bounds to be finite.")
                        return dual_annealing(f_m, bounds_free, maxiter=int(max_iter))
                    if method_name == "basinhopping":
                        minimizer_kwargs = {"method": "L-BFGS-B", "bounds": bounds_free, "options": options}
                        return basinhopping(
                            f_m, k_free0, niter=int(max_iter), minimizer_kwargs=minimizer_kwargs
                        )
                    if method_name == "global_local":
                        if not _bounds_finite(bounds_free):
                            raise ValueError("Global-local optimization requires all bounds to be finite.")
                        global_res = differential_evolution(
                            f_m,
                            bounds_free,
                            x0=k_free0,
                            strategy="best1bin",
                            maxiter=int(max_iter),
                            popsize=15,
                            tol=float(tol),
                            mutation=(0.5, 1),
                            recombination=0.7,
                            init="latinhypercube",
                        )
                        return optimize.minimize(
                            f_m, global_res.x, method="L-BFGS-B", bounds=bounds_free, options=options
                        )
                    return optimize.minimize(
                        f_m, k_free0, method=method_name, bounds=bounds_free, options=options
                    )

                def _valid_opt_res(res) -> bool:
                    if res is None:
                        return False
                    x = getattr(res, "x", None)
                    if x is None:
                        return False
                    x = np.asarray(x, dtype=float).ravel()
                    if x.size != free_idx.size:
                        return False
                    return bool(np.all(np.isfinite(x)))

                opt_res = None
                opt_err = None
                opt_method = optimizer
                try:
                    if optimizer == "trf":
                        opt_res = _trf_refit(k_free0)
                    else:
                        opt_res = _run_optimizer(optimizer)
                except Exception as exc:
                    opt_err = str(exc)

                # No substitute optimizer: a replicate the requested method cannot refit is a
                # failed replicate (counted and reported), never a silent Nelder-Mead refit.
                if not _valid_opt_res(opt_res):
                    return np.asarray(theta0, dtype=float), False, {
                        "error": opt_err or "Optimization failed.",
                        "failure_reason": "optimization_failed",
                        "failure_detail": "optimizer_exception" if opt_err else "optimizer_invalid_result",
                        "optimizer": optimizer,
                        "optimizer_requested": optimizer, "optimizer_used": optimizer,
                        "optimizer_success": False,
                        "fallback_used": False,
                    }

                theta_star = pack(opt_res.x)
                success = bool(getattr(opt_res, "success", True))
                n_iter = int(getattr(opt_res, "nit", 0) or 0)

            final_rms = f_m(theta_star[free_idx] if free_idx.size else np.array([]))
            theta_star = np.asarray(theta_star, dtype=float).ravel()
            finite = bool(np.isfinite(final_rms) and np.all(np.isfinite(theta_star)))
            # Same acceptance rule as Spectroscopy and acid-base: a replicate whose refit
            # did not converge is recorded and discarded, never kept or replaced.
            ok = bool(finite and success)
            info = {
                "n_iter": n_iter,
                "final_rms": final_rms,
                "success": success,
                "optimizer_success": success,
                "optimizer_requested": optimizer,
                "optimizer_used": opt_method if free_idx.size else None,
                "fallback_used": bool(free_idx.size and opt_method != optimizer),
            }
            checks = {"optimizer": "passed" if success else "failed",
                      "objective_finite": "passed" if finite else "failed",
                      # the shifts are an exact linear projection (no iterative inner solver)
                      "inner_solver": "not_applicable"}
            if finite:
                checks.update(_speciation_checks(res, theta_star))
            info["acceptance_checks"] = checks
            if not finite:
                info["failure_reason"] = "nonfinite_result"
            elif not success:
                info.update(failure_reason="optimization_failed", failure_detail="optimizer_not_converged",
                            theta_at_failure=theta_star.tolist())
            elif "failed" in (checks.get("speciation"), checks.get("mass_balance"),
                              checks.get("physical_concentrations")):
                ok = False
                info.update(failure_reason=("chemical_solver_failed" if checks.get("speciation") == "failed"
                                            else "mass_balance_failed"),
                            theta_at_failure=theta_star.tolist())
            return theta_star, ok, info
        except Exception as exc:
            return np.asarray(theta0, dtype=float), False, {"error": str(exc), "failure_reason": "refit_error"}


def _speciation_checks(res, theta):
    """Speciation and independent mass-balance recomputation at the final constants."""
    from hmfit_core.solvers.speciation_core import balance_report
    from hmfit_core.utils.scientific_status import BALANCE_RTOL, solver_balance_inputs

    out = {}
    try:
        _C, Co = res.concentraciones(np.asarray(theta, dtype=float))
        out["speciation"] = "passed"
    except Exception as exc:                 # noqa: BLE001 - recorded as a failed check
        return {"speciation": "failed", "speciation_error": str(exc)}
    model, totals = solver_balance_inputs(res)
    if model is None or totals is None or Co is None:
        out.update(mass_balance="not_assessed", physical_concentrations="not_assessed")
        return out
    rep = balance_report(model, totals, np.asarray(Co, dtype=float), rtol=BALANCE_RTOL)
    out["mass_balance"] = "passed" if rep["max_rel_error"] <= BALANCE_RTOL * (1.0 + 1e-6) else "failed"
    out["mass_balance_max_rel_error"] = rep["max_rel_error"]
    out["physical_concentrations"] = ("passed" if rep["n_negative_points"] == 0 and rep["n_nonfinite_points"] == 0
                                      else "failed")
    return out
