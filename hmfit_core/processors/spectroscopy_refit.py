# SPDX-License-Identifier: GPL-3.0-or-later
"""Full-refit bootstrap refit of a Spectroscopy fit, as a picklable callable.

``SpectroscopyRefit(context)(data_star, theta0, max_iter, tol)`` refits the constants to one
bootstrap data set with the estimator and optimizer of the original fit (same residual,
weights, absorptivity solver, regularization, bounds and fixed constants). It holds plain data
only, so it can be sent to worker processes (hmfit_core.compute). Formerly
``SpectroscopyTab._refit_from_data``; the logic is unchanged.
"""
from __future__ import annotations

import numpy as np


def _parse_float(text, default):
    try:
        return float(str(text).strip())
    except Exception:
        return float(default)


class SpectroscopyRefit:
    """Refit function of a spectroscopy errors context (callables in the context are dropped)."""

    def __init__(self, context):
        self.context = {k: v for k, v in dict(context or {}).items() if not callable(v)}

    def __call__(self, data_star, theta0, max_iter=None, tol=None):
        """``max_iter``/``tol``: None = the optimizer's validated defaults (TRF: TRF_DEFAULTS;
        minimize-based optimizers: 30 iterations, 1e-8); see REFIT_LIMITS_SEMANTICS. The
        effective settings and the acceptance checks are recorded in ``info``."""
        from hmfit_core.optimization.local import minimize_refit_options, trf_refit_options

        optimizer = str(self.context.get("optimizer") or "powell")
        try:
            if optimizer == "trf":
                o, src = trf_refit_options(max_iter, tol)
                settings = dict(o, optimizer="trf", source=src)
            else:
                mi, tl, src = minimize_refit_options(max_iter, tol)
                settings = {"optimizer": optimizer, "maxiter": mi, "tol": tl, "source": src}
        except ValueError as exc:
            return np.asarray(theta0, dtype=float), False, {"error": str(exc), "failure_reason": "invalid_settings"}
        theta, ok, info = self._refit(data_star, theta0, max_iter, tol)
        info = dict(info or {})
        info["refit_settings"] = settings
        return theta, ok, info

    def _refit(self, data_star, theta0, max_iter, tol):
        from hmfit_core.api import FitCancelled
        from hmfit_core.utils.errors import BootstrapCancelled

        class RefitFailure(Exception):
            def __init__(self, reason, message):
                super().__init__(message)
                self.reason = reason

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

            from scipy import optimize
            from scipy.optimize import differential_evolution, dual_annealing, basinhopping

            from hmfit_core.processors.spectroscopy_processor import (
                _build_bounds_list,
                _build_smoothness_laplacian,
                _solve_spectral_model,
                _spectral_profile_objective,
            )
            from hmfit_core.solvers import NewtonRaphson, LevenbergMarquardt
            from hmfit_core.utils.solver_param_transform import (
                SolverParamTransformWrapper,
                coerce_param_transform,
            )

            Y_star = np.asarray(data_star, dtype=float)
            efa = ctx.get("efa_context")
            if efa:
                # simulated *experimental* spectra: the SVD reconstruction (same rank) and the
                # baseline are repeated on every replicate, then the constants are refitted
                from hmfit_core.utils.svd_reconstruction import SpectralPreprocessing
                Y_star = SpectralPreprocessing.from_dict(efa["preprocessing"])(Y_star.T).T
            c_t_raw = ctx.get("C_T")
            C_T = np.asarray(c_t_raw if c_t_raw is not None else [], dtype=float)
            modelo_raw = ctx.get("modelo_solver")
            modelo = np.asarray(modelo_raw if modelo_raw is not None else [], dtype=float)
            nas_raw = ctx.get("non_abs_species")
            nas = list(nas_raw) if nas_raw is not None else []
            group_map_raw = ctx.get("abs_group_map")
            group_map = None
            if group_map_raw is not None:
                group_map_arr = np.asarray(group_map_raw, dtype=float)
                if group_map_arr.size > 0:
                    group_map = group_map_arr
            algorithm = str(ctx.get("algorithm") or "Newton-Raphson")
            model_settings = str(ctx.get("model_settings") or "Free")
            solver_model_settings = str(ctx.get("solver_model_settings") or model_settings)
            solver_param_transform = coerce_param_transform(
                ctx.get("solver_param_transform"),
                expected_rows=max(abs(int(modelo.shape[1] - modelo.shape[0])), 0) if modelo.ndim == 2 else None,
            )
            optimizer = str(ctx.get("optimizer") or "powell")
            from hmfit_core.optimization.local import minimize_refit_options, trf_refit_options
            if optimizer == "trf":
                trf_opts, settings_source = trf_refit_options(max_iter, tol)
                refit_settings = dict(trf_opts, optimizer="trf", source=settings_source)
            else:
                max_iter, tol, settings_source = minimize_refit_options(max_iter, tol)
                refit_settings = {"optimizer": optimizer, "maxiter": max_iter, "tol": tol, "source": settings_source}
            eps_solver_mode = str(ctx.get("eps_solver_mode") or "soft_penalty").strip().lower()
            eps_mu = _parse_float(ctx.get("mu", 1e-2), 1e-2)
            delta_mode = str(ctx.get("delta_mode") or "off").strip().lower()
            delta_rel = _parse_float(ctx.get("delta_rel", 0.01), 0.01)
            alpha_smooth = _parse_float(ctx.get("alpha_smooth", 0.0), 0.0)
            bounds_raw = ctx.get("bounds")
            bounds_raw = list(bounds_raw) if bounds_raw is not None else []
            weights_raw = ctx.get("weights")
            if weights_raw is None:
                weights_row = np.ones((1, Y_star.shape[0]), dtype=float)
            else:
                weights = np.asarray(weights_raw, dtype=float)
                if weights.size == 0:
                    weights_row = np.ones((1, Y_star.shape[0]), dtype=float)
                elif weights.shape == (Y_star.shape[0],):
                    weights_row = weights.reshape(1, -1)
                elif weights.shape == Y_star.T.shape:
                    weights_row = weights
                else:
                    raise ValueError("Weights shape does not match the spectra being refitted.")
            weights_row = np.nan_to_num(np.abs(weights_row), nan=1.0, posinf=1.0, neginf=1.0)
            smooth_matrix = None
            reg_block = ctx.get("regularization")
            if isinstance(reg_block, dict) and reg_block.get("solver_mode"):
                # full refit with the estimator of the original fit (P1.6)
                from hmfit_core.utils.regularization import rebuild as _rebuild_regularization
                _mode, eps_mu, alpha_smooth, smooth_matrix = _rebuild_regularization(
                    reg_block, int(Y_star.shape[0]))
                ctx = dict(ctx, weight_regularization_mode=_mode)
            elif alpha_smooth > 0.0 and Y_star.shape[0] >= 3:
                smooth_matrix = _build_smoothness_laplacian(int(Y_star.shape[0]))

            if algorithm == "Newton-Raphson":
                base_solver = NewtonRaphson(C_T, modelo, nas, solver_model_settings)
            elif algorithm == "Levenberg-Marquardt":
                base_solver = LevenbergMarquardt(C_T, modelo, nas, solver_model_settings)
            else:
                return np.asarray(theta0, dtype=float), False, {"error": f"Unknown algorithm: {algorithm}"}
            res = (
                SolverParamTransformWrapper(base_solver, solver_param_transform)
                if solver_param_transform is not None
                else base_solver
            )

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

            def f_m(theta_free: np.ndarray):
                k_curr_full = pack(theta_free)
                if not np.all(np.isfinite(k_curr_full)):
                    raise RefitFailure("nonfinite_result", "Non-finite parameters")
                try:
                    C = np.asarray(res.concentraciones(k_curr_full)[0], dtype=float)
                except (BootstrapCancelled, FitCancelled):
                    raise
                except Exception as exc:
                    raise RefitFailure("chemical_solver_failed", str(exc)) from exc
                if not np.all(np.isfinite(C)) or np.any(C < -1e-12):
                    raise RefitFailure("chemical_solver_failed", "Invalid concentrations")
                try:
                    fit = _solve_spectral_model(
                        C,
                        Y_star.T,
                        group_map=group_map,
                        eps_solver_mode=eps_solver_mode,
                        mu=float(eps_mu),
                        delta_mode=delta_mode,
                        delta_rel=float(delta_rel),
                        alpha_smooth=float(alpha_smooth),
                        smooth_matrix=smooth_matrix,
                        max_iters=300,
                        weights_row=weights_row,
                        weight_regularization_mode=ctx.get("weight_regularization_mode", "legacy"),
                    )
                    rms = _spectral_profile_objective(
                        fit, Y_star.T, weights_row, eps_mu, alpha_smooth, smooth_matrix,
                        ctx.get("weight_regularization_mode", "legacy"),
                    )
                except (BootstrapCancelled, FitCancelled):
                    raise
                except Exception as exc:
                    raise RefitFailure("linear_solver_failed", str(exc)) from exc
                if not np.isfinite(rms):
                    raise RefitFailure("nonfinite_result", "Non-finite objective")
                return rms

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
                    return bool(getattr(res, "success", False) and np.all(np.isfinite(x)))

                opt_res = None
                opt_err = None
                opt_method = optimizer
                try:
                    if optimizer == "trf":
                        # same residual, Jacobian and TRF settings as the main fit
                        from hmfit_core.optimization.local import trf_fit
                        from hmfit_core.processors.spectroscopy_processor import spectro_residual_model
                        _model = spectro_residual_model(
                            solver=res, y_transposed=Y_star.T, weights_row=weights_row,
                            eps_solver_mode=eps_solver_mode, eps_mu=float(eps_mu), delta_mode=delta_mode,
                            delta_rel=float(delta_rel), alpha_smooth=float(alpha_smooth),
                            smooth_matrix=smooth_matrix, abs_group_map=group_map,
                            weight_regularization_mode=ctx.get("weight_regularization_mode", "legacy"),
                            row_reduction="auto")
                        _bounds_full = [(float(p0_full[i]), float(p0_full[i])) if fixed_mask[i] else bnds[i]
                                        for i in range(p0_full.size)]
                        _r = trf_fit(_model, p0_full, _bounds_full, **trf_opts)
                        from types import SimpleNamespace
                        opt_res = SimpleNamespace(x=np.asarray(_r.x, dtype=float)[free_idx], success=_r.success,
                                                  nit=_r.njev, message=_r.message)
                    else:
                        opt_res = _run_optimizer(optimizer)
                except (RefitFailure, BootstrapCancelled, FitCancelled):
                    raise
                except Exception as exc:
                    opt_err = str(exc)

                # No substitute optimizer: a replicate the requested method cannot refit is a
                # failed replicate (counted and reported), never a silent Nelder-Mead refit.
                if not _valid_opt_res(opt_res):
                    _x_last = None
                    try:
                        _xl = np.asarray(getattr(opt_res, "x", None), dtype=float).ravel()
                        if _xl.size == free_idx.size and np.all(np.isfinite(_xl)):
                            _x_last = pack(_xl)
                    except Exception:
                        _x_last = None
                    return np.asarray(theta0, dtype=float), False, {
                        "error": opt_err or "Optimization failed or did not converge.",
                        "failure_reason": "optimization_failed",
                        "failure_detail": ("optimizer_exception" if opt_err else "optimizer_not_converged"),
                        "optimizer": optimizer,
                        "optimizer_requested": optimizer, "optimizer_used": optimizer,
                        "optimizer_success": False,
                        "theta_at_failure": None if _x_last is None else np.asarray(_x_last, float).tolist(),
                        "fallback_used": False,
                    }

                theta_star = pack(opt_res.x)
                success = bool(getattr(opt_res, "success", True))
                n_iter = int(getattr(opt_res, "nit", 0) or 0)

            theta_star = np.asarray(theta_star, dtype=float).ravel()
            if not np.all(np.isfinite(theta_star)):
                raise RefitFailure("nonfinite_result", "Non-finite fitted parameters")
            for value, (lower, upper) in zip(theta_star, bnds):
                if (lower is not None and value < lower - 1e-10) or (upper is not None and value > upper + 1e-10):
                    raise RefitFailure("bounds_violated", "Fitted parameter outside bounds")
            final_rms = f_m(theta_star[free_idx] if free_idx.size else np.array([]))
            checks = _final_checks(res, theta_star, Y_star, weights_row, group_map, eps_solver_mode, eps_mu,
                                   delta_mode, delta_rel, alpha_smooth, smooth_matrix,
                                   ctx.get("weight_regularization_mode", "legacy"))
            checks["optimizer"] = "passed" if success else "failed"
            checks["objective_finite"] = "passed" if np.isfinite(final_rms) else "failed"
            failed = [k for k, v in checks.items() if isinstance(v, str) and v == "failed"]
            ok = not failed
            info = {
                "n_iter": n_iter,
                "final_rms": final_rms,
                "success": success,
                "optimizer_success": success,
                "optimizer_requested": optimizer,
                "optimizer_used": opt_method if free_idx.size else None,
                "fallback_used": bool(free_idx.size and opt_method != optimizer),
                "acceptance_checks": checks,
            }
            if not ok:
                order = ("optimizer", "speciation", "mass_balance", "physical_concentrations", "inner_solver",
                         "objective_finite")
                first = next(k for k in order if k in failed)
                info.update(failure_reason={"optimizer": "optimization_failed", "speciation": "chemical_solver_failed",
                                            "mass_balance": "mass_balance_failed",
                                            "physical_concentrations": "chemical_solver_failed",
                                            "inner_solver": "inner_solver_not_converged",
                                            "objective_finite": "nonfinite_result"}[first],
                            failure_detail=", ".join(failed), theta_at_failure=theta_star.tolist())
            return theta_star, ok, info
        except (BootstrapCancelled, FitCancelled):
            raise
        except RefitFailure as exc:
            return np.asarray(theta0, dtype=float), False, {"error": str(exc), "failure_reason": exc.reason}
        except Exception as exc:
            return np.asarray(theta0, dtype=float), False, {"error": str(exc), "failure_reason": "refit_error"}


def _final_checks(res, theta, Y_star, weights_row, group_map, eps_solver_mode, eps_mu, delta_mode, delta_rel,
                  alpha_smooth, smooth_matrix, weight_regularization_mode):
    """Acceptance checks of a refitted replicate at its final constants.

    Each entry is "passed", "failed" or "not_assessed" (with a reason). Speciation and the
    independent mass-balance recomputation use the main fit's tolerance (BALANCE_RTOL). The
    inner (absorptivity) solution is checked with spectral_inner_optimality, the same test
    as the main fit: first-order / feasibility violations fail the replicate (a numerical
    failure); a rank-deficient or ill-conditioned design is *not assessed* (identifiability,
    not a numerical failure) and does not discard it.
    """
    from hmfit_core.processors.spectroscopy_processor import _solve_spectral_model, spectral_inner_optimality
    from hmfit_core.solvers.speciation_core import balance_report
    from hmfit_core.utils.scientific_status import BALANCE_RTOL, solver_balance_inputs

    out = {}
    try:
        C, Co = res.concentraciones(np.asarray(theta, dtype=float))
        C = np.asarray(C, dtype=float)
        out["speciation"] = "passed"
    except Exception as exc:                 # noqa: BLE001 - recorded as a failed check
        out.update(speciation="failed", speciation_error=str(exc))
        return out
    model, totals = solver_balance_inputs(getattr(res, "solver", res))
    if model is not None and totals is not None and Co is not None:
        rep = balance_report(model, totals, np.asarray(Co, dtype=float), rtol=BALANCE_RTOL)
        out["mass_balance"] = "passed" if rep["max_rel_error"] <= BALANCE_RTOL * (1.0 + 1e-6) else "failed"
        out["mass_balance_max_rel_error"] = rep["max_rel_error"]
        out["physical_concentrations"] = ("passed" if rep["n_negative_points"] == 0 and rep["n_nonfinite_points"] == 0
                                          else "failed")
    else:
        out["mass_balance"] = out["physical_concentrations"] = "not_assessed"
        out["mass_balance_reason"] = "solver does not expose its model and totals"
    try:
        fit = _solve_spectral_model(C, Y_star.T, group_map=group_map, eps_solver_mode=eps_solver_mode, mu=float(eps_mu),
                                    delta_mode=delta_mode, delta_rel=float(delta_rel),
                                    alpha_smooth=float(alpha_smooth), smooth_matrix=smooth_matrix, max_iters=300,
                                    weights_row=weights_row, weight_regularization_mode=weight_regularization_mode)
        rep = spectral_inner_optimality(fit["C_eff"], Y_star.T, fit["E_group"], eps_solver_mode=eps_solver_mode,
                                        weight_regularization_mode=weight_regularization_mode, mu=eps_mu,
                                        alpha_smooth=alpha_smooth, smooth_matrix=smooth_matrix,
                                        lower_bound=fit["lower_bound"], delta_mode=delta_mode,
                                        weights_row=weights_row)
        status = rep.get("status")
        out["inner_solver"] = {"verified": "passed", "not_converged": "failed"}.get(status, "not_assessed")
        out["inner_solver_reason"] = rep.get("reason")
    except Exception as exc:                 # noqa: BLE001
        out.update(inner_solver="failed", inner_solver_reason=str(exc))
    return out
