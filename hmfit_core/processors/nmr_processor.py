# SPDX-License-Identifier: GPL-3.0-or-later
"""
NMR Processor Module
--------------------
Handles the loading, processing, and fitting of NMR titration data.
This version includes a multi-start optimization strategy to improve
robustness when fitting NMR binding constants. The core algorithm
remains identical to the original HypNMR-inspired implementation
but wraps the optimizer in a loop over randomly perturbed initial
guesses. When multiple runs are specified via ``multi_start_runs``,
the optimizer is executed that many times and the best solution is
retained.

This file is auto-generated for testing purposes within the local
environment. It replicates the functionality of the original
``hmfit_core/processors/nmr_processor.py`` from the GUI_HM_fit
project, with minor additions to expose the multi-start feature.
"""
from __future__ import annotations

import io
import base64
import sys
import os
import time
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from scipy import optimize
from scipy.optimize import differential_evolution, dual_annealing, basinhopping
import logging

logger = logging.getLogger(__name__)

from ..solvers import NewtonRaphson, LevenbergMarquardt  # type: ignore
from ..utils.errors import compute_errors_nmr_varpro  # type: ignore
from ..utils.scientific_status import build_scientific_status, solver_balance_inputs, status_text
from ..optimization.validation import validation_text
from ..optimization.multistart_seeds import (
    data_scale,
    multistart_record,
    record_selection,
    resolve_multistart_seeds,
    select_run,
)
from ..optimization.multistart_seeds import valid_run as _ms_valid

from .spectroscopy_processor import (
    format_results_table,
    _build_bounds_list,
    _aliases_from_names,
    _alias_re,
    generate_figure_base64,
    generate_figure2_base64,
)
from ..utils.noncoop_utils import noncoop_derived_from_logK1  # type: ignore

# --- Progress callback (optional) ---
_progress_callback = None
_loop = None
_cancel_callback = None


def set_progress_callback(callback, loop=None):
    """Register callback to emit progress messages."""
    global _progress_callback, _loop, _cancel_callback
    _progress_callback = callback
    _loop = loop
    _cancel_callback = getattr(callback, "_hmfit_cancel", None)


def _cancel_requested() -> bool:
    if _cancel_callback is None:
        return False
    try:
        return bool(_cancel_callback())
    except Exception:
        return False


def _raise_if_cancelled() -> None:
    if not _cancel_requested():
        return
    try:
        from hmfit_core.api import FitCancelled
    except Exception:
        raise RuntimeError("Fit cancelled.")
    raise FitCancelled("Fit cancelled.")


def log_progress(message: str):
    """Send progress message if a callback is registered."""
    _raise_if_cancelled()
    if _progress_callback:
        if _loop:
            _loop.call_soon_threadsafe(_progress_callback, message)
        else:
            _progress_callback(message)


def _is_fit_cancelled(exc: BaseException) -> bool:
    return exc.__class__.__name__ == "FitCancelled"


def pinv_cs(A, rcond=1e-12):
    """Compute the Moore-Penrose pseudo-inverse of a matrix, handling complex numbers."""
    A = np.asarray(A)
    if not np.iscomplexobj(A):
        return np.linalg.pinv(A, rcond=rcond)
    m, n = A.shape
    Ar = np.block([[A.real, -A.imag], [A.imag, A.real]])
    Pr = np.linalg.pinv(Ar, rcond=rcond)
    X = Pr[:n, :m]
    Y = Pr[n: 2 * n, :m]
    return X + 1j * Y


def build_D_cols(CT, conc_colnames, signal_colnames, default_idx=0):
    """
    Low-level research helper: guesses each signal's parent column from its name.

    Not used by any fitting, error or export path: the fit requires an explicit
    per-signal stoichiometry map (hmfit_core.nmr_assignment).
    """
    # Normalize CT to ndarray and align names
    if isinstance(CT, pd.DataFrame):
        CT_arr = CT.to_numpy(dtype=float)
        if not conc_colnames or len(conc_colnames) != CT.shape[1]:
            conc_colnames = list(CT.columns)
    else:
        CT_arr = np.asarray(CT, dtype=float)

    alias2idx = _aliases_from_names(conc_colnames)
    m_sig = len(signal_colnames)
    n_i = CT_arr.shape[0]

    D_cols = np.empty((n_i, m_sig), float)
    parent_idx = []

    for j, sname in enumerate(signal_colnames):
        s = str(sname).lower()
        found = None
        for a in _alias_re.findall(s):
            k = a.strip().lower()
            if k in alias2idx:
                found = alias2idx[k]
                break
        if found is None:
            head = s.split("(")[0].strip().split()
            if head:
                found = alias2idx.get(head[-1])
        if (found is None) or (found < 0) or (found >= CT_arr.shape[1]):
            found = default_idx
        D_cols[:, j] = CT_arr[:, found]
        parent_idx.append(found)
    return D_cols, parent_idx


def project_coeffs_block_onp_frac(dq_block, C_block, D_cols, mask_block, stoichiometry=None, rcond=1e-10, ridge=0.0):
    """
    Project chemical shift differences using mole fractions.
    This supports explicit stoichiometry for equivalent nuclei.
    """
    m, nP = dq_block.shape
    dq_calc = np.full_like(dq_block, np.nan, dtype=float)
    S = None
    if stoichiometry is not None:
        # an explicit map that does not fit is an error, never silently dropped
        S = np.asarray(stoichiometry, dtype=float)
        if S.ndim != 2 or S.shape[0] != C_block.shape[1] or S.shape[1] != nP:
            raise ValueError(f"Stoichiometry map shape {S.shape} does not match "
                             f"({C_block.shape[1]} species x {nP} signals).")
    for j in range(nP):
        if S is not None:
            S_j = S[:, j]
            D = C_block @ S_j
            valid_D = (np.abs(D) > 1e-12)
        else:
            D = D_cols[:, j]
            valid_D = np.isfinite(D) & (np.abs(D) > 1e-12)
            S_j = None
        valid_C = np.isfinite(C_block).all(axis=1)
        mj = mask_block[:, j] & valid_C & valid_D & np.isfinite(D)
        nj = mj.sum()
        if nj < 2:
            continue
        if S is not None:
            C_sub = C_block[mj, :]
            D_sub = D[mj][:, None]
            F_j = (C_sub * S_j[None, :]) / D_sub
        else:
            F_j = C_block[mj, :] / D[mj][:, None]
        y = dq_block[mj, j]
        if not np.isfinite(F_j).all():
            continue
        try:
            delta_species, _, _, _ = np.linalg.lstsq(F_j, y, rcond=rcond)
        except np.linalg.LinAlgError:
            if ridge > 0.0:
                XtX = F_j.T @ F_j
                delta_species = np.linalg.solve(XtX + ridge * np.eye(XtX.shape[0]), F_j.T @ y)
            else:
                delta_species = np.linalg.pinv(F_j, rcond=rcond) @ y
        pred_mask = valid_C & valid_D & np.isfinite(D)
        if pred_mask.any():
            if S is not None:
                F_pred = (C_block[pred_mask, :] * S_j[None, :]) / D[pred_mask][:, None]
            else:
                F_pred = C_block[pred_mask, :] / D[pred_mask][:, None]
            dq_calc[pred_mask, j] = F_pred @ delta_species
    return dq_calc


def sanitize_for_json(obj):
    """Recursively sanitize data structure to replace NaN and Inf with None for JSON serialization."""
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_for_json(item) for item in obj]
    elif isinstance(obj, (np.ndarray,)):
        return sanitize_for_json(obj.tolist())
    elif isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return obj
    else:
        return obj


def _resolve_ms_workers(ms_runs: int, requested: int | None) -> int:
    cpu_count = int(os.cpu_count() or 1)
    max_recommended = max(1, cpu_count - 1)
    if requested is None:
        return max(1, min(int(ms_runs), max_recommended))
    try:
        req = int(requested)
    except (TypeError, ValueError):
        req = max_recommended
    return max(1, min(int(ms_runs), max_recommended, req))


def _build_nmr_solver(algorithm: str, c_t_array, modelo, nas, model_settings):
    c_t_df = pd.DataFrame(np.asarray(c_t_array, dtype=float))
    if algorithm == "Newton-Raphson":
        return NewtonRaphson(c_t_df, modelo, nas, model_settings)
    if algorithm == "Levenberg-Marquardt":
        return LevenbergMarquardt(c_t_df, modelo, nas, model_settings)
    raise ValueError(f"Unknown algorithm: {algorithm}")


def nmr_residual_model(*, solver, dq, d_cols, mask, weights_per_signal, stoichiometry=None, jacobian="auto"):
    """Residual model whose norm is this processor's objective for the given (fixed)
    per-signal weights; see hmfit_core.optimization.nmr."""
    from hmfit_core.optimization.nmr import NMRResidualModel
    return NMRResidualModel(solver=solver, dq=dq, d_cols=d_cols, mask=mask, weights_per_signal=weights_per_signal,
                            stoichiometry=stoichiometry, jacobian=jacobian, cancel_check=_raise_if_cancelled)


def _nmr_trf(*, solver, dq, d_cols, mask, stoich_mat, weights_per_signal, p0_full, free_idx, bounds_free,
             start_free, trf_options=None):
    """One bounded TRF refinement of the free constants (IRLS weights held fixed, as in
    every outer subproblem). Returns an OptimizeResult-like namespace over the free
    constants: x, fun (rms), success, message, nit, nfev, plus TRF diagnostics."""
    from types import SimpleNamespace

    from hmfit_core.optimization.local import trf_fit
    model = nmr_residual_model(solver=solver, dq=dq, d_cols=d_cols, mask=mask,
                               weights_per_signal=weights_per_signal, stoichiometry=stoich_mat)
    free_idx = np.asarray(free_idx, dtype=int).ravel()
    p0_full = np.asarray(p0_full, dtype=float).ravel()
    x0 = p0_full.copy()
    x0[free_idx] = np.asarray(start_free, dtype=float).ravel()
    bounds = [(float(v), float(v)) for v in p0_full]
    for j, i in enumerate(free_idx):
        lb, ub = bounds_free[j]
        bounds[i] = (-np.inf if lb is None else float(lb), np.inf if ub is None else float(ub))
    r = trf_fit(model, x0, bounds, **dict(trf_options or {}))
    return SimpleNamespace(
        x=np.asarray(r.x, dtype=float)[free_idx], fun=float(r.rms), success=bool(r.success),
        message=str(r.message), nit=int(r.njev), nfev=int(r.nfev),
        objective_evaluations=int(model.stats["residual_evaluations"]), jacobian_source=r.jacobian_source,
        returned_start=bool(r.returned_start), projected_gradient=float(r.projected_gradient),
        rms_start=float(r.rms_start), active_bounds=np.asarray(r.active_mask, bool)[free_idx].tolist())


def optimizer_jacobian_source(optimizer: str) -> str:
    optimizer = str(optimizer).strip().lower()
    if optimizer == "trf":
        return "analytic"
    if optimizer in {"powell", "nelder-mead", "cobyla", "differential_evolution", "dual_annealing"}:
        return "none"
    return "finite-difference (SciPy, objective)"


def _nmr_optimization_validation(*, solver, dq, d_cols, mask, stoich_mat, weights, k_start, k_final, bounds,
                                 fixed_mask, optimizer, optimizer_summary, scientific_status, trf_runs, extra,
                                 search_strategy="local"):
    """Result-validation fields with the weights used for the final fit (held fixed)."""
    from hmfit_core.optimization.validation import assess_point, build_optimization_validation
    k_final = np.asarray(k_final, dtype=float).ravel()
    bounds = [(-np.inf if b[0] is None else float(b[0]), np.inf if b[1] is None else float(b[1]))
              for b in list(bounds)[:k_final.size]]
    bounds += [(-np.inf, np.inf)] * (k_final.size - len(bounds))
    fixed = np.asarray(fixed_mask, dtype=bool).ravel()
    # fixed constants carry their value as (v, v) bounds for the check
    bounds = [(float(k_final[i]), float(k_final[i])) if fixed[i] else bounds[i] for i in range(k_final.size)]
    point_check, rms_start = None, None
    try:
        model = nmr_residual_model(solver=solver, dq=dq, d_cols=d_cols, mask=mask, weights_per_signal=weights,
                                   stoichiometry=stoich_mat)
        rms_start = float(model.objective(np.asarray(k_start, dtype=float)))
        C = np.asarray(solver.concentraciones(k_final)[0], dtype=float)
        n_obs = int(np.count_nonzero(mask & np.isfinite(dq)))
        # Linear parameters: the estimable limiting shifts (effective rank per signal), not
        # n_signals x n_species - species outside a signal's stoichiometry have no column.
        dof = n_obs - model.linear_parameter_count(C) - int((~fixed).sum())
        point_check = assess_point(model, k_final, bounds, fixed, dof=dof,
                                   names=[f"K{i + 1}" for i in range(k_final.size)])
        rms_final = float(model.objective(k_final))
    except Exception as exc:
        if _is_fit_cancelled(exc):
            raise
        point_check = {"local_optimality_verified": None, "local_optimality_reason": f"check failed: {exc}"}
        rms_final = None
    jac = optimizer_jacobian_source(optimizer)
    if optimizer == "trf" and trf_runs:
        srcs = {r.jacobian_source for r in trf_runs}
        jac = srcs.pop() if len(srcs) == 1 else "mixed"
    return build_optimization_validation(
        scientific_status=scientific_status, optimizer_success=bool(optimizer_summary.get("success", False)),
        rms_start=rms_start, rms_final=rms_final, theta_start=k_start, theta_final=k_final, bounds=bounds,
        fixed_mask=fixed, search_strategy=search_strategy, requested_optimizer=optimizer, actual_optimizer=optimizer,
        jacobian_source=jac, fallback_used=False, point_check=point_check,
        uncertainty_status=scientific_status.get("uncertainty_status"), extra=extra)


_NMR_STRATEGIES = ("local", "multistart", "global", "profile", "auto")
DEFAULT_MULTISTART_STARTS = 5


def _run_nmr_strategy(strategy, options, *, f_m, run_optimizer, p0_full, free_idx, bounds_full, fixed_mask, c_t,
                      modelo, model_settings, n_obs, n_linear, seed):
    """Search strategy around the user's NMR optimizer (hmfit_core.optimization.search), with
    the weights of the current cycle held fixed. Local runs are the user's optimizer; profile
    and global scans evaluate the same weighted objective. The user's start is always run."""
    from hmfit_core.optimization import search as S

    free_idx = np.asarray(free_idx, dtype=int)

    def objective(theta_full):
        _raise_if_cancelled()          # global and profile scans call only the objective
        v = float(f_m(np.asarray(theta_full, dtype=float)[free_idx]))
        return v if v < 1e8 else float("inf")      # f_m returns 1e9 for an invalid point

    def local(x0_full, label):
        _raise_if_cancelled()
        x0_full = np.asarray(x0_full, dtype=float)
        try:
            opt = run_optimizer(x0_full[free_idx], seed)
        except Exception as exc:
            if _is_fit_cancelled(exc):
                raise
            return S.Candidate(x0_full, float("inf"), label, {"success": False, "error": str(exc)})
        theta = np.asarray(p0_full, dtype=float).copy()
        theta[free_idx] = np.asarray(opt.x, dtype=float).ravel()
        rms = float(getattr(opt, "fun", np.inf))
        info = {"success": bool(getattr(opt, "success", False)), "message": str(getattr(opt, "message", "")),
                "nit": getattr(opt, "nit", None), "nfev": int(getattr(opt, "nfev", 0) or 0)}
        return S.Candidate(theta, rms if np.isfinite(rms) and rms < 1e8 else float("inf"), label, info)

    guided = None
    if strategy in ("multistart", "auto") and options.get("guided_start", True):
        try:
            guided = S.guided_parameters(modelo, c_t, model_settings=model_settings, n_params=len(p0_full))
        except Exception as exc:          # a suggestion only: never blocks the fit
            log_progress(f"[strategy] guided start not available: {exc}")
    seed_val = int(options["seed"]) if options.get("seed") is not None else (0 if seed is None else int(seed))
    problem = S.SearchProblem(objective, local, list(bounds_full), np.asarray(p0_full, dtype=float),
                              fixed_mask=np.asarray(fixed_mask, dtype=bool), guided=guided, seed=seed_val,
                              n_obs=n_obs, n_linear=n_linear)
    if guided is not None:
        problem.log.append("guided start (suggestion, run in addition to the user's start): "
                           + str(np.round(problem.guided, 4).tolist()))
    problem.log.append(f"strategy {strategy}, seed {seed_val}, weights of the first cycle held fixed")
    if strategy == "multistart":
        start_kind = str(options.get("start_kind") or "guided").strip().lower()
        if start_kind not in ("guided", "sobol"):
            raise ValueError(f"Unknown multi-start start kind {start_kind!r} (guided or sobol).")
        if start_kind == "guided" and problem.guided is None:
            raise ValueError("Guided multi-start needs the guided start, which is not available for this "
                             "model; choose start_kind='sobol' explicitly.")
        n = int(options.get("n_starts") or DEFAULT_MULTISTART_STARTS)
        if start_kind == "guided":
            starts = S.guided_perturbed_starts(problem, n)
            labels = ["guided"] + [f"guided+{j}" for j in range(1, len(starts))]
        else:
            starts = S.sobol_starts(problem, n) if problem.finite_box else S.random_starts(problem, n)
            labels = [f"start{j}" for j in range(len(starts))]
        problem.log.append(f"multi-start: user start + {len(starts)} {start_kind} starts")
        result = S.run_multistart(problem, starts, labels)
    elif strategy == "global":
        result = S.run_global(problem)
    elif strategy == "profile":
        result = S.run_profile(problem, h=float(options.get("profile_h", 0.5)))
    elif strategy == "auto":
        result = S.run_auto(problem)
    else:
        raise ValueError(f"unsupported strategy {strategy!r}")
    result.flags["seed"] = seed_val
    return result


def _run_nmr_single_start(payload: dict[str, Any]) -> dict[str, Any]:
    from hmfit_core.api import _reject_retired_optimizer
    _reject_retired_optimizer(payload)
    algorithm = str(payload["algorithm"])
    optimizer = str(payload["optimizer"])
    c_t_array = np.asarray(payload["c_t_array"], dtype=float)
    modelo = np.asarray(payload["modelo"], dtype=float)
    nas = payload["nas"]
    model_settings = payload["model_settings"]
    dq = np.asarray(payload["dq"], dtype=float)
    d_cols = np.asarray(payload["d_cols"], dtype=float)
    mask = np.asarray(payload["mask"], dtype=bool)
    stoich_mat = payload.get("stoich_mat")
    if stoich_mat is not None:
        stoich_mat = np.asarray(stoich_mat, dtype=float)
    weights_per_signal = np.asarray(payload["weights_per_signal"], dtype=float)
    p0_full = np.asarray(payload["p0_full"], dtype=float).ravel()
    free_idx = np.asarray(payload["free_idx"], dtype=int).ravel()
    bounds_free = list(payload["bounds_free"])
    start_free = np.asarray(payload["start_free"], dtype=float).ravel()
    seed = payload.get("seed")
    cycle_count = int(payload.get("cycle_count", 1))

    solver = _build_nmr_solver(algorithm, c_t_array, modelo, nas, model_settings)
    objective_state = {
        "eval_count": 0,
        "error_count": 0,
        "cache": {},
        "cache_max": 8192,
        "best_val": float("inf"),
        "best_theta": start_free.copy(),
    }
    local_best = {"val": float("inf"), "theta": start_free.copy()}

    def _pack(theta_free: np.ndarray) -> np.ndarray:
        k_full = p0_full.copy()
        if free_idx.size:
            k_full[free_idx] = np.asarray(theta_free, dtype=float).ravel()
        return k_full

    def _obj_key(theta_free) -> bytes:
        return np.asarray(theta_free, dtype=float).ravel().tobytes()

    def _eval(theta_free):
        theta = np.asarray(theta_free, dtype=float).ravel()
        if np.any(np.isnan(theta)) or np.any(np.isinf(theta)):
            return 1e9
        key = _obj_key(theta)
        cached = objective_state["cache"].get(key)
        if cached is not None:
            return float(cached)

        objective_state["eval_count"] += 1
        try:
            k_curr_full = _pack(theta)
            C = solver.concentraciones(k_curr_full)[0]
            dq_cal = project_coeffs_block_onp_frac(
                dq, C, d_cols, mask, stoichiometry=stoich_mat, rcond=1e-10, ridge=1e-8
            )
            diff = dq - dq_cal
            valid_residuals = mask & np.isfinite(dq_cal)
            w_mat = weights_per_signal[None, :]
            residuals_flat = diff[valid_residuals]
            weights_flat = np.broadcast_to(w_mat, diff.shape)[valid_residuals]
            w_r2 = (residuals_flat**2) * weights_flat
            if (residuals_flat.size <= len(theta)) or (not np.isfinite(w_r2).all()):
                val = 1e9
            else:
                val = float(np.sqrt(np.mean(w_r2)))
                if not np.isfinite(val):
                    val = 1e9
        except Exception:
            objective_state["error_count"] = objective_state.get("error_count", 0) + 1
            val = 1e9

        cache = objective_state["cache"]
        if len(cache) >= int(objective_state["cache_max"]):
            cache.clear()
        cache[key] = float(val)
        if val < objective_state["best_val"]:
            objective_state["best_val"] = float(val)
            objective_state["best_theta"] = theta.copy()
        return float(val)

    def _callback(theta, *args):
        del args
        key = _obj_key(theta)
        val = objective_state["cache"].get(key)
        if val is None:
            return
        if float(val) < float(local_best["val"]):
            local_best["val"] = float(val)
            local_best["theta"] = np.asarray(theta, dtype=float).ravel().copy()

    def _bounds_finite(bounds_list):
        for lb, ub in bounds_list:
            if lb is None or ub is None:
                return False
            if not np.isfinite(lb) or not np.isfinite(ub):
                return False
        return True

    try:
        if optimizer == "trf":
            opt_res = _nmr_trf(solver=solver, dq=dq, d_cols=d_cols, mask=mask, stoich_mat=stoich_mat,
                               weights_per_signal=weights_per_signal, p0_full=p0_full, free_idx=free_idx,
                               bounds_free=bounds_free, start_free=start_free)
            objective_state["eval_count"] += int(opt_res.objective_evaluations)
            local_best["val"] = float(opt_res.fun)
            local_best["theta"] = np.asarray(opt_res.x, dtype=float).copy()
        elif optimizer == "differential_evolution" and cycle_count == 1:
            opt_res = differential_evolution(
                _eval,
                bounds_free,
                x0=start_free,
                strategy="best1bin",
                maxiter=1000,
                popsize=15,
                tol=0.01,
                seed=seed,
                callback=_callback,
            )
        elif optimizer == "dual_annealing":
            if not _bounds_finite(bounds_free):
                raise ValueError("Dual annealing requires finite bounds. Set Min/Max for each K.")
            opt_res = dual_annealing(_eval, bounds_free, seed=seed)
        elif optimizer == "basinhopping":
            minimizer_kwargs = {"method": "L-BFGS-B", "bounds": bounds_free}
            opt_res = basinhopping(_eval, start_free, niter=100, minimizer_kwargs=minimizer_kwargs, seed=seed)
        elif optimizer == "global_local":
            if not _bounds_finite(bounds_free):
                raise ValueError("Global-local optimization requires finite bounds. Set Min/Max for each K.")
            global_res = differential_evolution(
                _eval, bounds_free, x0=start_free, maxiter=200, popsize=10, tol=0.05, seed=seed
            )
            opt_res = optimize.minimize(
                _eval, global_res.x, method="L-BFGS-B", bounds=bounds_free, callback=_callback
            )
        else:
            method = optimizer if optimizer != "differential_evolution" else "powell"
            opt_res = optimize.minimize(_eval, start_free, method=method, bounds=bounds_free, callback=_callback)
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "objective_evaluations": int(objective_state["eval_count"]),
        "objective_errors": int(objective_state.get("error_count", 0)),
            "nfev": 0,
            "run_rms": float("inf"),
            "run_full": p0_full.tolist(),
            "success": False,
            "message": str(exc),
        }

    run_theta = np.asarray(getattr(opt_res, "x", start_free), dtype=float).ravel()
    run_rms = float(getattr(opt_res, "fun", np.nan))
    if not np.isfinite(run_rms):
        cached = objective_state["cache"].get(_obj_key(run_theta))
        if cached is not None:
            run_rms = float(cached)
    if np.isfinite(local_best["val"]) and (not np.isfinite(run_rms) or float(local_best["val"]) < float(run_rms)):
        run_rms = float(local_best["val"])
        run_theta = np.asarray(local_best["theta"], dtype=float).ravel().copy()
    if np.isfinite(objective_state["best_val"]) and (
        not np.isfinite(run_rms) or float(objective_state["best_val"]) < float(run_rms)
    ):
        run_rms = float(objective_state["best_val"])
        run_theta = np.asarray(objective_state["best_theta"], dtype=float).ravel().copy()

    run_full = _pack(run_theta)
    return {
        "ok": True,
        "error": "",
        "objective_evaluations": int(objective_state["eval_count"]),
        "objective_errors": int(objective_state.get("error_count", 0)),
        "nfev": int(getattr(opt_res, "nfev", 0) or 0),
        "run_rms": float(run_rms if np.isfinite(run_rms) else float("inf")),
        "run_full": np.asarray(run_full, dtype=float).ravel().tolist(),
        "success": bool(getattr(opt_res, "success", np.isfinite(run_rms))),
        "message": str(getattr(opt_res, "message", "")),
        "nit": int(getattr(opt_res, "nit", 0) or 0),
        "scaled_gradient": getattr(opt_res, "scaled_gradient", None),
        "active_bounds": getattr(opt_res, "active_bounds", []),
    }


def process_nmr_data(
    file_path: str,
    spectra_sheet: str,
    conc_sheet: str,
    column_names: List[str],
    signal_names: List[str],
    receptor_label: str,
    guest_label: str,
    model_matrix: List[List[float]],
    k_initial: List[float],
    k_bounds: List[Dict[str, float]],
    algorithm: str,
    optimizer: str,
    model_settings: str,
    non_absorbent_species: List[int],
    k_fixed: Optional[List[bool]] = None,
    stoichiometry_map: Optional[List[List[float]]] = None,
    show_stability_diagnostics: bool = False,
    multi_start_runs: int = 1,
    multi_start_seeds: Optional[List[int]] = None,
    multi_start_parallel: bool = False,
    multi_start_max_workers: Optional[int] = None,
    weights_mode: str = "irls",
    data_frames=None,
    local_optimality_check: bool = True,
    render_graphs: bool = True,
    optimization_strategy: str = "local",
    strategy_options: Optional[Dict[str, Any]] = None,
    signal_parents: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Main entry point for processing NMR titration data and fitting binding constants.

    Parameters
    ----------
    file_path : str
        Path to the Excel workbook containing the NMR data.
    spectra_sheet : str
        Name of the sheet with chemical shift data.
    conc_sheet : str
        Name of the sheet with total concentrations.
    column_names : List[str]
        Columns in ``conc_sheet`` to use for concentration data.
    signal_names : List[str]
        Columns in ``spectra_sheet`` to use for chemical shifts.
    receptor_label : str
        Name of the receptor column in ``conc_sheet``.
    guest_label : str
        Name of the guest column in ``conc_sheet``.
    model_matrix : List[List[float]]
        Stoichiometric coefficients for each species.
    k_initial : List[float]
        Initial guesses for the binding constants (log10 values).
    k_bounds : List[Dict[str, float]]
        Bounds for each binding constant.
    algorithm : str
        Which algorithm to use for species distribution (Newton-Raphson or Levenberg-Marquardt).
    optimizer : str
        Optimizer to use (e.g. ``'powell'`` or ``'differential_evolution'``).
    model_settings : str
        Additional model settings (e.g. ``'Non-cooperative'`` or ``'Statistical'``).
    non_absorbent_species : List[int]
        Indices of species that do not absorb (excluded from fitting).
    k_fixed : Optional[List[bool]]
        Mask for binding constants that should be fixed during optimization.
    stoichiometry_map : Optional[List[List[float]]]
        Explicit stoichiometry map, species x signals: column s holds the coefficients
        nu_ij of the parent component j of signal s in every species i. Required unless
        ``signal_parents`` is given; there is no default mapping.
    signal_parents : Optional[List[str]]
        Parent component (one of ``column_names``) of each signal; the map is then the
        model column of that component. A missing or unknown parent raises
        :class:`hmfit_core.nmr_assignment.NMRAssignmentError`.
    show_stability_diagnostics : bool
        If True, include full stability diagnostics in the output.
    multi_start_runs : int
        Number of multi-start optimization runs. Set to >1 to enable random restarts.
    multi_start_seeds : Optional[List[int]]
        Optional RNG seeds for each restart (must match the number of runs).

    Returns
    -------
    Dict[str, Any]
        A JSON-serializable dictionary containing fit results, figures, and statistics.
    """
    from hmfit_core.api import _reject_retired_optimizer
    from hmfit_core.nmr_assignment import (
        NMRAssignmentError, build_stoichiometry_map, check_stoichiometry_map, missing_assignment_message)
    _reject_retired_optimizer({"optimizer": optimizer})
    # The parent component of every signal is explicit: an assignment or an explicit map.
    if signal_parents is not None:
        built = build_stoichiometry_map(model_matrix, list(column_names), list(signal_names),
                                        list(signal_parents))
        if stoichiometry_map is not None and not np.array_equal(
                np.asarray(stoichiometry_map, dtype=float), built):
            raise NMRAssignmentError("stoichiometry_map and signal_parents disagree.")
        stoichiometry_map = built.tolist()
    if stoichiometry_map is None or np.asarray(stoichiometry_map, dtype=object).size == 0:
        raise NMRAssignmentError(missing_assignment_message(signal_names), list(signal_names))
    weights_mode = str(weights_mode).strip().lower()
    if weights_mode not in {"irls", "unit"}:
        raise ValueError("weights_mode must be 'irls' or 'unit'")
    optimization_strategy = str(optimization_strategy or "local").strip().lower()
    if optimization_strategy not in _NMR_STRATEGIES:
        raise ValueError(f"Unknown optimization strategy {optimization_strategy!r}; "
                         f"use one of {', '.join(_NMR_STRATEGIES)}.")
    search_result = None
    t_total_start = time.perf_counter()
    stage_times = {
        "parse_s": 0.0,
        "solver_s": 0.0,
        "optimization_s": 0.0,
        "postprocess_s": 0.0,
        "graphs_s": 0.0,
        "total_s": 0.0,
    }
    objective_eval_count_total = 0

    # 1. Load Data
    t_parse_start = time.perf_counter()
    try:
        if data_frames is None:
            chemshift_data = pd.read_excel(file_path, spectra_sheet, header=0)
            conc_data = pd.read_excel(file_path, conc_sheet, header=0)
        else:
            if (not isinstance(data_frames, (tuple, list)) or len(data_frames) != 2
                    or not all(isinstance(frame, pd.DataFrame) for frame in data_frames)):
                raise ValueError('data_frames must contain shift and concentration DataFrames')
            chemshift_data, conc_data = (frame.copy(deep=True) for frame in data_frames)
    except Exception as e:
        source = "Excel file" if data_frames is None else "in-memory data"
        return {"error": f"Error loading {source}: {str(e)}"}

    # 2. Extract and prepare matrices
    try:
        Chem_Shift_T = chemshift_data[signal_names]
        Chem_Shift_T = Chem_Shift_T.apply(pd.to_numeric, errors='coerce')
        dq = np.asarray(Chem_Shift_T.to_numpy(dtype=float))
        mask = np.isfinite(dq)
        C_T_df = conc_data[column_names]
        C_T = C_T_df.to_numpy(dtype=float)
        H = None
        G = None
        try:
            h_idx = column_names.index(receptor_label)
            H = C_T[:, h_idx]
        except ValueError:
            pass
        try:
            g_idx = column_names.index(guest_label)
            G = C_T[:, g_idx]
        except ValueError:
            pass
        model_raw = np.asarray(model_matrix, dtype=float) if model_matrix is not None else np.zeros((0, 0))
        model_cols = model_raw.shape[1] if model_raw.ndim == 2 else 0
        model_rows = model_raw.shape[0] if model_raw.ndim == 2 else 0
        guest_missing = (guest_label is None) or (str(guest_label).strip() == "") or (G is None)
        expand_dummy_guest = guest_missing and model_cols == 1 and model_rows > 0
        if expand_dummy_guest:
            dummy_name = "__DUMMY_GUEST__"
            if dummy_name not in C_T_df.columns:
                C_T_df[dummy_name] = 0.0
                column_names = list(column_names) + [dummy_name]
                C_T = C_T_df.to_numpy(dtype=float)
            G = None
            if model_rows > 0:
                dummy_col = np.zeros((model_rows, 1), dtype=float)
                model_raw = np.concatenate([model_raw, dummy_col], axis=1)
                dummy_row = np.zeros((1, model_cols + 1), dtype=float)
                dummy_row[0, model_cols] = 1.0
                model_raw = np.concatenate(
                    [model_raw[:model_cols, :], dummy_row, model_raw[model_cols:, :]], axis=0
                )
                model_matrix = model_raw.tolist()
            if non_absorbent_species:
                non_absorbent_species = [
                    (int(idx) + 1) if int(idx) >= model_cols else int(idx)
                    for idx in non_absorbent_species
                ]
            if stoichiometry_map is not None and model_rows > 0:
                try:
                    stoich_arr = np.asarray(stoichiometry_map, dtype=float)
                    if stoich_arr.ndim == 2 and stoich_arr.shape[0] == model_rows:
                        zero_row = np.zeros((1, stoich_arr.shape[1]), dtype=float)
                        stoich_arr = np.concatenate(
                            [stoich_arr[:model_cols, :], zero_row, stoich_arr[model_cols:, :]], axis=0
                        )
                        stoichiometry_map = stoich_arr.tolist()
                except Exception:
                    pass
        if H is None and G is None:
            return {"error": "Could not identify Receptor or Guest columns."}
        if H is None:
            H = C_T[:, 0]
        nc = len(C_T)
        n_comp = C_T.shape[1]
        # The per-signal denominator is C @ S_j (explicit map); D_cols only marks the points
        # whose total concentrations are all finite (no parent is guessed from names).
        finite_rows = np.isfinite(C_T).all(axis=1)
        D_cols = np.where(finite_rows[:, None], 1.0, np.nan) * np.ones((1, dq.shape[1]))
        mask = mask & np.isfinite(D_cols)
        modelo = np.array(model_matrix).T
        nas = non_absorbent_species
        k = np.array(k_initial, dtype=float).ravel()
        bnds = _build_bounds_list(k_bounds)
        fixed_mask = np.zeros(len(k), dtype=bool)
        if k_fixed is not None:
            for i, f in enumerate(k_fixed[: len(k)]):
                fixed_mask[i] = bool(f)
        for i, (lb, ub) in enumerate(bnds):
            if np.isfinite(lb) and np.isfinite(ub) and lb == ub:
                fixed_mask[i] = True
        free_idx = np.where(~fixed_mask)[0]
        p0_full = k.copy()
        k_user_start = k.copy()  # p0_full is advanced between IRLS cycles
        def pack(theta_free: np.ndarray) -> np.ndarray:
            k_full = p0_full.copy()
            if free_idx.size:
                k_full[free_idx] = np.asarray(theta_free, dtype=float).ravel()
            return k_full
        n_signals = dq.shape[1]
        n_species_full = modelo.shape[1]
        nas_idx = sorted({int(x) for x in (nas or []) if isinstance(x, (int, np.integer)) or str(x).lstrip("-").isdigit()})
        nas_idx = [i for i in nas_idx if 0 <= i < n_species_full]
        n_species_eff = n_species_full - len(nas_idx)
        raw_shape = np.shape(stoichiometry_map)
        if nas_idx and raw_shape in ((n_species_eff, n_signals), (n_signals, n_species_eff)) \
                and n_species_eff != n_species_full:
            # already restricted to the observed (non-excluded) species
            stoich_mat = check_stoichiometry_map(stoichiometry_map, n_species_eff, n_signals)
        else:
            stoich_mat = check_stoichiometry_map(stoichiometry_map, n_species_full, n_signals)
            if nas_idx:
                stoich_mat = np.delete(stoich_mat, nas_idx, axis=0)
                if show_stability_diagnostics:
                    log_progress(
                        "[DEBUG] stoich_mat filtered for non_absorbent_species="
                        f"{nas_idx} -> shape={stoich_mat.shape}"
                    )
        if not all(np.any(stoich_mat[:, c] > 0) for c in range(stoich_mat.shape[1])):
            raise NMRAssignmentError("After excluding the non-observed species, a signal has no "
                                     "contributing species: check the exclusions and the assignments.")
        log_progress(f"[DEBUG] stoich_mat OK shape={stoich_mat.shape}")
        sig = [tuple(np.unique(stoich_mat[:, i]).tolist()) for i in range(min(stoich_mat.shape[1], 8))]
        log_progress(f"[DEBUG] stoich_mat unique values per signal (first 8 cols): {sig}")
    except NMRAssignmentError:
        raise
    except Exception as e:
        if _is_fit_cancelled(e):
            raise
        return {"error": f"Error preparing data matrices: {str(e)}"}
    stage_times["parse_s"] = time.perf_counter() - t_parse_start
    # one seed per run, fixed before any start is dispatched: explicit seeds are used exactly
    # (invalid ones are an error), missing ones are generated here and recorded
    ms_info = resolve_multistart_seeds(multi_start_runs, multi_start_seeds)
    ms_selection = {"index": None, "equivalent": [], "differ": False}     # strategies choose by themselves
    if ms_info["duplicates"]:
        log_progress(f"[MS] repeated seeds {ms_info['duplicates']}: those runs start from the same point.")
    log_progress("Iniciando procesamiento NMR…")
    log_progress(f"Optimizer: {optimizer} | Algorithm: {algorithm}")
    log_progress("Using the explicit per-signal stoichiometry map.")
    # 3. Initialize Algorithm
    t_solver_start = time.perf_counter()
    try:
        if algorithm == "Newton-Raphson":
            res = NewtonRaphson(C_T_df, modelo, nas, model_settings)
        elif algorithm == "Levenberg-Marquardt":
            res = LevenbergMarquardt(C_T_df, modelo, nas, model_settings)
        else:
            return {"error": f"Unknown algorithm: {algorithm}"}
    except Exception as e:
        if _is_fit_cancelled(e):
            raise
        return {"error": f"Error initializing algorithm: {str(e)}"}
    stage_times["solver_s"] = time.perf_counter() - t_solver_start
    # --- IRLS Loop Setup ---
    weights_per_signal = np.ones(dq.shape[1], dtype=float)
    weights_used_for_fit = weights_per_signal.copy()
    # 4. Define Objective Function
    iter_state = {"cnt": 0, "best": np.inf, "errors": 0}
    def f_m(theta_free):
        try:
            iter_state["cnt"] += 1
            k_curr_full = pack(theta_free)
            C = res.concentraciones(k_curr_full)[0]
            dq_cal = project_coeffs_block_onp_frac(
                dq, C, D_cols, mask, stoichiometry=stoich_mat, rcond=1e-10, ridge=1e-8
            )
            diff = dq - dq_cal
            valid_residuals = mask & np.isfinite(dq_cal)
            w_mat = weights_per_signal[None, :]
            residuals_flat = diff[valid_residuals]
            weights_flat = np.broadcast_to(w_mat, diff.shape)[valid_residuals]
            w_r2 = (residuals_flat**2) * weights_flat
            if (residuals_flat.size <= len(theta_free)) or (not np.isfinite(w_r2).all()):
                return 1e9
            weighted_rms = float(np.sqrt(np.mean(w_r2)))
            best = iter_state["best"]
            should_log = (
                iter_state["cnt"] == 1
                or (iter_state["cnt"] % 10 == 0)
                or (weighted_rms < best * 0.999)
            )
            if should_log:
                log_progress(
                    f"Iter {iter_state['cnt']}: f(x)={weighted_rms:.6e} | x={[float(xi) for xi in k_curr_full]}"
                )
                iter_state["best"] = min(best, weighted_rms)
            return weighted_rms
        except Exception as exc:
            if _is_fit_cancelled(exc):
                raise
            iter_state["errors"] += 1
            return 1e9
    # 5. Optimization (IRLS)
    t_opt_start = time.perf_counter()
    MAX_IRLS_CYCLES = 5
    cycle_count = 0
    k_opt_full = p0_full.copy()
    old_best_rms = np.inf
    param_opt_failed = False
    irls_stop_reason = "max_cycles"
    diff_w = None
    optimizer_summary = {"success": True, "message": "all parameters fixed", "nit": 0}
    optimizer_cycle_success = []
    # One record per individual optimizer start (including discarded ones), so
    # a failed start stays visible even when another start completes the fit.
    optimizer_start_records = []
    multistart_parallel_fallbacks = []

    def _record_start(ms_iter, seed, status, success, message, fval=None, execution_mode="sequential"):
        optimizer_start_records.append({
            "cycle": int(cycle_count),
            "start": ms_iter + 1 if isinstance(ms_iter, int) else ms_iter,
            "execution_mode": execution_mode,
            "seed": seed,
            "status": status,
            "optimizer_success": bool(success),
            "message": str(message or ""),
            "objective": float(fval) if fval is not None and np.isfinite(fval) else None,
        })

    trf_runs = []
    while cycle_count < MAX_IRLS_CYCLES:
        cycle_count += 1
        _raise_if_cancelled()
        diff_w = None  # No weight update has occurred in this cycle yet.
        iter_state["best"] = np.inf  # Reset for current weights
        weights_used_for_fit = weights_per_signal.copy()
        if weights_mode == "unit":
            log_progress("--- Optimization (unit weights) ---")
        else:
            log_progress(f"--- IRLS Cycle {cycle_count}/{MAX_IRLS_CYCLES} ---")
        param_opt_failed = False
        try:
            if free_idx.size == 0:
                k_opt_full = p0_full.copy()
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

                def _returned_objective(opt_res):
                    """The objective of the returned point: as reported by the optimizer, or
                    evaluated there when the result does not carry it (same function)."""
                    fun = getattr(opt_res, "fun", None)
                    return float(f_m(np.asarray(opt_res.x, dtype=float)) if fun is None else fun)

                def _run_optimizer(start_free, seed):
                    if optimizer == "trf":
                        r_trf = _nmr_trf(solver=res, dq=dq, d_cols=D_cols, mask=mask, stoich_mat=stoich_mat,
                                         weights_per_signal=weights_per_signal, p0_full=p0_full,
                                         free_idx=free_idx, bounds_free=bounds_free, start_free=start_free)
                        iter_state["cnt"] += int(r_trf.objective_evaluations)
                        trf_runs.append(r_trf)
                        log_progress(f"TRF: rms {r_trf.rms_start:.6e} -> {r_trf.fun:.6e} ({r_trf.nfev} residual "
                                     f"evaluations, {r_trf.jacobian_source} Jacobian; {r_trf.message})")
                        return r_trf
                    if optimizer == "differential_evolution" and cycle_count == 1:
                        return differential_evolution(
                            f_m,
                            bounds_free,
                            x0=start_free,
                            strategy='best1bin',
                            maxiter=1000,
                            popsize=15,
                            tol=0.01,
                            seed=seed,
                        )
                    if optimizer == "dual_annealing":
                        if not _bounds_finite(bounds_free):
                            msg = "Dual annealing requires finite bounds. Set Min/Max for each K."
                            log_progress(msg)
                            raise ValueError(msg)
                        return dual_annealing(f_m, bounds_free, seed=seed)
                    if optimizer == "basinhopping":
                        minimizer_kwargs = {"method": "L-BFGS-B", "bounds": bounds_free}
                        return basinhopping(
                            f_m, start_free, niter=100, minimizer_kwargs=minimizer_kwargs, seed=seed
                        )
                    if optimizer == "global_local":
                        if not _bounds_finite(bounds_free):
                            msg = "Global-local optimization requires finite bounds. Set Min/Max for each K."
                            log_progress(msg)
                            raise ValueError(msg)
                        global_res = differential_evolution(
                            f_m, bounds_free, x0=start_free, maxiter=200, popsize=10, tol=0.05, seed=seed
                        )
                        return optimize.minimize(
                            f_m, global_res.x, method="L-BFGS-B", bounds=bounds_free
                        )
                    method = optimizer if optimizer != "differential_evolution" else "powell"
                    return optimize.minimize(f_m, start_free, method=method, bounds=bounds_free)
                strategy_done = False
                if optimization_strategy != "local" and cycle_count == 1:
                    # strategy in the first weight cycle: every candidate is compared with the
                    # same weights (docs/NMR_OPTIMIZATION_STRATEGIES.md); later IRLS cycles
                    # refine locally from the previous cycle's constants, as before
                    def _strategy_local(start_free, seed):
                        iter_state["best"] = np.inf
                        iter_state["cnt"] = 0
                        try:
                            return _run_optimizer(start_free, seed)
                        finally:
                            nonlocal_counts["evals"] += int(iter_state.get("cnt", 0))

                    nonlocal_counts = {"evals": 0}
                    search_result = _run_nmr_strategy(
                        optimization_strategy, dict(strategy_options or {}), f_m=f_m, run_optimizer=_strategy_local,
                        p0_full=p0_full, free_idx=free_idx, bounds_full=bnds, fixed_mask=fixed_mask,
                        c_t=np.asarray(C_T, dtype=float), modelo=np.asarray(modelo, dtype=float),
                        model_settings=model_settings, n_obs=int(np.count_nonzero(mask & np.isfinite(dq))),
                        n_linear=int(dq.shape[1]) * int(np.asarray(res.concentraciones(p0_full)[0]).shape[1]),
                        seed=(ms_info["seeds"][0] if ms_info["seed_source"] == "explicit" else None))
                    objective_eval_count_total += int(nonlocal_counts["evals"])
                    for line in search_result.log:
                        log_progress("[strategy] " + line)
                    best_c = search_result.best
                    k_opt_full = np.asarray(best_c.theta, dtype=float).copy()
                    info = best_c.info or {}
                    optimizer_summary = {"success": bool(info.get("success", np.isfinite(best_c.rms))),
                                         "message": str(info.get("message", best_c.label)),
                                         "nit": info.get("nit")}
                    _record_start(str(best_c.label), None, "completed", optimizer_summary["success"],
                                  optimizer_summary["message"], float(best_c.rms))
                    strategy_done = True
                if not strategy_done:
                    # Multi-start optimization: run the optimizer multiple times with different initial guesses
                    # every finished run: index -> (objective, parameters, summary); the choice is
                    # made over all of them (select_run), the same for sequential and parallel runs
                    ms_results = {}
                    best_full_params = None
                    ms_runs = int(ms_info["runs"])
                    seed_list = list(ms_info["seeds"])
                    start_payloads = []
                    for ms_iter in range(ms_runs):
                        seed = seed_list[ms_iter]
                        if ms_iter == 0:
                            start_free = k_free0
                        else:
                            rng = np.random.default_rng(seed)
                            start_free = np.empty_like(k_free0, dtype=float)
                            for ii, (lb, ub) in enumerate(bounds_free):
                                lb_val = lb if lb is not None and np.isfinite(lb) else None
                                ub_val = ub if ub is not None and np.isfinite(ub) else None
                                if lb_val is not None and ub_val is not None:
                                    start_free[ii] = rng.uniform(lb_val, ub_val)
                                else:
                                    perturb = rng.uniform(-1.0, 1.0)
                                    start_free[ii] = k_free0[ii] + perturb
                        start_payloads.append((ms_iter, start_free, seed))

                    parallel_enabled = bool(multi_start_parallel and ms_runs > 1)
                    if parallel_enabled:
                        workers = _resolve_ms_workers(ms_runs, multi_start_max_workers)
                        log_progress(f"[MS] parallel enabled with {workers} workers ({ms_runs} runs).")
                        common_payload = {
                            "algorithm": algorithm,
                            "optimizer": optimizer,
                            "c_t_array": C_T,
                            "modelo": modelo,
                            "nas": nas,
                            "model_settings": model_settings,
                            "dq": dq,
                            "d_cols": D_cols,
                            "mask": mask,
                            "stoich_mat": stoich_mat,
                            "weights_per_signal": weights_per_signal,
                            "p0_full": p0_full,
                            "free_idx": free_idx,
                            "bounds_free": bounds_free,
                            "cycle_count": cycle_count,
                        }
                        try:
                            with ProcessPoolExecutor(max_workers=workers) as executor:
                                futures = {}
                                payload_seeds = {ms_iter: seed for ms_iter, _, seed in start_payloads}
                                for ms_iter, start_free, seed in start_payloads:
                                    payload = dict(common_payload)
                                    payload["start_free"] = np.asarray(start_free, dtype=float)
                                    payload["seed"] = seed
                                    fut = executor.submit(_run_nmr_single_start, payload)
                                    futures[fut] = ms_iter
                                pending = set(futures.keys())
                                finished_runs = {}
                                while pending:
                                    _raise_if_cancelled()
                                    done, pending = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
                                    if not done:
                                        continue
                                    for fut in done:
                                        ms_iter = futures[fut]
                                        try:
                                            finished_runs[ms_iter] = fut.result()
                                        except Exception as run_exc:
                                            finished_runs[ms_iter] = {
                                                "ok": False,
                                                "error": str(run_exc),
                                                "run_rms": np.inf,
                                                "run_full": None,
                                                "objective_evaluations": 0,
                                            }
                                        log_progress(f"[MS] run {ms_iter+1}/{ms_runs} finished "
                                                     f"({len(finished_runs)}/{ms_runs}).")
                                # results taken in run order, not completion order: the chosen run
                                # (lowest objective, ties to the lowest index) does not depend on
                                # the number of workers
                                for ms_iter in sorted(finished_runs):
                                    run_result = finished_runs[ms_iter]
                                    _ok = bool(run_result.get("ok", False))
                                    _rms = float(run_result.get("run_rms", np.inf))
                                    _record_start(
                                        ms_iter, payload_seeds.get(ms_iter),
                                        ("completed" if run_result.get("run_full") is not None
                                         and _ms_valid(_rms, run_result.get("run_full")) else "invalid_result")
                                        if _ok else "exception",
                                        _ok and bool(run_result.get("success", False)),
                                        run_result.get("message", "") if _ok else run_result.get("error", ""),
                                        _rms,
                                        execution_mode="parallel",
                                    )
                                    objective_eval_count_total += int(run_result.get("objective_evaluations", 0) or 0)
                                    iter_state["errors"] += int(run_result.get("objective_errors", 0) or 0)
                                    if run_result.get("ok", False):
                                        fval = float(run_result.get("run_rms", np.inf))
                                        run_full = run_result.get("run_full")
                                        current_full = (
                                            np.asarray(run_full, dtype=float).ravel()
                                            if run_full is not None
                                            else None
                                        )
                                        if current_full is not None and _ms_valid(fval, current_full):
                                            ms_results[ms_iter] = (fval, current_full, {
                                                "success": bool(run_result.get("success", False)),
                                                "message": str(run_result.get("message", "")),
                                                "nit": run_result.get("nit")})
                                    else:
                                        log_progress(
                                            f"[DEBUG] optimization run {ms_iter+1}/{ms_runs} failed: "
                                            f"{run_result.get('error', '')}"
                                        )
                                    if ms_runs > 1:
                                        best_msg = f"{min((r[0] for r in ms_results.values()), default=np.inf):.6e}"
                                        log_progress(f"[MS] run {ms_iter+1}/{ms_runs} best={best_msg}")
                        except Exception as parallel_exc:
                            if _is_fit_cancelled(parallel_exc):
                                raise
                            log_progress(f"[MS] parallel fallback to sequential: {parallel_exc}")
                            parallel_enabled = False
                            ms_results.clear()
                            # Parallel starts already recorded stay in the trace; the
                            # sequential rerun is distinguished by execution_mode.
                            multistart_parallel_fallbacks.append({
                                "cycle": int(cycle_count),
                                "reason": f"{type(parallel_exc).__name__}: {parallel_exc}",
                                "parallel_starts_recorded": sum(
                                    1 for r in optimizer_start_records
                                    if r["cycle"] == cycle_count and r["execution_mode"] == "parallel"
                                ),
                            })

                    if not parallel_enabled:
                        for ms_iter, start_free, seed in start_payloads:
                            # Reset iteration state for each run
                            iter_state["best"] = np.inf
                            iter_state["cnt"] = 0
                            run_failed = False
                            try:
                                opt_res = _run_optimizer(start_free, seed)
                                try:
                                    current_full = pack(opt_res.x)
                                    fval = _returned_objective(opt_res)
                                except Exception:
                                    fval = np.inf
                                    current_full = None
                                _record_start(
                                    ms_iter, seed,
                                    "completed" if current_full is not None and _ms_valid(fval, current_full)
                                    else "invalid_result",
                                    getattr(opt_res, "success", False),
                                    getattr(opt_res, "message", ""),
                                    fval,
                                )
                                if current_full is not None and _ms_valid(fval, current_full):
                                    ms_results[ms_iter] = (fval, current_full, {
                                        "success": bool(getattr(opt_res, "success", False)),
                                        "message": str(getattr(opt_res, "message", "")),
                                        "nit": getattr(opt_res, "nit", None)})
                            except Exception as run_exc:
                                if _is_fit_cancelled(run_exc):
                                    raise
                                _record_start(ms_iter, seed, "exception", False, f"{type(run_exc).__name__}: {run_exc}")
                                run_failed = True
                                log_progress(f"[DEBUG] optimization run {ms_iter+1}/{ms_runs} failed: {run_exc}")
                            objective_eval_count_total += int(iter_state.get("cnt", 0))
                            if ms_runs > 1:
                                best_msg = f"{min((r[0] for r in ms_results.values()), default=np.inf):.6e}"
                                log_progress(f"[MS] run {ms_iter+1}/{ms_runs} best={best_msg}")
                            if run_failed:
                                continue
                    ms_selection = select_run({i: r[:2] for i, r in ms_results.items()}, scale=data_scale(dq))
                    if ms_selection["index"] is not None:
                        best_full_params, optimizer_summary = ms_results[ms_selection["index"]][1:]
                    if best_full_params is not None:
                        k_opt_full = best_full_params
                    else:
                        iter_state["best"] = np.inf
                        iter_state["cnt"] = 0
                        _fb_seed = seed_list[0] if seed_list else None
                        try:
                            opt_res = _run_optimizer(k_free0, _fb_seed)
                        except Exception as fb_exc:
                            if not _is_fit_cancelled(fb_exc):
                                _record_start("fallback", _fb_seed, "exception", False,
                                              f"{type(fb_exc).__name__}: {fb_exc}")
                            raise
                        _fb_full = pack(opt_res.x)
                        try:
                            _fb_fun = _returned_objective(opt_res)
                        except Exception:
                            _fb_fun = np.nan
                        _fb_valid = _ms_valid(_fb_fun, _fb_full)
                        _record_start("fallback", _fb_seed, "completed" if _fb_valid else "invalid_result",
                                      getattr(opt_res, "success", False),
                                      getattr(opt_res, "message", ""), _fb_fun)
                        objective_eval_count_total += int(iter_state.get("cnt", 0))
                        if not _fb_valid:
                            # never continue from a non-finite objective or parameters
                            raise RuntimeError("No optimization run produced a valid solution (finite objective "
                                               "and parameters); see the start records.")
                        k_opt_full = _fb_full
                        optimizer_summary = {"success": bool(getattr(opt_res, "success", False)),
                                             "message": str(getattr(opt_res, "message", "")),
                                             "nit": getattr(opt_res, "nit", None)}
                p0_full = k_opt_full
        except Exception as e:
            if _is_fit_cancelled(e):
                raise
            log_progress(f"Optimization cycle failed: {e}")
            param_opt_failed = True
            irls_stop_reason = "optimization_failed"
            optimizer_cycle_success.append(False)
            break
        optimizer_cycle_success.append(bool(optimizer_summary['success']))
        if weights_mode == "unit":
            irls_stop_reason = "unit_weights"
            log_progress("Unit weights: one optimization cycle, no IRLS update.")
            break
        # Update weights
        C_opt = res.concentraciones(k_opt_full)[0]
        dq_fit = project_coeffs_block_onp_frac(
            dq, C_opt, D_cols, mask, stoichiometry=stoich_mat
        )
        residuals_mat = dq - dq_fit
        new_weights = []
        for j in range(dq.shape[1]):
            mj = mask[:, j] & np.isfinite(dq_fit[:, j])
            rj = residuals_mat[mj, j]
            if rj.size > 2:
                sigma_j = np.sqrt(np.mean(rj**2))
                sigma_j = max(sigma_j, 1e-4)
                w_j = 1.0 / (sigma_j**2)
            else:
                w_j = weights_per_signal[j]
            new_weights.append(w_j)
        new_weights = np.array(new_weights)
        diff_w = np.max(np.abs(weights_per_signal - new_weights) / (weights_per_signal + 1e-9))
        weights_per_signal = new_weights
        log_progress(f"Cycle {cycle_count} done. Max weight change: {diff_w:.2%}")
        current_best_rms = iter_state["best"]
        if cycle_count > 1 and np.abs(current_best_rms - old_best_rms) < 1e-6 * old_best_rms:
            irls_stop_reason = "rms_stable"
            log_progress("IRLS stopped: RMS stability criterion (weights change between cycles; convergence is not established).")
            break
        if diff_w < 0.05 and cycle_count > 1:
            irls_stop_reason = "weights_stable"
            log_progress("IRLS stopped: relative weight change below 5% (convergence is not established).")
            break
        old_best_rms = current_best_rms
    stage_times["optimization_s"] = time.perf_counter() - t_opt_start
    # Non-destructive local optimality diagnostic (never changes k): polish the final
    # objective, with the weights actually used, from the reported solution. Powell can
    # stop before the minimum, even reporting success, on correlated 1:2 surfaces.
    local_optimality = {"status": "not_run"}
    if local_optimality_check and not param_opt_failed and free_idx.size:
        saved_weights, saved_state = weights_per_signal, dict(iter_state)
        weights_per_signal = weights_used_for_fit
        log_progress("--- Local optimality check: Nelder–Mead polish from the final point "
                     "(diagnostic; the reported constants are not changed) ---")
        try:
            x_rep = np.asarray(k_opt_full, dtype=float)[free_idx]
            f_rep = float(f_m(x_rep))
            polish = optimize.minimize(
                f_m, x_rep, method="Nelder-Mead", bounds=[bnds[i] for i in free_idx],
                options={"xatol": 1e-7, "fatol": 1e-14, "maxfev": 200 * int(free_idx.size)},
            )
            gap = (f_rep - float(polish.fun)) / float(polish.fun) if float(polish.fun) > 0 else 0.0
            step = float(np.max(np.abs(np.asarray(polish.x, dtype=float) - x_rep)))
            improved = bool(np.isfinite(gap) and gap > 1e-6 and step > 1e-3)
            local_optimality = {
                "status": "improvement_found" if improved else "no_improvement_found",
                "relative_objective_gap": float(gap), "max_abs_step_log10": step,
                "evaluations": int(polish.nfev), "polish_converged": bool(polish.success),
                "note": ("Diagnostic only; constants were not changed. 'no_improvement_found' "
                         "is not a certificate of optimality."),
            }
        except Exception as exc:
            if _is_fit_cancelled(exc):
                raise
            local_optimality = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        finally:
            weights_per_signal = saved_weights
            iter_state.clear(); iter_state.update(saved_state)
    irls_diagnostics = {
        "cycles": cycle_count,
        "stop_reason": irls_stop_reason,
        "max_relative_weight_change": float(diff_w) if diff_w is not None else None,
        "optimizer_success": False if param_opt_failed else bool(optimizer_summary["success"]),
        "optimizer_cycle_success": optimizer_cycle_success,
        "all_optimizer_cycles_success": bool(optimizer_cycle_success) and all(optimizer_cycle_success),
        "optimizer_start_records": optimizer_start_records,
        "multistart_parallel_fallbacks": multistart_parallel_fallbacks,
        "local_optimality": local_optimality,
        "multistart": record_selection(
            multistart_record(ms_info, strategy=optimization_strategy,
                              parallel=bool(multi_start_parallel and int(ms_info["runs"]) > 1)), ms_selection),
    }
    log_progress(f"Objective evaluations (NMR f_m): {int(objective_eval_count_total)}")
    if param_opt_failed:
        # Never report the initial guess as if it were a fitted result: an
        # optimizer/runtime failure here used to echo k0 with success=True.
        log_progress("All optimization runs failed; aborting instead of returning initial values.")
        return sanitize_for_json({
            "success": False,
            "error": ("optimization failed for all runs (invalid optimizer or bounds?); "
                      "the returned result does NOT fall back to the initial values"),
            "results_text": "Optimization failed: no run produced a finite objective value.",
            "objective_evaluations": int(objective_eval_count_total),
            "irls_diagnostics": irls_diagnostics,
            "constants": [],
            "timings": dict(stage_times),
        })
    # 6. Calculate Results & Statistics
    t_post_start = time.perf_counter()
    try:
        C_opt, Co_opt = res.concentraciones(k_opt_full)
        dq_fit = project_coeffs_block_onp_frac(
            dq, C_opt, D_cols, mask, stoichiometry=stoich_mat, rcond=1e-10, ridge=1e-8
        )
        diff_final = dq - dq_fit
        valid_residuals_final = mask & np.isfinite(dq_fit)
        residuals_vec = diff_final[valid_residuals_final].ravel()
        # NaN (not zero) until the uncertainty is actually computed: a failure of the
        # error analysis must never be reported as a perfectly determined constant.
        SE_log10K_full = np.full(np.shape(k_opt_full), np.nan, dtype=float)
        percK_full = np.full(np.shape(k_opt_full), np.nan, dtype=float)
        covfit_val = np.nan
        error_notes = []
        try:
            k_names = [f"K{i+1}" for i in range(len(k_opt_full))]
            err_res = compute_errors_nmr_varpro(
                k_opt_full,
                res,
                dq,
                D_cols,
                modelo,
                nas,
                stoichiometry=stoich_mat,
                mask=mask,
                fixed_mask=fixed_mask,
                weights=weights_used_for_fit,
                rcond=1e-10,
                rcond_cov=1e-10,
                ridge=1e-8,
                ridge_cov=0.0,
                use_projector=True,
                debug=False,
                param_names=k_names,
            )
            stability_diag = err_res.get("stability_diag", {})
            SE_log10K_full = err_res["SE_log10K"]
            percK_full = err_res["percK"]
            covfit_val = err_res["covfit"]
            rms = err_res["rms"]
            residuals_vec = err_res.get("residuals_vec", residuals_vec)
            error_notes = [str(n) for n in err_res.get("notes") or []]
        except Exception as e:
            if _is_fit_cancelled(e):
                raise
            log_progress(f"Error calculando errores: {e}")
            import traceback
            logger.error(traceback.format_exc())
            covfit_val = np.nan
        SE_log10K_full[fixed_mask] = 0.0
        percK_full[fixed_mask] = 0.0
        bound_mask = np.zeros(len(k_opt_full), dtype=bool)
        # Conservative proximity diagnostic, not an active-set/KKT certificate.
        # Powell's default x tolerance is of order 1e-4; do not report symmetric
        # analytic SE near an imposed bound even if its optimum is slightly inside.
        for i, (lb, ub) in enumerate(bnds[:len(k_opt_full)]):
            if fixed_mask[i]:
                continue
            for edge in (lb, ub):
                if np.isfinite(edge) and abs(k_opt_full[i] - edge) <= 1e-4 * max(1.0, abs(edge)):
                    bound_mask[i] = True
        bound_note = None
        if np.any(bound_mask):
            SE_log10K_full[bound_mask] = np.nan
            percK_full[bound_mask] = np.nan
            bound_note = ("One or more fitted parameters are near a bound; symmetric analytic "
                          "uncertainties are not reported. Proximity is not an optimality certificate.")
        _bal_model, _bal_totals = solver_balance_inputs(res)
        scientific_status = build_scientific_status(
            optimizer_success=bool(optimizer_summary.get("success", False)),
            model=_bal_model, totals=_bal_totals, species=Co_opt,
            inner_solver_converged=None,  # shifts: direct linear least squares, no iteration
            inner_failures=int(iter_state.get("errors", 0)),
            objective_evaluations=int(objective_eval_count_total),
            constants_at_bounds=[f"K{i+1}" for i in np.flatnonzero(bound_mask)],
            uncertainty_status="analytic_conditional_on_final_weights",
        )
        optimization_validation = _nmr_optimization_validation(
            solver=res, dq=dq, d_cols=D_cols, mask=mask, stoich_mat=stoich_mat,
            weights=weights_used_for_fit, k_start=k_user_start, k_final=k_opt_full, bounds=bnds,
            fixed_mask=fixed_mask, optimizer=optimizer, optimizer_summary=optimizer_summary,
            scientific_status=scientific_status, trf_runs=trf_runs,
            extra={"irls_cycles": int(cycle_count), "irls_stop_reason": irls_stop_reason,
                   "nelder_mead_polish_status": local_optimality.get("status"),
                   **({} if search_result is None else {
                       "strategy_cycle": 1, "alternative_minima": search_result.alternatives,
                       "strategy_local_runs": int(search_result.local_runs),
                       "strategy_objective_evaluations": int(search_result.objective_evaluations),
                       "strategy_seed": search_result.flags.get("seed"),
                       "profile": search_result.profile})},
            search_strategy=optimization_strategy,
        )
        if scientific_status["scientific_status"] == "invalid":
            free_mask = ~np.asarray(fixed_mask, dtype=bool)  # fixed constants keep SE 0
            SE_log10K_full = np.where(free_mask, np.nan, SE_log10K_full)
            percK_full = np.where(free_mask, np.nan, percK_full)
        rms = np.sqrt(np.mean(residuals_vec**2)) if residuals_vec.size > 0 else 0.0
        dq_vec = dq.ravel()
        dq_fit_vec = dq_fit.ravel()
        residuals_masked = residuals_vec
        SS_res = float(np.sum(residuals_masked**2))
        dq_obs = dq[valid_residuals_final]
        SS_tot = float(np.sum((dq_obs - np.mean(dq_obs))**2))
        lof = 0.0 if SS_tot <= 1e-30 else 100.0 * SS_res / SS_tot
        MAE = float(np.mean(np.abs(residuals_masked)))
        if H is not None:
            dif_en_ct = round(max(100 - (np.sum(C_opt, 1) * 100 / max(H))), 2)
        else:
            dif_en_ct = 0.0
        results_text = format_results_table(
            k_opt_full,
            SE_log10K_full,
            percK_full,
            rms,
            covfit_val,
            lof=lof,
            fixed_mask=fixed_mask,
        )
        if bound_note:
            results_text += f"\n\n>>> WARNING: {bound_note}"
        results_text += "\n\n" + status_text(scientific_status)
        results_text += "\n\n" + validation_text(optimization_validation)
        if 'stability_diag' in locals() and stability_diag:
            status = stability_diag.get("status")
            summary = stability_diag.get("diag_summary", "")
            full = stability_diag.get("diag_full", "")
            if status == "critical":
                results_text += f"\n\n>>> CRITICAL WARNING: Ill-conditioned system ({summary}).\nParameters might not be identifiable. Review correlations/model."
            elif status == "warn":
                results_text += f"\n\n>>> WARNING: Poor conditioning ({summary}).\nHigh correlations might be present."
            if show_stability_diagnostics:
                results_text += f"\n\n{full}"
        local_note = None
        if local_optimality.get("status") == "improvement_found":
            local_note = (
                "Optimizer stopped before a local minimum: a Nelder-Mead polish from the reported "
                f"solution lowered the objective by {100 * local_optimality['relative_objective_gap']:.3g}% "
                f"at a point up to {local_optimality['max_abs_step_log10']:.3g} log units away. Constants "
                "and SE were not changed and should not be trusted; refit from other starts or multistart."
            )
            results_text += f"\n\n>>> WARNING: {local_note}"
        derived_noncoop = None
        if str(model_settings) in ("Non-cooperative", "Statistical") and np.asarray(k_opt_full).size == 1:
            try:
                derived = noncoop_derived_from_logK1(
                    np.asarray(modelo, dtype=float), float(np.asarray(k_opt_full).ravel()[0])
                )
                derived_noncoop = {
                    "N": int(derived["N"]),
                    "logK_by_j": np.asarray(derived["logK_by_j"], dtype=float).tolist(),
                }
                lines = ["", "Derived (Non-cooperative):", "j | log10(Kj)"]
                for j in range(1, int(derived["N"]) + 1):
                    lines.append(f"{j} | {derived['logK_by_j'][j-1]:.6g}")
                results_text += "\n" + "\n".join(lines)
            except Exception:
                derived_noncoop = None
        extra_stats = [
            f"LOF: {lof:.2e} %",
            f"MAE: {MAE:.2e}",
            f"Diferencia en C total (%): {dif_en_ct:.2f}",
            f"Optimizer: {optimizer}",
            f"Algorithm: {algorithm}",
            f"Model settings: {model_settings}",
            f"Weights: {weights_mode}; cycles: {cycle_count}",
            f"Weight iteration stop reason: {irls_stop_reason} (not proof of IRLS convergence).",
            "Analytic uncertainty is conditional on the weights used in the final fit.",
            "Final weights per signal: " + ", ".join(
                f"{name}={weight:.8g}" for name, weight in zip(signal_names, weights_used_for_fit)),
        ]
        results_text += "\n\nEstadísticas:\n" + "\n".join(extra_stats)
        graphs = {}
        t_graph_start = time.perf_counter()
        x_axis_conc = G if G is not None else H
        x_label_conc = f"[{guest_label}] Total (M)" if G is not None else f"[{receptor_label}] Total (M)"
        residuals = dq - dq_fit
        if render_graphs:
            # PNG copies for API users; the GUI draws its pages natively (docs/LAZY_PLOTTING.md)
            graphs['concentrations'] = generate_figure_base64(
                x_axis_conc, C_opt, ":o", "[Species], M", x_label_conc, "Concentration Profile"
            )
            graphs['fit'] = generate_figure2_base64(
                x_axis_conc, dq, dq_fit, "o", ":", "δ (ppm)", x_label_conc, 0.5, "Chemical Shifts Fit"
            )
            graphs['residuals'] = generate_figure_base64(
                x_axis_conc, residuals, "o", "Residuals (ppm)", x_label_conc, "Residuals"
            )
        else:
            graphs = {"concentrations": "", "fit": "", "residuals": ""}
        stage_times["graphs_s"] = time.perf_counter() - t_graph_start
        export_data = {
            "scientific_status": scientific_status,
            "optimization_validation": optimization_validation,
            "modelo": modelo.T.tolist() if modelo is not None else [],
            "C": C_opt.tolist() if C_opt is not None else [],
            "Co": Co_opt.tolist() if Co_opt is not None else [],
            "C_T": C_T.tolist() if C_T is not None else [],
            "Chemical_Shifts": dq.tolist() if dq is not None else [],
            "Calculated_Chemical_Shifts": dq_fit.tolist() if dq_fit is not None else [],
            "k": k_opt_full.tolist() if k_opt_full is not None else [],
            "k_ini": k_initial if k_initial is not None else [],
            "percK": percK_full.tolist() if percK_full is not None else [],
            "SE_log10K": SE_log10K_full.tolist() if SE_log10K_full is not None else [],
            "fixed_mask": fixed_mask.tolist(),
            "active_bound_mask": bound_mask.tolist(),
            "derived_noncoop": derived_noncoop,
            "signal_names": signal_names,
            "column_names": column_names,
            "stoichiometry_map": stoich_mat.tolist() if stoich_mat is not None else [],
            "stats_table": [
                ["RMS", float(rms)],
                ["Error absoluto medio", float(MAE)],
                ["Diferencia en C total (%)", float(dif_en_ct)],
                ["covfit", float(covfit_val)],
                ["LOF", float(lof)],
                ["optimizer", optimizer],
                ["algorithm", algorithm],
                ["objective_evaluations", int(objective_eval_count_total)],
                ["weights_mode", weights_mode],
                ["irls_cycles", cycle_count],
            ] + [[f"weight {name}", float(weight)] for name, weight in zip(signal_names, weights_used_for_fit)],
            "uncertainty_notes": ["Analytic uncertainty is conditional on the weights used in the final fit."]
                                 + error_notes
                                 + ([bound_note] if bound_note else [])
                                 + ([local_note] if local_note else []),
            "local_optimality": local_optimality,
            "weights_used_for_fit": weights_used_for_fit.tolist(),
            "weights_mode": weights_mode,
            "irls_weights_final": weights_used_for_fit.tolist(),
            "irls_weights_proposed_next": weights_per_signal.tolist(),
            "irls_cycles": cycle_count,
            "irls_diagnostics": irls_diagnostics,
            "multistart": irls_diagnostics["multistart"],
            "weighted_ssq_fit": float(np.sum((diff_final[valid_residuals_final] ** 2) *
                np.broadcast_to(weights_used_for_fit[None, :], diff_final.shape)[valid_residuals_final])),
            "unweighted_ssq": SS_res,
            "non_absorbent_species": non_absorbent_species,
            "objective_evaluations": int(objective_eval_count_total),
        }
        log_progress("Procesamiento NMR completado.")
        availablePlots = []
        if dq is not None:
            availablePlots.append({"id": "nmr_shifts_fit", "title": "Chemical shifts fit", "kind": "plotly"})
        if C_opt is not None and len(C_opt) > 0:
            availablePlots.append({"id": "nmr_species_distribution", "title": "Species distribution", "kind": "plotly"})
        if dq is not None:
            availablePlots.append({"id": "nmr_residuals", "title": "Residuals", "kind": "plotly"})
        x_axis_values = (G if G is not None else H).tolist() if (G is not None or H is not None) else []
        x_label = f"[{guest_label}] Total (M)" if G is not None else f"[{receptor_label}] Total (M)"
        def make_signal_id(name):
            return name.replace(' ', '_').replace('(', '').replace(')', '').replace('-', '_')
        residuals_arr = (dq - dq_fit) if dq is not None and dq_fit is not None else np.zeros_like(dq)
        signal_options = []
        signals_data = {}
        for i, sig_name in enumerate(signal_names):
            sig_id = make_signal_id(sig_name)
            signal_options.append({"id": sig_id, "label": sig_name})
            signals_data[sig_id] = {
                "obs": dq[:, i].tolist() if dq is not None else [],
                "fit": dq_fit[:, i].tolist() if dq_fit is not None else [],
                "resid": residuals_arr[:, i].tolist() if residuals_arr is not None else [],
            }
        species_labels = [f"sp{j+1}" for j in range(C_opt.shape[1])] if C_opt is not None else []
        species_options = [{"id": sp, "label": sp} for sp in species_labels]
        C_by_species = {}
        for j, sp_label in enumerate(species_labels):
            C_by_species[sp_label] = C_opt[:, j].tolist() if C_opt is not None else []
        axis_options = [{"id": "titrant_total", "label": x_label}]
        axis_vectors = {"titrant_total": x_axis_values}
        for j, sp_label in enumerate(species_labels):
            axis_options.append({"id": f"species:{sp_label}", "label": f"[{sp_label}]"})
            axis_vectors[f"species:{sp_label}"] = C_opt[:, j].tolist() if C_opt is not None else []
        nmr_plot_data = {
            "nmr_shifts_fit": {
                "x": x_axis_values,
                "xLabel": x_label,
                "signalOptions": signal_options,
                "signals": signals_data,
            },
            "nmr_species_distribution": {
                "axisOptions": axis_options,
                "axisVectors": axis_vectors,
                "speciesOptions": species_options,
                "C_by_species": C_by_species,
                "x_default": x_axis_values,
            },
            "nmr_residuals": {
                "x": x_axis_values,
                "xLabel": x_label,
                "signalOptions": signal_options,
                "signals": signals_data,
            },
        }
        post_elapsed = time.perf_counter() - t_post_start
        stage_times["postprocess_s"] = max(0.0, post_elapsed - stage_times["graphs_s"])
        stage_times["total_s"] = time.perf_counter() - t_total_start
        export_data["timings"] = dict(stage_times)
        log_progress(
            "Timing (s): parse={parse_s:.3f} solver={solver_s:.3f} opt={optimization_s:.3f} "
            "post={postprocess_s:.3f} graphs={graphs_s:.3f} total={total_s:.3f}".format(**stage_times)
        )
        constants = []
        for i in range(len(k_opt_full)):
            is_fixed = bool(fixed_mask[i]) if fixed_mask is not None else False
            se_val = 0.0 if is_fixed else float(SE_log10K_full[i]) if np.isfinite(SE_log10K_full[i]) else None
            perc_val = 0.0 if is_fixed else float(percK_full[i]) if np.isfinite(percK_full[i]) else None
            constants.append({
                "name": f"K{i+1}",
                "log10K": float(k_opt_full[i]),
                "SE_log10K": se_val,
                "percent_error": perc_val,
                "fixed": is_fixed,
            })
        return sanitize_for_json({
            "success": True,
            "results_text": results_text,
            "graphs": graphs,
            "availablePlots": availablePlots,
            "plotData": {"nmr": nmr_plot_data},
            "export_data": export_data,
            "timings": dict(stage_times),
            "objective_evaluations": int(objective_eval_count_total),
            "optimizer_result": optimizer_summary,
            "weights_mode": weights_mode,
            "final_weights_per_signal": dict(zip(signal_names, weights_used_for_fit.tolist())),
            "irls_cycles": cycle_count,
            "irls_diagnostics": irls_diagnostics,
            "scientific_status": scientific_status,
            "optimization_validation": optimization_validation,
            "constants": constants,
            "derived_noncoop": export_data.get("derived_noncoop"),
            "stability_status": stability_diag.get("status") if 'stability_diag' in locals() else None,
            "condition_number": stability_diag.get("cond_jjt") if 'stability_diag' in locals() else None,
            "stability_indicator": stability_diag.get("stability_indicator") if 'stability_diag' in locals() else None,
            "diagnostics_summary": stability_diag.get("diag_summary") if 'stability_diag' in locals() else None,
            "diagnostics_full": stability_diag.get("diag_full") if 'stability_diag' in locals() else None,
        })
    except Exception as e:
        if _is_fit_cancelled(e):
            raise
        logger.exception("Error calculating NMR results")
        return {"error": f"Error calculating results: {str(e)}"}

def list_sheets_from_bytes(file_bytes: bytes) -> List[str]:
    """Return available sheet names from an Excel workbook."""
    xl = pd.ExcelFile(io.BytesIO(file_bytes))
    return xl.sheet_names

def list_columns_from_bytes(file_bytes: bytes, sheet_name: str) -> List[str]:
    """Return column headers for a given sheet."""
    df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name, nrows=0)
    return list(df.columns)
