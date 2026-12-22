# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence
import re
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from hmfit_core.acid_base import (
    AcidBaseSystem,
    predict_nmr_acid_base,
    predict_spectroscopy_acid_base,
    update_system_from_parameter_vector,
    NMRAcidBaseDataset,
    SpectroscopicAcidBaseDataset,
    log_beta_to_pka,
    pka_to_log_beta,
    nmr_acid_base_residuals,
    spectroscopy_acid_base_residuals,
)
from hmfit_core.acid_base_model_utils import acid_base_system_from_model
from hmfit_core.potentiometry import PotentiometryExperiment, potentiometry_residuals
from hmfit_core.utils.errors import (
    bootstrap_accounting,
    bootstrap_accounting_lines,
    bootstrap_full_refit,
    bootstrap_linearized_wild,
    block_wild_multipliers,
    bootstrap_quality_notes,
    build_identifiability_report,
    hc1_rescale_factor,
    linearized_covariance,
    percent_metrics_from_log10K,
    t_quantile,
)

_PKA_RE = re.compile(r"^pka(?:[_\-\s]*|\[)?(\d+)\]?$", re.IGNORECASE)
_LOGBETA_RE = re.compile(
    r"^(?:log[_\-\s]*beta|logbeta|beta)(?:[_\-\s]*|\[)?(\d+)\]?$",
    re.IGNORECASE,
)


def _array_or_empty(value: Any) -> np.ndarray:
    """None -> empty float array; anything else -> float ndarray (never `value or []`,
    whose truth test raises for NumPy arrays with more than one element)."""
    if value is None:
        return np.zeros(0, dtype=float)
    return np.asarray(value, dtype=float)


def _as_float_vector(values: Sequence[float] | np.ndarray | None, *, name: str) -> np.ndarray:
    arr = np.asarray([] if values is None else values, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} is empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    return arr


def _normalize_fixed_mask(fixed_mask: Sequence[bool] | np.ndarray | None, size: int) -> np.ndarray:
    """None or empty -> nothing fixed; otherwise exactly one entry per parameter."""
    if fixed_mask is None:
        return np.zeros(size, dtype=bool)
    mask = np.asarray(fixed_mask, dtype=bool).reshape(-1)
    if mask.size == 0:
        return np.zeros(size, dtype=bool)
    if mask.size != size:
        raise ValueError(
            f"fixed_mask has {mask.size} entries but there are {size} parameters."
        )
    return mask


def _normalize_bounds(bounds: Any, size: int) -> tuple[np.ndarray, np.ndarray]:
    lower = np.full(size, -np.inf, dtype=float)
    upper = np.full(size, np.inf, dtype=float)
    if bounds is None:
        return lower, upper
    if isinstance(bounds, Mapping):
        picked = bounds.get("pairs")
        if picked is None:
            picked = bounds.get("bounds")
        bounds = [] if picked is None else picked
    if isinstance(bounds, tuple) and len(bounds) == 2:
        left, right = bounds
        left_arr = np.asarray(left, dtype=float).reshape(-1)
        right_arr = np.asarray(right, dtype=float).reshape(-1)
        if left_arr.size == 1:
            left_arr = np.full(size, float(left_arr[0]), dtype=float)
        if right_arr.size == 1:
            right_arr = np.full(size, float(right_arr[0]), dtype=float)
        if left_arr.size != size or right_arr.size != size:
            raise ValueError("Bounds must have one entry per parameter.")
        lower[:] = left_arr
        upper[:] = right_arr
    else:
        rows = list(bounds) if bounds is not None else []
        for idx in range(min(size, len(rows))):
            row = rows[idx]
            if isinstance(row, Mapping):
                lo = row.get("min")
                hi = row.get("max")
            else:
                seq = [] if row is None else list(np.asarray(row, dtype=object).reshape(-1))
                lo = seq[0] if len(seq) >= 1 else None
                hi = seq[1] if len(seq) >= 2 else None
            if lo is not None and lo != "":
                lower[idx] = float(lo)
            if hi is not None and hi != "":
                upper[idx] = float(hi)
    if np.any(np.isnan(lower)) or np.any(np.isnan(upper)):
        raise ValueError("Bounds contain NaN.")
    bad = np.where(lower > upper)[0]
    if bad.size:
        raise ValueError(
            "Invalid bounds (lower > upper) for parameter index(es): "
            + ", ".join(str(int(i) + 1) for i in bad)
        )
    return lower, upper


def _match_param_index(pattern: re.Pattern[str], name: str) -> int | None:
    match = pattern.match(str(name).strip())
    if not match:
        return None
    idx = int(match.group(1)) - 1
    return idx if idx >= 0 else None


def _cov_to_corr(cov: np.ndarray) -> np.ndarray:
    if cov.size == 0:
        return np.empty((0, 0), dtype=float)
    diag = np.clip(np.diag(cov), 0.0, np.inf)
    scale = np.sqrt(diag)
    denom = np.outer(scale, scale)
    corr = np.zeros_like(cov, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.divide(cov, denom, out=np.zeros_like(cov, dtype=float), where=denom > 0.0)
    corr = np.nan_to_num(corr, nan=0.0)
    corr = np.clip(corr, -1.0, 1.0)
    for idx in range(corr.shape[0]):
        corr[idx, idx] = 1.0
    return corr


def _lower_triangular_ones(n: int) -> np.ndarray:
    return np.tril(np.ones((n, n), dtype=float))


def _first_difference_matrix(n: int) -> np.ndarray:
    out = np.zeros((n, n), dtype=float)
    if n <= 0:
        return out
    out[0, 0] = 1.0
    for idx in range(1, n):
        out[idx, idx] = 1.0
        out[idx, idx - 1] = -1.0
    return out


def propagate_pka_to_log_beta(
    pka_values: Sequence[float] | np.ndarray,
    covariance_pka: Sequence[Sequence[float]] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pka = np.asarray(pka_values, dtype=float).reshape(-1)
    cov = np.asarray(covariance_pka, dtype=float)
    if cov.shape != (pka.size, pka.size):
        raise ValueError("covariance_pka shape does not match pKa vector.")
    transform = _lower_triangular_ones(pka.size)
    log_beta = transform @ pka
    cov_log_beta = transform @ cov @ transform.T
    return log_beta, cov_log_beta, transform


def propagate_log_beta_to_pka(
    log_beta_values: Sequence[float] | np.ndarray,
    covariance_log_beta: Sequence[Sequence[float]] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    log_beta = np.asarray(log_beta_values, dtype=float).reshape(-1)
    cov = np.asarray(covariance_log_beta, dtype=float)
    if cov.shape != (log_beta.size, log_beta.size):
        raise ValueError("covariance_log_beta shape does not match log_beta vector.")
    transform = _first_difference_matrix(log_beta.size)
    pka = transform @ log_beta
    cov_pka = transform @ cov @ transform.T
    return pka, cov_pka, transform


def _acid_base_constant_info(
    parameter_names: Sequence[str],
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    names = [str(name) for name in parameter_names]
    ctx = dict(context or {})
    explicit_indices = ctx.get("constant_parameter_indices")
    if explicit_indices is not None:
        indices = [int(idx) for idx in explicit_indices]
    else:
        pka_hits: list[tuple[int, int]] = []
        lb_hits: list[tuple[int, int]] = []
        for param_pos, name in enumerate(names):
            pka_idx = _match_param_index(_PKA_RE, name)
            if pka_idx is not None:
                pka_hits.append((param_pos, pka_idx))
                continue
            lb_idx = _match_param_index(_LOGBETA_RE, name)
            if lb_idx is not None:
                lb_hits.append((param_pos, lb_idx))
        primary_space = str(ctx.get("primary_constant_space") or "").strip().lower()
        hits = pka_hits
        if primary_space == "log_beta":
            hits = lb_hits
        elif not hits and lb_hits:
            hits = lb_hits
            primary_space = "log_beta"
        else:
            primary_space = "pka"
        hits = sorted(hits, key=lambda item: item[1])
        indices = [param_pos for param_pos, _ in hits]
    if not indices:
        count = int(ctx.get("n_acid_base_constants") or 0)
        indices = list(range(min(count, len(names))))
    primary_space = str(ctx.get("primary_constant_space") or "pka").strip().lower()
    if primary_space not in {"pka", "log_beta"}:
        primary_space = "pka"
    labels = [names[idx] for idx in indices]
    return {
        "indices": indices,
        "labels": labels,
        "primary_space": primary_space,
    }


def _finite_difference_jacobian(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    theta_hat: np.ndarray,
    *,
    fixed_mask: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    rel_step: float = 1e-6,
    abs_step: float = 1e-8,
) -> np.ndarray:
    theta = np.asarray(theta_hat, dtype=float).reshape(-1)
    base = np.asarray(residual_fn(theta), dtype=float).reshape(-1)
    nobs = base.size
    npar = theta.size
    lower, upper = bounds
    jac = np.zeros((nobs, npar), dtype=float)
    for idx in range(npar):
        if fixed_mask[idx]:
            continue
        step = max(abs(theta[idx]) * rel_step, abs_step)
        step_plus = min(step, max(upper[idx] - theta[idx], 0.0)) if np.isfinite(upper[idx]) else step
        step_minus = min(step, max(theta[idx] - lower[idx], 0.0)) if np.isfinite(lower[idx]) else step
        if step_plus > 0.0 and step_minus > 0.0:
            plus = theta.copy()
            minus = theta.copy()
            plus[idx] += step_plus
            minus[idx] -= step_minus
            r_plus = np.asarray(residual_fn(plus), dtype=float).reshape(-1)
            r_minus = np.asarray(residual_fn(minus), dtype=float).reshape(-1)
            jac[:, idx] = (r_plus - r_minus) / (step_plus + step_minus)
        elif step_plus > 0.0:
            plus = theta.copy()
            plus[idx] += step_plus
            r_plus = np.asarray(residual_fn(plus), dtype=float).reshape(-1)
            jac[:, idx] = (r_plus - base) / step_plus
        elif step_minus > 0.0:
            minus = theta.copy()
            minus[idx] -= step_minus
            r_minus = np.asarray(residual_fn(minus), dtype=float).reshape(-1)
            jac[:, idx] = (base - r_minus) / step_minus
        else:
            jac[:, idx] = 0.0
    return jac


def _parameter_percent_error(
    name: str,
    estimate: float,
    se: float,
) -> float | None:
    if not np.isfinite(estimate) or not np.isfinite(se):
        return None
    if _match_param_index(_LOGBETA_RE, name) is not None:
        return float(100.0 * np.log(10.0) * se)
    return None


def _linear_metrics_from_log_beta(values: np.ndarray, se_values: np.ndarray) -> dict[str, np.ndarray]:
    metrics = percent_metrics_from_log10K(values, se_values)
    return {
        "linear_value": np.asarray(metrics["K"], dtype=float),
        "se_linear": np.asarray(metrics["SE_K"], dtype=float),
        "percent_error": np.asarray(metrics["perc_linear"], dtype=float),
    }


def _linear_metrics_from_pka(values: np.ndarray, se_values: np.ndarray) -> dict[str, np.ndarray]:
    ka = np.power(10.0, -values)
    rel = np.log(10.0) * se_values
    return {
        "linear_value": ka,
        "se_linear": ka * rel,
        "percent_error": 100.0 * rel,
    }


def _all_fixed_result(parameter_names: Sequence[str], theta_hat: np.ndarray, residuals: np.ndarray) -> dict[str, Any]:
    p = theta_hat.size
    warnings.warn("All parameters are fixed; returning zero uncertainty estimates.", UserWarning)
    stability_diag = {
        "status": "warn",
        "cond_jjt": 1.0,
        "diag_summary": "All parameters are fixed; uncertainty estimates are zero.",
        "diag_full": "All parameters are fixed; covariance and correlation are not informative.",
        "max_abs_corr": 0.0,
        "rank_eff": 0,
        "p_free": 0,
        "high_corr_pairs": [],
        "stability_indicator": {
            "status": "warn",
            "label": "All fixed",
            "icon": "⚠️",
            "cond": 1.0,
            "max_abs_corr": 0.0,
            "rank_eff": 0,
            "p_free": 0,
            "reasons": ["all fixed"],
        },
    }
    return {
        "theta_hat": theta_hat,
        "param_names": list(parameter_names),
        "residuals": residuals,
        "jacobian": np.zeros((residuals.size, p), dtype=float),
        "covariance_matrix": np.zeros((p, p), dtype=float),
        "correlation_matrix": np.full((p, p), np.nan, dtype=float),
        "se": np.zeros(p, dtype=float),
        "nobs": int(residuals.size),
        "p_free": 0,
        "dof": int(residuals.size),
        "sse": float(np.sum(residuals**2)),
        "s2": float(np.sum(residuals**2) / max(int(residuals.size), 1)),
        "rms": float(np.sqrt(np.mean(residuals**2))) if residuals.size else 0.0,
        "stability_diag": stability_diag,
        "samples": None,
        "bootstrap_summary": None,
    }


def compute_errors_acid_base(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    theta_hat: Sequence[float] | np.ndarray,
    parameter_names: Sequence[str],
    fixed_mask: Sequence[bool] | np.ndarray | None = None,
    bounds: Any = None,
    method: str = "analytic",
    options: Mapping[str, Any] | None = None,
    progress_cb=None,
    cancel_cb=None,
) -> dict[str, Any]:
    opts = dict(options or {})
    theta = _as_float_vector(theta_hat, name="theta_hat")
    param_names = [str(name) for name in parameter_names]
    if len(param_names) != theta.size:
        raise ValueError("parameter_names length does not match theta_hat.")
    fixed = _normalize_fixed_mask(fixed_mask, theta.size)
    bounds_norm = _normalize_bounds(bounds, theta.size)
    residuals = np.asarray(residual_fn(theta), dtype=float).reshape(-1)
    if residuals.size == 0:
        raise ValueError("Residual function returned an empty vector.")
    if not np.all(np.isfinite(residuals)):
        raise ValueError("Residual function returned non-finite values.")

    free_idx = np.where(~fixed)[0]
    if free_idx.size == 0:
        result = _all_fixed_result(param_names, theta, residuals)
    else:
        jacobian = opts.get("jacobian")
        if jacobian is not None:
            J_full = np.asarray(jacobian, dtype=float)
            if J_full.ndim != 2 or J_full.shape[0] != residuals.size or J_full.shape[1] != theta.size:
                J_full = None
        else:
            J_full = None
        if J_full is None:
            J_full = _finite_difference_jacobian(
                residual_fn,
                theta,
                fixed_mask=fixed,
                bounds=bounds_norm,
                rel_step=float(opts.get("fd_rel_step", 1e-6) or 1e-6),
                abs_step=float(opts.get("fd_abs_step", 1e-8) or 1e-8),
            )
        J_free = np.asarray(J_full[:, free_idx], dtype=float)
        jtj = J_free.T @ J_free
        nobs = int(residuals.size)
        p_free = int(free_idx.size)
        n_linear = int(opts.get("n_linear", 0) or 0)
        sse = float(np.sum(residuals**2))
        # Linear observation coefficients (pure-species signals / limiting shifts) are
        # eliminated by projection but are fitted parameters and consume dof. dof <= 0 or a
        # rank-deficient Jacobian yield NaN uncertainties with an explicit note, never zeros.
        lin = linearized_covariance(J_free, sse, nobs, n_linear)
        dof = lin["dof"]
        s2 = lin["s2"]
        cov_free = lin["cov"]
        cov_full = np.zeros((theta.size, theta.size), dtype=float)
        cov_full[np.ix_(free_idx, free_idx)] = cov_free
        d_full = np.diag(cov_full)
        se = np.where(np.isfinite(d_full), np.sqrt(np.clip(d_full, 0.0, np.inf)), np.nan)
        corr = _cov_to_corr(np.nan_to_num(cov_full))
        nonid_full = np.zeros(theta.size, dtype=bool)
        nonid_full[free_idx] = lin["nonidentifiable"]
        corr[nonid_full, :] = np.nan
        corr[:, nonid_full] = np.nan
        stability_diag = build_identifiability_report(
            jtj, np.nan_to_num(cov_free), param_names=[param_names[i] for i in free_idx]
        )
        if lin["notes"]:
            stability_diag = dict(stability_diag)
            stability_diag["notes"] = list(lin["notes"])
        result = {
            "theta_hat": theta,
            "param_names": param_names,
            "residuals": residuals,
            "jacobian": J_full,
            "covariance_matrix": cov_full,
            "correlation_matrix": corr,
            "se": se,
            "nobs": nobs,
            "p_free": p_free,
            "dof": dof,
            "n_linear": n_linear,
            "sse": sse,
            "s2": float(s2),
            "rms": float(np.sqrt(np.mean(residuals**2))),
            "stability_diag": stability_diag,
            "samples": None,
            "bootstrap_summary": None,
            "nonidentifiable": nonid_full,
            "notes": list(lin["notes"]),
        }

    if method == "analytic":
        return result

    if method == "bootstrap_onestep":
        raise NotImplementedError("Bootstrap (one-step LM) is not available for acid-base fits yet.")

    free_idx = np.where(~fixed)[0]
    if method == "bootstrap_linear":
        if free_idx.size == 0:
            samples = np.tile(theta, (int(opts.get("B", 0) or 0), 1))
        else:
            boot = bootstrap_linearized_wild(
                theta[free_idx],
                np.asarray(result["jacobian"], dtype=float)[:, free_idx].T,
                result["residuals"],
                int(opts.get("B", 500) or 500),
                seed=opts.get("seed"),
                wild=str(opts.get("wild") or "rademacher"),
                rcond=float(opts.get("rcond", 1e-12) or 1e-12),
                ridge=0.0,
                groups=opts.get("groups") if str(opts.get("wild_block") or "row") == "row" else None,
                n_linear=int(opts.get("n_linear", 0) or 0),
            )
            samples = np.tile(theta, (boot["samples"].shape[0], 1))
            samples[:, free_idx] = np.asarray(boot["samples"], dtype=float)
        result["samples"] = samples
        result["bootstrap_summary"] = None
        return result

    if method != "bootstrap_full_refit_audit":
        raise ValueError(f"Unsupported acid-base error method: {method}")

    make_data_star_fn = opts.get("make_data_star_fn")
    refit_from_data = opts.get("refit_from_data")
    if not callable(make_data_star_fn):
        raise ValueError("Missing make_data_star_fn for acid-base bootstrap refit.")
    if not callable(refit_from_data):
        raise ValueError("Missing refit_from_data for acid-base bootstrap refit.")
    boot_summary = bootstrap_full_refit(
        theta,
        make_data_star_fn,
        refit_from_data,
        int(opts.get("B", 50) or 50),
        seed=opts.get("seed"),
        wild=str(opts.get("wild") or "rademacher"),
        # None: the main fit's settings (custom refit limits only when the user asks)
        max_iter=None if opts.get("max_iter") is None else int(opts["max_iter"]),
        tol=None if opts.get("tol") is None else float(opts["tol"]),
        fail_policy=str(opts.get("fail_policy") or "skip"),
        progress_cb=progress_cb,
        cancel_cb=cancel_cb,
        strategy=str(opts.get("bootstrap_strategy") or "standard"),
        strategy_options={"n_starts": int(opts.get("n_starts", 5) or 5),
                          "bounds": list(zip(*_normalize_bounds(bounds, theta.size))),
                          "fixed_mask": fixed.tolist()},
        execution={"policy": str(opts.get("execution_policy") or "auto"), "workers": opts.get("workers")},
        confirm_cb=opts.get("confirm_cb"),
    )
    result["samples"] = np.asarray(boot_summary.get("samples"), dtype=float)
    result["bootstrap_summary"] = boot_summary
    return result


def _stability_classification(diag: Mapping[str, Any]) -> str:
    status = str(diag.get("status") or "").strip().lower()
    if status == "excellent":
        return "stable"
    if status == "warn":
        return "warning"
    if status == "critical":
        return "ill-conditioned"
    return status or "unknown"


def residual_serial_correlation(context: Mapping[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """
    Lag-1 autocorrelation of the fit residuals along the titration order (titrant volume
    for potentiometry, pH for spectroscopy/NMR) and its warning text ("" if none).

    Uses the observed and calculated values stored in the errors context, so the Errors tab,
    the fit report and the export all describe the same residuals.
    """
    from hmfit_core.utils.residual_diagnostics import lag1_autocorrelation, serial_correlation_note

    dataset = dict(context.get("dataset") or {})
    kind = str(context.get("analysis_kind") or "").strip().lower()
    try:
        if kind == "potentiometry":
            use_emf = str(dataset.get("observed_kind") or "ph") == "emf"
            observed = dataset.get("E_mV_observed") if use_emf else dataset.get("pH_observed")
            fitted = dataset.get("E_mV_calculated") if use_emf else dataset.get("pH_calculated")
            order, label = dataset.get("volume_mL"), "the titrant volume"
        elif kind == "spectroscopy":
            observed, fitted = dataset.get("signal_observed"), dataset.get("signal_calculated")
            order, label = dataset.get("pH"), "pH"
        elif kind == "nmr":
            observed, fitted = dataset.get("shifts_observed"), dataset.get("shifts_calculated")
            order, label = dataset.get("pH"), "pH"
        else:
            return None, ""
        if observed is None or fitted is None:
            return None, ""
        obs = np.asarray(observed, dtype=float)
        fit = np.asarray(fitted, dtype=float)
        if obs.size == 0 or obs.size != fit.size:
            return None, ""
        resid = obs - fit.reshape(obs.shape)
        order_arr = None
        if order is not None:
            order_arr = np.asarray(order, dtype=float).reshape(-1)
            if order_arr.size != resid.shape[0] or not np.all(np.isfinite(order_arr)):
                order_arr = None
        diag = lag1_autocorrelation(resid, order=order_arr)
    except Exception:
        return None, ""
    return diag, serial_correlation_note(diag, label)


def _acid_base_notes(
    context: Mapping[str, Any],
    *,
    pka_values: np.ndarray,
    corr: np.ndarray,
    parameter_names: list[str],
    stability_diag: Mapping[str, Any],
    nobs: int,
    p_free: int,
) -> list[str]:
    notes: list[str] = []
    dataset = dict(context.get("dataset") or {})
    analysis_kind = str(context.get("analysis_kind") or "").strip().lower()

    pH_axis = None
    if dataset.get("pH") is not None:
        pH_axis = np.asarray(dataset.get("pH"), dtype=float).reshape(-1)
    elif dataset.get("pH_calculated") is not None:
        pH_axis = np.asarray(dataset.get("pH_calculated"), dtype=float).reshape(-1)
    elif dataset.get("pH_observed") is not None:
        pH_axis = np.asarray(dataset.get("pH_observed"), dtype=float).reshape(-1)
    if pH_axis is not None and pH_axis.size:
        pH_axis = pH_axis[np.isfinite(pH_axis)]
    if pH_axis is not None and pH_axis.size:
        pH_min = float(np.min(pH_axis))
        pH_max = float(np.max(pH_axis))
        for idx, value in enumerate(pka_values):
            if value < pH_min - 1.0 or value > pH_max + 1.0:
                notes.append(
                    f"pKa{idx + 1} lies outside the sampled transition region ({pH_min:.2f} to {pH_max:.2f} pH)."
                )

    if p_free > 0 and p_free >= max(2, nobs // 8):
        notes.append("Too many protonation steps or local parameters are being fitted relative to the amount of data.")

    high_pairs = list(stability_diag.get("high_corr_pairs") or [])
    for left, right, value in high_pairs:
        left_name = str(left).lower()
        right_name = str(right).lower()
        if left_name.startswith("pka") and right_name.startswith("pka"):
            notes.append(f"{left} and {right} are highly correlated (r={float(value):.3f}).")
        if {"electrode_e0", "electrode_slope"} & {left_name, right_name}:
            notes.append(f"Electrode parameters and acid-base constants are strongly correlated ({left}, {right}, r={float(value):.3f}).")
        if "pkw" in {left_name, right_name}:
            notes.append(f"pKw is strongly correlated with another fitted constant ({left}, {right}, r={float(value):.3f}).")

    if analysis_kind == "potentiometry" and dataset.get("pH_calculated") is not None:
        calc_pH = np.asarray(dataset.get("pH_calculated"), dtype=float).reshape(-1)
        calc_pH = calc_pH[np.isfinite(calc_pH)]
        if calc_pH.size >= 3:
            curvature = np.max(np.abs(np.diff(calc_pH, n=2)))
            if curvature < 0.02:
                notes.append("Potentiometric data show limited curvature, which weakens pKa identifiability.")

    if analysis_kind == "potentiometry" and pka_values.size and np.any(pka_values >= 10.0):
        lowered = [str(name).lower() for name in parameter_names]
        if "pkw" in lowered:
            pkw_idx = lowered.index("pkw")
            for idx, value in enumerate(pka_values):
                if value >= 10.0:
                    corr_val = abs(float(corr[idx, pkw_idx])) if corr.size else 0.0
                    if corr_val >= 0.95:
                        notes.append(
                            f"High-pH pKa{idx + 1} is strongly correlated with pKw (|r|={corr_val:.3f})."
                        )
    _diag, serial_note = residual_serial_correlation(context)
    if serial_note:
        notes.append(serial_note)
    return notes


def _summarize_constant_table(
    labels: list[str],
    estimate: np.ndarray,
    se: np.ndarray,
    ci_2p5: np.ndarray,
    ci_97p5: np.ndarray,
    ci_16: np.ndarray | None,
    ci_84: np.ndarray | None,
) -> pd.DataFrame:
    data: dict[str, Any] = {
        "Parameter": labels,
        "Estimate": estimate,
        "SE": se,
        "CI 2.5": ci_2p5,
        "CI 97.5": ci_97p5,
    }
    if ci_16 is not None and ci_84 is not None:
        data["CI 16"] = ci_16
        data["CI 84"] = ci_84
    return pd.DataFrame(data)


def _expand_with_fixed_constants(
    raw: dict[str, Any], context: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Insert acid-base constants that were held fixed *outside* the parameter vector.

    Potentiometry removes fixed pKa from the optimised vector entirely (the residual
    function only sees the fitted subset). Uncertainties are therefore computed on that
    subset, and the fixed constants are re-inserted here so every technique reports the
    same table: fixed entries carry SE = 0, zero covariance, undefined (NaN)
    correlations, a degenerate interval at the value and ``Fixed = Yes``.
    """
    fixed_constants = list(context.get("fixed_constants") or [])
    if not fixed_constants:
        return raw, dict(context)
    theta = np.asarray(raw["theta_hat"], dtype=float).reshape(-1)
    names = [str(name) for name in raw["param_names"]]
    n_fit = theta.size
    fixed_mask_fit = _normalize_fixed_mask(context.get("fixed_mask"), n_fit)
    n_const = int(context.get("n_acid_base_constants") or 0)
    fixed_by_index = {int(item["index"]): item for item in fixed_constants}
    fitted_pos = {name: pos for pos, name in enumerate(names)}
    order: list[tuple[str, int | None, float]] = []  # (name, source position or None, value)
    for idx in range(n_const):
        if idx in fixed_by_index:
            item = fixed_by_index[idx]
            order.append((str(item["name"]), None, float(item["value"])))
        else:
            name = f"pKa{idx + 1}"
            if name not in fitted_pos:
                raise ValueError(f"Constant {name} is neither fitted nor listed as fixed.")
            order.append((name, fitted_pos[name], float(theta[fitted_pos[name]])))
    used = {pos for _, pos, _ in order if pos is not None}
    for pos, name in enumerate(names):
        if pos not in used:
            order.append((name, pos, float(theta[pos])))
    src = np.asarray([-1 if pos is None else pos for _, pos, _ in order], dtype=int)
    keep = src >= 0
    n_all = src.size

    def _vec(values, fill):
        values = np.asarray(values, dtype=float).reshape(-1)
        out = np.full(n_all, fill, dtype=float)
        out[keep] = values[src[keep]]
        return out

    def _mat(values, fill_fixed):
        values = np.asarray(values, dtype=float)
        out = np.full((n_all, n_all), fill_fixed, dtype=float)
        out[np.ix_(keep, keep)] = values[np.ix_(src[keep], src[keep])]
        return out

    expanded = dict(raw)
    expanded["theta_hat"] = np.asarray([value for _, _, value in order], dtype=float)
    expanded["param_names"] = [name for name, _, _ in order]
    expanded["se"] = _vec(raw["se"], 0.0)
    expanded["covariance_matrix"] = _mat(raw["covariance_matrix"], 0.0)
    corr = _mat(raw["correlation_matrix"], np.nan)
    expanded["correlation_matrix"] = corr
    if raw.get("nonidentifiable") is not None:
        nonid = np.zeros(n_all, dtype=bool)
        nonid[keep] = np.asarray(raw["nonidentifiable"], dtype=bool).reshape(-1)[src[keep]]
        expanded["nonidentifiable"] = nonid
    samples = raw.get("samples")
    if samples is not None and np.asarray(samples).size:
        samples = np.asarray(samples, dtype=float)
        full = np.tile(expanded["theta_hat"], (samples.shape[0], 1))
        full[:, keep] = samples[:, src[keep]]
        expanded["samples"] = full
    ctx = dict(context)
    mask = np.ones(n_all, dtype=bool)
    mask[keep] = fixed_mask_fit[src[keep]]
    ctx["fixed_mask"] = mask.tolist()
    ctx["constant_parameter_indices"] = list(range(n_const))
    ctx["theta_hat"] = expanded["theta_hat"].tolist()
    ctx["parameter_names"] = expanded["param_names"]
    return expanded, ctx


def _build_acid_base_output(
    raw: dict[str, Any],
    context: Mapping[str, Any],
    method: str,
    options: Mapping[str, Any],
) -> dict[str, Any]:
    theta_hat = np.asarray(raw["theta_hat"], dtype=float).reshape(-1)
    param_names = [str(name) for name in raw["param_names"]]
    fixed_mask = _normalize_fixed_mask(context.get("fixed_mask"), theta_hat.size)
    se = np.asarray(raw["se"], dtype=float).reshape(-1)
    cov = np.asarray(raw["covariance_matrix"], dtype=float)
    corr = np.asarray(raw["correlation_matrix"], dtype=float)
    bootstrap_samples = raw.get("samples")
    include_16_84 = bool(options.get("include_16_84", False))
    # Student-t quantiles with the residual degrees of freedom.
    z95 = t_quantile(raw.get("dof"), 0.975)
    z68 = t_quantile(raw.get("dof"), 0.8413447460685429)

    if method == "analytic" or bootstrap_samples is None or np.asarray(bootstrap_samples).size == 0:
        ci_2p5 = theta_hat - z95 * se
        ci_97p5 = theta_hat + z95 * se
        ci_16 = theta_hat - z68 * se if include_16_84 else None
        ci_84 = theta_hat + z68 * se if include_16_84 else None
        summary_median = theta_hat.copy()
        sample_corr = corr
        sample_count = None
        n_success = None
        n_fail = None
    else:
        samples = np.asarray(bootstrap_samples, dtype=float)
        summary_median = np.median(samples, axis=0)
        ci_2p5 = np.percentile(samples, 2.5, axis=0)
        ci_97p5 = np.percentile(samples, 97.5, axis=0)
        ci_16 = np.percentile(samples, 16.0, axis=0) if include_16_84 else None
        ci_84 = np.percentile(samples, 84.0, axis=0) if include_16_84 else None
        se = np.std(samples, axis=0, ddof=1 if samples.shape[0] > 1 else 0)
        from hmfit_core.utils.errors import sample_correlation

        sample_corr = sample_correlation(samples) if samples.shape[0] >= 2 else corr
        sample_count = int(samples.shape[0])
        boot_summary = dict(raw.get("bootstrap_summary") or {})
        n_success = boot_summary.get("n_success")
        n_fail = boot_summary.get("n_fail")

    from hmfit_core.utils.errors import enforce_uncertainty_convention

    nonid_mask = np.asarray(
        raw.get("nonidentifiable") if raw.get("nonidentifiable") is not None else np.zeros(theta_hat.size, bool),
        dtype=bool,
    ).reshape(-1)
    if nonid_mask.size != theta_hat.size:
        nonid_mask = np.zeros(theta_hat.size, dtype=bool)
    not_located = np.asarray(raw.get("not_located") if raw.get("not_located") is not None
                             else np.zeros(theta_hat.size, bool), dtype=bool).reshape(-1)
    structural_mask = nonid_mask & ~fixed_mask
    nonid_mask = (nonid_mask | not_located) & ~fixed_mask          # undefined uncertainty, whatever the reason
    dof_raw = raw.get("dof")
    dof_undefined = dof_raw is not None and int(dof_raw) <= 0
    se, ci_2p5, ci_97p5, sample_corr, (ci_16, ci_84), convention_notes = enforce_uncertainty_convention(
        theta_hat,
        se,
        ci_2p5,
        ci_97p5,
        sample_corr,
        fixed_mask=fixed_mask,
        nonidentifiable=nonid_mask,
        dof=dof_raw,
        extra_ci=(ci_16, ci_84),
    )

    const_info = _acid_base_constant_info(param_names, context)
    const_idx = const_info["indices"]
    const_labels = const_info["labels"]
    primary_space = const_info["primary_space"]
    constant_estimate = theta_hat[const_idx] if const_idx else np.asarray([], dtype=float)
    constant_cov = cov[np.ix_(const_idx, const_idx)] if const_idx else np.empty((0, 0), dtype=float)

    if primary_space == "log_beta":
        log_beta_estimate = constant_estimate
        cov_log_beta = constant_cov
        pka_estimate, cov_pka, _ = propagate_log_beta_to_pka(log_beta_estimate, cov_log_beta) if const_idx else (np.asarray([]), np.empty((0, 0)), np.empty((0, 0)))
    else:
        pka_estimate = constant_estimate
        cov_pka = constant_cov
        log_beta_estimate, cov_log_beta, _ = propagate_pka_to_log_beta(pka_estimate, cov_pka) if const_idx else (np.asarray([]), np.empty((0, 0)), np.empty((0, 0)))

    se_pka = np.sqrt(np.clip(np.diag(cov_pka), 0.0, np.inf)) if cov_pka.size else np.asarray([], dtype=float)
    se_log_beta = np.sqrt(np.clip(np.diag(cov_log_beta), 0.0, np.inf)) if cov_log_beta.size else np.asarray([], dtype=float)

    if bootstrap_samples is not None and np.asarray(bootstrap_samples).size and const_idx:
        samples = np.asarray(bootstrap_samples, dtype=float)
        samples_constants = samples[:, const_idx]
        if primary_space == "log_beta":
            samples_log_beta = samples_constants
            samples_pka = np.asarray(
                [log_beta_to_pka(row.tolist()) if np.all(np.isfinite(row)) else np.full(row.size, np.nan)
                 for row in samples_log_beta],
                dtype=float,
            )
        else:
            samples_pka = samples_constants
            # Undefined (NaN) constants propagate as undefined derived constants.
            samples_log_beta = np.asarray(
                [pka_to_log_beta(row.tolist()) if np.all(np.isfinite(row)) else np.full(row.size, np.nan)
                 for row in samples_pka],
                dtype=float,
            )
        pka_ci_2p5 = np.percentile(samples_pka, 2.5, axis=0)
        pka_ci_97p5 = np.percentile(samples_pka, 97.5, axis=0)
        pka_ci_16 = np.percentile(samples_pka, 16.0, axis=0) if include_16_84 else None
        pka_ci_84 = np.percentile(samples_pka, 84.0, axis=0) if include_16_84 else None
        log_beta_ci_2p5 = np.percentile(samples_log_beta, 2.5, axis=0)
        log_beta_ci_97p5 = np.percentile(samples_log_beta, 97.5, axis=0)
        log_beta_ci_16 = np.percentile(samples_log_beta, 16.0, axis=0) if include_16_84 else None
        log_beta_ci_84 = np.percentile(samples_log_beta, 84.0, axis=0) if include_16_84 else None
        se_pka = np.std(samples_pka, axis=0, ddof=1 if samples_pka.shape[0] > 1 else 0)
        se_log_beta = np.std(samples_log_beta, axis=0, ddof=1 if samples_log_beta.shape[0] > 1 else 0)
    else:
        pka_ci_2p5 = pka_estimate - z95 * se_pka
        pka_ci_97p5 = pka_estimate + z95 * se_pka
        pka_ci_16 = pka_estimate - z68 * se_pka if include_16_84 else None
        pka_ci_84 = pka_estimate + z68 * se_pka if include_16_84 else None
        log_beta_ci_2p5 = log_beta_estimate - z95 * se_log_beta
        log_beta_ci_97p5 = log_beta_estimate + z95 * se_log_beta
        log_beta_ci_16 = log_beta_estimate - z68 * se_log_beta if include_16_84 else None
        log_beta_ci_84 = log_beta_estimate + z68 * se_log_beta if include_16_84 else None

    if const_idx:
        const_fixed = fixed_mask[const_idx]
        const_nonid = nonid_mask[const_idx]
        # Derived constants mix every acid-base constant: undefined as soon as one of
        # them is non-identifiable or dof <= 0; fixed only if all of them are fixed.
        derived_undefined = bool(dof_undefined or np.any(const_nonid))
        primary_undefined = (~const_fixed) & (const_nonid | dof_undefined)
        derived_mask = np.full(const_fixed.size, derived_undefined) & ~np.full(const_fixed.size, bool(np.all(const_fixed)))
        if primary_space == "log_beta":
            lb_bad, pka_bad = primary_undefined, derived_mask
        else:
            pka_bad, lb_bad = primary_undefined, derived_mask
        for arrs, bad in (
            ((se_pka, pka_ci_2p5, pka_ci_97p5, pka_ci_16, pka_ci_84), pka_bad),
            ((se_log_beta, log_beta_ci_2p5, log_beta_ci_97p5, log_beta_ci_16, log_beta_ci_84), lb_bad),
        ):
            for arr in arrs:
                if arr is not None and np.size(arr) == bad.size:
                    np.asarray(arr)[bad] = np.nan
        primary = (
            (log_beta_estimate, se_log_beta, (log_beta_ci_2p5, log_beta_ci_97p5, log_beta_ci_16, log_beta_ci_84))
            if primary_space == "log_beta"
            else (pka_estimate, se_pka, (pka_ci_2p5, pka_ci_97p5, pka_ci_16, pka_ci_84))
        )
        if np.size(primary[1]) == const_fixed.size:
            np.asarray(primary[1])[const_fixed] = 0.0
            for arr in primary[2]:
                if arr is not None and np.size(arr) == const_fixed.size:
                    np.asarray(arr)[const_fixed] = np.asarray(primary[0])[const_fixed]

    linear_beta = _linear_metrics_from_log_beta(log_beta_estimate, se_log_beta) if log_beta_estimate.size else {
        "linear_value": np.asarray([], dtype=float),
        "se_linear": np.asarray([], dtype=float),
        "percent_error": np.asarray([], dtype=float),
    }
    linear_ka = _linear_metrics_from_pka(pka_estimate, se_pka) if pka_estimate.size else {
        "linear_value": np.asarray([], dtype=float),
        "se_linear": np.asarray([], dtype=float),
        "percent_error": np.asarray([], dtype=float),
    }

    from hmfit_core.utils.errors import PARAM_STATUS_NOTES, parameter_status_codes

    param_status = parameter_status_codes(se, fixed_mask=fixed_mask, nonidentifiable=structural_mask, dof=dof_raw,
                                          not_located=not_located)
    fixed_labels = ["Yes" if bool(value) else "" for value in fixed_mask]
    primary_rows: list[list[Any]] = []
    for idx, name in enumerate(param_names):
        primary_rows.append(
            [
                name,
                theta_hat[idx],
                se[idx],
                ci_2p5[idx],
                ci_97p5[idx],
                (ci_16[idx] if ci_16 is not None else ""),
                (ci_84[idx] if ci_84 is not None else ""),
                (_parameter_percent_error(name, theta_hat[idx], se[idx]) if _parameter_percent_error(name, theta_hat[idx], se[idx]) is not None else ""),
                fixed_labels[idx],
            ]
        )

    pka_labels = [f"pKa{i + 1}" for i in range(pka_estimate.size)]
    log_beta_labels = [f"log_beta{i + 1}" for i in range(log_beta_estimate.size)]
    pka_df = _summarize_constant_table(
        pka_labels,
        pka_estimate,
        se_pka,
        pka_ci_2p5,
        pka_ci_97p5,
        pka_ci_16,
        pka_ci_84,
    )
    equilibria = [str(v) for v in list(context.get("pka_equilibria") or [])]
    if len(equilibria) == pka_df.shape[0]:
        # HM fit convention: pKa_n belongs to H_nL <=> H_(n-1)L + H+ (pKa1 = most basic site).
        pka_df.insert(1, "Equilibrium", equilibria)
    log_beta_df = _summarize_constant_table(
        log_beta_labels,
        log_beta_estimate,
        se_log_beta,
        log_beta_ci_2p5,
        log_beta_ci_97p5,
        log_beta_ci_16,
        log_beta_ci_84,
    )

    linear_rows: list[dict[str, Any]] = []
    for idx in range(log_beta_estimate.size):
        linear_rows.append(
            {
                "Constant": f"beta{idx + 1}",
                "log value": log_beta_estimate[idx],
                "value in linear scale": linear_beta["linear_value"][idx],
                "SE(log)": se_log_beta[idx],
                "SE(linear)": linear_beta["se_linear"][idx],
                "% error": linear_beta["percent_error"][idx],
            }
        )
    for idx in range(pka_estimate.size):
        linear_rows.append(
            {
                "Constant": f"Ka{idx + 1}",
                "log value": -pka_estimate[idx],
                "value in linear scale": linear_ka["linear_value"][idx],
                "SE(log)": se_pka[idx],
                "SE(linear)": linear_ka["se_linear"][idx],
                "% error": linear_ka["percent_error"][idx],
            }
        )
    linear_df = pd.DataFrame(linear_rows)

    stability_diag = dict(raw.get("stability_diag") or {})
    notes = _acid_base_notes(
        context,
        pka_values=pka_estimate,
        corr=np.asarray(sample_corr, dtype=float),
        parameter_names=param_names,
        stability_diag=stability_diag,
        nobs=int(raw.get("nobs") or 0),
        p_free=int(raw.get("p_free") or 0),
    )
    for _note in list(raw.get("notes") or []) + list(convention_notes):
        if _note not in notes:
            notes.append(str(_note))

    method_labels = {
        "analytic": "Analytical covariance",
        "bootstrap_linear": "Bootstrap (linearized + wild)",
        "bootstrap_full_refit_audit": "Bootstrap (full refit, audit)",
    }
    summary_lines = [f"Method: {method_labels.get(method, method)}"]
    summary_lines.append(
        f"nobs={int(raw.get('nobs') or 0)}, p_free={int(raw.get('p_free') or 0)}, "
        f"linear params={int(raw.get('n_linear') or 0)}, dof={int(raw.get('dof') or 0)}"
    )
    summary_lines.append(
        f"SSE={float(raw.get('sse') or 0.0):.6g}, RMS={float(raw.get('rms') or 0.0):.6g}, s2={float(raw.get('s2') or 0.0):.6g}"
    )
    if sample_count is not None:
        summary_lines.append(f"bootstrap_samples={sample_count}")
    boot_full = dict(raw.get("bootstrap_summary") or {})
    if n_success is not None or n_fail is not None:
        summary_lines.append(f"n_success={int(n_success or 0)}, n_fail={int(n_fail or 0)}")
        if boot_full:
            summary_lines.extend(bootstrap_accounting_lines(boot_full))
            for _note in boot_full.get("quality_notes") or []:
                summary_lines.append(f"WARNING: {_note}")
        else:
            for _note in bootstrap_quality_notes(int(n_success or 0), int(n_fail or 0), int(options.get("B", 0) or (int(n_success or 0) + int(n_fail or 0)) or 1)):
                summary_lines.append(f"WARNING: {_note}")
    resampling = {}
    if method == "analytic":
        summary_lines.append(f"CI from Student-t (dof={int(raw.get('dof') or 0)})")
    else:
        from hmfit_core.utils.errors import describe_resampling

        block = str(options.get("wild_block") or "row")
        kind = str(context.get("analysis_kind") or "").lower()
        _ds = dict(context.get("dataset") or {})
        _obs = _ds.get("pH_observed") if kind == "potentiometry" else (
            _ds.get("signal_observed") if kind == "spectroscopy" else _ds.get("shifts_observed"))
        _obs_arr = _array_or_empty(_obs)
        if _obs_arr.ndim <= 1 or kind == "potentiometry":
            n_units, scalar = int(np.count_nonzero(np.isfinite(_obs_arr))), True
        else:
            n_units = int(np.count_nonzero(np.any(np.isfinite(_obs_arr), axis=1))) if block == "row" else int(raw.get("nobs") or 0)
            scalar = False
        _jac, _fixed = raw.get("jacobian"), np.asarray(raw.get("fixed_mask_fit", []), dtype=bool)
        _free = None if _jac is None else np.asarray(_jac, dtype=float)[:, ~_fixed if _fixed.size == np.shape(_jac)[1] else slice(None)].T
        resampling = describe_resampling(
            block=block, n_units=n_units, scalar=scalar, J=_free, n_params_free=int(raw.get("p_free") or 0),
            groups=np.arange(_free.shape[1]) if scalar and _free is not None else raw.get("groups"),
            point_name="titration point" if kind == "potentiometry" else "pH point")
        summary_lines.append(resampling["text"])
        for _note in resampling["notes"]:
            summary_lines.append(f"NOTE: {_note}")
    if stability_diag:
        summary_lines.append(f"Stability class: {_stability_classification(stability_diag)}")
        diag_summary = str(stability_diag.get("diag_summary") or "").strip()
        if diag_summary:
            summary_lines.append(diag_summary)
    if notes:
        summary_lines.append("")
        summary_lines.append("Acid-base diagnostics:")
        for note in notes:
            summary_lines.append(f"- {note}")
    diag_full = str(stability_diag.get("diag_full") or "").strip()
    if diag_full:
        summary_lines.append("")
        summary_lines.append(diag_full)

    diagnostics_rows = [
        {"metric": "classification", "value": _stability_classification(stability_diag)},
        {"metric": "condition_number", "value": stability_diag.get("cond_jjt")},
        {"metric": "effective_rank", "value": stability_diag.get("rank_eff")},
        {"metric": "p_free", "value": stability_diag.get("p_free")},
        {"metric": "max_abs_correlation", "value": stability_diag.get("max_abs_corr")},
    ]
    for idx, note in enumerate(notes, start=1):
        diagnostics_rows.append({"metric": f"note_{idx}", "value": note})

    export_frames: dict[str, Any] = {
        "Parameters": pd.DataFrame(
            [row + [PARAM_STATUS_NOTES.get(code, "")] for row, code in zip(primary_rows, param_status)],
            columns=[
                "Parameter",
                "Estimate",
                "SE",
                "CI 2.5",
                "CI 97.5",
                "CI 16",
                "CI 84",
                "%err(linear)",
                "Fixed",
                "Note",
            ],
        ),
        "pKa": pka_df,
        "log_beta": log_beta_df,
        "Derived constants": linear_df,
        "Covariance": pd.DataFrame(cov, index=param_names, columns=param_names),
        "Correlation": pd.DataFrame(sample_corr, index=param_names, columns=param_names),
        "Error diagnostics": pd.DataFrame(diagnostics_rows),
    }
    if bootstrap_samples is not None and np.asarray(bootstrap_samples).size:
        export_frames["Bootstrap samples"] = pd.DataFrame(np.asarray(bootstrap_samples), columns=param_names)

    return {
        "param_names": param_names,
        "method": method,
        "B": options.get("B"),
        "seed": options.get("seed"),
        "wild": options.get("wild"),
        "lam": options.get("lam"),
        "max_iter": options.get("max_iter"),
        "tol": options.get("tol"),
        "n_success": n_success,
        "n_fail": n_fail,
        "bootstrap_strategy": (raw.get("bootstrap_summary") or {}).get("strategy"),
        "bootstrap_starts": (raw.get("bootstrap_summary") or {}).get("n_starts"),
        "bootstrap_accounting": bootstrap_accounting(raw.get("bootstrap_summary")),
        **{k: resampling.get(k) for k in ("resample_by", "n_resampling_units", "n_effective_units")},
        "dof": int(raw.get("dof") or 0),
        "rms": float(raw.get("rms") or 0.0),
        "s2": float(raw.get("s2") or 0.0),
        "corr": np.asarray(sample_corr, dtype=float),
        "summary": "\n".join(summary_lines),
        "results_columns": [
            "Parameter",
            "Estimate",
            "SE",
            "CI 2.5",
            "CI 97.5",
            "CI 16",
            "CI 84",
            "%err(linear)",
            "Fixed",
        ],
        "results_rows": primary_rows,
        "param_status": param_status,
        "extra_tables": [
            {
                "name": "pKa",
                "columns": list(pka_df.columns),
                "rows": pka_df.values.tolist(),
            },
            {
                "name": "log_beta",
                "columns": list(log_beta_df.columns),
                "rows": log_beta_df.values.tolist(),
            },
            {
                "name": "Derived constants",
                "columns": list(linear_df.columns),
                "rows": linear_df.values.tolist(),
            },
            {
                "name": "Covariance",
                "columns": param_names,
                "rows": pd.DataFrame(cov).values.tolist(),
                "row_headers": param_names,
            },
        ],
        "export_frames": export_frames,
        "core_metrics": {
            "covariance_matrix": cov,
            "correlation_matrix": np.asarray(sample_corr, dtype=float),
            "stability_diag": stability_diag,
            "notes": notes,
            "identifiability": raw.get("identifiability"),
            "theta_hat": theta_hat,
            "se": np.asarray(se, dtype=float),
            "nonidentifiable": structural_mask,          # rank or no sensitivity
            "not_located": not_located & ~fixed_mask,    # practical criterion
            "pka_table": pka_df,
            "log_beta_table": log_beta_df,
            "derived_constants_table": linear_df,
            "bootstrap_samples": None if bootstrap_samples is None else np.asarray(bootstrap_samples, dtype=float),
        },
    }


def _serialize_bounds(bounds: Any) -> tuple[np.ndarray, np.ndarray]:
    return _normalize_bounds(bounds, len(bounds) if isinstance(bounds, list) else 0)


def _system_from_serializable_model(model_meta: Mapping[str, Any]) -> AcidBaseSystem:
    return acid_base_system_from_model(
        dict(model_meta.get("acid_base_model") or {}),
        temperature=float(model_meta.get("temperature", 298.15) or 298.15),
        ionic_strength=(
            None
            if model_meta.get("ionic_strength") in (None, "")
            else float(model_meta.get("ionic_strength"))
        ),
        kw=float(model_meta.get("kw", 1e-14) or 1e-14),
    )


def _system_from_context(context: Mapping[str, Any]):
    model_meta = dict(context.get("model") or {})
    return _system_from_serializable_model(model_meta)


def _potentiometry_objects(context: Mapping[str, Any], observed_override: np.ndarray | None = None):
    dataset = dict(context.get("dataset") or {})
    fit_options = dict(context.get("fit_options") or {})
    experiment = PotentiometryExperiment(
        initial_volume=float(dataset.get("initial_volume", 10.0) or 10.0),
        titrant_volumes=_array_or_empty(dataset.get("volume_mL")),
        measured_pH=(
            observed_override
            if observed_override is not None and str(dataset.get("observed_kind") or "ph") == "ph"
            else (
                None
                if dataset.get("pH_observed") is None
                else np.asarray(dataset.get("pH_observed"), dtype=float)
            )
        ),
        measured_emf=(
            observed_override
            if observed_override is not None and str(dataset.get("observed_kind") or "ph") == "emf"
            else (
                None
                if dataset.get("E_mV_observed") is None
                else np.asarray(dataset.get("E_mV_observed"), dtype=float)
            )
        ),
        analyte_concentration=dataset.get("analyte_concentration"),
        titrant_concentration=dataset.get("titrant_concentration"),
        titrant_type=str(dataset.get("titrant_type") or "base"),
        temperature=float(dataset.get("temperature", 298.15) or 298.15),
        electrode_e0=dataset.get("electrode_e0"),
        electrode_slope=dataset.get("electrode_slope"),
        volume_offset=float(dataset.get("volume_offset", 0.0) or 0.0),
    )
    return experiment, fit_options


def _spectroscopy_objects(context: Mapping[str, Any], observed_override: np.ndarray | None = None):
    dataset = dict(context.get("dataset") or {})
    fit_options = dict(context.get("fit_options") or {})
    signal = np.asarray(dataset.get("signal_observed"), dtype=float)
    if observed_override is not None:
        signal = np.asarray(observed_override, dtype=float)
    obj = SpectroscopicAcidBaseDataset(
        pH=_array_or_empty(dataset.get("pH")),
        signal=signal,
        wavelengths=(
            None
            if dataset.get("wavelengths") is None
            else np.asarray(dataset.get("wavelengths"), dtype=float)
        ),
        totals=None if dataset.get("totals") is None else np.asarray(dataset["totals"], dtype=float),
        path_length=None if dataset.get("path_length") is None else np.asarray(dataset["path_length"], dtype=float),
    )
    return obj, fit_options


def _nmr_objects(context: Mapping[str, Any], observed_override: np.ndarray | None = None):
    dataset = dict(context.get("dataset") or {})
    fit_options = dict(context.get("fit_options") or {})
    shifts = np.asarray(dataset.get("shifts_observed"), dtype=float)
    if observed_override is not None:
        shifts = np.asarray(observed_override, dtype=float)
    obj = NMRAcidBaseDataset(
        pH=_array_or_empty(dataset.get("pH")),
        shifts=shifts,
        nuclei_labels=[str(value) for value in (list(dataset.get("nuclei_labels")) if dataset.get("nuclei_labels") is not None else [])],
    )
    return obj, fit_options


def _residual_fn_from_context(context: Mapping[str, Any], observed_override: np.ndarray | None = None):
    analysis_kind = str(context.get("analysis_kind") or "").strip().lower()
    system = _system_from_context(context)
    if analysis_kind == "potentiometry":
        experiment, fit_options = _potentiometry_objects(context, observed_override=observed_override)
        return lambda theta: potentiometry_residuals(theta, experiment, system, fit_options)
    if analysis_kind == "spectroscopy":
        dataset, fit_options = _spectroscopy_objects(context, observed_override=observed_override)
        return lambda theta: spectroscopy_acid_base_residuals(theta, dataset, system, fit_options)
    if analysis_kind == "nmr":
        dataset, fit_options = _nmr_objects(context, observed_override=observed_override)
        return lambda theta: nmr_acid_base_residuals(theta, dataset, system, fit_options)
    raise ValueError(f"Unknown acid-base analysis kind: {analysis_kind}")


def _linear_structure(context: Mapping[str, Any]) -> tuple[int, np.ndarray | None]:
    """
    Number of linear observation parameters solved by projection and the titration-point
    index of every residual element (for block bootstrap), in residual order.
    """
    dataset = dict(context.get("dataset") or {})
    analysis_kind = str(context.get("analysis_kind") or "").strip().lower()
    theta = _array_or_empty(context.get("theta_hat")).reshape(-1)
    if True:
        if analysis_kind == "potentiometry":
            n = int(np.asarray(_residual_fn_from_context(context)(theta)).size)
            return 0, np.arange(n)
        system_t = _system_from_context(context)
        if analysis_kind == "spectroscopy":
            obj, fit_options = _spectroscopy_objects(context)
            system, _ = update_system_from_parameter_vector(theta, system_t, fit_options)
            pred = predict_spectroscopy_acid_base(obj, system, fit_options)
            pure_given = fit_options.get("species_signals") is not None
        elif analysis_kind == "nmr":
            obj, fit_options = _nmr_objects(context)
            system, _ = update_system_from_parameter_vector(theta, system_t, fit_options)
            pred = predict_nmr_acid_base(obj, system, fit_options)
            pure_given = fit_options.get("species_shifts") is not None
        else:
            return 0, None
        resid = np.asarray(pred["residuals"], dtype=float)
        if resid.ndim == 1:
            resid = resid.reshape(-1, 1)
        finite = np.isfinite(resid)
        groups = np.nonzero(finite)[0]  # row index, C-order == residual vector order
        from hmfit_core.acid_base import _count_linear_coefficients

        n_linear = _count_linear_coefficients(
            pred, fit_options, "species_signals" if analysis_kind == "spectroscopy" else "species_shifts"
        )
        return n_linear, groups


class _AcidBaseDataStar:
    """Wild bootstrap data of an acid-base context (picklable)."""

    def __init__(self, fitted, observed, residuals, valid, block):
        self.fitted, self.observed, self.residuals, self.valid, self.block = fitted, observed, residuals, valid, block

    def __call__(self, rng, wild: str = "rademacher"):
        if self.residuals.ndim <= 1:
            multipliers = block_wild_multipliers(rng, self.residuals.shape, kind=wild, block="element")
        else:
            # rows = pH points: one multiplier per spectrum / NMR row keeps channel correlation
            multipliers = block_wild_multipliers(rng, self.residuals.shape, kind=wild, block=self.block)
        star = self.fitted + self.residuals * multipliers
        return np.where(self.valid, star, self.observed)


def _make_data_star_fn(context: Mapping[str, Any], fit_values: np.ndarray, *, block: str = "row",
                       n_params_total: int = 0):
    dataset = dict(context.get("dataset") or {})
    analysis_kind = str(context.get("analysis_kind") or "").strip().lower()
    if analysis_kind == "potentiometry":
        observed_kind = str(dataset.get("observed_kind") or "ph")
        observed = dataset.get("E_mV_observed") if observed_kind == "emf" else dataset.get("pH_observed")
        fitted = dataset.get("E_mV_calculated") if observed_kind == "emf" else dataset.get("pH_calculated")
    elif analysis_kind == "spectroscopy":
        observed = dataset.get("signal_observed")
        fitted = dataset.get("signal_calculated")
    elif analysis_kind == "nmr":
        observed = dataset.get("shifts_observed")
        fitted = dataset.get("shifts_calculated")
    else:
        raise ValueError("Unknown acid-base analysis kind for bootstrap data generation.")
    observed_arr = np.asarray(observed, dtype=float)
    fitted_arr = np.asarray(fitted, dtype=float).reshape(observed_arr.shape)
    residuals = observed_arr - fitted_arr
    valid = np.isfinite(residuals)
    residuals = np.where(valid, residuals, 0.0)
    # HC1-type correction: fitted (nonlinear + linear) parameters absorb part of the noise.
    residuals = residuals * hc1_rescale_factor(int(np.count_nonzero(valid)), n_params_total)
    return _AcidBaseDataStar(fitted_arr, observed_arr, residuals, valid, block)


def _imposed_ph_model(context: Mapping[str, Any], data_star: np.ndarray | None, *, row_reduction: str = "off"):
    """Analytic-Jacobian residual model of a UV-Vis / NMR acid-base context (None for
    potentiometry, whose pH is an unknown, or when the analytic path is switched off)."""
    kind = str(context.get("analysis_kind") or "").strip().lower()
    if kind not in ("spectroscopy", "nmr"):
        return None
    if (context.get("fit_options") or {}).get("analytic_jacobian") is False:
        return None
    from hmfit_core.acid_base import AcidBaseLinearModel, uses_component_model

    objects = _spectroscopy_objects if kind == "spectroscopy" else _nmr_objects
    dataset, fit_options = objects(context, observed_override=data_star)
    system = _system_from_context(context)
    if uses_component_model(system, dataset):
        # the model of the main fit; the single-component one would use the wrong fractions
        from hmfit_core.acid_base_multicomponent import MultiComponentKnownPHModel

        return MultiComponentKnownPHModel(dataset, system, fit_options, kind=kind)
    return AcidBaseLinearModel(dataset, system, fit_options, kind=kind, row_reduction=row_reduction)


#: tolerances of the acid-base main fits (hmfit_core/acid_base.py), reused by bootstrap refits
ACID_BASE_FIT_TOLERANCES = {"xtol": 1e-10, "ftol": 1e-10, "gtol": 1e-10, "max_nfev": None}

def _refit_from_context(
    context: Mapping[str, Any],
    data_star: np.ndarray,
    theta0: np.ndarray,
    *,
    max_iter: int | None = None,
    tol: float | None = None,
):
    """Bounded TRF refit of one bootstrap data set. ``max_iter``/``tol`` None: the main fit's
    settings (xtol = ftol = gtol = 1e-10, SciPy's default evaluation limit); custom values:
    max_nfev = max_iter, xtol = ftol = gtol = tol (hmfit_core.optimization.local)."""
    from hmfit_core.optimization.local import trf_refit_options

    trf_opts, settings_source = trf_refit_options(max_iter, tol, defaults=ACID_BASE_FIT_TOLERANCES)
    settings = dict(trf_opts, optimizer="trf", source=settings_source)
    theta0 = np.asarray(theta0, dtype=float).reshape(-1)
    fixed_mask = _normalize_fixed_mask(context.get("fixed_mask"), theta0.size)
    lower, upper = _normalize_bounds(context.get("bounds"), theta0.size)
    free_idx = np.where(~fixed_mask)[0]
    if free_idx.size == 0:
        return theta0.copy(), True, {"message": "All parameters fixed.", "refit_settings": settings}

    # one model per replicate: the QR reduction of Y* is computed once and reused by every start
    model = _imposed_ph_model(context, np.asarray(data_star, dtype=float), row_reduction="auto")
    residual_full = (model.residual if model is not None else
                     _residual_fn_from_context(context, observed_override=np.asarray(data_star, dtype=float)))

    def full_theta(free_theta: np.ndarray) -> np.ndarray:
        theta = theta0.copy()
        theta[free_idx] = np.asarray(free_theta, dtype=float).reshape(-1)
        return theta

    def residual_free(free_theta: np.ndarray) -> np.ndarray:
        return residual_full(full_theta(free_theta))

    extra = {}
    jac_stats: dict[str, Any] = {}
    if model is not None:
        extra["jac"] = lambda free_theta: model.jacobian(full_theta(free_theta))[:, free_idx]
    elif str(context.get("analysis_kind") or "").strip().lower() == "potentiometry":
        # implicit pH sensitivities, 2-point differences where they do not apply
        from hmfit_core.potentiometry_sensitivities import potentiometry_jacobian_fn

        experiment, fit_options = _potentiometry_objects(context, observed_override=np.asarray(data_star, dtype=float))
        pot_jac = potentiometry_jacobian_fn(residual_full, experiment, _system_from_context(context), fit_options,
                                            (lower, upper), jac_stats)
        extra["jac"] = lambda free_theta: np.asarray(pot_jac(full_theta(free_theta)))[:, free_idx]
    if trf_opts["max_nfev"] is not None:
        extra["max_nfev"] = int(trf_opts["max_nfev"])
    opt = least_squares(
        residual_free,
        theta0[free_idx],
        bounds=(lower[free_idx], upper[free_idx]),
        xtol=float(trf_opts["xtol"]),
        ftol=float(trf_opts["ftol"]),
        gtol=float(trf_opts["gtol"]),
        **extra,
    )
    theta_star = theta0.copy()
    theta_star[free_idx] = np.asarray(opt.x, dtype=float).reshape(-1)
    info = {"message": str(opt.message), "nfev": int(opt.nfev), "optimizer_success": bool(opt.success),
            "optimizer_requested": "trf", "optimizer_used": "trf",
            "objective": float(np.sum(np.asarray(opt.fun, dtype=float) ** 2)),
            "jacobian_source": ("analytic" if model is not None else
                                "implicit-analytic" if jac_stats.get("analytic") and not jac_stats.get("finite_difference")
                                else "finite-difference"),
            "refit_settings": settings}
    finite = bool(np.all(np.isfinite(theta_star)) and np.isfinite(info["objective"]))
    info["acceptance_checks"] = {"optimizer": "passed" if opt.success else "failed",
                                 "objective_finite": "passed" if finite else "failed"}
    if opt.success and not finite:
        info.update(failure_reason="nonfinite_result", theta_at_failure=theta_star.tolist())
        return theta_star, False, info
    if not opt.success:
        info.update(failure_reason="optimization_failed", failure_detail="optimizer_not_converged",
                    theta_at_failure=theta_star.tolist())
    return theta_star, bool(opt.success), info


class _AcidBaseRefit:
    """``refit_from_data`` of an acid-base context (picklable: the context is plain data)."""

    def __init__(self, context):
        self.context = {k: v for k, v in dict(context).items() if not callable(v)}

    def __call__(self, data_star, theta0, max_iter=None, tol=None):
        return _refit_from_context(self.context, np.asarray(data_star, dtype=float),
                                   np.asarray(theta0, dtype=float), max_iter=max_iter, tol=tol)


def compute_errors_acid_base_from_context(
    context: Mapping[str, Any],
    options: Mapping[str, Any] | None = None,
    progress_cb=None,
    cancel_cb=None,
) -> dict[str, Any]:
    ctx = dict(context or {})
    opts = dict(options or {})
    theta_hat = _as_float_vector(ctx.get("theta_hat"), name="theta_hat")
    parameter_names = [str(value) for value in (list(ctx.get("parameter_names")) if ctx.get("parameter_names") is not None else [])]
    fixed_mask = _normalize_fixed_mask(ctx.get("fixed_mask"), theta_hat.size)
    method = str(opts.get("method") or "analytic")

    residual_fn = _residual_fn_from_context(ctx)
    call_options = dict(opts)
    n_linear, groups = _linear_structure(ctx)
    call_options.setdefault("n_linear", n_linear)
    if groups is not None:
        call_options.setdefault("groups", groups)
    if ctx.get("jacobian") is not None:
        call_options["jacobian"] = np.asarray(ctx.get("jacobian"), dtype=float)
    if method == "bootstrap_full_refit_audit":
        call_options["make_data_star_fn"] = _make_data_star_fn(
            ctx,
            theta_hat,
            block=str(opts.get("wild_block") or "row"),
            n_params_total=int(np.count_nonzero(~fixed_mask)) + int(n_linear),
        )
        call_options["refit_from_data"] = _AcidBaseRefit(ctx)
    raw = compute_errors_acid_base(
        residual_fn,
        theta_hat,
        parameter_names,
        fixed_mask=fixed_mask,
        bounds=ctx.get("bounds"),
        method=method,
        options=call_options,
        progress_cb=progress_cb,
        cancel_cb=cancel_cb,
    )
    raw["groups"], raw["fixed_mask_fit"] = groups, fixed_mask        # as fitted, before the fixed constants are added
    raw = _multicomponent_identifiability(ctx, raw)
    raw, ctx = _expand_with_fixed_constants(raw, ctx)
    return _build_acid_base_output(raw, ctx, method, opts)


#: |r| above which two constants are reported as strongly correlated
CORRELATION_NOTE = 0.95


def _multicomponent_identifiability(ctx: Mapping[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    """Known pH (one or several components): the identifiability report of the model and the
    practical criteria for the pKa.

    *Structural or without sensitivity* (rank, fitted values independent of the constant):
    ``nonidentifiable``. *Not located* (``not_located``): identifiable in principle, but these
    data give no evidence of the titration (F test), do not exclude values on one side (scan)
    or give an interval wider than the pH range, where its quadratic approximation does not
    hold. These are practical criteria, not proofs of non-identifiability. In both cases the
    fitted value stays and the uncertainty is NaN with the reason, never a finite number that
    looks reliable. A pKa outside the measured pH and strong correlations are noted."""
    kind = str(ctx.get("analysis_kind") or "").strip().lower()
    if kind not in ("spectroscopy", "nmr"):
        return raw
    system = _system_from_context(ctx)
    if not system.components or any((ctx.get("fit_options") or {}).get(k) is not None
                                    for k in ("species_signals", "species_shifts")):
        return raw                    # known pure responses: another (smaller) linear model
    from hmfit_core.acid_base_multicomponent import MultiComponentKnownPHModel
    from hmfit_core.utils.errors import t_quantile

    obj, fit_options = (_spectroscopy_objects if kind == "spectroscopy" else _nmr_objects)(ctx)
    model = MultiComponentKnownPHModel(obj, system, fit_options, kind=kind)
    theta = np.asarray(raw["theta_hat"], dtype=float)
    if theta.size != model.n_params:
        return raw
    ident = model.identifiability(theta)
    pH = np.asarray(obj.pH, dtype=float)
    span = float(np.nanmax(pH) - np.nanmin(pH)) if pH.size else float("nan")
    raw = dict(raw)
    se = np.asarray(raw.get("se"), dtype=float).copy()
    nonid = np.asarray(raw.get("nonidentifiable"), dtype=bool).copy()
    cov = np.asarray(raw.get("covariance_matrix"), dtype=float).copy()
    corr = np.asarray(raw.get("correlation_matrix"), dtype=float).copy()
    notes = list(raw.get("notes") or [])
    tq = t_quantile(raw.get("dof"))
    s2 = float(raw.get("s2") or np.nan)
    fixed = _normalize_fixed_mask(ctx.get("fixed_mask"), theta.size)
    flat = set(ident["nonlinear"].get("zero_columns") or [])
    scan = model.location_scan(theta, s2, tq ** 2) if np.isfinite(s2) and s2 > 0 else []
    open_sides = {r["parameter"]: [side for side in ("low", "high") if not r[f"closed_{side}"]] for r in scan}
    titration = model.titration_test(theta)
    practical, reasons, categories = [], {}, {}
    loose = np.zeros(theta.size, dtype=bool)
    lo_pH, hi_pH = (float(np.nanmin(pH)), float(np.nanmax(pH))) if pH.size else (np.nan, np.nan)
    one = theta.size == 1
    for j, name in enumerate(raw.get("param_names") or []):
        if fixed[j]:
            continue
        if not np.isfinite(se[j]) and str(name) not in flat:
            categories[str(name)] = "structural" if nonid[j] else "not_estimable"
            continue
        why = kind_of = None
        if str(name) in flat:
            why, kind_of = "the fitted values do not depend on it", "no_sensitivity"
        elif titration.get("significant") is False:
            why = (f"insufficient statistical evidence: no significant titration of the component, F test p = "
                   f"{titration['p_value']:.3g}; this does not prove that it is not identifiable")
            kind_of = "insufficient_evidence"
        elif open_sides.get(str(name)):
            why = (f"the {'likelihood profile' if one else 'conditional scan (other constants held)'} is open on the "
                   f"{' and '.join(open_sides[str(name)])} side: no value there raises the SSE significantly")
            kind_of = "open_interval"
        elif se[j] > 0 and np.isfinite(span) and tq * se[j] > span:
            why = (f"practical criterion: its linearized 95 % interval (±{tq * se[j]:.3g}) is wider than the pH range "
                   f"of the data ({span:.3g})")
            kind_of = "wide_interval"
        if why:
            reasons[str(name)] = why
            categories[str(name)] = kind_of
            practical.append(str(name))
            nonid[j], loose[j] = nonid[j] or kind_of == "no_sensitivity", kind_of != "no_sensitivity"
            corr[j, :] = np.nan
            corr[:, j] = np.nan
            se[j] = np.nan
            cov[j, :] = np.nan
            cov[:, j] = np.nan
    for name in practical:
        notes.append(f"{name} is not located by these data ({reasons[name]}): its uncertainty is not reported.")
    for j, name in enumerate(raw.get("param_names") or []):
        if not fixed[j] and str(name) not in practical and np.isfinite(theta[j]) and not lo_pH <= theta[j] <= hi_pH:
            categories.setdefault(str(name), "outside_domain")
            notes.append(f"{name} = {theta[j]:.3g} lies outside the measured pH ({lo_pH:.3g} to {hi_pH:.3g}): it rests on "
                         "a partial titration, and on the model outside the data.")
        for i in range(j):
            if np.isfinite(corr[i, j]) and abs(corr[i, j]) > CORRELATION_NOTE:
                notes.append(f"{raw['param_names'][i]} and {name} are strongly correlated (r = {corr[i, j]:.3f}): their "
                             "separate uncertainties do not describe the joint one.")
    ident["practical"] = {
                          "scan_kind": "likelihood profile (single constant)" if one else
                          "conditional scan (the other constants held; not a full likelihood profile)",
                          "categories": categories, "titration_test": titration,
                          "criteria": ["fitted values independent of the constant (see nonlinear.zero_columns)",
                                       "nested F test of the pH dependence of the fitted component: p >= 0.05",
                                       "scan along each constant: (SSE - SSE_min) / s2 < t(0.975, dof)^2 on one side",
                                       "t(0.975, dof) * SE > pH range of the data"],
                          "pH_range": span, "scan": scan, "not_located": practical, "reasons": reasons}
    raw.update(se=se, nonidentifiable=nonid, not_located=loose, covariance_matrix=cov, correlation_matrix=corr, notes=notes + list(ident["notes"]),
               identifiability=ident)
    return raw


__all__ = [
    "residual_serial_correlation",
    "compute_errors_acid_base",
    "compute_errors_acid_base_from_context",
    "propagate_log_beta_to_pka",
    "propagate_pka_to_log_beta",
]
