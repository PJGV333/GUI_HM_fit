# SPDX-License-Identifier: GPL-3.0-or-later
"""
Spectroscopy processor module.
Business logic for data processing (formerly used in FastAPI).
"""
import io
import base64
import numpy as onp
from ..utils.np_backend import xp as np, jit, jacrev, vmap, lax
import pandas as pd
import matplotlib
import sys
import os
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

# When used from a GUI (historical reference) we don't want to override the interactive backend.
# For headless/server usage, force a non-interactive backend before importing pyplot.
if "matplotlib.pyplot" not in sys.modules:
    matplotlib.use("Agg")
from matplotlib.figure import Figure
from scipy import optimize
from scipy.optimize import differential_evolution, dual_annealing, basinhopping
import warnings
import re
import logging
warnings.filterwarnings("ignore")
from ..utils.errors import compute_errors_spectro_varpro, pinv_cs, percent_error_log10K, sensitivities_wrt_logK
from ..utils import regularization as _regularization
from ..utils.regularization import CONVENTIONS as REGULARIZATION_CONVENTIONS
from ..utils.scientific_status import build_scientific_status, solver_balance_inputs, status_text
from ..optimization.validation import validation_text
from ..utils.nnls_utils import WeightedLinearSolveError, _solve_weighted_penalty_newton, solve_A_nnls_pgd, solve_A_nnls_pgd2
from ..utils.noncoop_utils import noncoop_block
from ..utils import svd_reconstruction as _svd_rec
from ..utils.solver_param_transform import (
    SolverParamTransformWrapper,
    coerce_param_transform,
    expand_solver_params,
)

logger = logging.getLogger(__name__)

# === Progress tracking (Historical WebSocket support) ===
_progress_callback = None
_loop = None
_cancel_callback = None

def set_progress_callback(callback, loop=None):
    """Registrar callback para emitir progreso (p.ej. al WebSocket)."""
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


def _raise_if_cancelled():
    if not _cancel_requested():
        return
    try:
        from hmfit_core.api import FitCancelled
    except Exception:
        raise RuntimeError("Fit cancelled.")
    raise FitCancelled("Fit cancelled.")

def log_progress(message: str):
    """Enviar mensaje de progreso si hay callback; si no, imprime a consola."""
    _raise_if_cancelled()
    if _progress_callback:
        if _loop:
            _loop.call_soon_threadsafe(_progress_callback, message)
        else:
            _progress_callback(message)
        return
    print(message)


def _is_fit_cancelled(exc: BaseException) -> bool:
    return exc.__class__.__name__ == "FitCancelled"

# === Shared helper utilities (used by both Spectroscopy and NMR) ===
_alias_re = re.compile(r"\(([^)]+)\)")

def _aliases_from_names(names):
    """Build a dictionary mapping aliases to column indices from column names."""
    alias2idx = {}
    for i, nm in enumerate(names):
        s = str(nm).lower()
        # Extract aliases from parentheses
        for a in _alias_re.findall(s):
            alias2idx[a.strip().lower()] = i
        # Also use first token as alias
        head = s.split("(")[0].strip().split()
        if head:
            alias2idx[head[0]] = i
    return alias2idx

def _build_bounds_list(bounds):
    """
    Convert list of bound dicts to list of (min, max) tuples.
    Each dict should have 'min' and 'max' keys, or be a list/tuple.
    Empty/None values default to ±inf.
    """
    def _to_bound(val, default):
        try:
            v = float(val)
        except (TypeError, ValueError):
            return default
        if onp.isnan(v):
            return default
        return v
    
    processed = []
    for raw in bounds:
        if isinstance(raw, dict):
            min_val = _to_bound(raw.get('min'), -onp.inf)
            max_val = _to_bound(raw.get('max'), onp.inf)
        elif isinstance(raw, (list, tuple)) and len(raw) >= 2:
            min_val = _to_bound(raw[0], -onp.inf)
            max_val = _to_bound(raw[1], onp.inf)
        else:
            min_val, max_val = -onp.inf, onp.inf
        processed.append((min_val, max_val))
    return processed


# === Result formatting (Historical reference to previous UI output) ===
def format_results_table(k, SE_log10K, percK, rms, covfit, lof=None, fixed_mask=None, param_names=None,
                         undefined_reason="not identifiable / dof<=0"):
    """
    Build an ASCII table with aligned columns for constants and diagnostics.
    Build an ASCII table with aligned columns for constants and diagnostics.
    """
    # Helper: maximum widths per column
    def calculate_max_column_widths(headers, data_rows):
        widths = [len(h) for h in headers]
        for row in data_rows:
            for i, item in enumerate(row):
                widths[i] = max(widths[i], len(str(item)))
        return widths

    headers = [
        "Constant",
        "log10(K) ± SE(log10K)",
        "% Error (K, Δ-method)",
        "RMS",
        "s² (reduced variance)",
    ]

    rows = []
    for i in range(len(k)):
        is_fixed = bool(fixed_mask[i]) if fixed_mask is not None and i < len(fixed_mask) else False
        param_label = (
            str(param_names[i])
            if param_names is not None and i < len(param_names) and str(param_names[i]).strip()
            else f"K{i+1}"
        )
        if is_fixed:
            se_str = "const"
            perc_str = ""
        elif not onp.isfinite(SE_log10K[i]):
            se_str = "undefined"
            perc_str = undefined_reason
        else:
            se_str = f"{SE_log10K[i]:.2e}"
            perc_str = f"{percK[i]:.2f} %"

        rows.append([
            param_label,
            f"{k[i]:.2e} ± {se_str}",
            perc_str,
            f"{rms:.2e}" if i == 0 else "",
            f"{covfit:.2e}" if i == 0 else "",
        ])

    max_widths = calculate_max_column_widths(headers, rows)

    table_lines = []
    header_line = " | ".join(f"{h.ljust(max_widths[i])}" for i, h in enumerate(headers))
    table_lines.append("-" * len(header_line))
    table_lines.append(header_line)
    table_lines.append("-" * len(header_line))
    for row in rows:
        line = " | ".join(f"{str(item).ljust(max_widths[i])}" for i, item in enumerate(row))
        table_lines.append(line)

    table = "\n".join(table_lines)
    return "=== RESULTS ===\n" + table

def pinv_cs_local(A, rcond=1e-12):
    """
    Pseudoinversa estable (ahora sin complex-step).
    Thin wrapper sobre np.linalg.pinv con fallback por si SVD no converge.
    """
    try:
        return np.linalg.pinv(A, rcond=rcond)
    except np.linalg.LinAlgError:
        # Fallback regularizado tipo ridge
        ATA = A.T @ A + (rcond if np.isscalar(rcond) else 1e-12) * np.eye(A.shape[1], dtype=A.dtype)
        return np.linalg.solve(ATA, A.T)

def _solve_A(C, YT, rcond=1e-10):
    # C: (m×s), YT: (nw×m)  →  A: (s×nw)
    A, *_ = np.linalg.lstsq(C, YT, rcond=rcond)
    return A

def apply_efa_svd(Y: onp.ndarray, ev_requested: int | None):
    """
    Apply global rank-k SVD reconstruction (EFA denoise).
    Returns (Y_denoised, ev_used, max_ev).
    """
    Y_arr = onp.asarray(Y)
    if Y_arr.ndim != 2:
        raise ValueError(f"EFA expects a 2D matrix, got shape={Y_arr.shape}")
    max_ev = int(min(Y_arr.shape))
    if max_ev < 1:
        return Y_arr, 0, max_ev
    if ev_requested is None:
        return Y_arr, max_ev, max_ev
    try:
        ev_used = int(ev_requested)
    except (TypeError, ValueError):
        ev_used = 0
    if ev_used <= 0:
        ev_used = max_ev
    ev_used = max(1, min(ev_used, max_ev))
    U, s, Vt = onp.linalg.svd(Y_arr, full_matrices=False)
    Y_rec = (U[:, :ev_used] * s[:ev_used]) @ Vt[:ev_used, :]
    return Y_rec, ev_used, max_ev


def _normalize_mode(raw, allowed, default):
    mode = str(raw or default).strip().lower()
    if mode not in allowed:
        return default
    return mode


#: Absorptivity estimators. ``unconstrained`` is ordinary (OLS) or weighted (WLS) least
#: squares: absorptivities of either sign, no penalty, no bound, no clipping. It is the
#: default of new computations; penalties and bounds are an explicit choice.
EPS_SOLVER_MODES = ("unconstrained", "soft_penalty", "soft_bound", "nnls_hard")
DEFAULT_EPS_SOLVER_MODE = "unconstrained"
#: estimator of projects saved before the unconstrained default (key absent from the file)
LEGACY_EPS_SOLVER_MODE = "soft_penalty"
#: other names of the same estimators (before 2026-12 an unknown name such as "ols" was
#: silently replaced by the soft penalty; it now means what it says)
EPS_SOLVER_ALIASES = {"ols": "unconstrained", "wls": "unconstrained", "nnls": "nnls_hard"}


def normalize_eps_solver_mode(raw, *, missing=DEFAULT_EPS_SOLVER_MODE):
    """The absorptivity estimator; ``missing`` when none is given. An unknown name is an
    error: it is never replaced by another estimator."""
    if raw is None or str(raw).strip() == "":
        return str(missing)
    mode = str(raw).strip().lower()
    mode = EPS_SOLVER_ALIASES.get(mode, mode)
    if mode not in EPS_SOLVER_MODES:
        raise ValueError(f"unknown absorptivity solver {raw!r}; expected one of {', '.join(EPS_SOLVER_MODES)}")
    return mode


def baseline_correct(
    Y,
    wavelengths,
    mode="off",
    start=450.0,
    end=600.0,
    auto_quantile=0.20,
    apply_per_spectrum=True,
):
    """
    Baseline correction over spectral axis (columns = wavelengths).
    Y shape: (m_points, n_lambda)
    """
    Y_arr = onp.asarray(Y, dtype=float)
    wl = onp.asarray(wavelengths, dtype=float).ravel()
    if Y_arr.ndim != 2:
        raise ValueError(f"baseline_correct expects 2D Y, got shape={Y_arr.shape}")
    if wl.size != Y_arr.shape[1]:
        raise ValueError(f"baseline_correct wavelength size mismatch: {wl.size} != {Y_arr.shape[1]}")

    mode_norm = _normalize_mode(mode, {"off", "range", "auto"}, "off")
    baseline_vals = onp.zeros(Y_arr.shape[0], dtype=float)
    meta = {
        "mode": mode_norm,
        "apply_per_spectrum": bool(apply_per_spectrum),
        "n_baseline_channels": 0,
    }
    if mode_norm == "off":
        return Y_arr.copy(), baseline_vals, meta

    if mode_norm == "range":
        lo, hi = sorted((float(start), float(end)))
        baseline_idx = (wl >= lo) & (wl <= hi)
        meta["start"] = lo
        meta["end"] = hi
        if not baseline_idx.any():
            # Guardrail: fallback automático si el rango no existe tras recorte.
            meta["requested_mode"] = "range"
            meta["warning"] = (
                "No channels found in selected baseline range. Falling back to auto baseline."
            )
            mode_norm = "auto"
            meta["mode"] = "auto"
            q = float(auto_quantile)
            if not onp.isfinite(q):
                q = 0.20
            q = min(max(q, 0.0), 1.0)
            std_per_lambda = onp.nanstd(Y_arr, axis=0)
            std_per_lambda = onp.nan_to_num(std_per_lambda, nan=0.0, posinf=0.0, neginf=0.0)
            thr = float(onp.quantile(std_per_lambda, q))
            baseline_idx = std_per_lambda <= thr
            if not baseline_idx.any():
                baseline_idx[onp.argmin(std_per_lambda)] = True
            meta["quantile"] = q
            meta["threshold"] = thr
    else:
        q = float(auto_quantile)
        if not onp.isfinite(q):
            q = 0.20
        q = min(max(q, 0.0), 1.0)
        std_per_lambda = onp.nanstd(Y_arr, axis=0)
        std_per_lambda = onp.nan_to_num(std_per_lambda, nan=0.0, posinf=0.0, neginf=0.0)
        thr = float(onp.quantile(std_per_lambda, q))
        baseline_idx = std_per_lambda <= thr
        if not baseline_idx.any():
            baseline_idx[onp.argmin(std_per_lambda)] = True
        meta["quantile"] = q
        meta["threshold"] = thr

    n_base = int(onp.count_nonzero(baseline_idx))
    meta["n_baseline_channels"] = n_base
    meta["channel_indices"] = onp.flatnonzero(baseline_idx).tolist()
    if n_base <= 0:
        return Y_arr.copy(), baseline_vals, meta

    if bool(apply_per_spectrum):
        baseline_vals = onp.nanmean(Y_arr[:, baseline_idx], axis=1)
        baseline_vals = onp.nan_to_num(baseline_vals, nan=0.0, posinf=0.0, neginf=0.0)
        Y_corr = Y_arr - baseline_vals[:, None]
    else:
        b0 = float(onp.nanmean(Y_arr[:, baseline_idx]))
        if not onp.isfinite(b0):
            b0 = 0.0
        baseline_vals = onp.full(Y_arr.shape[0], b0, dtype=float)
        Y_corr = Y_arr - b0

    return Y_corr, baseline_vals, meta


def compute_spectral_weights(Y, mode="none", eps=1e-12, power=1.0, normalize=True):
    """
    Build per-wavelength weights from Y shape (m_points, n_lambda).
    """
    Y_arr = onp.asarray(Y, dtype=float)
    if Y_arr.ndim != 2:
        raise ValueError(f"compute_spectral_weights expects 2D Y, got shape={Y_arr.shape}")
    n_lambda = int(Y_arr.shape[1])
    mode_norm = _normalize_mode(mode, {"none", "std", "max"}, "none")
    try:
        eps_val = float(eps)
    except (TypeError, ValueError):
        eps_val = 1e-12
    if not onp.isfinite(eps_val):
        eps_val = 1e-12
    eps_val = max(eps_val, 1e-16)
    try:
        p = float(power)
    except (TypeError, ValueError):
        p = 1.0
    if not onp.isfinite(p):
        p = 1.0

    if mode_norm == "none":
        w = onp.ones(n_lambda, dtype=float)
        return w, {
            "mode": mode_norm,
            "eps": eps_val,
            "power": p,
            "normalize": bool(normalize),
            "w_min": 1.0,
            "w_max": 1.0,
        }

    if mode_norm == "std":
        w = onp.nanstd(Y_arr, axis=0)
    elif mode_norm == "max":
        w = onp.nanmax(onp.abs(Y_arr), axis=0)
    else:
        w = onp.ones(n_lambda, dtype=float)

    w = onp.nan_to_num(onp.abs(w), nan=0.0, posinf=0.0, neginf=0.0)
    if bool(normalize):
        w_max = float(onp.max(w)) if w.size else 0.0
        if w_max > eps_val:
            w = w / (w_max + eps_val)
        else:
            w = onp.ones_like(w)
            warning = "Degenerate weighting profile (max≈0). Falling back to uniform weights."
            meta = {
                "mode": mode_norm,
                "eps": eps_val,
                "power": p,
                "normalize": bool(normalize),
                "w_min": 1.0,
                "w_max": 1.0,
                "warning": warning,
            }
            return w, meta
    if p != 1.0:
        w = w ** p
    w = onp.maximum(w, eps_val)
    if not onp.isfinite(w).all():
        w = onp.ones(n_lambda, dtype=float)
        warning = "Invalid weighting values encountered. Falling back to uniform weights."
    else:
        warning = None

    meta = {
        "mode": mode_norm,
        "eps": eps_val,
        "power": p,
        "normalize": bool(normalize),
        "w_min": float(onp.min(w)) if w.size else 0.0,
        "w_max": float(onp.max(w)) if w.size else 1.0,
    }
    if warning:
        meta["warning"] = warning
    return w, meta


def _compute_lower_bound(C, YT, delta_mode="off", delta_rel=0.01, weights_row=None):
    mode_norm = _normalize_mode(delta_mode, {"off", "relative"}, "off")
    if mode_norm == "off":
        return None
    rel = float(delta_rel)
    if not onp.isfinite(rel) or rel <= 0.0:
        return None
    try:
        W, per_point = _resolve_weights_matrix(weights_row, C.shape[0], YT.shape[1])
        if per_point:
            A0 = onp.zeros((onp.asarray(C).shape[1], YT.shape[1]), dtype=float)
            for j in range(YT.shape[1]):
                Cs, idx, _ = _weighted_column_system(onp.asarray(C, dtype=float), W[:, j])
                if Cs is None or idx is None:
                    continue
                A0[:, j] = onp.linalg.lstsq(Cs, YT[idx, j] * W[idx, j], rcond=None)[0]
        else:
            A0 = onp.linalg.pinv(onp.asarray(C, dtype=float)) @ onp.asarray(YT, dtype=float)
    except Exception:
        return None
    if A0.size == 0:
        return None
    amax = onp.nanmax(onp.abs(A0), axis=1)
    amax = onp.nan_to_num(amax, nan=0.0, posinf=0.0, neginf=0.0)
    if not onp.isfinite(amax).all() or float(onp.max(amax)) <= 0.0:
        return None
    return -rel * amax


def _build_smoothness_laplacian(n_lambda: int):
    """
    Build L = D2.T @ D2 for second-difference smoothness over wavelength axis.
    """
    n = int(max(n_lambda, 0))
    if n <= 0:
        return onp.zeros((0, 0), dtype=float)
    if n < 3:
        return onp.zeros((n, n), dtype=float)
    D2 = onp.zeros((n - 2, n), dtype=float)
    for i in range(n - 2):
        D2[i, i] = 1.0
        D2[i, i + 1] = -2.0
        D2[i, i + 2] = 1.0
    return D2.T @ D2


def absorptivity_constraint_report(
    A_unconstrained,
    *,
    eps_solver_mode="soft_penalty",
    delta_mode="off",
    alpha_smooth=0.0,
    lower_bound=None,
):
    """
    Compare the absorptivity estimator used by the fit with the one assumed by the
    linearized (VarPro) uncertainty analysis.

    The fit imposes epsilon >= 0 (``soft_penalty``: quadratic penalty on negative values;
    ``nnls_hard``: exact NNLS; ``soft_bound``/``delta_mode``: lower bound) and may add a
    smoothness penalty. The analytic covariance, the linearized bootstrap and the one-step
    bootstrap use the *unconstrained* projection A = C^+ Y. When the unconstrained
    solution violates the constraint, those two estimators differ and the analytic
    covariance is not derived for the estimator actually used (no general direction of the
    discrepancy can be asserted; near epsilon = 0 the estimator is not Gaussian).

    Returns {"n_active", "n_total", "fraction", "penalized", "note"}.
    """
    A = onp.asarray(A_unconstrained, dtype=float)
    n_total = int(A.size)
    mode = normalize_eps_solver_mode(eps_solver_mode, missing=LEGACY_EPS_SOLVER_MODE)
    constrained = mode in {"soft_penalty", "nnls_hard", "soft_bound"} or (
        mode != "unconstrained" and str(delta_mode).lower() != "off")
    if lower_bound is not None:
        lb = onp.asarray(lower_bound, dtype=float)
        if lb.ndim == 1 and A.ndim == 2 and lb.size == A.shape[0]:
            lb = lb[:, None]
        active = A < lb
    else:
        active = A < 0.0
    n_active = int(onp.count_nonzero(active)) if constrained else 0
    penalized = bool(float(alpha_smooth or 0.0) > 0.0)
    notes = []
    if n_active:
        notes.append(
            f"{n_active} of {n_total} absorptivity coefficients ({100.0 * n_active / max(n_total, 1):.0f}%) "
            f"are at the epsilon>=0 constraint ({mode}). Analytic / linearized / one-step "
            "uncertainties assume unconstrained absorptivities and are not derived for the "
            "constrained estimator; use Bootstrap (full refit) as the reference."
        )
    if penalized:
        notes.append(
            "A smoothness penalty on the absorptivities is active (alpha_smooth > 0): the "
            "linearized covariance does not include the penalty."
        )
    return {
        "n_active": n_active,
        "n_total": n_total,
        "fraction": (n_active / n_total) if n_total else 0.0,
        "penalized": penalized,
        "note": " ".join(notes),
    }


#: negative coefficients within this many units of rounding of a species' largest
#: |absorptivity| are rounding, not evidence of a chemical problem
NEGATIVE_ABSORPTIVITY_ROUNDING_ULPS = 1e3

NEGATIVE_ABSORPTIVITY_HINT = (
    "Negative absorptivities do not invalidate the fit; they may point to an incomplete chemical "
    "model (missing species or wrong stoichiometry), a baseline problem, poor identifiability "
    "or noise.")


def negative_absorptivity_report(A_species, species_names=None, axis=None):
    """Informative diagnostic of negative absorptivities (never a validity verdict).

    For each species: the minimum absorptivity and its channel, the number and percentage of
    channels below zero, and the contiguous channel ranges where it is negative (on ``axis``,
    e.g. wavelengths, when given). Values above -1000 ulps of the species' largest |a| are
    rounding and are not counted; no physical threshold is applied.
    """
    A = onp.asarray(A_species, dtype=float)
    if A.ndim == 1:
        A = A[None, :]
    out = {"species": [], "any_negative": False, "note": ""}
    if A.size == 0:
        return out
    nw = A.shape[1]
    ax = onp.arange(nw, dtype=float) if axis is None or len(axis) != nw else onp.asarray(axis, dtype=float)
    names = list(species_names or [])
    lines = []
    for i in range(A.shape[0]):
        a = A[i]
        finite = onp.isfinite(a)
        if not finite.any():
            continue
        scale = float(onp.max(onp.abs(a[finite])))
        tol = NEGATIVE_ABSORPTIVITY_ROUNDING_ULPS * onp.finfo(float).eps * scale
        neg = finite & (a < -tol)
        n_neg = int(neg.sum())
        name = names[i] if i < len(names) else f"sp{i + 1}"
        row = {"species": str(name), "n_negative": n_neg, "n_channels": int(finite.sum()),
               "percent_negative": 100.0 * n_neg / max(int(finite.sum()), 1),
               "min_absorptivity": None, "min_at": None, "max_abs_absorptivity": scale, "ranges": []}
        if n_neg:
            k = int(onp.argmin(onp.where(finite, a, onp.inf)))
            row["min_absorptivity"] = float(a[k])
            row["min_at"] = float(ax[k])
            edges = onp.flatnonzero(onp.diff(onp.concatenate(([0], neg.astype(int), [0]))))
            row["ranges"] = [[float(ax[s]), float(ax[e - 1])] for s, e in zip(edges[::2], edges[1::2])]
            widest = max(row["ranges"], key=lambda r: abs(r[1] - r[0]))
            lines.append(f"{name}: min {row['min_absorptivity']:.3g} at {row['min_at']:g}, "
                         f"{n_neg}/{row['n_channels']} channels ({row['percent_negative']:.0f}%) negative, "
                         f"{len(row['ranges'])} region(s), widest {widest[0]:g}-{widest[1]:g}")
        out["species"].append(row)
    out["any_negative"] = bool(lines)
    if lines:
        out["note"] = "Negative absorptivities: " + "; ".join(lines) + ". " + NEGATIVE_ABSORPTIVITY_HINT
    return out


def regularization_scale_report(C, weights_row, mu, alpha_smooth, smooth_matrix,
                                weight_regularization_mode="legacy", n_lambda=None,
                                *, A=None, Y=None, lambda_max_L=None, L_eig=None,
                                eps_solver_mode="soft_penalty"):
    """Dimensionless strength of mu and alpha against the data curvature.

    Diagnostic only: it reads the final fit and changes nothing. For column j
    the inner data Hessian is H_j = C^T diag(m_j^2) C, with m the residual
    multipliers the inner solver uses (unit multipliers on the legacy path
    unless the weights vary per point). With d_max = max_j lambda_max(H_j) and
    d_min = min_j lambda_min(H_j) (one s x s eigendecomposition per distinct
    column; lambda_max(L) is reused when the caller has it):

      rho_alpha      = alpha lambda_max(L) / d_max
      rho_alpha_weak = alpha lambda_max(L) / d_min
      rho_mu         = mu / d_max

    In the eigenbasis of H_j and L the smoothed estimate multiplies a data
    component by lambda / (lambda + alpha gamma). rho_alpha > 1: the
    highest-frequency spectral mode is shrunk by more than half even along
    the best-determined data direction ('smoothing_dominates').
    rho_alpha_weak > 1 with rho_alpha <= 1: only the weakest direction is
    affected. Neither is a bias: smooth spectra have little energy in the
    rough modes. The realized effect of all penalties and bounds together is
    measured against the unpenalized weighted least-squares estimate A_LS at
    the same concentrations (needs A and Y):
      penalized_coefficient_change = ||A - A_LS||_F / ||A_LS||_F
      penalized_fit_change         = ||m (C (A - A_LS))||_F / ||m Y||_F
    the latter to be compared with the relative noise level. Attenuation of
    the spectral structure itself: each row a of A_LS is filtered mode by
    mode with d / (d + alpha gamma_q) (L = V diag(gamma) V^T, decomposed once,
    or L_eig = (gamma, V) from the caller) and 1 - ||F a|| / ||a|| reported,
    worst species, for d = d_max (best determined direction: a lower bound)
    and for d = (C^T m^2 C)_ss (the species alone):
      spectral_attenuation_best, spectral_attenuation_species
    Linear trends (null space of L) are never attenuated. (The share of
    the objective taken by a penalty is not used: with little noise any
    penalty dominates the residual term.)
    The negativity penalty mu acts only on negative coefficients; with none
    it is inactive, does not change the estimate, and rho_mu is then not a
    bias measure ('mu_penalty_active' False). Hard NNLS uses neither penalty.
    """
    report = {"data_curvature_max": None, "data_curvature_min": None, "effective_rank": None,
              "n_species": None, "rho_mu": None, "rho_alpha": None, "rho_alpha_weak": None,
              "lambda_max_L": None, "smoothing_dominates": False,
              "smoothing_active": False, "mu_penalty_active": None, "negative_coefficients": None,
              "penalized_coefficient_change": None, "penalized_fit_change": None,
              "spectral_attenuation_best": None, "spectral_attenuation_species": None}
    try:
        C = onp.asarray(C, dtype=float)
        m, s = C.shape
        report["n_species"] = int(s)
        hard = eps_solver_mode == "nnls_hard"
        mu = 0.0 if hard else float(mu)
        alpha = 0.0 if hard else float(alpha_smooth)
        nw = int(n_lambda) if n_lambda is not None else (
            onp.asarray(smooth_matrix).shape[0] if smooth_matrix is not None else 1)
        W, per_point = _resolve_weights_matrix(weights_row, m, nw)
        if W is None or ((weight_regularization_mode == "legacy" or hard) and not per_point):
            W = None
            columns = [C.T @ C]
        else:
            W = onp.asarray(W, dtype=float)
            distinct = onp.unique(W.T, axis=0)  # identical columns: one decomposition
            columns = [C.T @ (C * (w ** 2)[:, None]) for w in distinct]
        eig = [onp.linalg.eigvalsh(H) for H in columns]
        curv = max(float(e[-1]) for e in eig)
        if not onp.isfinite(curv) or curv <= 0.0:
            return report
        weak = min(float(e[0]) for e in eig)
        report["data_curvature_max"] = curv
        report["data_curvature_min"] = max(weak, 0.0)
        report["effective_rank"] = int(min(onp.count_nonzero(e > 1e-12 * curv) for e in eig))
        report["rho_mu"] = mu / curv
        report["rho_alpha"] = 0.0
        if alpha > 0.0 and smooth_matrix is not None:
            if L_eig is None and A is not None:
                L_eig = onp.linalg.eigh(onp.asarray(smooth_matrix, dtype=float))
            if L_eig is not None:
                lmax = float(onp.max(L_eig[0]))
            elif lambda_max_L is not None:
                lmax = float(lambda_max_L)
            else:
                lmax = float(onp.linalg.eigvalsh(onp.asarray(smooth_matrix, dtype=float)).max())
            report["lambda_max_L"] = lmax
            report["rho_alpha"] = alpha * lmax / curv
            report["rho_alpha_weak"] = (alpha * lmax / weak) if weak > 0 else float("inf")
            report["smoothing_dominates"] = bool(report["rho_alpha"] > 1.0)
            report["smoothing_active"] = True
        if A is not None:
            A = onp.asarray(A, dtype=float)
            if A.shape == (s, nw):
                neg = onp.minimum(A, 0.0)
                report["negative_coefficients"] = int(onp.count_nonzero(neg))
                report["mu_penalty_active"] = bool(mu > 0 and report["negative_coefficients"] > 0)
                if Y is not None and onp.asarray(Y).shape == (m, nw):
                    Yf = onp.asarray(Y, dtype=float)
                    if W is None:
                        A_ls = onp.linalg.lstsq(C, Yf, rcond=None)[0]
                        Wm = onp.ones_like(Yf)
                    else:
                        Wm = W
                        A_ls = onp.column_stack([
                            onp.linalg.lstsq(C * Wm[:, j:j + 1], Wm[:, j] * Yf[:, j], rcond=None)[0]
                            for j in range(nw)])
                    den_a = float(onp.linalg.norm(A_ls))
                    den_y = float(onp.linalg.norm(Wm * Yf))
                    if den_a > 0:
                        report["penalized_coefficient_change"] = float(onp.linalg.norm(A - A_ls)) / den_a
                    if den_y > 0:
                        report["penalized_fit_change"] = float(onp.linalg.norm(Wm * (C @ (A - A_ls)))) / den_y
                    if report["smoothing_active"] and L_eig is not None:
                        gamma, V = onp.maximum(onp.asarray(L_eig[0], float), 0.0), onp.asarray(L_eig[1], float)
                        coef = A_ls @ V  # (s, n) mode coefficients of each spectrum
                        norms = onp.linalg.norm(coef, axis=1)
                        d_species = onp.mean([onp.diag(H) for H in columns], axis=0)
                        best = spec = 0.0
                        for i in onp.flatnonzero(norms > 0):
                            fb = curv / (curv + alpha * gamma)
                            best = max(best, 1.0 - float(onp.linalg.norm(fb * coef[i])) / norms[i])
                            if d_species[i] > 0:
                                fs = d_species[i] / (d_species[i] + alpha * gamma)
                                spec = max(spec, 1.0 - float(onp.linalg.norm(fs * coef[i])) / norms[i])
                            else:
                                spec = 1.0
                        report["spectral_attenuation_best"] = best
                        report["spectral_attenuation_species"] = spec
    except (ValueError, TypeError, onp.linalg.LinAlgError):
        pass
    return report


def _resolve_weights_matrix(weights_row, m, nw):
    """
    Normalize ``weights_row`` (element-wise residual weights) to an (m, nw)
    matrix plus a ``per_point`` flag.

    Accepted shapes: (nw,), (m, nw), or (1, nw)/(m, 1) broadcasts. ``per_point``
    is True only when at least one wavelength column varies along the points;
    that is the case where the linear estimator must be re-weighted per column
    (constant per-wavelength weights do not change the argmin of any of the
    column problems: a positive scalar column scaling cancels).
    """
    if weights_row is None:
        return None, False
    W = np.asarray(weights_row, dtype=float)
    W = np.nan_to_num(np.abs(W), nan=0.0, posinf=0.0, neginf=0.0)
    if W.ndim == 1:
        if W.size == nw:
            W = np.broadcast_to(W.reshape(1, nw), (m, nw))
        elif W.size == m:
            W = np.broadcast_to(W.reshape(m, 1), (m, nw))
        else:
            raise ValueError(f"weights_row size {W.size} incompatible with ({m}, {nw}).")
    elif W.shape == (1, nw):
        W = np.broadcast_to(W, (m, nw))
    elif W.shape != (m, nw):
        try:
            W = np.broadcast_to(W, (m, nw))
        except ValueError:
            raise ValueError(f"weights_row shape {W.shape} incompatible with ({m}, {nw}).")
    return W, bool(np.any(W != W[0:1, :]))


def _weighted_column_system(C, W_col):
    """Row-scaled system for one wavelength: rows scaled by the residual
    multiplier W_col (the data term is sum_i (W_i r_i)^2)."""
    valid = W_col > 0.0
    idx = np.flatnonzero(valid)
    if idx.size == 0:
        return None, None, idx
    Cs = C[idx] * W_col[idx, None]
    return Cs, idx, idx


def _exact_soft_penalty_columns(C, YT, mu=1e-2, max_newton=60, weights_row=None):
    """Semismooth-Newton (active set) solver for the soft non-negativity penalty.

    With per-point weights W (m x nw, varying along the points) each wavelength
    column is solved on the row-scaled system (rows scaled by the residual
    multiplier w_ij); the penalty constant is scaled per column as
    mu_j = mu * mean_{w>0}(w_ij^2) so
    its strength relative to the weighted data term matches the unweighted
    problem. For weights constant along a column this reproduces the
    unweighted absorptivities exactly (positive column scaling cancels).
    """
    C = onp.asarray(C, dtype=float)
    Y = onp.asarray(YT, dtype=float)
    W, per_point = _resolve_weights_matrix(weights_row, C.shape[0], Y.shape[1])
    if not per_point:
        G = C.T @ C
        B = C.T @ Y
        A = onp.linalg.lstsq(C, Y, rcond=None)[0]
        neg_cols = onp.where(onp.any(A < 0.0, axis=0))[0]
        for j in neg_cols:
            a = A[:, j]
            active = a < 0.0
            for _ in range(int(max_newton)):
                H = G + float(mu) * onp.diag(active.astype(float))
                try:
                    a_new = onp.linalg.solve(H, B[:, j])
                except onp.linalg.LinAlgError:
                    a_new = onp.linalg.lstsq(H, B[:, j], rcond=None)[0]
                new_active = a_new < 0.0
                a = a_new
                if onp.array_equal(new_active, active):
                    break
                active = new_active
            A[:, j] = a
        return A
    # Per-point weights: exact weighted column problems.
    s = C.shape[1]
    A = onp.zeros((s, Y.shape[1]), dtype=float)
    for j in range(Y.shape[1]):
        Cs, idx, _ = _weighted_column_system(C, W[:, j])
        if Cs is None or idx is None:
            continue
        ys = Y[idx, j] * W[idx, j]
        Gj = Cs.T @ Cs
        bj = Cs.T @ ys
        mu_j = float(mu) * float(onp.mean(W[idx, j] ** 2))
        a = onp.linalg.lstsq(Cs, ys, rcond=None)[0]
        if onp.any(a < 0.0):
            active = a < 0.0
            for _ in range(int(max_newton)):
                H = Gj + mu_j * onp.diag(active.astype(float))
                try:
                    a_new = onp.linalg.solve(H, bj)
                except onp.linalg.LinAlgError:
                    a_new = onp.linalg.lstsq(H, bj, rcond=None)[0]
                new_active = a_new < 0.0
                a = a_new
                if onp.array_equal(new_active, active):
                    break
                active = new_active
        A[:, j] = a
    return A


def _weighted_lstsq_grouped(C, Y, W):
    """Per-column weighted least squares min ||w_j (C a_j - y_j)||, all columns at once.

    Columns whose multipliers are proportional and share the same zero pattern have the same
    weighted design (a positive scale cancels), so each such group is one least-squares
    problem with several right-hand sides. Exact: the grouping changes the floating-point
    order only. Columns with no positive multiplier keep a zero coefficient vector."""
    m, nw = Y.shape
    A = onp.zeros((C.shape[1], nw), dtype=float)
    groups = {}
    for j in range(nw):
        w = W[:, j]
        pos = w > 0.0
        if not pos.any():
            continue
        ref = w[pos][0]
        key = (pos.tobytes(), (w / ref).tobytes())
        groups.setdefault(key, []).append(j)
    for cols in groups.values():
        w = W[:, cols[0]]
        idx = onp.flatnonzero(w > 0.0)
        Cs = C[idx] * w[idx, None]
        Ys = Y[onp.ix_(idx, cols)] * w[idx, None]
        A[:, cols] = onp.linalg.lstsq(Cs, Ys, rcond=None)[0]
    return A


def _unconstrained_absorptivities(C, YT, W_per_point, alpha_smooth, smooth_matrix, weight_regularization_mode):
    """OLS / WLS absorptivities of either sign (no penalty, bound or clipping).

    Without per-point weights every wavelength column has the same design matrix: one
    least-squares solve with all columns as right-hand sides (per-wavelength weights do not
    change a column's solution). Per-point weights: weighted columns, grouped by weight
    profile. A smoothing penalty (alpha_smooth > 0, an explicit choice) couples the
    wavelengths and is solved exactly as a linear system (no sign constraint)."""
    C = onp.asarray(C, dtype=float)
    Y = onp.asarray(YT, dtype=float)
    if float(alpha_smooth) > 0.0 and smooth_matrix is not None:
        multipliers = onp.ones_like(Y) if W_per_point is None else onp.asarray(W_per_point, dtype=float)
        return _solve_weighted_penalty_newton(C, Y, multipliers, 0.0, 0.0, None, float(alpha_smooth),
                                              smooth_matrix, 300)
    if W_per_point is None:
        return onp.linalg.lstsq(C, Y, rcond=None)[0]
    return _weighted_lstsq_grouped(C, Y, onp.asarray(W_per_point, dtype=float))


def _exact_nnls_columns(C, YT, weights_row=None):
    """Exact NNLS (Lawson-Hanson active set) for every wavelength column.

    Per-point weights scale each column system's rows by the residual
    multiplier w_ij; NNLS is invariant under positive scaling of the whole
    system, so weights constant along a column leave the solution unchanged.
    """
    from scipy.optimize import nnls as _nnls

    C = onp.asarray(C, dtype=float)
    Y = onp.asarray(YT, dtype=float)
    W, per_point = _resolve_weights_matrix(weights_row, C.shape[0], Y.shape[1])
    A = onp.zeros((C.shape[1], Y.shape[1]), dtype=float)
    for j in range(Y.shape[1]):
        if per_point:
            Cs, idx, _ = _weighted_column_system(C, W[:, j])
            if Cs is None or idx is None:
                continue
            ys = Y[idx, j] * W[idx, j]
        else:
            Cs = C
            ys = Y[:, j]
        # Column scaling improves the conditioning of the active-set solver.
        norms = onp.linalg.norm(Cs, axis=0)
        norms = onp.where(norms > 0, norms, 1.0)
        Csc = Cs / norms[None, :]
        A[:, j] = _nnls(Csc, ys, maxiter=50 * max(Cs.shape[1], 1))[0] / norms
    return A


def spectral_inner_optimality(C, Y, A, *, eps_solver_mode, weight_regularization_mode,
                             mu=0.0, alpha_smooth=0.0, smooth_matrix=None,
                             lower_bound=None, delta_mode="off", weights_row=None):
    """Assess first-order conditions for the *actual* inner estimator, without refitting.

    The dimensionless residual is the maximum over coefficients of the gradient
    divided by its largest gradient-term magnitude. This avoids a strong channel
    or species hiding a weak one. These thresholds are not an identifiability test.
    """
    report = {"status": "not_verified", "reason": "insufficient information",
              "projected_gradient_normalized": None, "projected_gradient_max": None,
              "gradient_max": None, "constraint_violation": None,
              "constraint_violation_normalized": None, "complementarity_normalized": None,
              "gradient_tolerance": 1e-6, "feasibility_tolerance": 1e-10,
              "complementarity_tolerance": 1e-6, "condition_number_max": None}
    try:
        C, Y, A = (onp.asarray(v, dtype=float) for v in (C, Y, A))
        if (C.ndim != 2 or Y.ndim != 2 or A.ndim != 2 or not C.size or not Y.size
                or C.shape[0] != Y.shape[0] or A.shape != (C.shape[1], Y.shape[1])
                or not all(onp.isfinite(x).all() for x in (C, Y, A))):
            report["reason"] = "invalid, empty or nonfinite arrays"
            return report
        if eps_solver_mode not in EPS_SOLVER_MODES or weight_regularization_mode not in {"legacy", "absolute"}:
            report["reason"] = "unsupported solver mode"
            return report
        mu, alpha = float(mu), float(alpha_smooth)
        if not onp.isfinite(mu) or not onp.isfinite(alpha) or mu < 0 or alpha < 0:
            report["reason"] = "nonconvex or invalid regularization"
            return report
        if weights_row is not None and not onp.isfinite(onp.asarray(weights_row, dtype=float)).all():
            report["reason"] = "nonfinite residual multipliers"
            return report
        W, per_point = _resolve_weights_matrix(weights_row, *Y.shape)
        W = onp.ones_like(Y) if W is None else onp.asarray(W, dtype=float)
        hard = eps_solver_mode == "nnls_hard"
        if eps_solver_mode == "unconstrained":
            mu, delta_mode, lower_bound = 0.0, "off", None
        exact_soft = (weight_regularization_mode == "legacy" and eps_solver_mode == "soft_penalty"
                      and delta_mode == "off" and alpha <= 0)
        if weight_regularization_mode == "absolute" and hard and alpha > 0:
            report["reason"] = "unsupported absolute NNLS smoothing"
            return report
        # Legacy wavelength-only estimates ignore those weights internally.
        if (weight_regularization_mode == "legacy" or hard) and not per_point:
            W = onp.ones_like(Y)
        # Hard NNLS uses neither soft negativity nor smoothness penalties.
        if hard:
            mu, alpha = 0., 0.
            lower = onp.zeros_like(A)
        else:
            lower = None
            if lower_bound is not None:
                lb = onp.asarray(lower_bound, dtype=float)
                if lb.ndim == 1 and lb.size == A.shape[0]:
                    lb = lb[:, None]
                lower = onp.broadcast_to(lb, A.shape)
                if not onp.isfinite(lower).all():
                    report["reason"] = "nonfinite lower bound"
                    return report
            elif eps_solver_mode == "soft_bound" or delta_mode != "off":
                report["reason"] = "requested lower bounds unavailable"
                return report
        if alpha > 0:
            L = onp.asarray(smooth_matrix, dtype=float)
            if L.shape != (Y.shape[1], Y.shape[1]) or not onp.isfinite(L).all():
                report["reason"] = "smoothness matrix unavailable"
                return report
            smooth = alpha * (A @ L)
            smooth_abs = alpha * (onp.abs(A) @ onp.abs(L))
        else:
            smooth = smooth_abs = onp.zeros_like(A)
        mu_by_channel = onp.full(Y.shape[1], mu)
        if exact_soft and per_point:
            for j in range(Y.shape[1]):
                positive = W[:, j] > 0
                mu_by_channel[j] *= float(onp.mean(W[positive, j] ** 2)) if positive.any() else 0.
        penalty = onp.minimum(A, 0.) * mu_by_channel[None, :]
        predicted = C @ A
        data_pred = C.T @ ((W * W) * predicted)
        data_rhs = C.T @ ((W * W) * Y)
        grad = data_pred - data_rhs + penalty + smooth
        # Componentwise (Oettli-Prager) scale: the gradient is compared with
        # the sum of magnitudes of its terms, |C|^T m^2 |C| |A| + |C^T m^2 Y| +
        # alpha |A| |L| + |penalty|, i.e. A is accepted when it is the exact
        # optimum of a problem perturbed by that relative amount. The signed
        # terms alone (still included) cancel in smoothed problems and would
        # reject solutions that are exact to rounding.
        absC = onp.abs(C)
        data_abs = absC.T @ ((W * W) * (absC @ onp.abs(A)))
        scales = onp.maximum.reduce([onp.abs(v) for v in (data_pred, data_rhs, penalty, smooth)]
                                    + [data_abs, smooth_abs])
        if not onp.isfinite(scales).all() or not onp.isfinite(grad).all():
            report["reason"] = "nonfinite gradient scale"
            return report
        scales = onp.maximum(scales, onp.finfo(float).tiny)
        projected = grad.copy()
        violation = complementarity = 0.
        coefficient_scale = onp.maximum(1., onp.abs(A))
        violation_normalized = 0.
        if lower is not None:
            coefficient_scale = onp.maximum(coefficient_scale, onp.abs(lower))
            gap = A - lower
            violation = float(onp.max(onp.maximum(-gap, 0.), initial=0.))
            violation_normalized = float(onp.max(onp.maximum(-gap, 0.) / coefficient_scale, initial=0.))
            active = (gap <= 1e-10 * coefficient_scale) & (grad > 0.)
            projected[active] = 0.
            complementarity = float(onp.max(onp.abs(onp.maximum(grad, 0.) / scales * gap / coefficient_scale), initial=0.))
        pg = float(onp.max(onp.abs(projected), initial=0.))
        pg_normalized = float(onp.max(onp.abs(projected) / scales, initial=0.))
        report.update(gradient_max=float(onp.max(onp.abs(grad), initial=0.)),
                      projected_gradient_max=pg, projected_gradient_normalized=pg_normalized,
                      constraint_violation=violation, constraint_violation_normalized=violation_normalized,
                      complementarity_normalized=complementarity)
        if (pg_normalized > report["gradient_tolerance"] or violation_normalized > report["feasibility_tolerance"]
                or complementarity > report["complementarity_tolerance"]):
            report.update(status="not_converged", reason="first-order conditions or feasibility not satisfied")
            return report
        # A stationary point can be non-unique or data-free: do not certify it.
        conditions = []
        for j in range(Y.shape[1]):
            singular = onp.linalg.svd(C * W[:, j, None], compute_uv=False)
            if singular.size < C.shape[1] or singular[0] <= 0 or singular[-1] <= singular[0] * 1e-12:
                report["reason"] = "rank-deficient or ill-conditioned weighted design"
                return report
            conditions.append(float(singular[0] / singular[-1]))
        report.update(status="verified", reason="first-order and feasibility checks passed",
                      condition_number_max=max(conditions))
    except (ValueError, TypeError, FloatingPointError, onp.linalg.LinAlgError) as exc:
        report["reason"] = "diagnostic unavailable: " + str(exc)
    return report


def _solve_absorptivities(
    C,
    YT,
    eps_solver_mode="soft_penalty",
    mu=1e-2,
    delta_mode="off",
    delta_rel=0.01,
    alpha_smooth=0.0,
    smooth_matrix=None,
    max_iters=300,
    weights_row=None,
    weight_regularization_mode="legacy",
):
    mode_norm = normalize_eps_solver_mode(eps_solver_mode, missing=LEGACY_EPS_SOLVER_MODE)
    if weight_regularization_mode not in {"legacy", "absolute"}:
        raise ValueError("weight_regularization_mode must be 'legacy' or 'absolute'")
    if weight_regularization_mode == "absolute" and (
        not onp.isfinite(mu) or float(mu) < 0 or not onp.isfinite(alpha_smooth) or float(alpha_smooth) < 0
    ):
        raise ValueError("absolute mode requires finite, nonnegative mu and alpha_smooth")
    W, per_point = _resolve_weights_matrix(weights_row, C.shape[0] if hasattr(C, "shape") else len(C), YT.shape[1])
    W_arg = W if per_point else weights_row
    if mode_norm == "unconstrained":
        return _unconstrained_absorptivities(C, YT, W if per_point else None, float(alpha_smooth), smooth_matrix,
                                             weight_regularization_mode), None
    if weight_regularization_mode == "absolute" and mode_norm != "nnls_hard":
        lb_mode = "relative" if mode_norm == "soft_bound" else delta_mode
        lower_bound = _compute_lower_bound(C, YT, delta_mode=lb_mode, delta_rel=delta_rel, weights_row=W_arg)
        multipliers = onp.ones_like(YT, dtype=float) if W is None else W
        if float(alpha_smooth) == 0.0:
            # Without spectral coupling, solve each column independently. This
            # avoids allocating a (species*wavelengths)^2 dense Hessian.
            columns = []
            for j in range(YT.shape[1]):
                a = _solve_weighted_penalty_newton(
                    C, YT[:, j:j + 1], multipliers[:, j:j + 1], 0.0, float(mu),
                    lower_bound, 0.0, None, max_iters,
                )
                columns.append(onp.asarray(a, dtype=float))
            A = onp.concatenate(columns, axis=1)
        else:
            A = _solve_weighted_penalty_newton(C, YT, multipliers, 0.0, float(mu), lower_bound,
                                               float(alpha_smooth), smooth_matrix, max_iters)
        return A, lower_bound
    if weight_regularization_mode == "absolute" and mode_norm == "nnls_hard" and float(alpha_smooth) > 0.0:
        raise NotImplementedError("absolute mode does not support NNLS with smoothing")
    if mode_norm == "nnls_hard":
        return _exact_nnls_columns(C, YT, weights_row=W_arg), None
    if mode_norm == "soft_penalty" and delta_mode == "off" and float(alpha_smooth) <= 0.0:
        # Exact solution of  min 1/2||C a - y||^2 + 1/2 mu ||min(a,0)||^2  per wavelength.
        # The former fixed-iteration gradient descent did not converge whenever mu
        # dominated C^T C (concentrations ~1e-3 M => C^T C ~1e-5): negative entries were
        # clipped without re-fitting the rest, which biased log K (~+0.04 in a 1:1
        # benchmark) and artificially shrank its variance.
        return _exact_soft_penalty_columns(C, YT, mu=float(mu), weights_row=W_arg), None
    lb_mode = "relative" if mode_norm == "soft_bound" else delta_mode
    lower_bound = _compute_lower_bound(C, YT, delta_mode=lb_mode, delta_rel=delta_rel, weights_row=W_arg)
    A = solve_A_nnls_pgd(
        C,
        YT,
        ridge=0.0,
        mu=float(mu),
        max_iters=max_iters,
        lower_bound=lower_bound,
        alpha_smooth=float(alpha_smooth),
        smooth_matrix=smooth_matrix,
        # Preserve the legacy wavelength-only regularized estimator until an
        # explicit absolute-weight mode is selected; per-point weights are new.
        weights_row=W_arg if per_point else None,
    )
    return A, lower_bound


def _normalize_species_names(species_names, nspec):
    names = []
    raw = list(species_names) if isinstance(species_names, (list, tuple)) else []
    for idx in range(int(max(nspec, 0))):
        if idx < len(raw):
            label = str(raw[idx] or "").strip()
            names.append(label or f"sp{idx + 1}")
        else:
            names.append(f"sp{idx + 1}")
    return names


def _format_abs_group_label(group_id):
    gid = str(group_id or "").strip()
    if not gid:
        return "absgrp"
    if gid.lower().startswith("absgrp"):
        return gid
    return f"absgrp{gid}"


def _coerce_abs_group_map(group_map, n_abs):
    n_abs = int(max(n_abs, 0))
    if n_abs == 0:
        return onp.zeros((0, 0), dtype=float)
    if group_map is None:
        return onp.eye(n_abs, dtype=float)
    arr = onp.asarray(group_map, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"abs_group_map must be 2D, got shape={arr.shape}")
    if arr.shape[0] != n_abs:
        raise ValueError(f"abs_group_map row mismatch: expected {n_abs}, got {arr.shape[0]}")
    if arr.shape[1] <= 0:
        raise ValueError("abs_group_map must contain at least one absorptivity group.")
    return arr


def _apply_abs_group_map(C_abs, group_map=None):
    C_arr = onp.asarray(C_abs, dtype=float)
    G_map = _coerce_abs_group_map(group_map, C_arr.shape[1])
    return C_arr @ G_map, G_map


def _build_absorptivity_grouping(species_names, nas, abs_groups, nspec=None):
    n_species = int(nspec) if nspec is not None else len(species_names or [])
    species_all = _normalize_species_names(species_names, n_species)
    nas_idx = sorted(
        {
            int(idx)
            for idx in (nas or [])
            if isinstance(idx, (int, onp.integer)) or str(idx).lstrip("-").isdigit()
        }
    )
    nas_idx = [idx for idx in nas_idx if 0 <= idx < n_species]
    nas_idx_set = set(nas_idx)
    abs_indices = [idx for idx in range(n_species) if idx not in nas_idx_set]
    abs_species_names = [species_all[idx] for idx in abs_indices]

    if not abs_species_names:
        return {
            "species_names": species_all,
            "abs_species_names": [],
            "abs_indices": [],
            "group_ids": [],
            "group_labels": [],
            "group_members": [],
            "group_labels_with_members": [],
            "group_map": onp.zeros((0, 0), dtype=float),
            "active": False,
        }

    abs_lookup = {name: pos for pos, name in enumerate(abs_species_names)}
    if not abs_groups:
        ident = onp.eye(len(abs_species_names), dtype=float)
        return {
            "species_names": species_all,
            "abs_species_names": abs_species_names,
            "abs_indices": abs_indices,
            "group_ids": list(abs_species_names),
            "group_labels": list(abs_species_names),
            "group_members": [[name] for name in abs_species_names],
            "group_labels_with_members": list(abs_species_names),
            "group_map": ident,
            "active": False,
        }

    if not isinstance(abs_groups, dict):
        raise ValueError("abs_groups must be a mapping {group_id: [species, ...]}.")

    groups = []
    assigned_species: set[str] = set()
    for raw_group_id, raw_members in abs_groups.items():
        group_id = str(raw_group_id or "").strip()
        if not group_id:
            raise ValueError("abs_groups contains an empty group id.")
        if not isinstance(raw_members, (list, tuple)):
            raise ValueError(f"abs_groups[{group_id!r}] must be a list of species names.")
        members = []
        for raw_name in raw_members:
            species_name = str(raw_name or "").strip()
            if not species_name:
                continue
            if species_name not in abs_lookup:
                if species_name in species_all:
                    raise ValueError(
                        f"Species {species_name!r} is marked as non-absorbent and cannot be used in abs_groups."
                    )
                raise ValueError(f"Unknown species {species_name!r} in abs_groups[{group_id!r}].")
            if species_name in assigned_species:
                raise ValueError(f"Species {species_name!r} is assigned to multiple absorptivity groups.")
            assigned_species.add(species_name)
            members.append(species_name)
        if not members:
            raise ValueError(f"Absorptivity group {group_id!r} is empty.")
        groups.append({"id": group_id, "members": members})

    for species_name in abs_species_names:
        if species_name not in assigned_species:
            groups.append({"id": f"auto_{species_name}", "members": [species_name]})

    group_map = onp.zeros((len(abs_species_names), len(groups)), dtype=float)
    group_ids = []
    group_labels = []
    group_members = []
    group_labels_with_members = []
    for col, group in enumerate(groups):
        members = list(group["members"])
        for species_name in members:
            group_map[abs_lookup[species_name], col] = 1.0
        group_ids.append(str(group["id"]))
        label = _format_abs_group_label(group["id"])
        group_labels.append(label)
        group_members.append(members)
        if len(members) == 1 and members[0] == label:
            group_labels_with_members.append(label)
        else:
            group_labels_with_members.append(f"{label} ({','.join(members)})")

    return {
        "species_names": species_all,
        "abs_species_names": abs_species_names,
        "abs_indices": abs_indices,
        "group_ids": group_ids,
        "group_labels": group_labels,
        "group_members": group_members,
        "group_labels_with_members": group_labels_with_members,
        "group_map": group_map,
        "active": len(groups) < len(abs_species_names),
    }


def _solve_spectral_model(
    C_abs,
    YT,
    *,
    group_map=None,
    eps_solver_mode="soft_penalty",
    mu=1e-2,
    delta_mode="off",
    delta_rel=0.01,
    alpha_smooth=0.0,
    smooth_matrix=None,
    max_iters=300,
    weights_row=None,
    weight_regularization_mode="legacy",
):
    C_eff, G_map = _apply_abs_group_map(C_abs, group_map=group_map)
    E_group, lower_bound = _solve_absorptivities(
        C_eff,
        YT,
        eps_solver_mode=eps_solver_mode,
        mu=mu,
        delta_mode=delta_mode,
        delta_rel=delta_rel,
        alpha_smooth=alpha_smooth,
        smooth_matrix=smooth_matrix,
        max_iters=max_iters,
        weights_row=weights_row,
        weight_regularization_mode=weight_regularization_mode,
    )
    E_group = onp.asarray(E_group, dtype=float)
    A_species = G_map @ E_group
    yfit = C_eff @ E_group
    return {
        "C_eff": C_eff,
        "group_map": G_map,
        "E_group": E_group,
        "A_species": A_species,
        "yfit": yfit,
        "lower_bound": lower_bound,
    }

def _spectral_profile_objective(fit, YT, weights_row, mu, alpha_smooth, smooth_matrix, mode):
    """RMS-equivalent profiled objective; legacy mode preserves the old fit."""
    residual = (onp.asarray(fit["yfit"]) - onp.asarray(YT)) * onp.asarray(weights_row)
    total = float(onp.sum(residual ** 2))
    if mode == "absolute":
        A = onp.asarray(fit["E_group"], dtype=float)
        total += float(mu) * float(onp.sum(onp.minimum(A, 0.0) ** 2))
        if float(alpha_smooth) > 0.0 and smooth_matrix is not None:
            total += float(alpha_smooth) * float(onp.sum((A @ onp.asarray(smooth_matrix)) * A))
    return float(onp.sqrt(max(total, 0.0) / residual.size))


def _spectral_profile_residual(fit, YT, weights_row, mu, alpha_smooth, smooth_matrix, mode):
    """Residual whose squared norm reproduces the profiled Powell objective.

    The profile objective divides SSQ by the number of data points, not by
    the number of residuals including regularization. Keep that normalization
    even when the penalty contributes additional residuals.
    """
    residual = ((onp.asarray(fit["yfit"]) - onp.asarray(YT)) * onp.asarray(weights_row)).ravel()
    parts = [residual]
    if mode == "absolute":
        A = onp.asarray(fit["E_group"], dtype=float)
        parts.append(onp.sqrt(float(mu)) * onp.minimum(A, 0.0).ravel())
        if float(alpha_smooth) > 0.0 and smooth_matrix is not None:
            L = onp.asarray(smooth_matrix, dtype=float)
            eigenvalues, eigenvectors = onp.linalg.eigh((L + L.T) / 2)
            scale = max(float(onp.max(onp.abs(eigenvalues), initial=0.0)), 1.0)
            if onp.min(eigenvalues, initial=0.0) < -1e-12 * scale:
                raise ValueError("smoothness matrix must be positive semidefinite")
            root = eigenvectors * onp.sqrt(onp.maximum(eigenvalues, 0.0))
            parts.append((onp.sqrt(float(alpha_smooth)) * (A @ root)).ravel())
    return onp.concatenate(parts) / onp.sqrt(residual.size)


def _resolve_render_profile(render_quality: str):
    q = str(render_quality or "preview").strip().lower()
    if q == "full":
        return (8, 6), 100
    if q == "draft":
        return (5.5, 3.5), 72
    # preview default: lighter rendering while keeping legibility.
    return (6.5, 4.2), 82


def generate_figure_base64(
    x,
    y,
    mark,
    ylabel,
    xlabel,
    title,
    *,
    figsize=None,
    dpi=None,
    series_labels=None,
):
    """Generate a matplotlib figure and return as base64 encoded PNG."""
    try:
        # Debug shapes
        x_shape = np.shape(x)
        y_shape = np.shape(y)
        logger.debug("plot %r: x=%s, y=%s", title, x_shape, y_shape)
    except Exception:
        pass

    if figsize is None:
        figsize = (8, 6)
    if dpi is None:
        dpi = 100
    fig = Figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111)
    
    # Normaliza dimensiones para evitar mismatches (se comporta como en la interfaz anterior)
    x_arr = np.asarray(x).reshape(-1)
    y_arr = np.asarray(y)
    labels = list(series_labels) if isinstance(series_labels, (list, tuple)) else []

    if y_arr.ndim == 1:
        ax.plot(x_arr, y_arr, mark, label=(labels[0] if labels else None))
    elif y_arr.ndim == 2:
        if y_arr.shape[0] == x_arr.shape[0]:
            for i in range(y_arr.shape[1]):
                ax.plot(x_arr, y_arr[:, i], mark, label=(labels[i] if i < len(labels) else None))
        elif y_arr.shape[1] == x_arr.shape[0]:
            for i in range(y_arr.shape[0]):
                ax.plot(x_arr, y_arr[i, :], mark, label=(labels[i] if i < len(labels) else None))
        elif y_arr.size == x_arr.shape[0]:
            ax.plot(x_arr, y_arr.reshape(-1), mark, label=(labels[0] if labels else None))
        else:
            m = min(x_arr.shape[0], y_arr.shape[0])
            ax.plot(x_arr[:m], y_arr[:m, 0], mark, label=(labels[0] if labels else None))
    else:
        ax.plot(x_arr, y_arr.reshape(-1), mark, label=(labels[0] if labels else None))
    
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if labels:
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    
    # Save to base64
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    
    return img_base64

def generate_figure2_base64(x, y, y2, mark1, mark2, ylabel, xlabel, alpha, title, *, figsize=None, dpi=None):
    """Generate a matplotlib figure with two series and return as base64 encoded PNG."""
    try:
        # Debug shapes
        x_shape = np.shape(x)
        y_shape = np.shape(y)
        y2_shape = np.shape(y2)
        logger.debug("plot2 %r: x=%s, y=%s, y2=%s", title, x_shape, y_shape, y2_shape)
    except Exception:
        pass

    if figsize is None:
        figsize = (8, 6)
    if dpi is None:
        dpi = 100
    fig = Figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111)
    
    # Plot first series
    if isinstance(y, pd.DataFrame) or isinstance(y, onp.ndarray):
        y_arr = y.values if isinstance(y, pd.DataFrame) else y
        if y_arr.ndim == 2:
            # Check if dimensions match x
            if y_arr.shape[0] != len(x) and y_arr.shape[1] == len(x):
                y_arr = y_arr.T
                
            for i in range(y_arr.shape[1]):
                ax.plot(x, y_arr[:, i], mark1, alpha=alpha)
        else:
            ax.plot(x, y_arr, mark1, alpha=alpha)
    else:
        ax.plot(x, y, mark1, alpha=alpha)
    
    # Plot second series
    if isinstance(y2, pd.DataFrame) or isinstance(y2, onp.ndarray):
        y2_arr = y2.values if isinstance(y2, pd.DataFrame) else y2
        if y2_arr.ndim == 2:
            # Check if dimensions match x
            if y2_arr.shape[0] != len(x) and y2_arr.shape[1] == len(x):
                y2_arr = y2_arr.T
                
            for i in range(y2_arr.shape[1]):
                ax.plot(x, y2_arr[:, i], mark2, alpha=1.0)
        else:
            ax.plot(x, y2_arr, mark2, alpha=1.0)
    else:
        ax.plot(x, y2, mark2, alpha=1.0)
    
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    
    # Save to base64
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    
    return img_base64

def build_spectroscopy_plot_data(
    nm,
    Ct,
    ct_columns,
    Y_exp,
    Y_fit,
    residuals,
    C,
    species_labels,
    eigenvalues=None,
    efa_forward=None,
    efa_backward=None,
):
    """
    Construye una estructura genérica de datos para gráficas
    que la GUI pueda usar de forma flexible.
    """
    import numpy as np
    ct_columns = list(ct_columns) if ct_columns is not None else []

    numerics = {
        "nm": np.asarray(nm).tolist(),           # eje espectral
        "Ct": np.asarray(Ct).tolist(),           # concentraciones totales
        "Y_exp": np.asarray(Y_exp).tolist(),     # espectros exp.
        "Y_fit": np.asarray(Y_fit).tolist(),     # espectros ajustados
        "residuals": np.asarray(residuals).tolist(),
        "species_conc": np.asarray(C).tolist(),  # concentraciones de especies
    }

    if eigenvalues is not None:
        numerics["eigenvalues"] = np.asarray(eigenvalues).tolist()
    if efa_forward is not None:
        numerics["efa_forward"] = np.asarray(efa_forward).tolist()
    if efa_backward is not None:
        numerics["efa_backward"] = np.asarray(efa_backward).tolist()

    # Metadatos de ejes
    axes = {
        "wavelength": {
            "id": "wavelength",
            "label": "λ",
            "unit": "nm",
            "values_key": "nm",
        },
        "titration_step": {
            "id": "titration_step",
            "label": "Titration step",
            "unit": None,
            "length": len(numerics["Y_exp"][0]) if numerics["Y_exp"] else 0,
        },
    }

    # Añadir cada columna de Ct como eje posible
    for idx, col in enumerate(ct_columns):
        axes[f"Ct_{idx}"] = {
            "id": f"Ct_{idx}",
            "label": str(col),
            "unit": "M",
            "values_key": "Ct",
            "column": idx,
        }

    # Metadatos de series
    series = {
        "Y_exp": {
            "id": "Y_exp",
            "label": "Experimental spectra",
            "data_key": "Y_exp",
            "dims": ["wavelength", "titration_step"],
        },
        "Y_fit": {
            "id": "Y_fit",
            "label": "Fitted spectra",
            "data_key": "Y_fit",
            "dims": ["wavelength", "titration_step"],
        },
        "residuals": {
            "id": "residuals",
            "label": "Residuals",
            "data_key": "residuals",
            "dims": ["wavelength", "titration_step"],
        },
        "species_conc": {
            "id": "species_conc",
            "label": "Species concentrations",
            "data_key": "species_conc",
            "dims": ["titration_step", "species"],
            "categories": list(species_labels),
        },
    }

    if "eigenvalues" in numerics:
        series["eigenvalues"] = {
            "id": "eigenvalues",
            "label": "EFA eigenvalues",
            "data_key": "eigenvalues",
            "dims": ["eigenvalue_index"],
        }

    presets = [
        {
            "id": "main_spectra",
            "name": "Experimental vs fitted spectra",
            "x_axis": "wavelength",
            "y_series": ["Y_exp", "Y_fit"],
            "vary_along": "titration_step",
        },
        {
            "id": "residuals_vs_wavelength",
            "name": "Residuals vs λ",
            "x_axis": "wavelength",
            "y_series": ["residuals"],
            "vary_along": "titration_step",
        },
        {
            "id": "species_vs_titrant",
            "name": "Species distribution vs titrant",
            "x_axis": "Ct_0",  # luego mapearemos esto al huésped real
            "y_series": ["species_conc"],
            "vary_along": "species",
        },
    ]

    plot_meta = {"axes": axes, "series": series, "presets": presets}
    return {"numerics": numerics, "plot_meta": plot_meta}

def _sanitize_for_json(obj):
    """
    Replace NaN/Inf with None so Starlette's JSON encoder doesn't explode.
    Works recursively on dicts/lists/tuples.
    """
    import math
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [ _sanitize_for_json(v) for v in obj ]
    if isinstance(obj, (float, int)):
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        return obj
    return obj


def _resolve_ms_workers(ms_runs: int, requested: int | None) -> int:
    cpu_count = int(os.cpu_count() or 1)
    # Leave one CPU free by default to avoid UI starvation.
    max_recommended = max(1, cpu_count - 1)
    if requested is None:
        return max(1, min(int(ms_runs), max_recommended))
    try:
        req = int(requested)
    except (TypeError, ValueError):
        req = max_recommended
    return max(1, min(int(ms_runs), max_recommended, req))


def _objective_cache_key(k_vec) -> bytes:
    arr = onp.asarray(k_vec, dtype=float).ravel()
    return arr.tobytes()


def _new_objective_state(start_k) -> dict:
    return {
        "eval_count": 0,
        "cache": {},
        "cache_max": 8192,
        "error_count": 0,
        "best_rms": float("inf"),
        "best_k": onp.asarray(start_k, dtype=float).ravel().copy(),
    }


def _evaluate_spectro_objective(
    k_vec,
    *,
    solver,
    y_transposed,
    weights_row,
    eps_solver_mode,
    eps_mu,
    delta_mode,
    delta_rel,
    alpha_smooth,
    smooth_matrix,
    abs_group_map=None,
    objective_state: dict,
    weight_regularization_mode="legacy",
):
    expected_nk = getattr(solver, "n_constants", None)
    k_arr = _normalize_param_length(k_vec, expected_nk)
    if onp.any(onp.isnan(k_arr)) or onp.any(onp.isinf(k_arr)):
        return 1e50

    key = _objective_cache_key(k_arr)
    cached = objective_state["cache"].get(key)
    if cached is not None:
        return float(cached)

    if objective_state["eval_count"] % 16 == 0:
        _raise_if_cancelled()

    objective_state["eval_count"] += 1
    try:
        C = solver.concentraciones(k_arr)[0]
        if onp.any(onp.isnan(C)) or onp.any(onp.isinf(C)):
            val = 1e50
        else:
            fit = _solve_spectral_model(
                C,
                y_transposed,
                group_map=abs_group_map,
                eps_solver_mode=eps_solver_mode,
                mu=eps_mu,
                delta_mode=delta_mode,
                delta_rel=delta_rel,
                alpha_smooth=alpha_smooth,
                smooth_matrix=smooth_matrix,
                max_iters=300,
                weights_row=weights_row,
                weight_regularization_mode=weight_regularization_mode,
            )
            rms = _spectral_profile_objective(fit, y_transposed, weights_row, eps_mu,
                                               alpha_smooth, smooth_matrix, weight_regularization_mode)
            val = rms if onp.isfinite(rms) else 1e50
    except WeightedLinearSolveError:
        raise
    except Exception:
        objective_state["error_count"] += 1
        val = 1e50

    cache = objective_state["cache"]
    if len(cache) >= int(objective_state["cache_max"]):
        cache.clear()
    cache[key] = float(val)

    if onp.isfinite(val) and float(val) < float(objective_state["best_rms"]):
        objective_state["best_rms"] = float(val)
        objective_state["best_k"] = k_arr.copy()
    return float(val)


def _infer_n_complex_from_model(modelo) -> int:
    arr = onp.asarray(modelo, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Invalid model matrix shape: {arr.shape}")
    return max(int(abs(arr.shape[1] - arr.shape[0])), 0)


def _expected_param_count(modelo, model_settings, solver_param_transform=None) -> int:
    transform = coerce_param_transform(
        solver_param_transform,
        expected_rows=_infer_n_complex_from_model(modelo),
    )
    if transform is not None:
        return int(transform.shape[1])
    if str(model_settings or "").strip() in ("Non-cooperative", "Statistical"):
        return 1
    return int(_infer_n_complex_from_model(modelo))


def _normalize_param_length(k_vec, expected_nk: int | None, *, default_value: float = 1.0) -> onp.ndarray:
    arr = onp.asarray(k_vec, dtype=float).ravel()
    if expected_nk is None:
        return arr
    n_k = max(int(expected_nk), 0)
    if arr.size == n_k:
        return arr
    logger.warning(
        "Parameter length mismatch: resetting to nK (expected %d, got %d)",
        n_k,
        int(arr.size),
    )
    if n_k == 0:
        return onp.zeros((0,), dtype=float)
    out = onp.full(n_k, float(default_value), dtype=float)
    n_copy = min(int(arr.size), n_k)
    if n_copy > 0:
        out[:n_copy] = arr[:n_copy]
    return out


def _build_equilibrium_solver(
    algorithm,
    c_t_array,
    modelo,
    non_abs_species,
    model_settings,
    *,
    solver_param_transform=None,
    solver_model_settings=None,
):
    c_t_df = pd.DataFrame(onp.asarray(c_t_array, dtype=float))
    effective_model_settings = str(solver_model_settings or model_settings or "Free")
    expected_nk = _expected_param_count(modelo, effective_model_settings, solver_param_transform)
    if algorithm == "Newton-Raphson":
        from ..solvers import NewtonRaphson

        solver = NewtonRaphson(c_t_df, modelo, non_abs_species, effective_model_settings)
    elif algorithm == "Levenberg-Marquardt":
        from ..solvers import LevenbergMarquardt

        solver = LevenbergMarquardt(c_t_df, modelo, non_abs_species, effective_model_settings)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    transform = coerce_param_transform(
        solver_param_transform,
        expected_rows=_infer_n_complex_from_model(modelo),
    )
    if transform is None:
        setattr(solver, "n_constants", int(expected_nk))
        return solver
    wrapped = SolverParamTransformWrapper(solver=solver, transform=transform)
    setattr(wrapped, "n_constants", int(expected_nk))
    return wrapped


def _run_spectro_single_start(
    *,
    optimizer,
    algorithm,
    c_t_array,
    modelo,
    non_abs_species,
    model_settings,
    solver_param_transform,
    solver_model_settings,
    start_k,
    processed_bounds,
    seed,
    y_transposed,
    weights_row,
    eps_solver_mode,
    eps_mu,
    delta_mode,
    delta_rel,
    alpha_smooth,
    smooth_matrix,
    abs_group_map=None,
    weight_regularization_mode="legacy",
):
    from hmfit_core.api import _reject_retired_optimizer
    _reject_retired_optimizer({"optimizer": optimizer})
    solver = _build_equilibrium_solver(
        algorithm,
        c_t_array,
        modelo,
        non_abs_species,
        model_settings,
        solver_param_transform=solver_param_transform,
        solver_model_settings=solver_model_settings,
    )
    state = _new_objective_state(start_k)
    local_best = {"rms": float("inf"), "k": onp.asarray(start_k, dtype=float).ravel().copy()}
    callback_logs = []
    opt_result_obj = None

    def f_m(k_vec):
        return _evaluate_spectro_objective(
            k_vec,
            solver=solver,
            y_transposed=y_transposed,
            weights_row=weights_row,
            eps_solver_mode=eps_solver_mode,
            eps_mu=eps_mu,
            delta_mode=delta_mode,
            delta_rel=delta_rel,
            alpha_smooth=alpha_smooth,
            smooth_matrix=smooth_matrix,
            abs_group_map=abs_group_map,
            objective_state=state,
            weight_regularization_mode=weight_regularization_mode,
        )

    def callback_log(xk, convergence=None):
        del convergence
        key = _objective_cache_key(xk)
        val = state["cache"].get(key)
        if val is None:
            return
        if float(val) < float(local_best["rms"]):
            local_best["rms"] = float(val)
            local_best["k"] = onp.asarray(xk, dtype=float).ravel().copy()
            callback_logs.append(
                f"Iter: f(x)={float(val):.6e} | x={[float(xi) for xi in onp.asarray(xk, dtype=float).ravel()]}"
            )

    def _bounds_finite(bounds_list):
        for lb, ub in bounds_list:
            if lb is None or ub is None:
                return False
            if not onp.isfinite(lb) or not onp.isfinite(ub):
                return False
        return True

    if optimizer == "trf":
        return _run_spectro_trf(
            solver=solver, start_k=start_k, processed_bounds=processed_bounds, y_transposed=y_transposed,
            weights_row=weights_row, eps_solver_mode=eps_solver_mode, eps_mu=eps_mu, delta_mode=delta_mode,
            delta_rel=delta_rel, alpha_smooth=alpha_smooth, smooth_matrix=smooth_matrix,
            abs_group_map=abs_group_map, weight_regularization_mode=weight_regularization_mode,
        )

    try:
        if optimizer == "differential_evolution":
            opt_result_obj = differential_evolution(
                f_m,
                processed_bounds,
                x0=onp.asarray(start_k, dtype=float).ravel(),
                strategy="best1bin",
                maxiter=1000,
                popsize=15,
                tol=0.01,
                mutation=(0.5, 1),
                recombination=0.7,
                init="latinhypercube",
                callback=callback_log,
                seed=seed,
            )
        elif optimizer == "dual_annealing":
            opt_result_obj = dual_annealing(f_m, processed_bounds, seed=seed)
        elif optimizer == "basinhopping":
            minimizer_kwargs = {"method": "L-BFGS-B", "bounds": processed_bounds}
            opt_result_obj = basinhopping(
                f_m,
                onp.asarray(start_k, dtype=float).ravel(),
                niter=100,
                minimizer_kwargs=minimizer_kwargs,
                seed=seed,
            )
        elif optimizer == "global_local":
            if not _bounds_finite(processed_bounds):
                raise ValueError(
                    "Global-local optimization requires all bounds to be finite. Please set Min/Max for each parameter."
                )
            global_res = differential_evolution(
                f_m,
                processed_bounds,
                x0=onp.asarray(start_k, dtype=float).ravel(),
                maxiter=200,
                popsize=10,
                tol=0.05,
                seed=seed,
            )
            opt_result_obj = optimize.minimize(
                f_m,
                global_res.x,
                method="L-BFGS-B",
                bounds=processed_bounds,
                callback=callback_log,
            )
        else:
            opt_result_obj = optimize.minimize(
                f_m,
                onp.asarray(start_k, dtype=float).ravel(),
                method=optimizer,
                bounds=processed_bounds,
                callback=callback_log,
            )
    except WeightedLinearSolveError:
        raise
    except Exception as exc:
        if _is_fit_cancelled(exc):
            raise
        return {
            "ok": False,
            "error": str(exc),
            "run_k": onp.asarray(start_k, dtype=float).ravel().tolist(),
            "run_rms": float("inf"),
            "objective_evaluations": int(state["eval_count"]),
            "objective_errors": int(state["error_count"]),
            "nfev": 0,
            "success": False,
            "message": str(exc),
            "callback_logs": callback_logs[-5:],
        }

    run_k = onp.asarray(getattr(opt_result_obj, "x", start_k), dtype=float).ravel()
    try:
        run_rms = float(getattr(opt_result_obj, "fun"))
    except Exception:
        run_rms = float("nan")

    if not onp.isfinite(run_rms):
        cached = state["cache"].get(_objective_cache_key(run_k))
        if cached is not None:
            run_rms = float(cached)
    if onp.isfinite(local_best["rms"]) and (not onp.isfinite(run_rms) or float(local_best["rms"]) < float(run_rms)):
        run_rms = float(local_best["rms"])
        run_k = onp.asarray(local_best["k"], dtype=float).ravel().copy()
    if onp.isfinite(state["best_rms"]) and (not onp.isfinite(run_rms) or float(state["best_rms"]) < float(run_rms)):
        run_rms = float(state["best_rms"])
        run_k = onp.asarray(state["best_k"], dtype=float).ravel().copy()

    return {
        "ok": True,
        "error": "",
        "run_k": run_k.tolist(),
        "run_rms": float(run_rms if onp.isfinite(run_rms) else float("inf")),
        "objective_evaluations": int(state["eval_count"]),
        "objective_errors": int(state["error_count"]),
        "nfev": int(getattr(opt_result_obj, "nfev", 0) or 0),
        "success": bool(getattr(opt_result_obj, "success", onp.isfinite(run_rms))),
        "message": str(getattr(opt_result_obj, "message", "")),
        "nit": int(getattr(opt_result_obj, "nit", 0) or 0),
        "scaled_gradient": getattr(opt_result_obj, "scaled_gradient", None),
        "active_bounds": onp.asarray(getattr(opt_result_obj, "active_bounds", []), dtype=bool).tolist(),
        "callback_logs": callback_logs[-5:],
    }


#: optimizers that use no derivative of the objective
DERIVATIVE_FREE_OPTIMIZERS = frozenset({"powell", "nelder-mead", "cobyla", "differential_evolution",
                                        "dual_annealing"})


def optimizer_jacobian_source(optimizer: str) -> str:
    """Derivative information used by an optimizer of the spectroscopy objective."""
    optimizer = str(optimizer).strip().lower()
    if optimizer == "trf":
        return "analytic"
    if optimizer in DERIVATIVE_FREE_OPTIMIZERS:
        return "none"
    return "finite-difference (SciPy, objective)"


def spectro_residual_model(*, solver, y_transposed, weights_row, eps_solver_mode, eps_mu, delta_mode, delta_rel,
                           alpha_smooth, smooth_matrix, abs_group_map=None, weight_regularization_mode="legacy",
                           jacobian="auto", row_reduction="off"):
    """Residual model whose squared norm is this processor's objective (rms^2); see
    hmfit_core.optimization.spectroscopy. The estimator is never altered. ``row_reduction``
    'auto' lets the optimizer work on the exact QR-reduced residual where it applies (same
    objective, fewer rows); diagnostics keep 'off'."""
    from hmfit_core.optimization.spectroscopy import SpectroscopyResidualModel
    return SpectroscopyResidualModel(
        solver=solver, y_transposed=y_transposed, weights_row=weights_row, eps_solver_mode=eps_solver_mode,
        eps_mu=eps_mu, delta_mode=delta_mode, delta_rel=delta_rel, alpha_smooth=alpha_smooth,
        smooth_matrix=smooth_matrix, abs_group_map=abs_group_map,
        weight_regularization_mode=weight_regularization_mode, jacobian=jacobian,
        cancel_check=_raise_if_cancelled, row_reduction=row_reduction)


def _run_spectro_trf(*, solver, start_k, processed_bounds, **estimator):
    """One bounded trust-region-reflective refinement (SciPy least_squares) of the
    production residual with the analytic VarPro Jacobian (finite differences
    only where the analytic form does not apply; reported)."""
    from hmfit_core.optimization.local import trf_fit
    model = spectro_residual_model(solver=solver, row_reduction="auto", **estimator)
    x0 = onp.asarray(start_k, dtype=float).ravel()
    try:
        r = trf_fit(model, x0, processed_bounds)
    except WeightedLinearSolveError:
        raise
    except Exception as exc:
        if _is_fit_cancelled(exc):
            raise
        return {"ok": False, "error": str(exc), "run_k": x0.tolist(), "run_rms": float("inf"),
                "objective_evaluations": int(model.stats["residual_evaluations"]),
                "objective_errors": 0, "nfev": 0, "success": False, "message": str(exc),
                "callback_logs": [], "actual_optimizer": "trf", "jacobian_source": "none"}
    return {
        "ok": True, "error": "", "run_k": r.x.tolist(), "run_rms": float(r.rms),
        "objective_evaluations": int(model.stats["residual_evaluations"]), "objective_errors": 0,
        "nfev": int(r.nfev), "njev": int(r.njev), "success": bool(r.success), "message": str(r.message),
        "nit": int(r.njev), "scaled_gradient": None, "active_bounds": onp.asarray(r.active_mask, bool).tolist(),
        "callback_logs": [f"TRF: rms {r.rms_start:.6e} -> {r.rms:.6e} ({r.nfev} residual evaluations, "
                          f"{r.njev} Jacobians, {r.jacobian_source}; {r.message})"],
        "actual_optimizer": "trf", "jacobian_source": r.jacobian_source, "returned_start": bool(r.returned_start),
        "start_clipped": bool(r.start_clipped), "projected_gradient": float(r.projected_gradient),
        "rms_start": float(r.rms_start), "jacobian_stats": {k: v for k, v in model.stats.items() if k != "seconds"},
    }


#: starts of the default (guided) multi-start: the guided start and four perturbations
DEFAULT_MULTISTART_STARTS = 5


def _run_spectro_strategy(strategy, options, *, common_payload, solver, k_start, processed_bounds, fixed_mask,
                          c_t, modelo, model_settings, solver_param_transform, seed, consume, removed_rss=0.0):
    """Search strategy around the user's optimizer (hmfit_core.optimization.search).

    Every local run is one call of _run_spectro_single_start with the optimizer
    the user chose; profile and global scans evaluate the production objective
    directly. The guided start (equilibrium-scale heuristic) is only an extra
    start: the user's start is always run and the best feasible point is kept.
    """
    from hmfit_core.optimization import search as S

    state = _new_objective_state(k_start)
    obj_kw = {key: common_payload[key] for key in (
        "y_transposed", "weights_row", "eps_solver_mode", "eps_mu", "delta_mode", "delta_rel", "alpha_smooth",
        "smooth_matrix", "abs_group_map", "weight_regularization_mode")}

    def objective(theta):
        val = _evaluate_spectro_objective(theta, solver=solver, objective_state=state, **obj_kw)
        return val if val < 1e49 else float("inf")

    local_evals = {"n": 0}

    def local(x0, label):
        payload = dict(common_payload, start_k=onp.asarray(x0, dtype=float).ravel(), seed=seed)
        rr = _run_spectro_single_start(**payload)
        consume(rr)
        local_evals["n"] += int(rr.get("objective_evaluations", 0) or 0)
        info = {key: rr.get(key) for key in ("success", "message", "nfev", "active_bounds", "returned_start",
                                              "jacobian_source", "projected_gradient", "rms_start")
                if rr.get(key) is not None}
        info["optimizer"] = info["actual_optimizer"] = rr.get("actual_optimizer", common_payload["optimizer"])
        info["objective_evaluations"] = int(rr.get("objective_evaluations", 0) or 0)
        if not rr.get("ok", False):
            info.update(success=False, error=rr.get("error", ""))
            return S.Candidate(onp.asarray(x0, dtype=float), float("inf"), label, info)
        return S.Candidate(onp.asarray(rr["run_k"], dtype=float), float(rr["run_rms"]), label, info)

    guided = None
    if strategy in ("multistart", "auto") and options.get("guided_start", True):
        try:
            guided = S.guided_parameters(modelo, c_t, model_settings=model_settings,
                                         transform=solver_param_transform, n_params=len(k_start))
        except Exception as exc:          # a suggestion only: never blocks the fit
            log_progress(f"[strategy] guided start not available: {exc}")
    seed_val = int(options["seed"]) if options.get("seed") is not None else (0 if seed is None else int(seed))
    n_obs = int(onp.asarray(common_payload["y_transposed"]).size)
    gm = common_payload.get("abs_group_map")
    n_abs = int(onp.asarray(gm).shape[1]) if gm is not None else int(
        max(onp.asarray(modelo).shape[1] - len(common_payload["non_abs_species"]), 1))
    n_linear = n_abs * int(onp.asarray(common_payload["y_transposed"]).shape[1])
    problem = S.SearchProblem(objective, local, processed_bounds, k_start, fixed_mask=fixed_mask, guided=guided,
                              seed=seed_val, n_obs=n_obs, n_linear=n_linear, removed_rss=removed_rss)
    if guided is not None:
        problem.log.append("guided start (suggestion, run in addition to the user's start): "
                           + str(onp.round(problem.guided, 4).tolist()))
    problem.log.append(f"strategy {strategy}, local optimizer {common_payload['optimizer']}, seed {seed_val}")
    if strategy == "multistart":
        start_kind = str(options.get("start_kind") or "guided").strip().lower()
        if start_kind not in ("guided", "sobol"):
            raise ValueError(f"Unknown multi-start start kind {start_kind!r} (guided or sobol).")
        if start_kind == "guided" and problem.guided is None:
            raise ValueError("Guided multi-start needs the guided start, which is not available for this "
                             "model; choose start_kind='sobol' explicitly.")
        if start_kind == "guided":
            # validated configuration (docs/TRF_CONFIRMATORY_VALIDATION.md): the guided start and
            # n - 1 perturbations of +-1 log unit around it, besides the user's start
            n = int(options.get("n_starts") or DEFAULT_MULTISTART_STARTS)
            starts = S.guided_perturbed_starts(problem, n)
            labels = ["guided"] + [f"guided+{j}" for j in range(1, len(starts))]
            problem.log.append(f"multi-start: user start + {len(starts)} guided starts (guided and "
                               f"{len(starts) - 1} perturbations of +-1 log unit)")
        else:
            n = int(options.get("n_starts") or (2 * int(problem.free.sum()) + 2))
            starts = S.sobol_starts(problem, n) if problem.finite_box else S.random_starts(problem, n)
            kind = "Sobol" if problem.finite_box else "random (bounds not finite)"
            labels = [f"{kind.split()[0].lower()}{j}" for j in range(len(starts))]
            if problem.guided is not None:
                starts, labels = [problem.guided] + list(starts), ["guided"] + labels
            problem.log.append(f"multi-start: user start + {len(starts)} starts ({kind})")
        result = S.run_multistart(problem, starts, labels)
    elif strategy == "global":
        result = S.run_global(problem)
    elif strategy == "profile":
        result = S.run_profile(problem, h=float(options.get("profile_h", 0.5)))
    elif strategy == "auto":
        result = S.run_auto(problem)
    else:
        raise ValueError(f"unsupported strategy {strategy!r}")
    result.flags["_local_evaluations"] = local_evals["n"]
    result.flags["guided_start"] = None if problem.guided is None else problem.guided.tolist()
    result.flags["seed"] = seed_val
    return result


def _spectro_optimization_validation(*, solver, common_payload, k_start, k_final, processed_bounds, fixed_mask,
                                     optimizer, strategy, search_result, optimizer_summary, rms_final,
                                     scientific_status, uncertainty_status, skipped, param_names=None,
                                     noise_rss=None, noise_ratio=None):
    """Result-validation fields (hmfit_core.optimization.validation) of the returned constants."""
    from hmfit_core.optimization.validation import assess_point, build_optimization_validation
    est = {key: common_payload[key] for key in (
        "y_transposed", "weights_row", "eps_solver_mode", "eps_mu", "delta_mode", "delta_rel", "alpha_smooth",
        "smooth_matrix", "abs_group_map", "weight_regularization_mode")}
    run_info = dict(optimizer_summary.get("run_info") or {})
    point_check = None
    rms_start = None
    scan = None
    try:
        model = spectro_residual_model(solver=solver, **est)
        rms_start = float(model.objective(onp.asarray(k_start, dtype=float)))
        if not skipped:
            n_obs = int(onp.count_nonzero(onp.isfinite(common_payload["y_transposed"])))
            gm = common_payload.get("abs_group_map")
            n_abs = int(onp.asarray(gm).shape[1]) if gm is not None else int(
                max(onp.asarray(common_payload["modelo"]).shape[1] - len(common_payload["non_abs_species"]), 1))
            n_free = int(sum(1 for f in fixed_mask if not f)) if len(fixed_mask) else len(k_final)
            try:                       # absorptivities that the data determine (rank per channel)
                C_final = onp.asarray(solver.concentraciones(onp.asarray(k_final, dtype=float))[0], dtype=float)
                n_abs = int(onp.linalg.matrix_rank(C_final if gm is None else C_final @ onp.asarray(gm, dtype=float)))
            except (onp.linalg.LinAlgError, ValueError):
                pass
            dof = n_obs - n_abs * int(onp.asarray(common_payload["y_transposed"]).shape[1]) - n_free
            point_check = assess_point(model, onp.asarray(k_final, dtype=float), processed_bounds, fixed_mask,
                                       dof=dof, names=param_names, noise_ratio=noise_ratio)
            if n_free == 1:
                from hmfit_core.optimization.search import scan_one_constant
                scan = scan_one_constant(
                    spectro_residual_model(solver=solver, row_reduction="auto", **est).objective, k_final, k_start,
                    processed_bounds, fixed_mask, dof=dof, n_obs=n_obs, noise_rss=noise_rss,
                    cancel_check=_raise_if_cancelled)
    except Exception as exc:
        if _is_fit_cancelled(exc):
            raise
        logger.exception("Unable to assess the returned constants")
        point_check = {"local_optimality_verified": None, "local_optimality_reason": f"check failed: {exc}"}
    actual = run_info.get("actual_optimizer") or optimizer
    jac = run_info.get("jacobian_source") or optimizer_jacobian_source(actual)
    alternatives, multiple = [], False
    log_lines = []
    extra = {}
    if search_result is not None:
        alternatives = search_result.alternatives
        multiple = len(search_result.candidates) > 1 or bool(search_result.profile)
        log_lines = list(search_result.log)
        extra = {"local_runs": search_result.local_runs, "search_objective_evaluations":
                 search_result.objective_evaluations, "search_seconds": search_result.seconds,
                 "best_candidate": search_result.best.label, "guided_start": search_result.flags.get("guided_start"),
                 "strategy_seed": search_result.flags.get("seed"),
                 "auto_path": search_result.flags.get("auto_path"),
                 "auto_reasons": search_result.flags.get("auto_reasons")}
    if run_info.get("projected_gradient") is not None:
        extra["optimizer_projected_gradient"] = run_info["projected_gradient"]
    return build_optimization_validation(
        scientific_status=scientific_status,
        optimizer_success=None if skipped else bool(optimizer_summary.get("success", False)),
        rms_start=rms_start, rms_final=None if skipped else rms_final, theta_start=k_start,
        theta_final=k_final, bounds=processed_bounds, fixed_mask=fixed_mask,
        search_strategy="none (optimization skipped)" if skipped else strategy, requested_optimizer=optimizer,
        actual_optimizer="none" if skipped else actual, jacobian_source="none" if skipped else jac,
        fallback_used=False, point_check=point_check, alternatives=alternatives,
        explored_multiple_starts=multiple, uncertainty_status=uncertainty_status, search_log=log_lines,
        extra=extra, scan=scan)


def _run_spectro_single_start_worker(payload: dict):
    return _run_spectro_single_start(**payload)

def process_spectroscopy_data(
    file_path,
    spectra_sheet,
    conc_sheet,
    column_names,
    receptor_label,
    guest_label,
    efa_enabled,
    efa_eigenvalues,
    modelo,
    non_abs_species,
    species_names,
    abs_groups,
    solver_param_transform,
    solver_model_settings,
    param_names,
    algorithm,
    model_settings,
    optimizer,
    initial_k,
    bounds,
    channels_raw=None,
    channels_mode=None,
    channels_resolved=None,
    show_stability_diagnostics: bool = False,
    multi_start_runs: int = 1,
    multi_start_seeds=None,
    baseline_mode: str = "off",
    baseline_start: float = 450.0,
    baseline_end: float = 600.0,
    baseline_auto_quantile: float = 0.20,
    baseline_apply_per_spectrum: bool = True,
    weighting_mode: str = "none",
    weighting_eps: float = 1e-12,
    weighting_power: float = 1.0,
    weighting_normalize: bool = True,
    eps_solver_mode: str = DEFAULT_EPS_SOLVER_MODE,
    eps_mu: float = 1e-2,
    delta_mode: str = "off",
    delta_rel: float = 0.01,
    alpha_smooth: float = 0.0,
    render_graphs: bool = True,
    render_quality: str = "preview",
    skip_optimization: bool = False,
    preset_k=None,
    multi_start_parallel: bool = False,
    multi_start_max_workers: int | None = None,
    weights_matrix=None,
    weight_regularization_mode="legacy",
    optimization_strategy: str = "local",
    strategy_options=None,
):
    """
    Main processing function.
    Returns dict with results and optional base64-encoded graphs.
    weights_matrix contains nonnegative statistical weights per observation;
    existing wavelength weights remain residual multipliers.
    optimization_strategy selects how starts are explored around the chosen
    optimizer (hmfit_core.optimization.search): "local" (historical behaviour,
    including multi_start_runs), "multistart", "global", "profile" or "auto"
    (experimental). No strategy changes the model, the fixed constants, the
    bounds or the estimator; every decision is logged.
    """
    from hmfit_core.api import _reject_retired_optimizer
    _reject_retired_optimizer({"optimizer": optimizer})
    from hmfit_core.optimization.search import STRATEGIES as _STRATEGIES
    optimization_strategy = str(optimization_strategy or "local").strip().lower()
    if optimization_strategy not in _STRATEGIES:
        raise ValueError(f"Unknown optimization strategy {optimization_strategy!r}; "
                         f"choose one of {', '.join(_STRATEGIES)}.")
    strategy_options = dict(strategy_options or {})
    # one seed per run, fixed before anything is read or dispatched: explicit seeds are used
    # exactly (invalid ones are an error), missing ones are generated here and recorded
    from hmfit_core.optimization.multistart_seeds import (
        data_scale,
        multistart_record,
        record_selection,
        resolve_multistart_seeds,
        select_run,
        valid_run,
    )

    ms_info = resolve_multistart_seeds(multi_start_runs, multi_start_seeds)
    if ms_info["duplicates"]:
        log_progress(f"[MS] repeated seeds {ms_info['duplicates']}: those runs start from the same point.")
    log_lines = []
    t_total_start = time.perf_counter()
    stage_times = {
        "parse_s": 0.0,
        "solver_s": 0.0,
        "optimization_s": 0.0,
        "postprocess_s": 0.0,
        "graphs_s": 0.0,
        "total_s": 0.0,
    }

    def log(msg: str):
        try:
            log_lines.append(str(msg))
        except Exception:
            pass
        log_progress(str(msg))

    log_progress("Processing started...")
    t_parse_start = time.perf_counter()

    weight_regularization_mode = str(weight_regularization_mode).strip().lower()
    if weight_regularization_mode not in REGULARIZATION_CONVENTIONS:
        raise ValueError("weight_regularization_mode must be one of " + ", ".join(REGULARIZATION_CONVENTIONS))
    # the convention entered by the user; the solver mode is resolved below
    regularization_convention = weight_regularization_mode
    baseline_mode = _normalize_mode(baseline_mode, {"off", "range", "auto"}, "off")
    weighting_mode = _normalize_mode(weighting_mode, {"none", "std", "max"}, "none")
    eps_solver_mode = normalize_eps_solver_mode(eps_solver_mode)
    delta_mode = _normalize_mode(delta_mode, {"off", "relative"}, "off")
    try:
        baseline_start = float(baseline_start)
    except (TypeError, ValueError):
        baseline_start = 450.0
    try:
        baseline_end = float(baseline_end)
    except (TypeError, ValueError):
        baseline_end = 600.0
    try:
        baseline_auto_quantile = float(baseline_auto_quantile)
    except (TypeError, ValueError):
        baseline_auto_quantile = 0.20
    try:
        weighting_eps = float(weighting_eps)
    except (TypeError, ValueError):
        weighting_eps = 1e-12
    try:
        weighting_power = float(weighting_power)
    except (TypeError, ValueError):
        weighting_power = 1.0
    try:
        eps_mu = float(eps_mu)
    except (TypeError, ValueError):
        eps_mu = 1e-2
    try:
        delta_rel = float(delta_rel)
    except (TypeError, ValueError):
        delta_rel = 0.01
    try:
        alpha_smooth = float(alpha_smooth)
    except (TypeError, ValueError):
        alpha_smooth = 0.0
    if weight_regularization_mode in ("absolute", "dimensionless_v1"):
        if not onp.isfinite(eps_mu) or eps_mu < 0 or not onp.isfinite(alpha_smooth) or alpha_smooth < 0:
            raise ValueError("absolute mode requires finite, nonnegative mu and alpha_smooth")
        if eps_solver_mode == "nnls_hard" and alpha_smooth > 0:
            raise ValueError("absolute mode does not support NNLS with smoothing")
    render_quality = str(render_quality or "preview").strip().lower()
    if render_quality not in {"preview", "full", "draft"}:
        render_quality = "preview"
    render_figsize, render_dpi = _resolve_render_profile(render_quality)
    
    # Read Excel data
    spec = pd.read_excel(file_path, spectra_sheet, header=0, index_col=0)
    axis_numeric = pd.to_numeric(spec.index, errors="coerce")
    spec = spec.loc[axis_numeric.notna()].copy()
    spec.index = axis_numeric[axis_numeric.notna()].astype(float)

    channels_total = int(len(spec))
    warnings_list = []

    resolved = channels_resolved or []
    if isinstance(resolved, (list, tuple)) and len(resolved) > 0:
        resolved = [float(x) for x in resolved]
        axis_vals = spec.index.to_numpy(dtype=float)
        mask = onp.zeros_like(axis_vals, dtype=bool)
        for target in resolved:
            mask |= onp.isclose(axis_vals, float(target), rtol=0.0, atol=1e-8)
        if not mask.any():
            raise ValueError("No matching channels found in Spectra axis for the provided channels_resolved.")
        spec = spec.iloc[mask].copy()

    # Guardrail: EFA needs at least 2 spectral channels
    if efa_enabled and int(len(spec)) < 2:
        efa_enabled = False
        warnings_list.append("EFA disabled: requires at least 2 channels.")

    nm = spec.index.to_numpy()
    
    concentracion = pd.read_excel(file_path, conc_sheet, header=0)
    C_T = concentracion[column_names].to_numpy()
    n_comp = len(column_names)
    model_raw = np.asarray(modelo, dtype=float) if modelo is not None else np.zeros((0, 0))
    model_cols = model_raw.shape[1] if model_raw.ndim == 2 else 0
    model_rows = model_raw.shape[0] if model_raw.ndim == 2 else 0
    
    # Create column index mapping
    column_indices_in_C_T = {name: index for index, name in enumerate(column_names)}
    
    receptor_index_in_C_T = column_indices_in_C_T.get(receptor_label, -1)
    guest_index_in_C_T = column_indices_in_C_T.get(guest_label, -1)
    
    G = None
    H = None
    if guest_index_in_C_T != -1:
        G = C_T[:, guest_index_in_C_T]
    if receptor_index_in_C_T != -1:
        H = C_T[:, receptor_index_in_C_T]

    guest_missing = (guest_label is None) or (str(guest_label).strip() == "") or (G is None)
    guest_label_display = str(receptor_label or "") if guest_missing else str(guest_label or "")
    n_comp_plot = n_comp
    
    nc = len(C_T)
    nw = len(spec)
    channels_used = int(nw)

    spec_arr = spec.to_numpy(dtype=float)
    # Fit matrix convention: A_exp = (n_points × n_channels).
    A_exp_raw = spec_arr.T
    A_exp_used = A_exp_raw
    efa_ev_used = None
    efa_max_ev = int(min(A_exp_raw.shape)) if A_exp_raw.ndim == 2 else 0
    if efa_enabled:
        if efa_max_ev < 1:
            efa_enabled = False
            warnings_list.append("EFA disabled: empty spectra matrix.")
        else:
            A_exp_used, efa_ev_used, efa_max_ev = apply_efa_svd(A_exp_raw, efa_eigenvalues)
            log_progress(
                "EFA SVD: Y_raw shape=%s, Y_used shape=%s, ev_requested=%s, ev_used=%s, max_ev=%s"
                % (A_exp_raw.shape, A_exp_used.shape, efa_eigenvalues, efa_ev_used, efa_max_ev)
            )
            assert A_exp_used.shape == A_exp_raw.shape, "EFA shape mismatch"
            if A_exp_used.shape != A_exp_raw.shape:
                raise ValueError(
                    f"EFA shape mismatch: raw={A_exp_raw.shape}, used={A_exp_used.shape}"
                )

    Y_used_matrix_raw = onp.asarray(A_exp_used, dtype=float)  # (m_points x n_lambda)
    Y_used_matrix_corr, baseline_vals, baseline_meta = baseline_correct(
        Y_used_matrix_raw,
        nm,
        mode=baseline_mode,
        start=baseline_start,
        end=baseline_end,
        auto_quantile=baseline_auto_quantile,
        apply_per_spectrum=baseline_apply_per_spectrum,
    )
    if baseline_meta.get("warning"):
        warnings_list.append(str(baseline_meta["warning"]))
    # With EFA (fewer singular values than the maximum) three matrices are kept apart, in the
    # scale of the fit: experimental, reconstructed (the one the optimizer uses) and calculated.
    efa_active = bool(efa_enabled) and _svd_rec.is_active(efa_ev_used, A_exp_raw.shape)
    preprocessing = _svd_rec.SpectralPreprocessing(
        efa_ev_used if efa_active else None, baseline_meta.pop("channel_indices", None), baseline_apply_per_spectrum)
    Y_experimental = Y_used_matrix_corr if not efa_active else A_exp_raw - preprocessing.baseline(A_exp_raw)[:, None]
    experimental_data = None
    if efa_active:
        experimental_data = {"Y_exp": Y_experimental.T, "Y_raw": onp.asarray(A_exp_raw, dtype=float).T,
                             "rank": int(efa_ev_used), "preprocessing": preprocessing.to_dict()}

    baseline_mode_used = str(baseline_meta.get("mode", baseline_mode))
    if baseline_mode_used == "range":
        log_progress(
            "Baseline: range %.3g-%.3g nm (%d channels)"
            % (
                float(baseline_meta.get("start", baseline_start)),
                float(baseline_meta.get("end", baseline_end)),
                int(baseline_meta.get("n_baseline_channels", 0)),
            )
        )
    elif baseline_mode_used == "auto":
        log_progress(
            "Baseline: auto (quantile=%.3g, channels=%d)"
            % (
                float(baseline_meta.get("quantile", baseline_auto_quantile)),
                int(baseline_meta.get("n_baseline_channels", 0)),
            )
        )
    else:
        log_progress("Baseline: off")

    weights_per_lambda, weighting_meta = compute_spectral_weights(
        Y_used_matrix_corr,
        mode=weighting_mode,
        eps=weighting_eps,
        power=weighting_power,
        normalize=weighting_normalize,
    )
    if weighting_meta.get("warning"):
        warnings_list.append(str(weighting_meta["warning"]))
        log_progress(str(weighting_meta["warning"]))
    log_progress(
        "Weighting: %s (min=%.3g, max=%.3g, power=%.3g)"
        % (
            str(weighting_meta.get("mode", weighting_mode)),
            float(weighting_meta.get("w_min", 0.0)),
            float(weighting_meta.get("w_max", 1.0)),
            float(weighting_meta.get("power", weighting_power)),
        )
    )

    Y = np.asarray(Y_used_matrix_corr.T)
    Y_raw = np.asarray(A_exp_raw.T)              # as measured, also with EFA
    weights_lambda = np.asarray(weights_per_lambda, dtype=float)
    weights_row = weights_lambda[None, :]
    # Phase 2: optional per-point weight matrix (n_points x n_lambda), in the
    # same orientation as the residual matrix used by the fit (rows = titration
    # points, columns = wavelengths). Multiplies the per-wavelength profile and
    # drives the weighted column estimator so the linear projection minimizes
    # exactly the same weighted residual as the objective.
    if weights_matrix is not None:
        Wm = np.asarray(weights_matrix, dtype=float)
        expected_shape = (int(Y_used_matrix_corr.shape[0]), int(Y_used_matrix_corr.shape[1]))
        if Wm.shape == (1, expected_shape[1]):
            Wm = np.broadcast_to(Wm, expected_shape).copy()
        elif Wm.shape == (expected_shape[0], 1):
            Wm = np.broadcast_to(Wm, expected_shape).copy()
        if Wm.shape != expected_shape:
            raise ValueError(
                f"weights_matrix shape {Wm.shape} does not match data matrix {expected_shape} "
                "(rows = titration points, columns = wavelengths)."
            )
        if not np.all(np.isfinite(Wm)) or np.any(Wm < 0):
            raise ValueError("weights_matrix must contain finite nonnegative statistical weights.")
        weights_row = weights_lambda[None, :] * np.sqrt(Wm)
        log_progress(
            "Per-point weights matrix active: shape %s, min=%.3g, max=%.3g, zeros=%d"
            % (
                tuple(Wm.shape),
                float(Wm.min()) if Wm.size else 0.0,
                float(Wm.max()) if Wm.size else 0.0,
                int(np.count_nonzero(Wm == 0.0)),
            )
        )
    n_lambda = int(Y.shape[0])
    smooth_matrix = None
    if alpha_smooth > 0.0 and n_lambda < 3:
        warnings_list.append("alpha_smooth requested but fewer than 3 channels are available; smoothing disabled.")
        alpha_smooth = 0.0
    regularization = _regularization.resolve(
        regularization_convention, mu=eps_mu, alpha=alpha_smooth, n_lambda=n_lambda,
        wavelengths=onp.asarray(nm, dtype=float), totals=onp.asarray(C_T, dtype=float),
        weights_row=weights_row)
    weight_regularization_mode = regularization["solver_mode"]
    eps_mu = float(regularization["mu_effective"])
    alpha_smooth = float(regularization["alpha_effective"])
    smooth_matrix = regularization["smooth_matrix"]
    regularization_block = _regularization.public_block(regularization, onp.asarray(nm, dtype=float))
    if regularization_convention == "dimensionless_v1":
        log_progress(
            "Regularization dimensionless_v1: mu~=%.3g alpha~=%.3g d_ref=%.4g -> mu=%.4g alpha=%.4g (%s)"
            % (regularization["mu_user"], regularization["alpha_user"], regularization["d_ref"],
               eps_mu, alpha_smooth, regularization["operator"]))
    smooth_eig = None
    if alpha_smooth > 0.0 and smooth_matrix is not None:
        smooth_eig = onp.linalg.eigh(onp.asarray(smooth_matrix, dtype=float))  # once; reused by the diagnostic
        smax_l = float(onp.max(smooth_eig[0]))
        regularization_block["lambda_max_L"] = smax_l
        log_progress(
            "Smoothness: alpha=%.3g, n_lambda=%d, ||L||2=%.3g"
            % (alpha_smooth, n_lambda, smax_l)
        )
    
    graphs = {
        "fit": "",
        "concentrations": "",
        "absorptivities": "",
        "eigenvalues": "",
        "efa": "",
        "residuals": "",
    }
    
    # SVD/EFA function
    def SVD_EFA(spec, ev_used):
        spec_arr = onp.asarray(spec, dtype=float)
        n_channels = spec_arr.shape[0]
        n_points = spec_arr.shape[1] if spec_arr.ndim > 1 else 0
        n_max = int(min(n_points, n_channels))

        u, s_full, vh = onp.linalg.svd(spec_arr, full_matrices=False)

        if n_max < 1:
            EV = 0
        elif ev_used is None:
            EV = n_max
        else:
            try:
                EV = int(ev_used)
            except (TypeError, ValueError):
                EV = n_max
            if EV <= 0:
                EV = n_max
            EV = max(1, min(EV, n_max))
        log_progress(f"Eigenvalues used: {EV}")
        logger.debug(
            "EFA SVD shapes: spec=%s u=%s s=%s vh=%s EV=%s",
            spec_arr.shape,
            u.shape,
            s_full.shape,
            vh.shape,
            EV,
        )

        forward = np.full((n_points, EV), np.nan)
        backward = np.full((n_points, EV), np.nan)
        for i in range(1, n_points + 1):
            s_sub = onp.linalg.svd(spec_arr.T[:i, :], compute_uv=False)
            m = min(EV, s_sub.size)
            forward[i - 1, :m] = s_sub[:m]
        for i in range(n_points):
            s_sub = onp.linalg.svd(spec_arr.T[i:, :], compute_uv=False)
            m = min(EV, s_sub.size)
            backward[i, :m] = s_sub[:m]

        if EV <= 0:
            Y = spec_arr
        else:
            Y = (u[:, :EV] * s_full[:EV]) @ vh[:EV, :]
        return Y, EV, s_full, forward, backward
    
    eigenvalues = None
    efa_forward = None
    efa_backward = None
    if efa_enabled:
        _, EV, eigenvalues, efa_forward, efa_backward = SVD_EFA(spec_arr, efa_ev_used)
    else:
        EV = nc
    
    C_T_df = pd.DataFrame(C_T)
    modelo = np.array(modelo).T if isinstance(modelo, list) else np.array(modelo)
    nas = non_abs_species

    # ---- Inicialización de parámetros y límites (replica flujo anterior) ----
    def _safe_float_list(seq):
        vals = []
        for v in seq:
            try:
                vals.append(float(v))
            except (TypeError, ValueError):
                continue
        return vals

    solver_model_settings = str(solver_model_settings or model_settings or "Free")
    expected_nk = _expected_param_count(modelo, solver_model_settings, solver_param_transform)
    k = np.asarray(_normalize_param_length(_safe_float_list(initial_k), expected_nk), dtype=float)
    solver_param_transform_arr = coerce_param_transform(
        solver_param_transform,
        expected_rows=_infer_n_complex_from_model(modelo),
    )
    param_names = list(param_names or [])
    if len(param_names) != int(k.size):
        param_names = [f"K{i+1}" for i in range(int(k.size))]
    if solver_param_transform_arr is not None:
        log_progress(
            "Equation parameter mapping active: %d reaction constants -> %d solver betas."
            % (int(solver_param_transform_arr.shape[1]), int(solver_param_transform_arr.shape[0]))
        )

    def _to_bound(val, default):
        try:
            v = float(val)
        except (TypeError, ValueError):
            return default
        if np.isnan(v):
            return default
        return v

    n_params = len(k) if len(k) else len(bounds)
    processed_bounds = []
    for i in range(n_params):
        raw = bounds[i] if i < len(bounds) else None
        if isinstance(raw, dict):
            raw = (raw.get("min"), raw.get("max"))
        if isinstance(raw, (list, tuple)) and len(raw) >= 2:
            min_raw, max_raw = raw[0], raw[1]
        else:
            min_raw, max_raw = None, None

        # Vacíos -> ±inf (sin introducir rangos artificiales)
        min_val = _to_bound(min_raw, -np.inf)
        max_val = _to_bound(max_raw, np.inf)
        if min_val > max_val:
            raise ValueError(
                f"Invalid bounds for parameter {i + 1}: min={min_val:g} > max={max_val:g}."
            )
        processed_bounds.append((min_val, max_val))
    # Parameters fixed in the GUI arrive as min == max == value (finite).
    fixed_from_bounds = [
        bool(np.isfinite(lo) and np.isfinite(hi) and lo == hi) for (lo, hi) in processed_bounds
    ]
    stage_times["parse_s"] = time.perf_counter() - t_parse_start
    t_solver_start = time.perf_counter()
    
    # Select algorithm
    res = _build_equilibrium_solver(
        algorithm,
        C_T_df,
        modelo,
        nas,
        model_settings,
        solver_param_transform=solver_param_transform_arr,
        solver_model_settings=solver_model_settings,
    )

    species_all = _normalize_species_names(species_names, int(getattr(res, "nspec", 0) or 0))
    abs_grouping = _build_absorptivity_grouping(
        species_all,
        nas,
        abs_groups,
        nspec=int(getattr(res, "nspec", 0) or 0),
    )
    abs_group_map = abs_grouping["group_map"]
    abs_species_labels = list(abs_grouping["abs_species_names"])
    group_labels = list(abs_grouping["group_labels"])
    group_members = [list(members) for members in abs_grouping["group_members"]]
    group_summary = "; ".join(
        f"{label}: {','.join(members)}"
        for label, members in zip(group_labels, group_members)
    )
    grouped_abs_active = bool(abs_grouping["active"])
    if group_labels:
        log_progress(f"Absorptivity groups: {len(group_labels)} ({group_summary})")
    else:
        log_progress("Absorptivity groups: 0")
    if grouped_abs_active:
        log_progress("Grouped absorptivities active.")
    
    if eps_solver_mode == "soft_bound" and delta_mode == "off":
        delta_mode = "relative"
    if eps_solver_mode == "unconstrained":
        # OLS / WLS: no negativity penalty and no lower bound, whatever the fields say
        if eps_mu != 0.0 or delta_mode != "off":
            log_progress("Unconstrained absorptivities: mu and delta_rel are not used.")
        eps_mu, delta_mode = 0.0, "off"
    log(
        "Epsilon solver: %s (mu=%.3g, delta_mode=%s, delta_rel=%.3g, alpha_smooth=%.3g)"
        % (eps_solver_mode, eps_mu, delta_mode, delta_rel, alpha_smooth)
    )
    try:
        k_preview = _normalize_param_length(k, getattr(res, "n_constants", None))
        C_preview = onp.asarray(res.concentraciones(k_preview)[0], dtype=float)
        preview_fit = _solve_spectral_model(
            C_preview,
            onp.asarray(Y.T, dtype=float),
            group_map=abs_group_map,
            eps_solver_mode=eps_solver_mode,
            mu=eps_mu,
            delta_mode=delta_mode,
            delta_rel=delta_rel,
            alpha_smooth=alpha_smooth,
            smooth_matrix=smooth_matrix,
            max_iters=300,
            weights_row=weights_row,
            weight_regularization_mode=weight_regularization_mode,
        )
        lb_preview = preview_fit.get("lower_bound")
    except Exception:
        lb_preview = None
    if lb_preview is not None:
        lb_arr = onp.asarray(lb_preview, dtype=float).ravel()
        log_progress(
            "Soft lower bound preview: min=%.3g, max=%.3g"
            % (float(onp.min(lb_arr)), float(onp.max(lb_arr)))
        )
    else:
        log_progress("Soft lower bound preview: off")
    if alpha_smooth > 0:
        log_progress("Smoothness penalty is active.")
    stage_times["solver_s"] = time.perf_counter() - t_solver_start

    # Best-so-far tracking
    best_result = {"rms": float("inf"), "k": onp.copy(k)}
    optimizer_summary = {"success": False, "message": "", "nfev": 0}
    objective_eval_count = 0
    objective_error_count = 0

    def _random_start(base, bounds_list, rng):
        start = onp.empty_like(onp.asarray(base, dtype=float), dtype=float)
        for ii, (lb, ub) in enumerate(bounds_list):
            lb_val = lb if lb is not None and onp.isfinite(lb) else None
            ub_val = ub if ub is not None and onp.isfinite(ub) else None
            if lb_val is not None and ub_val is not None:
                start[ii] = rng.uniform(lb_val, ub_val)
            else:
                start[ii] = onp.asarray(base, dtype=float)[ii] + rng.uniform(-1.0, 1.0)
        return start

    # Optimization
    log(f"Optimizer: {optimizer}")
    log(f"Bounds (processed): {processed_bounds}")  # keep visible for debugging powell with ±inf

    if optimizer in ("differential_evolution", "dual_annealing", "global_local"):
        # differential_evolution/dual_annealing/global_local requieren límites finitos
        for (min_val, max_val) in processed_bounds:
            if np.isinf(min_val) or np.isinf(max_val):
                if optimizer == "dual_annealing":
                    msg = "Dual annealing requires all bounds to be finite. Please set Min/Max for each parameter."
                elif optimizer == "global_local":
                    msg = "Global-local optimization requires all bounds to be finite. Please set Min/Max for each parameter."
                else:
                    msg = "Differential evolution requires all bounds to be finite. Please set Min/Max for each parameter."
                log_progress(msg)
                raise ValueError(msg)

    ms_runs = int(ms_info["runs"])
    seed_list = list(ms_info["seeds"])
    multistart_info = multistart_record(ms_info, strategy=optimization_strategy,
                                        parallel=bool(multi_start_parallel and ms_runs > 1))

    start_points = []
    for ms_iter in range(ms_runs):
        seed = seed_list[ms_iter]
        if ms_iter == 0:
            start_k = onp.asarray(k, dtype=float)
        else:
            rng = onp.random.default_rng(seed)
            start_k = _random_start(k, processed_bounds, rng)
        start_points.append((start_k, seed))
    if skip_optimization:
        preset_arr = onp.asarray(preset_k if preset_k is not None else k, dtype=float).ravel()
        if preset_arr.size != onp.asarray(k, dtype=float).ravel().size:
            preset_arr = onp.asarray(k, dtype=float).ravel().copy()
            warnings_list.append("preset_k size mismatch; using initial_k for deferred render.")
        best_result["k"] = preset_arr.copy()
        best_result["rms"] = float("inf")
        optimizer_summary["success"] = True
        optimizer_summary["message"] = "Optimization skipped (preset_k)."
        optimizer_summary["nfev"] = 0
        start_points = []
        ms_runs = 0
        log_progress("Optimization skipped; using preset_k.")

    t_opt_start = time.perf_counter()
    y_transposed = onp.asarray(Y.T, dtype=float)
    common_payload = {
        "optimizer": optimizer,
        "algorithm": algorithm,
        "c_t_array": onp.asarray(C_T, dtype=float),
        "modelo": onp.asarray(modelo, dtype=float),
        "non_abs_species": list(nas),
        "model_settings": model_settings,
        "solver_param_transform": (
            None if solver_param_transform_arr is None else onp.asarray(solver_param_transform_arr, dtype=float)
        ),
        "solver_model_settings": solver_model_settings,
        "processed_bounds": list(processed_bounds),
        "y_transposed": y_transposed,
        "weights_row": onp.asarray(weights_row, dtype=float),
        "weight_regularization_mode": weight_regularization_mode,
        "eps_solver_mode": eps_solver_mode,
        "eps_mu": float(eps_mu),
        "delta_mode": delta_mode,
        "delta_rel": float(delta_rel),
        "alpha_smooth": float(alpha_smooth),
        "smooth_matrix": onp.asarray(smooth_matrix, dtype=float) if smooth_matrix is not None else None,
        "abs_group_map": onp.asarray(abs_group_map, dtype=float) if abs_group_map is not None else None,
    }

    # every finished run; the reported one is chosen over all of them (select_run), the same for
    # sequential and parallel runs
    ms_results = {}
    ms_scale = data_scale(Y)

    def _consume_run(ms_idx, run_result):
        nonlocal objective_eval_count, objective_error_count
        objective_eval_count += int(run_result.get("objective_evaluations", 0) or 0)
        objective_error_count += int(run_result.get("objective_errors", 0) or 0)
        if not run_result.get("ok", False):
            log_progress(f"[DEBUG] optimization run {ms_idx+1}/{ms_runs} failed: {run_result.get('error', '')}")
        else:
            for line in run_result.get("callback_logs", []):
                log(line)
            run_rms = float(run_result.get("run_rms", float("inf")))
            run_k = onp.asarray(run_result.get("run_k", []), dtype=float).ravel()
            if valid_run(run_rms, run_k):
                ms_results[ms_idx] = (run_rms, run_k.copy(), run_result)
                chosen = select_run({i: r[:2] for i, r in ms_results.items()}, scale=ms_scale)["index"]
                if best_result.get("run") != chosen or chosen == ms_idx:
                    run_rms, run_k, run_result = ms_results[chosen]
                    best_result["run"] = chosen
                    best_result["rms"] = run_rms
                    best_result["k"] = run_k.copy()
                    optimizer_summary["success"] = bool(run_result.get("success", True))
                    optimizer_summary["message"] = str(run_result.get("message", ""))
                    optimizer_summary["nfev"] = int(run_result.get("nfev", 0) or 0)
                    optimizer_summary["nit"] = int(run_result.get("nit", 0) or 0)
                    optimizer_summary["scaled_gradient"] = run_result.get("scaled_gradient")
                    optimizer_summary["active_bounds"] = run_result.get("active_bounds", [])
                    optimizer_summary["run_info"] = {
                        key: run_result.get(key) for key in (
                            "actual_optimizer", "jacobian_source", "returned_start", "projected_gradient",
                            "rms_start", "jacobian_stats", "start_clipped")
                        if run_result.get(key) is not None}
        if ms_runs > 1:
            best_msg = f"{best_result['rms']:.6e}" if onp.isfinite(best_result["rms"]) else "inf"
            log_progress(f"[MS] run {ms_idx+1}/{ms_runs} best={best_msg}")

    k_user_start = onp.asarray(k, dtype=float).ravel().copy()
    # noise that EFA removed: the objective does not see it, the variance must include it
    removed_rss = float(onp.sum(((Y_experimental - y_transposed) * onp.asarray(weights_row)) ** 2)) if efa_active else 0.0
    search_result = None
    if optimization_strategy != "local" and not skip_optimization:
        if ms_runs > 1:
            log_progress(f"Strategy '{optimization_strategy}' defines its own starts; the {ms_runs - 1} random "
                         "multi-start runs requested are not added.")
        search_result = _run_spectro_strategy(
            optimization_strategy, strategy_options, common_payload=common_payload, solver=res,
            k_start=k_user_start, processed_bounds=processed_bounds, fixed_mask=fixed_from_bounds,
            c_t=onp.asarray(C_T, dtype=float), modelo=onp.asarray(modelo, dtype=float),
            model_settings=model_settings, solver_param_transform=solver_param_transform_arr,
            seed=(seed_list[0] if ms_info["seed_source"] == "explicit" else None),
            consume=lambda r: _consume_run(0, r), removed_rss=removed_rss,
        )
        for line in search_result.log:
            log_progress("[strategy] " + line)
        best_c = search_result.best
        best_result["rms"] = float(best_c.rms)
        best_result["k"] = onp.asarray(best_c.theta, dtype=float).copy()
        info = best_c.info or {}
        optimizer_summary["success"] = bool(info.get("success", onp.isfinite(best_c.rms)))
        optimizer_summary["message"] = str(info.get("message", best_c.label))
        optimizer_summary["nfev"] = int(info.get("nfev", 0) or 0)
        optimizer_summary["active_bounds"] = info.get("active_bounds", [])
        optimizer_summary["run_info"] = {key: info.get(key) for key in (
            "actual_optimizer", "jacobian_source", "returned_start", "projected_gradient", "rms_start")
            if info.get(key) is not None}
        if "actual_optimizer" not in optimizer_summary["run_info"]:
            # a profile, global or direct candidate is not the output of a local run
            label = str(best_c.label)
            optimizer_summary["run_info"]["actual_optimizer"] = (
                "profile scan + bounded Brent" if label.startswith("profile") else
                "differential_evolution" if label.startswith("global") else
                "none (direct evaluation)" if label == "direct" else label)
            optimizer_summary["run_info"]["jacobian_source"] = "none"
        objective_eval_count += int(search_result.objective_evaluations) - int(
            search_result.flags.get("_local_evaluations", 0))
        start_points = []
        ms_runs = 1

    parallel_enabled = bool(multi_start_parallel and ms_runs > 1)
    if parallel_enabled:
        workers = _resolve_ms_workers(ms_runs, multi_start_max_workers)
        log_progress(f"[MS] parallel enabled with {workers} workers ({ms_runs} runs).")
        payloads = []
        for start_k, seed in start_points:
            payload = dict(common_payload)
            payload["start_k"] = onp.asarray(start_k, dtype=float).ravel()
            payload["seed"] = seed
            payloads.append(payload)
        try:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(_run_spectro_single_start_worker, payload): idx
                    for idx, payload in enumerate(payloads)
                }
                pending = set(futures.keys())
                finished_runs = {}
                while pending:
                    _raise_if_cancelled()
                    done, pending = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
                    if not done:
                        continue
                    for fut in done:
                        ms_idx = futures[fut]
                        try:
                            finished_runs[ms_idx] = fut.result()
                        except WeightedLinearSolveError:
                            raise
                        except Exception as run_exc:
                            finished_runs[ms_idx] = {
                                "ok": False,
                                "error": str(run_exc),
                                "objective_evaluations": 0,
                            }
                        log_progress(f"[MS] run {ms_idx+1}/{ms_runs} finished ({len(finished_runs)}/{ms_runs}).")
                # results taken in run order, not completion order: the chosen run (lowest
                # objective, ties to the lowest index) does not depend on the number of workers
                for ms_idx in sorted(finished_runs):
                    _consume_run(ms_idx, finished_runs[ms_idx])
        except WeightedLinearSolveError:
            raise
        except Exception as parallel_exc:
            if _is_fit_cancelled(parallel_exc):
                raise
            log_progress(f"[MS] parallel fallback to sequential: {parallel_exc}")
            parallel_enabled = False
            ms_results.clear()
            best_result.update(rms=float("inf"), run=None)

    if not parallel_enabled:
        for ms_idx, (start_k, seed) in enumerate(start_points):
            payload = dict(common_payload)
            payload["start_k"] = onp.asarray(start_k, dtype=float).ravel()
            payload["seed"] = seed
            run_result = _run_spectro_single_start(**payload)
            _consume_run(ms_idx, run_result)

    stage_times["optimization_s"] = time.perf_counter() - t_opt_start
    if start_points and not onp.isfinite(best_result["rms"]):
        # every run failed or was invalid: never report the starting values as a fit
        raise RuntimeError("No optimization run produced a valid solution (finite objective and parameters).")
    record_selection(multistart_info, select_run({i: r[:2] for i, r in ms_results.items()}, scale=ms_scale))
    k = np.ravel(best_result["k"])
    k_solver = expand_solver_params(k, solver_param_transform_arr)

    log("Optimization finished")
    log_progress(f"Objective evaluations (f_m): {int(objective_eval_count)}")
    t_post_start = time.perf_counter()
    
    # Compute errors
    k_names = list(param_names) if param_names else [f"K{i+1}" for i in range(len(k))]
    metrics = compute_errors_spectro_varpro(
        k=k, res=res, Y=Y, modelo=modelo, nas=nas,
        rcond=1e-10, use_projector=True,
        param_names=k_names,
        weights=weights_row,
        group_map=abs_group_map,
        param_transform=solver_param_transform_arr,
        fixed_mask=fixed_from_bounds if len(fixed_from_bounds) == len(k) else None,
        experimental=experimental_data,
    )
    
    SE_log10K = metrics["SE_log10K"]
    SE_K = metrics["SE_K"]
    percK = metrics["percK"]
    rms_analytic_weighted = metrics["RMS"]
    covfit = metrics["s2"]
    A = metrics["A"]
    A_species = metrics.get("A_species")
    yfit_analytic = metrics["yfit"]
    stability_diag = metrics.get("stability_diag", {})
    bound_hits = onp.array(optimizer_summary.get("active_bounds", []), dtype=bool)
    if bound_hits.size != len(k):
        bound_hits = onp.zeros(len(k), dtype=bool)
    # Only the explicit LM optimizer reports an active set; Powell and the other
    # SciPy optimizers do not, so a log beta stopped on its box limit was shown
    # as an interior estimate with a symmetric SE. Same conservative proximity
    # rule as the NMR processor (17056b8): not an active-set/KKT certificate.
    for i, (lo, hi) in enumerate(processed_bounds[:len(k)]):
        if i < len(fixed_from_bounds) and fixed_from_bounds[i]:
            continue
        for edge in (lo, hi):
            if onp.isfinite(edge) and abs(float(k[i]) - edge) <= 1e-4 * max(1.0, abs(edge)):
                bound_hits[i] = True
    bound_note = None
    if bound_hits.any():
        SE_log10K = onp.array(SE_log10K, dtype=float)
        SE_K = onp.array(SE_K, dtype=float)
        percK = onp.array(percK, dtype=float)
        SE_log10K[bound_hits] = onp.nan
        SE_K[bound_hits] = onp.nan
        percK[bound_hits] = onp.nan
        bound_note = ("One or more fitted parameters are near a bound; symmetric analytic "
                      "uncertainties are not reported. Proximity is not an optimality certificate.")
        warnings_list.append(bound_note)
        log_progress("WARNING: " + bound_note)
    k_final = _normalize_param_length(k, getattr(res, "n_constants", None))
    C, Co = res.concentraciones(k_final)
    species_labels = abs_species_labels if C is not None else []
    final_fit = _solve_spectral_model(
        C,
        Y.T,
        group_map=abs_group_map,
        eps_solver_mode=eps_solver_mode,
        mu=eps_mu,
        delta_mode=delta_mode,
        delta_rel=delta_rel,
        alpha_smooth=alpha_smooth,
        smooth_matrix=smooth_matrix,
        max_iters=300,
        weights_row=weights_row,
        weight_regularization_mode=weight_regularization_mode,
    )
    A_solver = final_fit["E_group"]
    A_species_solver = final_fit["A_species"]
    y_cal = final_fit["yfit"]
    yfit = onp.asarray(y_cal).T
    lower_bound_final = final_fit["lower_bound"]
    try:
        inner_optimality = spectral_inner_optimality(
            final_fit["C_eff"], Y.T, A_solver, eps_solver_mode=eps_solver_mode,
            weight_regularization_mode=weight_regularization_mode, mu=eps_mu,
            alpha_smooth=alpha_smooth, smooth_matrix=smooth_matrix,
            lower_bound=lower_bound_final, delta_mode=delta_mode, weights_row=weights_row,
        )
    except Exception as exc:
        # Diagnostics must never replace or alter the historical fit.
        logger.exception("Unable to assess inner spectral optimality")
        inner_optimality = {"status": "not_verified", "reason": "diagnostic failed: " + str(exc)}
    inner_warning = None
    if inner_optimality["status"] != "verified":
        inner_warning = ("Spectral inner absorptivity solution is " + inner_optimality["status"]
                         + "; outer optimizer completion does not establish inner optimality. "
                         + inner_optimality["reason"] + ".")
        warnings_list.append(inner_warning)
        log_progress("WARNING: " + inner_warning)
    regularization_scale = regularization_scale_report(
        final_fit["C_eff"], weights_row, eps_mu, alpha_smooth, smooth_matrix,
        weight_regularization_mode=weight_regularization_mode, n_lambda=Y.shape[0],
        A=A_solver, Y=Y.T, L_eig=smooth_eig,
        eps_solver_mode=eps_solver_mode,
    )
    smoothing_warning = None
    if regularization_scale["smoothing_dominates"]:
        _share = regularization_scale.get("penalized_fit_change")
        smoothing_warning = (
            "Smoothness penalty dominates the data: alpha_smooth*lambda_max(L) is %.3g times "
            "the largest data curvature of the absorptivity problem, so the highest-frequency "
            "spectral modes are shrunk more than the data constrain them%s. This can bias the "
            "constants when the spectra have sharp features; it is not a measured bias. "
            % (regularization_scale["rho_alpha"],
               "" if _share is None else
               " (penalties and bounds change the fitted spectra by %.2g of the data norm "
               "relative to unpenalized least squares; up to %.0f %% of the estimated spectral "
               "structure is attenuated)" % (_share, 100 * float(
                   regularization_scale.get("spectral_attenuation_species") or 0.0)))
            + ("alpha_smooth is an absolute number: its effect depends on the concentration "
               "unit (as 1/unit^2) and on the number of channels."
               if regularization_convention != "dimensionless_v1" else
               "Under dimensionless_v1, alpha~^(1/4) ~ the smoothed spectral length as a "
               "fraction of the window / 2 pi; a smaller alpha~ preserves narrower bands.")
        )
        warnings_list.append(smoothing_warning)
        log_progress("WARNING: " + smoothing_warning)
    uncertainty_status = ("not_validated_for_constrained_smoothed_estimator"
                          if eps_solver_mode in {"soft_bound", "nnls_hard"} or delta_mode != "off"
                          or alpha_smooth > 0 or eps_mu > 0 else "not_assessed")
    if metrics["rank_insufficient"]:
        uncertainty_status = "not_available: EFA keeps fewer singular values than independently absorbing species"
    _bal_model, _bal_totals = solver_balance_inputs(res)
    scientific_status = build_scientific_status(
        optimizer_success=bool(optimizer_summary.get("success", onp.isfinite(best_result["rms"]))),
        model=_bal_model, totals=_bal_totals, species=Co,
        inner_solver_converged=inner_optimality.get("status") == "verified",
        inner_failures=int(objective_error_count),
        objective_evaluations=int(objective_eval_count),
        constants_at_bounds=[str(k_names[i]) for i in onp.flatnonzero(bound_hits) if i < len(k_names)],
        uncertainty_status=uncertainty_status,
    )
    uncertainty_status = scientific_status["uncertainty_status"]
    if scientific_status["scientific_status"] == "invalid":
        # no conventional uncertainty for a rejected result (SE of a fixed
        # constant is kept: it is zero by definition)
        _free = onp.ones(len(k), dtype=bool)
        if len(fixed_from_bounds) == len(k):
            _free = ~onp.asarray(fixed_from_bounds, dtype=bool)
        SE_log10K = onp.where(_free, onp.nan, onp.asarray(SE_log10K, dtype=float))
        SE_K = onp.where(_free, onp.nan, onp.asarray(SE_K, dtype=float))
        percK = onp.where(_free, onp.nan, onp.asarray(percK, dtype=float))
        for _reason in scientific_status["invalid_reasons"]:
            warnings_list.append("INVALID RESULT: " + _reason)
            log_progress("WARNING: INVALID RESULT: " + _reason)
    noise_rss = noise_ratio = None
    if efa_active:             # weighted residuals against the experimental and the fitted spectra
        _fit = onp.asarray(y_cal, dtype=float)
        noise_rss = float(onp.sum(((_fit - Y_experimental) * onp.asarray(weights_row)) ** 2))
        _rec = float(onp.sum(((_fit - onp.asarray(Y.T, dtype=float)) * onp.asarray(weights_row)) ** 2))
        noise_ratio = noise_rss / _rec if _rec > 0 else None
    optimization_validation = _spectro_optimization_validation(
        solver=res, common_payload=common_payload, k_start=k_user_start, k_final=k,
        processed_bounds=processed_bounds, fixed_mask=fixed_from_bounds, optimizer=optimizer,
        strategy=optimization_strategy, search_result=search_result, optimizer_summary=optimizer_summary,
        rms_final=float(best_result["rms"]), scientific_status=scientific_status,
        uncertainty_status=uncertainty_status, skipped=bool(skip_optimization),
        param_names=[str(n) for n in k_names] if k_names is not None else None,
        noise_rss=noise_rss, noise_ratio=noise_ratio,
    )
    from hmfit_core.optimization.search import scan_note as _scan_note
    _scan = optimization_validation.get("one_constant_scan")
    minimum_note = _scan_note(_scan, str(k_names[_scan["parameter_index"]])) if _scan else None
    if minimum_note:
        warnings_list.append(minimum_note)
        log_progress("WARNING: " + minimum_note)
    constraint_report = absorptivity_constraint_report(
        A_solver,
        eps_solver_mode=eps_solver_mode,
        delta_mode=delta_mode,
        alpha_smooth=alpha_smooth,
        lower_bound=lower_bound_final,
    )
    if constraint_report["note"]:
        log_progress("WARNING: " + constraint_report["note"])
    try:
        negative_report = negative_absorptivity_report(A_species_solver, species_labels, nm)
    except Exception as exc:  # a diagnostic never alters the fit
        negative_report = {"species": [], "any_negative": False, "note": "", "error": str(exc)}
    if negative_report["note"]:
        log_progress("NOTE: " + negative_report["note"])
    if lower_bound_final is not None:
        lb_fin = onp.asarray(lower_bound_final, dtype=float).ravel()
        log_progress(
            "Soft lower bound final: min=%.3g, max=%.3g"
            % (float(onp.min(lb_fin)), float(onp.max(lb_fin)))
        )
    else:
        log_progress("Soft lower bound final: off")
    
    # Decide "main plot" mode based on channels actually used
    channels_used_values = nm.tolist() if hasattr(nm, "tolist") else list(nm)
    k_used = int(len(channels_used_values))
    plot_mode = "isotherms" if k_used <= 10 else "spectra"
    x_titrant = G if G is not None else H
    if x_titrant is None:
        plot_mode = "spectra"

    # Generate concentration and spectra plots
    t_graph_start = time.perf_counter()
    if render_graphs:
        if efa_enabled and eigenvalues is not None:
            eig_idx = range(len(onp.asarray(eigenvalues)))
            graphs["eigenvalues"] = generate_figure_base64(
                eig_idx,
                np.log10(onp.asarray(eigenvalues, dtype=float)),
                "o",
                "log(EV)",
                "Eigenvalue number",
                "Eigenvalues",
                figsize=render_figsize,
                dpi=render_dpi,
            )
            if G is not None and efa_forward is not None and efa_backward is not None:
                graphs["efa"] = generate_figure2_base64(
                    G,
                    np.log10(onp.asarray(efa_forward, dtype=float)),
                    np.log10(onp.asarray(efa_backward, dtype=float)),
                    "k-o",
                    "b:o",
                    "log(EV)",
                    "[G], M",
                    1,
                    "EFA",
                    figsize=render_figsize,
                    dpi=render_dpi,
                )
        if n_comp_plot == 1 and H is not None:
            graphs["concentrations"] = generate_figure_base64(
                H,
                C,
                ":o",
                "[Species], M",
                "[H], M",
                "Concentration profile",
                figsize=render_figsize,
                dpi=render_dpi,
            )

            A_plot = A_solver
            eps_mark = "-" if k_used > 1 else "o-"
            graphs["absorptivities"] = generate_figure_base64(
                nm,
                A_plot.T,
                eps_mark,
                "Epsilon (a.u.)",
                "$\\lambda$ (nm)",
                "Molar absorptivities",
                figsize=render_figsize,
                dpi=render_dpi,
                series_labels=abs_grouping["group_labels_with_members"],
            )
            if plot_mode == "isotherms":
                idx = slice(0, min(k_used, 10))
                graphs["fit"] = generate_figure2_base64(
                    x_titrant,
                    Y.T[:, idx],
                    y_cal[:, idx],
                    "ko",
                    ":",
                    "Observed absorbance (a.u.)",
                    "[X], M",
                    1,
                    "Fit",
                    figsize=render_figsize,
                    dpi=render_dpi,
                )
            else:
                graphs["fit"] = generate_figure2_base64(
                    nm,
                    Y,
                    y_cal.T,
                    "-k",
                    "k:",
                    "Observed absorbance (a.u.)",
                    "$\\lambda$ (nm)",
                    0.5,
                    "Fit",
                    figsize=render_figsize,
                    dpi=render_dpi,
                )
        elif G is not None:
            graphs["concentrations"] = generate_figure_base64(
                G,
                C,
                ":o",
                "[Species], M",
                "[G], M",
                "Concentration profile",
                figsize=render_figsize,
                dpi=render_dpi,
            )

            A_plot = A_solver

            if plot_mode == "isotherms":
                eps_mark = "-" if k_used > 1 else "o-"
                graphs["absorptivities"] = generate_figure_base64(
                    nm,
                    A_plot.T,
                    eps_mark,
                    "Epsilon (a.u.)",
                    "$\\lambda$ (nm)",
                    "Molar absorptivities",
                    figsize=render_figsize,
                    dpi=render_dpi,
                    series_labels=abs_grouping["group_labels_with_members"],
                )
                idx = slice(0, min(k_used, 10))
                graphs["fit"] = generate_figure2_base64(
                    G,
                    Y.T[:, idx],
                    y_cal[:, idx],
                    "ko",
                    ":",
                    "Observed absorbance (a.u.)",
                    "[X], M",
                    1,
                    "Fit",
                    figsize=render_figsize,
                    dpi=render_dpi,
                )
            else:
                graphs["absorptivities"] = generate_figure_base64(
                    nm,
                    A_plot.T,
                    "-",
                    "Epsilon (a.u.)",
                    "$\\lambda$ (nm)",
                    "Molar absorptivities",
                    figsize=render_figsize,
                    dpi=render_dpi,
                    series_labels=abs_grouping["group_labels_with_members"],
                )
                graphs["fit"] = generate_figure2_base64(
                    nm,
                    Y,
                    y_cal.T,
                    "-k",
                    "k:",
                    "Observed absorbance (a.u.)",
                    "$\\lambda$ (nm)",
                    0.5,
                    "Fit",
                    figsize=render_figsize,
                    dpi=render_dpi,
                )
    else:
        log_progress("Graph rendering skipped (render_graphs=False).")
    stage_times["graphs_s"] = time.perf_counter() - t_graph_start
    
    # Statistics of the fit against the experimental spectra; the objective uses the spectra
    # reconstructed by EFA when it is active (reported separately in statistics["efa"]).
    weighted_residuals = (onp.asarray(y_cal, dtype=float) - onp.asarray(Y.T, dtype=float)
                          ) * onp.asarray(weights_row, dtype=float)
    Y_exp = onp.asarray(Y) if not efa_active else onp.asarray(Y_experimental.T)
    r0 = onp.asarray(y_cal, dtype=float) - onp.asarray(Y_exp.T, dtype=float)
    residuals_matrix = r0.T
    efa_report = None
    if efa_active:
        efa_report = _svd_rec.reconstruction_report(
            A_exp_raw, efa_ev_used, Y_exp.T, onp.asarray(Y.T), onp.asarray(y_cal),
            int(onp.linalg.matrix_rank(onp.asarray(final_fit["C_eff"], dtype=float))))
        efa_report["uncertainty_schema"] = _svd_rec.UNCERTAINTY_SCHEMA
        efa_report["uncertainty_status"] = "available" if efa_report["rank_sufficient"] else "not_available"
        efa_report["uncertainty_method"] = _svd_rec.METHOD_RECONSTRUCTED if efa_report["rank_sufficient"] else ""
        for _note in efa_report["notes"]:
            warnings_list.append(_note)
            log_progress("WARNING: " + _note)
    Y_fit_arr = onp.asarray(yfit) if yfit is not None else []
    
    # Statistics
    Yvec = Y_exp.T
    SS_res = float(np.sum(r0**2))
    rms = float(np.sqrt(np.mean(r0**2)))
    SS_tot = float(np.sum((Yvec - np.mean(Yvec))**2))
    lof = 0.0 if SS_tot <= 1e-30 else 100.0 * SS_res / SS_tot
    
    MAE = np.mean(abs(r0))
    if H is not None:
        dif_en_ct = round(max(100 - (np.sum(C, 1) * 100 / max(H))), 2)
    else:
        dif_en_ct = 0.0

    # Tabla formateada para resultados (alineada como en la interfaz anterior)
    results_text = format_results_table(
        k, SE_log10K, percK, rms, covfit, lof=lof, param_names=k_names,
        fixed_mask=fixed_from_bounds if len(fixed_from_bounds) == len(k) else None,
        **({"undefined_reason": "not reported (EFA rank)"} if metrics["rank_insufficient"] else {}),
    )
    for _note in list(metrics.get("notes") or []):
        if efa_report is None or not _note.startswith("EFA keeps"):      # written below, with the alternatives
            results_text += f"\n\n>>> WARNING: {_note}"
    if efa_report is not None:
        results_text += "\n\n" + _svd_rec.report_text(efa_report)
    if constraint_report["note"]:
        results_text += f"\n\n>>> WARNING (uncertainty model): {constraint_report['note']}"
    if negative_report["note"]:
        results_text += f"\n\n>>> NOTE (absorptivities): {negative_report['note']}"
    if inner_warning:
        results_text += f"\n\n>>> WARNING (inner optimality): {inner_warning}"
    if bound_note:
        results_text += f"\n\n>>> WARNING: {bound_note}"
    if minimum_note:
        results_text += f"\n\n>>> WARNING: {minimum_note}"
    if smoothing_warning:
        results_text += f"\n\n>>> WARNING (regularization scale): {smoothing_warning}"
    if uncertainty_status == "not_validated_for_constrained_smoothed_estimator":
        results_text += ("\n\n>>> UNCERTAINTY: Existing SE are not validated for the "
                         "constrained or regularized spectral estimator.")
    results_text += "\n\n" + status_text(scientific_status)
    results_text += "\n\n" + validation_text(optimization_validation)

    # Stability Diagnostics
    if stability_diag:
        status = stability_diag.get("status")
        summary = stability_diag.get("diag_summary", "")
        full = stability_diag.get("diag_full", "")

        if status == "critical":
            results_text += f"\n\n>>> CRITICAL WARNING: Ill-conditioned system ({summary}).\nParameters might not be identifiable. Review correlations/model."
        elif status == "warn":
            results_text += f"\n\n>>> WARNING: Poor conditioning ({summary}).\nHigh correlations might be present."
        
        if show_stability_diagnostics:
            results_text += f"\n\n{full}"

    derived_noncoop = None
    if str(model_settings) in ("Non-cooperative", "Statistical") and np.asarray(k).size == 1:
        try:
            derived_noncoop, _text = noncoop_block(onp.asarray(modelo, dtype=float), float(np.asarray(k).ravel()[0]))
            results_text += "\n\n" + _text
        except Exception:
            derived_noncoop = None

    # Estadísticas sin duplicar RMS/s² (ya aparecen en la tabla)
    extra_stats = [
        "RMS and MAE: unweighted residuals of the fitted spectral model" + (
            "" if efa_report is None else " against the experimental spectra"),
        f"RMS (unconstrained analytic projection, weighted): {rms_analytic_weighted:.2e}",
        f"LOF: {lof:.2e} %",
        f"MAE: {MAE:.2e}",
                f"Eigenvalues: {EV}",
        f"Optimizer: {optimizer}",
        f"Baseline: {baseline_mode_used}",
        f"Weighting: {weighting_mode}",
        f"Epsilon solver: {eps_solver_mode}",
        f"Absorptivity groups: {len(group_labels)}",
    ]
    if group_summary:
        extra_stats.append(f"Abs groups map: {group_summary}")
    results_text += "\n\nStatistics:\n" + "\n".join(extra_stats)
    
    # Export payload to mimic previous save_results (DataFrames per sheet)
    # Preparar payload de exportación (imitando el flujo anterior)
    A_export = None
    A_solver_export = None
    A_species_export = None
    A_species_solver_export = None
    nm_list = nm.tolist() if hasattr(nm, "tolist") else []

    def _orient_abs_matrix(matrix):
        if matrix is None:
            return None
        arr = np.asarray(matrix)
        if nm_list:
            if arr.shape[1] == len(nm_list):
                return arr.T
            return arr
        return arr

    if A is not None:
        A_export = _orient_abs_matrix(A)
    if A_solver is not None:
        A_solver_export = _orient_abs_matrix(A_solver)
    if A_species is not None:
        A_species_export = _orient_abs_matrix(A_species)
    if A_species_solver is not None:
        A_species_solver_export = _orient_abs_matrix(A_species_solver)

    export_data = {
        "modelo": modelo.tolist() if modelo is not None else [],
        "C": np.asarray(C).tolist() if C is not None else [],
        "Co": np.asarray(Co).tolist() if Co is not None else [],
        "C_T": np.asarray(C_T).tolist() if C_T is not None else [],
        "A": A_export.tolist() if A_export is not None else [],
        "A_analytic_unconstrained": A_export.tolist() if A_export is not None else [],
        "A_solver": A_solver_export.tolist() if A_solver_export is not None else [],
        "A_species": A_species_export.tolist() if A_species_export is not None else [],
        "A_species_analytic_unconstrained": A_species_export.tolist() if A_species_export is not None else [],
        "A_species_solver": (
            A_species_solver_export.tolist() if A_species_solver_export is not None else []
        ),
        "A_index": nm_list,
        "k": np.asarray(k).tolist(),
        "k_solver": np.asarray(k_solver).tolist(),
        "k_ini": np.asarray(initial_k).tolist() if initial_k is not None else [],
        "k_ini_solver": (
            expand_solver_params(initial_k if initial_k is not None else [], solver_param_transform_arr).tolist()
            if initial_k is not None
            else []
        ),
        "percK": np.asarray(percK).tolist(),
        "SE_log10K": np.asarray(SE_log10K).tolist(),
        "active_bound_mask": bound_hits.tolist(),
        "param_names": list(k_names),
        "solver_param_transform": (
            None
            if solver_param_transform_arr is None
            else onp.asarray(solver_param_transform_arr, dtype=float).tolist()
        ),
        "solver_model_settings": str(solver_model_settings),
        "nm": nm_list,
        "Y": np.asarray(Y).tolist() if Y is not None else [],        # what the optimizer fitted
        **({} if efa_report is None else {
            "Y_experimental": Y_exp.tolist(), "Y_reconstructed": np.asarray(Y).tolist(),
            "residuals_reconstruction": (onp.asarray(y_cal, dtype=float) - onp.asarray(Y.T, dtype=float)).T.tolist(),
            "residuals_removed": (Y_exp - onp.asarray(Y, dtype=float)).tolist(),
            "efa": efa_report, "efa_preprocessing": preprocessing.to_dict()}),
        "Y_raw": np.asarray(Y_raw).tolist() if Y_raw is not None else [],
        "Y_corr": np.asarray(Y).tolist() if Y is not None else [],
        "A_exp_raw": onp.asarray(A_exp_raw).tolist() if A_exp_raw is not None else [],
        "A_exp_used": onp.asarray(A_exp_used).tolist() if A_exp_used is not None else [],
        "yfit": np.asarray(yfit).tolist() if yfit is not None else [],
        "yfit_analytic_unconstrained": np.asarray(yfit_analytic).tolist(),
        "residuals": residuals_matrix.tolist() if hasattr(residuals_matrix, "tolist") else [],
        "residuals_weighted": weighted_residuals.T.tolist(),
        "baseline_vals": onp.asarray(baseline_vals, dtype=float).tolist(),
        "baseline_meta": baseline_meta,
        "weights": (onp.asarray(weights_row, dtype=float).tolist() if weights_matrix is not None
                    else onp.asarray(weights_per_lambda, dtype=float).tolist()),
        "weighting_meta": weighting_meta,
        "weight_regularization_mode": weight_regularization_mode,
        "regularization": regularization_block,
        "eps_solver_mode": eps_solver_mode,
        "inner_optimality": inner_optimality,
        "scientific_status": scientific_status,
        "optimization_validation": optimization_validation,
        "uncertainty_status": uncertainty_status,
        "regularization_scale": regularization_scale,
        "eps_constraint_active": int(constraint_report["n_active"]),
        "negative_absorptivities": negative_report,
        "eps_constraint_total": int(constraint_report["n_total"]),
        "uncertainty_notes": [n for n in (list(metrics.get("notes") or []) + [constraint_report["note"]] +
                                              [bound_note]) if n],
        "mu": float(eps_mu),
        "delta_mode": delta_mode,
        "delta_rel": float(delta_rel),
        "alpha_smooth": float(alpha_smooth),
        "lower_bound": (
            onp.asarray(lower_bound_final, dtype=float).ravel().tolist()
            if lower_bound_final is not None
            else None
        ),
        "stats_table": [
            ["RMS", float(rms)],
            ["MAE", float(MAE)],
            ["Legacy C-sum indicator (%)", float(dif_en_ct)],
            ["covfit", float(covfit)],
            ["optimizer", optimizer],
            ["objective_evaluations", int(objective_eval_count)],
        ],
        "non_abs_species": non_abs_species,
        "render_graphs": bool(render_graphs),
        "render_quality": render_quality,
        "objective_evaluations": int(objective_eval_count),
        "species_names": species_all,
        "abs_species_labels": abs_species_labels,
        "abs_group_map": onp.asarray(abs_group_map, dtype=float).tolist(),
        "abs_group_ids": list(abs_grouping["group_ids"]),
        "abs_group_labels": list(group_labels),
        "abs_group_members": [list(members) for members in group_members],
        "abs_group_labels_with_members": list(abs_grouping["group_labels_with_members"]),
        "abs_group_count": int(len(group_labels)),
        "grouped_absorptivities_active": grouped_abs_active,
    }
    if derived_noncoop is not None:
        export_data["derived_noncoop"] = derived_noncoop

    plot_data = None
    try:
        plot_data = build_spectroscopy_plot_data(
            nm=nm,
            Ct=C_T,
            ct_columns=column_names,
            Y_exp=Y_exp,
            Y_fit=Y_fit_arr,
            residuals=residuals_matrix,
            C=C,
            species_labels=species_labels,
            eigenvalues=eigenvalues,
            efa_forward=efa_forward,
            efa_backward=efa_backward,
        )
    except Exception as exc:
        # No interrumpir la respuesta por errores de plot_data
        logger.exception("Error construyendo plot_data: %s", exc)
        plot_data = None
    legacy_graphs = graphs

    # Build availablePlots list (ordered pages for carousel navigation)
    availablePlots = []
    
    # Pages are listed from the data, not from the PNGs: the GUI draws every page natively
    # from plot_data["numerics"] when it is opened (docs/LAZY_PLOTTING.md), so a fit run
    # with render_graphs=False lists the same pages.
    if y_cal is not None:
        availablePlots.append({
            "id": "spec_fit_overlay",
            "title": "Experimental vs fitted spectra",
            "kind": "image"
        })
    
    # Species distribution - interactive (kind: plotly)
    if C is not None and len(C) > 0:
        availablePlots.append({
            "id": "spec_species_distribution",
            "title": "Species distribution",
            "kind": "plotly"
        })
    
    if A_solver is not None:
        availablePlots.append({
            "id": "spec_molar_absorptivities",
            "title": "Molar absorptivities",
            "kind": "image"
        })
    
    # EFA plots only when EFA is enabled
    if efa_enabled:
        if eigenvalues is not None:
            availablePlots.append({
                "id": "spec_efa_eigenvalues",
                "title": "EFA eigenvalues",
                "kind": "image"
            })
        if G is not None and efa_forward is not None and efa_backward is not None:
            availablePlots.append({
                "id": "spec_efa_components",
                "title": "EFA forward/backward",
                "kind": "image"
            })
    
    # Build axis options for species distribution
    axis_options = [{"id": "titrant_total", "label": f"[{guest_label_display}] total"}]
    axis_vectors = {"titrant_total": (G if G is not None else H).tolist() if (G is not None or H is not None) else []}
    
    # Build species options with id/label and C_by_species for direct lookup
    species_options = [{"id": sp, "label": sp} for sp in species_labels]
    C_by_species = {}
    for i, sp_label in enumerate(species_labels):
        C_by_species[sp_label] = np.asarray(C[:, i]).tolist() if C is not None else []
        # Also add species as potential X axis
        axis_options.append({"id": f"species:{sp_label}", "label": f"[{sp_label}]"})
        axis_vectors[f"species:{sp_label}"] = C_by_species[sp_label]
    
    # Build plotData with PNG base64 keyed by plot ID (images) and arrays (plotly)
    spec_plot_data = {
        "spec_fit_overlay": {"png_base64": graphs.get('fit', '')},
        "spec_species_distribution": {
            "axisOptions": axis_options,
            "axisVectors": axis_vectors,
            "speciesOptions": species_options,
            "C_by_species": C_by_species,
            "x_default": axis_vectors.get("titrant_total", []),
        },
        "spec_molar_absorptivities": {
            "png_base64": graphs.get('absorptivities', ''),
            "speciesOptions": [
                {"id": lbl, "label": lbl}
                for lbl in abs_grouping["group_labels_with_members"]
            ],
        },
        "spec_efa_eigenvalues": {"png_base64": graphs.get('eigenvalues', '')},
        "spec_efa_components": {"png_base64": graphs.get('efa', '')},
    }
    post_elapsed = time.perf_counter() - t_post_start
    stage_times["postprocess_s"] = max(0.0, post_elapsed - stage_times["graphs_s"])
    stage_times["total_s"] = time.perf_counter() - t_total_start
    export_data["timings"] = dict(stage_times)
    export_data["multistart"] = multistart_info

    # Format results
    results = {
        "success": True,
        "constants": [
            {
                "name": str(k_names[i]),
                "log10K": float(k[i]),
                "SE_log10K": float(SE_log10K[i]),
                "K": float(10**k[i]),
                "SE_K": float(SE_K[i]),
                "percent_error": float(percK[i]),
            }
            for i in range(len(k))
        ],
        "derived_noncoop": export_data.get("derived_noncoop"),
        "statistics": {
            "RMS": float(rms),
            "SSE": SS_res,
            "SSE_weighted_fit": float(onp.sum(weighted_residuals**2)),
            "RMS_weighted_fit": float(onp.sqrt(onp.mean(weighted_residuals**2))),
            "RMS_analytic_unconstrained_weighted": float(rms_analytic_weighted),
            "lof": float(lof),
            "MAE": float(MAE),
            "dif_en_ct": float(dif_en_ct),
            "eigenvalues": int(EV),
            "covfit": float(covfit),
            "optimizer": optimizer,
            **({} if efa_report is None else {"efa": efa_report}),
        },
        "graphs": legacy_graphs,
        "legacy_graphs": legacy_graphs,
        "plot_data": plot_data,
        "availablePlots": availablePlots,
        "plotData": {"spec": spec_plot_data},
        "results_text": results_text,
        "export_data": export_data,
        "inner_optimality": inner_optimality,
        "scientific_status": scientific_status,
        "optimization_validation": optimization_validation,
        "uncertainty_status": uncertainty_status,
        "optimizer_result": {
            "success": bool(optimizer_summary.get("success", onp.isfinite(best_result["rms"]))),
            "message": str(optimizer_summary.get("message", "")),
            "nfev": int(optimizer_summary.get("nfev", 0) or 0),
            "objective_evaluations": int(objective_eval_count),
            "iterations": optimizer_summary.get("nit"),
            "scaled_gradient": optimizer_summary.get("scaled_gradient"),
            "active_bounds": optimizer_summary.get("active_bounds", []),
            "objective_rms": float(best_result["rms"]),
        },
        "timings": dict(stage_times),
        "render_graphs": bool(render_graphs),
        "render_quality": render_quality,
        "channels_total": int(channels_total),
        "channels_used": int(channels_used),
        "channels_mode": "custom"
        if (isinstance(resolved, (list, tuple)) and len(resolved) > 0)
        else "all",
        "plot_mode": plot_mode,
        "warnings": warnings_list,
        "stability_status": stability_diag.get("status") if stability_diag else None,
        "condition_number": stability_diag.get("cond_jjt") if stability_diag else None,
        "stability_indicator": stability_diag.get("stability_indicator") if stability_diag else None,
        "diagnostics_summary": stability_diag.get("diag_summary") if stability_diag else None,
        "diagnostics_full": stability_diag.get("diag_full") if stability_diag else None,
    }
    
    log_progress(
        "Timing (s): parse={parse_s:.3f} solver={solver_s:.3f} opt={optimization_s:.3f} "
        "post={postprocess_s:.3f} graphs={graphs_s:.3f} total={total_s:.3f}".format(**stage_times)
    )
    log_progress(
        "Optimizer summary: nfev=%d objective_evals=%d best_rms=%.6e"
        % (
            int(optimizer_summary.get("nfev", 0) or 0),
            int(objective_eval_count),
            float(best_result["rms"]),
        )
    )
    log_progress("Processing finished")
    
    try:
        log(results_text)
    except Exception:
        pass
    results["log_output"] = "\n".join(log_lines)
    return _sanitize_for_json(results)
