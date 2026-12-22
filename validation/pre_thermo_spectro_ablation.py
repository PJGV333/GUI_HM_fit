"""Pre-thermodynamics audit: ablation of the spectral golden acceptance failure.

Reproduces ``tests/test_spectro_golden_regression.py::test_spectro_golden_scientific_fit_quality``
and decomposes the "enhanced" configuration (baseline correction, spectral
weighting, soft-bound solver, relative lower bounds, negative-coefficient
penalty mu, smoothness alpha) without changing any estimator.

The generator is a parameterised copy of the test generator; with the
default parameters it reproduces the test data bit for bit (checked at run
time). Extra parameters change only the concentration unit and the number
of channels, so that the scale dependence of mu and alpha can be measured.

Reference quantities are exact consequences of the generator:

* Truth: log beta = 3 (M^-1). In unit u = 10^-p M the same equilibrium has
  log beta = 3 - p, and every absorptivity is divided by 10^p.
* The drift added by the generator is d_i = 0.02 - 15 * G_tot,i (M), and
  H_tot is constant (1e-3 M). Since H_tot = [H] + [HG] and G_tot = [G] + [HG],
  d_i = 20 ([H] + [HG]) - 15 ([G] + [HG]) lies in the column space of C(k) for
  ANY k. Without baseline correction the exact representation of the noiseless
  data is eps_ref = eps + (20, -15, 5)^T 1^T (in M units).
* With a per-spectrum baseline equal to the mean over the tail channels T,
  Y_corr = C (eps - mean_T(eps)) + (noise - mean_T(noise)). The correction is
  exact for this generator and eps_ref = eps - mean_T(eps).

Run:  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 QT_QPA_PLATFORM=offscreen \
      .venv/bin/python -m validation.pre_thermo_spectro_ablation
Writes validation/results/pre_thermo_spectro_ablation.json
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import itertools
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hmfit_core import run_spectroscopy  # noqa: E402
from hmfit_core.processors import spectroscopy_processor as sp  # noqa: E402
from hmfit_core.solvers import NewtonRaphson  # noqa: E402
from hmfit_core.utils.nnls_utils import _solve_weighted_penalty_newton, solve_A_nnls_pgd  # noqa: E402

NOISE_SD = 2.0e-4
LOG_BETA_TRUE_M = 3.0
SEEDS = ((1, 0.0), (2, 0.0), (3, 1.5e-3))
ENHANCED = dict(baseline_mode="range", baseline_start=450.0, baseline_end=600.0,
                baseline_auto_quantile=0.20, weighting_mode="std", weighting_power=1.0,
                weighting_normalize=True, eps_solver_mode="soft_bound", mu=1e-2,
                delta_mode="relative", delta_rel=0.005, alpha_smooth=0.02)


def _quiet(f, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return f(*a, **kw)


def generate(seed, tail_noise, *, unit_power=0, n_lambda=31):
    """Copy of tests/test_spectro_golden_regression._build_dataset.

    Random draws happen in the same order and with the same shapes as the
    test when n_lambda == 31, so unit_power=0, n_lambda=31 is the test data.
    unit_power p expresses concentrations in 10^-p M (numbers times 10^p) and
    absorptivities in the matching unit (numbers divided by 10^p): Y is unchanged.
    """
    rng = np.random.default_rng(seed)
    wl = np.linspace(240.0, 600.0, n_lambda)
    m = 10
    h_tot = np.full(m, 1.0e-3)
    g_tot = np.linspace(0.0, 2.0e-3, m)
    c_tot = np.column_stack([h_tot, g_tot])
    modelo = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    c_abs, _ = NewtonRaphson(c_tot, modelo, nas=[], model_sett="Free").concentraciones(np.array([3.0]))
    eps = np.zeros((3, wl.size))
    eps[0] = 1.2e3 * np.exp(-((wl - 265.0) ** 2) / (2 * 22.0 ** 2))
    eps[1] = 0.8e3 * np.exp(-((wl - 320.0) ** 2) / (2 * 26.0 ** 2))
    eps[2] = 1.6e3 * np.exp(-((wl - 350.0) ** 2) / (2 * 30.0 ** 2))
    signal = c_abs @ eps
    drift = np.linspace(0.020, -0.010, m)
    y = signal + drift[:, None] + rng.normal(scale=NOISE_SD, size=signal.shape)
    tail = wl >= 450.0
    if tail_noise > 0:
        y[:, tail] += rng.normal(scale=tail_noise, size=(m, int(tail.sum())))
    s = 10.0 ** unit_power
    return dict(wl=wl, y=y, c_tot=c_tot * s, c_true=c_abs * s, eps=eps / s, signal=signal,
                drift=drift, tail=tail, unit_power=unit_power)


def write_xlsx(data, path):
    m = data["y"].shape[0]
    spec = pd.DataFrame(data["y"].T, index=data["wl"], columns=[f"p{i+1}" for i in range(m)])
    conc = pd.DataFrame({"H": data["c_tot"][:, 0], "G": data["c_tot"][:, 1]})
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        spec.to_excel(writer, sheet_name="Spectra", index=True)
        conc.to_excel(writer, sheet_name="Conc", index=False)


def base_config(path, unit_power=0):
    shift = float(unit_power)
    return {
        "eps_solver_mode": "soft_penalty",  # the estimator studied here
        "file_path": str(path), "spectra_sheet": "Spectra", "conc_sheet": "Conc",
        "column_names": ["H", "G"], "receptor_label": "H", "guest_label": "G",
        "efa_enabled": False, "efa_eigenvalues": 0,
        "modelo": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], "non_abs_species": [],
        "algorithm": "Newton-Raphson", "model_settings": "Free", "optimizer": "powell",
        "initial_k": [3.0 - shift], "bounds": [(0.0 - shift, 6.0 - shift)],
        "channels_raw": "All", "channels_mode": "all", "channels_resolved": [],
        "show_stability_diagnostics": False, "multi_start_runs": 1, "render_graphs": False,
    }


def _rms(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x ** 2)))


def _lag1(r):
    """Mean lag-1 autocorrelation of residuals along wavelength (structure index)."""
    vals = []
    for row in r:
        row = row - row.mean()
        den = float(row @ row)
        if den > 0:
            vals.append(float(row[:-1] @ row[1:]) / den)
    return float(np.mean(vals)) if vals else float("nan")


def metrics(out, data, cfg):
    ed = out["export_data"]
    st = out["statistics"]
    p = data["unit_power"]
    s = 10.0 ** p
    truth = LOG_BETA_TRUE_M - p
    nm = len(ed["nm"])
    Y = np.asarray(ed["Y"], float)                    # corrected data, (lambda, points)
    Yraw = np.asarray(ed["Y_raw"], float)
    yfit = np.asarray(ed["yfit"], float)
    if Y.shape[0] != nm:
        Y, Yraw, yfit = Y.T, Yraw.T, yfit.T
    b = np.asarray(ed["baseline_vals"], float)        # per spectrum
    R = (yfit - Y).T                                  # (points, lambda)
    w = np.asarray(ed["weights"], float).ravel()
    A = np.asarray(ed["A_solver"], float)
    if A.shape[0] == nm:
        A = A.T
    C = np.asarray(ed["C"], float)
    mu = float(cfg.get("mu", 1e-2))
    alpha = float(cfg.get("alpha_smooth", 0.0))
    L = sp._build_smoothness_laplacian(nm)
    data_term = 0.5 * float(np.sum(R ** 2))
    data_term_w = 0.5 * float(np.sum((R * w[None, :]) ** 2))
    mu_term = 0.5 * mu * float(np.sum(np.minimum(A, 0.0) ** 2))
    alpha_term = 0.5 * alpha * float(np.sum((A @ L) * A))
    # comparable observations: prediction of the RAW data = fit + baseline
    pred_raw = yfit.T + b[:, None]
    noiseless_raw = data["signal"] + data["drift"][:, None]
    # exact spectral references (see module docstring), in the run's unit
    eps = data["eps"]
    if str(ed.get("baseline_meta", {}).get("mode", "off")) == "range":
        ref = eps - eps[:, data["tail"]].mean(axis=1, keepdims=True)
    else:
        ref = eps + np.array([20.0, -15.0, 5.0])[:, None] / s
    spec_rmse_rel = float(np.linalg.norm(A - ref) / np.linalg.norm(ref))
    # dimensionless dominance of the penalties over the data curvature
    eig = np.linalg.eigvalsh(C.T @ C)
    lmax_l = float(np.linalg.eigvalsh(L).max()) if nm >= 3 else 0.0
    inner = ed.get("inner_optimality") or {}
    k = float(ed["k"][0])
    return {
        "log_beta": k, "log_beta_error": k - truth,
        "rms_reported": float(st["RMS"]), "rms_weighted_reported": float(st["RMS_weighted_fit"]),
        "rms_vs_raw_data": _rms(pred_raw - Yraw.T), "rms_vs_noiseless_signal": _rms(pred_raw - noiseless_raw),
        "rms_over_noise": float(st["RMS"]) / NOISE_SD,
        "objective_rms_outer": float(out["optimizer_result"].get("objective_rms", float("nan"))),
        "data_term": data_term, "data_term_weighted": data_term_w,
        "mu_term": mu_term, "alpha_term": alpha_term,
        "inner_objective_legacy": data_term + mu_term + alpha_term,
        "inner_objective_absolute": data_term_w + mu_term + alpha_term,
        "spectral_rel_rmse": spec_rmse_rel,
        "residual_max_abs": float(np.max(np.abs(R))), "residual_lag1": _lag1(R),
        "rho_mu_max": mu / float(eig.max()), "rho_mu_min": mu / max(float(eig.min()), 1e-300),
        "rho_alpha_max": alpha * lmax_l / float(eig.max()),
        "optimizer_success": bool(out["optimizer_result"].get("success")),
        "k_at_bound": bool(any(ed.get("active_bound_mask") or [])),
        "inner_status": inner.get("status"),
        "inner_pg_normalized": inner.get("projected_gradient_normalized",
                                         inner.get("max_projected_gradient_normalized")),
        "eps_constraint_active": int(ed.get("eps_constraint_active") or 0),
        "eps_constraint_total": int(ed.get("eps_constraint_total") or 0),
        "baseline_mode_used": str(ed.get("baseline_meta", {}).get("mode", "off")),
    }


def run_case(data, overrides, tmp):
    path = Path(tmp) / "case.xlsx"
    write_xlsx(data, path)
    cfg = base_config(path, data["unit_power"])
    cfg.update(overrides)
    t0 = time.perf_counter()
    out = _quiet(run_spectroscopy, cfg)
    if not out.get("success"):
        return {"config": overrides, "error": str(out.get("error"))}
    res = metrics(out, data, cfg)
    res["seconds"] = time.perf_counter() - t0
    res["config"] = {k: v for k, v in overrides.items()}
    return res


def check_generator_identity(tmp):
    sys.path.insert(0, str(ROOT / "tests"))
    import test_spectro_golden_regression as g
    for seed, tn in SEEDS:
        path = Path(tmp) / "t.xlsx"
        g._build_dataset(path, seed=seed, tail_noise=tn)
        theirs = pd.read_excel(path, sheet_name="Spectra", index_col=0).to_numpy().T
        # compare what the fits read: both go through the same xlsx round trip
        mine = Path(tmp) / "m.xlsx"
        write_xlsx(generate(seed, tn), mine)
        ours = pd.read_excel(mine, sheet_name="Spectra", index_col=0).to_numpy().T
        if not np.array_equal(theirs, ours):
            raise AssertionError(f"generator copy differs from the test for seed {seed}")


def factorial(tmp):
    rows = []
    levels = dict(baseline=("off", "range"), weighting=("none", "std"),
                  solver=("soft_penalty", "soft_bound"), delta=("off", "relative"),
                  mu=(0.0, 1e-2), alpha=(0.0, 0.02))
    for seed, tn in SEEDS:
        data = generate(seed, tn)
        for bl, wt, sv, dl, mu, al in itertools.product(*levels.values()):
            ov = dict(baseline_mode=bl, baseline_start=450.0, baseline_end=600.0,
                      baseline_auto_quantile=0.2, weighting_mode=wt, weighting_power=1.0,
                      weighting_normalize=True, eps_solver_mode=sv, mu=mu, delta_mode=dl,
                      delta_rel=0.005, alpha_smooth=al)
            r = run_case(data, ov, tmp)
            r.update(seed=seed, factors=dict(baseline=bl, weighting=wt, solver=sv, delta=dl, mu=mu, alpha=al))
            rows.append(r)
    return rows


def sweeps(tmp):
    rows = []
    for seed, tn in SEEDS:
        data = generate(seed, tn)
        for a in (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 2e-2, 1e-1):
            rows.append(dict(run_case(data, {**ENHANCED, "alpha_smooth": a}, tmp), seed=seed, sweep="alpha"))
        for m in (0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1):
            rows.append(dict(run_case(data, {**ENHANCED, "mu": m}, tmp), seed=seed, sweep="mu"))
            rows.append(dict(run_case(data, {**ENHANCED, "mu": m, "alpha_smooth": 0.0}, tmp),
                             seed=seed, sweep="mu_no_smoothing"))
            rows.append(dict(run_case(data, {"mu": m}, tmp), seed=seed, sweep="mu_basic"))
        for d in (0.001, 0.005, 0.01, 0.05, 0.1):
            rows.append(dict(run_case(data, {**ENHANCED, "delta_rel": d}, tmp), seed=seed, sweep="delta_rel"))
    return rows


def scaling(tmp):
    rows = []
    for seed, tn in SEEDS:
        for p in (0, 3, 6):
            data = generate(seed, tn, unit_power=p)
            for name, ov in (("basic", {}), ("enhanced", dict(ENHANCED)),
                             ("enhanced_absolute", {**ENHANCED, "weight_regularization_mode": "absolute"})):
                rows.append(dict(run_case(data, ov, tmp), seed=seed, scan="units", unit_power=p, variant=name))
        for n in (16, 31, 61, 121):
            data = generate(seed, tn, n_lambda=n)
            for name, ov in (("basic", {}), ("enhanced", dict(ENHANCED)),
                             ("enhanced_no_smoothing", {**ENHANCED, "alpha_smooth": 0.0})):
                rows.append(dict(run_case(data, ov, tmp), seed=seed, scan="channels", n_lambda=n, variant=name))
    return rows


def inner_convergence_control():
    """At fixed log beta, compare the 300-step legacy PGD with the converged
    solution of the same legacy inner objective (Newton, unit multipliers)."""
    rows = []
    for seed, tn in SEEDS:
        data = generate(seed, tn)
        Y = data["y"] - data["y"][:, data["tail"]].mean(axis=1, keepdims=True)
        L = sp._build_smoothness_laplacian(Y.shape[1])
        solver = NewtonRaphson(data["c_tot"], np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]), nas=[], model_sett="Free")
        for lb in (2.6887, 3.0):
            C = np.asarray(solver.concentraciones(np.array([lb]))[0], float)
            low = sp._compute_lower_bound(C, Y, delta_mode="relative", delta_rel=0.005)
            out = {}
            for name, fn in (
                ("pgd300", lambda: np.asarray(solve_A_nnls_pgd(C, Y, mu=1e-2, max_iters=300, lower_bound=low,
                                                              alpha_smooth=0.02, smooth_matrix=L))),
                ("converged", lambda: np.asarray(_solve_weighted_penalty_newton(
                    C, Y, np.ones_like(Y), 0.0, 1e-2, low, 0.02, L, 300))),
                ("unregularized_bounded", lambda: np.asarray(_solve_weighted_penalty_newton(
                    C, Y, np.ones_like(Y), 0.0, 0.0, low, 0.0, None, 300))),
            ):
                try:
                    A = fn()
                    R = C @ A - Y
                    out[name] = {"rms": _rms(R),
                                 "inner_objective": 0.5 * float(np.sum(R ** 2)) + 0.5e-2 * float(np.sum(np.minimum(A, 0) ** 2))
                                 + 0.01 * float(np.sum((A @ L) * A))}
                except Exception as exc:  # report, do not hide
                    out[name] = {"error": repr(exc)}
            eig = np.linalg.eigvalsh(C.T @ C)
            rows.append({"seed": seed, "log_beta": lb, "lambda_CtC": eig.tolist(),
                         "alpha_lambda_max_L": 0.02 * float(np.linalg.eigvalsh(L).max()), **out})
    return rows


def main():
    with tempfile.TemporaryDirectory() as tmp:
        check_generator_identity(tmp)
        t0 = time.perf_counter()
        result = {
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(),
            "reproduce_test": [dict(run_case(generate(s, tn), {}, tmp), seed=s, variant="basic")
                               for s, tn in SEEDS]
            + [dict(run_case(generate(s, tn), dict(ENHANCED), tmp), seed=s, variant="enhanced") for s, tn in SEEDS],
            "inner_convergence_control": inner_convergence_control(),
            "factorial": factorial(tmp),
            "sweeps": sweeps(tmp),
            "scaling": scaling(tmp),
        }
        result["total_seconds"] = time.perf_counter() - t0
    out = ROOT / "validation/results/pre_thermo_spectro_ablation.json"
    out.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print("wrote", out, "in %.1f s" % result["total_seconds"])


if __name__ == "__main__":
    main()
