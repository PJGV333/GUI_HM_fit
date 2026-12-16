"""Small, reproducible performance benchmark (docs/NUMERICAL_PERFORMANCE.md).

Not a scientific campaign: a handful of fixed synthetic data sets, wall-clock medians of
a few repetitions, one BLAS thread unless stated. Every section reports what it measured,
the numerical agreement where two code paths are compared, and the configuration.

    OPENBLAS_NUM_THREADS=1 python -m validation.numerical_performance OUT.json [--sections a,b] [--label L]

``HMFIT_ROOT`` selects the source tree to import (default: this repository), so the same
script measures an older commit checked out in a worktree.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("HMFIT_ROOT") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

AB_PKA = [11.0, 9.4, 7.8, 6.2, 4.6, 3.0]
AB_PKA_START_OFFSET = [0.4, -0.3, 0.3, -0.4, 0.3, -0.3]


def _median_time(fn, reps):
    times = []
    out = None
    for _ in range(int(reps)):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return float(statistics.median(times)), out


def _sha():
    try:
        sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return sha, bool(dirty)
    except Exception:
        return None, None


def environment():
    import scipy
    blas = {}
    try:
        cfg = np.show_config(mode="dicts")
        bl = cfg.get("Build Dependencies", {}).get("blas", {})
        blas = {k: bl.get(k) for k in ("name", "version", "openblas configuration") if k in bl}
    except Exception:
        pass
    sha, dirty = _sha()
    env_threads = {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    return {"sha": sha, "dirty": dirty, "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "platform": platform.platform(), "machine": platform.machine(),
            "logical_cpus": os.cpu_count(), "blas": blas, "thread_env": env_threads}


# ----------------------------------------------------------------------------- acid-base
def ab_dataset(seed=20261216, n_ph=41, n_wl=301, sigma=1e-3):
    """6 protonation constants, 41 pH points 1-13, 301 wavelengths 240-600 nm, 7 Gaussian
    species spectra, N(0, sigma) noise (the feasibility prototype of the brief)."""
    from hmfit_core.acid_base import distribution_fractions_from_pH, pka_to_log_beta
    rng = np.random.default_rng(seed)
    pH = np.linspace(1.0, 13.0, n_ph)
    wl = np.linspace(240.0, 600.0, n_wl)
    F = distribution_fractions_from_pH(pH, pka_to_log_beta(AB_PKA))
    centres = np.linspace(260.0, 560.0, F.shape[1])
    E = np.stack([0.4 + 0.6 * k / F.shape[1] for k in range(F.shape[1])])[:, None] * np.exp(
        -0.5 * ((wl[None, :] - centres[:, None]) / 35.0) ** 2)
    Y = F @ E + rng.normal(0.0, sigma, size=(n_ph, n_wl))
    return pH, wl, Y


def bench_acid_base(reps=5, boot_B=10):
    from hmfit_core.acid_base import (fit_spectroscopy_acid_base, make_simple_acid_base_system,
                                      spectroscopy_acid_base_residuals, SpectroscopicAcidBaseDataset)
    from scipy.optimize._numdiff import approx_derivative
    pH, wl, Y = ab_dataset()
    system = make_simple_acid_base_system(pka=AB_PKA, base_charge=-6)
    ds = SpectroscopicAcidBaseDataset(pH=pH, signal=Y, wavelengths=wl)
    x0 = np.asarray(AB_PKA) + np.asarray(AB_PKA_START_OFFSET)
    opts = {"bounds": (-5.0, 25.0)}
    t_res, r = _median_time(lambda: spectroscopy_acid_base_residuals(x0, ds, system, opts), reps * 4)
    t_fd, _ = _median_time(lambda: approx_derivative(
        lambda t: spectroscopy_acid_base_residuals(t, ds, system, opts), x0, method="2-point"), reps)
    out = {"n_points": int(Y.shape[0]), "n_channels": int(Y.shape[1]), "n_params": len(AB_PKA),
           "residual_seconds": t_res, "fd_jacobian_seconds": t_fd, "n_residuals": int(r.size)}
    # analytic Jacobian, when the code provides it
    try:
        from hmfit_core.acid_base import AcidBaseLinearModel   # added by the performance work
        model = AcidBaseLinearModel(ds, system, opts, kind="spectroscopy")
        t_aj, (_, J) = _median_time(lambda: model.residual_jacobian(x0)[:2], reps * 4)
        Jfd = approx_derivative(lambda t: spectroscopy_acid_base_residuals(t, ds, system, opts), x0,
                                method="3-point")
        out["analytic_jacobian_seconds"] = t_aj
        out["analytic_vs_fd3_max_rel"] = float(np.max(np.abs(J - Jfd)) / np.max(np.abs(Jfd)))
    except ImportError:
        out["analytic_jacobian_seconds"] = None
    variants = {"default": {}}
    if out.get("analytic_jacobian_seconds") is not None:
        variants = {"finite_difference": {"analytic_jacobian": False},
                    "analytic": {"row_reduction": "off"},
                    "analytic_qr": {"row_reduction": "auto"}}
    out["fits"] = {}
    for name, extra in variants.items():
        fo = dict(opts, **extra)
        t_fit, res = _median_time(lambda: fit_spectroscopy_acid_base(ds, system, initial_pka=x0, fit_options=fo), reps)
        out["fits"][name] = {
            "fit_seconds": t_fit, "fit_pka": [float(v) for v in res.fitted_pka], "fit_success": bool(res.success),
            "fit_message": res.message, "fit_chi_square": float(res.chi_square),
            "fit_max_abs_pka_error": float(np.max(np.abs(np.asarray(res.fitted_pka) - AB_PKA))),
            "fit_se": [float(v) for v in res.parameter_table["stderr"]],
            "jacobian_source": getattr(res, "jacobian_source", None),
            "stats": {k: v for k, v in (getattr(res, "optimizer_stats", None) or {}).items()
                      if k in ("nfev", "njev", "speciations", "speciations_reused", "row_reduction")}}
    ref = out["fits"].get("finite_difference") or out["fits"].get("default")
    for row in out["fits"].values():
        row["max_abs_pka_diff_vs_reference"] = float(np.max(np.abs(np.asarray(row["fit_pka"]) - ref["fit_pka"])))
    # bootstrap (full refit) through the production context
    from hmfit_core.run_acid_base import run_acid_base
    from hmfit_core.acid_base_errors import compute_errors_acid_base_from_context
    cfg = {"data_type": "spectroscopy", "known_pH": pH.tolist(), "signal_matrix": Y.tolist(),
           "channel_values": wl.tolist(), "pka_initial": ",".join(str(v) for v in x0),
           "analyte_concentration": 1e-3, "base_charge": -6, "baseline": False}
    t0 = time.perf_counter()
    run = run_acid_base(cfg, progress_cb=lambda _m: None)
    out["run_acid_base_seconds"] = time.perf_counter() - t0
    out["run_acid_base_pka"] = [float(v) for v in run["errors_context"]["theta_hat"]]
    ctx = run["errors_context"]
    t0 = time.perf_counter()
    err = compute_errors_acid_base_from_context(ctx, {"method": "bootstrap_full_refit_audit", "B": boot_B,
                                                      "seed": 7, "max_iter": 30, "tol": 1e-8})
    sec = time.perf_counter() - t0
    out["bootstrap_B"] = boot_B
    out["bootstrap_seconds"] = sec
    out["bootstrap_seconds_per_replicate"] = sec / boot_B
    out["bootstrap_n_success"] = err.get("n_success")
    for key in ("bootstrap_strategy", "bootstrap_starts"):
        if key in err:
            out[key] = err[key]
    return out


# --------------------------------------------------------------------------- spectroscopy
def spectro_dataset(n_wl=301, seed=20261217, scenario="M4", sigma=2e-3):
    """Audit scenario M4 (1:1, 1:2, 2:1 host-guest; 28 points) with its true concentrations and
    301-channel Gaussian absorptivities."""
    from validation import solver_optimizer_audit as A
    data = dict(A.model_dataset(scenario, "none", 0))
    rng = np.random.default_rng(seed)
    Cabs = np.asarray(data["C_true"], float)[:, data["absorbing"]]
    wl = np.linspace(240.0, 600.0, n_wl)
    centres = np.linspace(270.0, 560.0, Cabs.shape[1])
    E = (1e3 * (1.0 + np.arange(Cabs.shape[1]))[:, None]
         * np.exp(-0.5 * ((wl[None, :] - centres[:, None]) / 40.0) ** 2))
    y = Cabs @ E
    data["y"] = y + rng.normal(0.0, sigma, size=y.shape)
    return data


def bench_spectroscopy(reps=5, eps_modes=("soft_penalty_mu0", "soft_penalty", "unconstrained", "unconstrained_qr")):
    from validation import analytical_varpro as AV
    from hmfit_core.optimization.local import trf_fit
    from validation import solver_optimizer_audit as A
    data = spectro_dataset()
    box = A._box(data["model"])
    x0 = np.asarray(data["log_beta"], float) + np.asarray([0.4, -0.5, 0.3])
    out = {"n_points": int(data["y"].shape[0]), "n_channels": int(data["y"].shape[1]), "modes": {}}
    for mode in eps_modes:
        est = {"soft_penalty_mu0": dict(eps_solver_mode="soft_penalty", eps_mu=0.0),
               "soft_penalty": dict(eps_solver_mode="soft_penalty", eps_mu=1e-2),
               "unconstrained": dict(eps_solver_mode="unconstrained", eps_mu=0.0),
               "unconstrained_qr": dict(eps_solver_mode="unconstrained", eps_mu=0.0, row_reduction="auto")}[mode]
        try:
            model = AV.prod_model(data, **est)
            if mode.startswith("unconstrained") and model.eps_solver_mode != "unconstrained":
                out["modes"][mode] = {"available": False}
                continue
        except Exception as exc:  # older code
            out["modes"][mode] = {"available": False, "error": str(exc)}
            continue
        t_res, _ = _median_time(lambda: model.residual(x0), reps * 4)
        t_jac, (_, _, info) = _median_time(lambda: model.residual_jacobian(x0), reps)
        t_fit, r = _median_time(lambda: trf_fit(model, x0, box), reps)
        row = {"residual_seconds": t_res, "jacobian_seconds": t_jac, "jacobian_path": info.get("path"),
               "jacobian_source": info.get("jacobian_source"), "fit_seconds": t_fit, "nfev": int(r.nfev),
               "njev": int(r.njev), "rms": float(r.rms), "theta": r.x.tolist()}
        reduced = getattr(model, "row_reduction", None)
        if reduced is not None:
            row["row_reduction"] = reduced
        out["modes"][mode] = row
    return out


SECTIONS = {"acid_base": bench_acid_base, "spectroscopy": bench_spectroscopy}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sections", default=",".join(SECTIONS))
    ap.add_argument("--label", default="")
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args(argv)
    res = {"label": a.label, "environment": environment(), "sections": {}}
    t0 = time.perf_counter()
    for name in a.sections.split(","):
        ts = time.perf_counter()
        try:
            res["sections"][name] = SECTIONS[name](reps=a.reps)
        except Exception as exc:
            import traceback
            res["sections"][name] = {"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-2000:]}
        res["sections"][name]["section_seconds"] = time.perf_counter() - ts
    res["total_seconds"] = time.perf_counter() - t0
    res["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "sections"}, default=float))
    for name, sec in res["sections"].items():
        print(name, json.dumps(sec, default=float)[:1500])


if __name__ == "__main__":
    main()
