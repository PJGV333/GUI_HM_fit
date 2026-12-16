# SPDX-License-Identifier: GPL-3.0-or-later
"""Small benchmark of the full-refit bootstrap: Standard vs Robust, and 1/2/4/Auto workers.

Engineering benchmark (docs/ADAPTIVE_PARALLELISM.md, docs/BOOTSTRAP_STRATEGIES.md), not a
statistical campaign: one synthetic Spectroscopy titration (H + G -> HG, HG2; 2 constants,
21 spectra x 151 wavelengths), the GUI's refit (hmfit_core.processors.spectroscopy_refit) and
a fixed seed. Usage:

    python validation/bootstrap_benchmark.py OUT.json --B 20 --optimizer trf \
        --runs standard:1,standard:2,robust:1 [--pilot]

Each run: strategy:workers (workers "auto" = Auto policy). The samples of every run are
compared with those of the first run of the same strategy (they must be identical).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.environ.get("HMFIT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def build_context(optimizer, tmpdir):
    import pandas as pd

    from hmfit_core import run_spectroscopy
    from hmfit_core.solvers import NewtonRaphson

    n_points, n_lam = 21, 151
    wl = np.linspace(250.0, 550.0, n_lam)
    c = np.column_stack([np.full(n_points, 1e-3), np.linspace(0.0, 4e-3, n_points)])
    M = np.asarray([[1, 0], [0, 1], [1, 1], [1, 2]], dtype=float).T
    C, _ = NewtonRaphson(c, M, nas=[], model_sett="Free").concentraciones(np.array([3.5, 6.0]))
    centers = np.linspace(280.0, 480.0, C.shape[1])
    eps = np.vstack([1.2e3 * np.exp(-((wl - c0) ** 2) / (2 * 25.0 ** 2)) for c0 in centers])
    y = C @ eps + np.random.default_rng(20261216).normal(0.0, 2e-3, (n_points, n_lam))
    path = os.path.join(tmpdir, "bench.xlsx")
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        pd.DataFrame(y.T, index=wl, columns=[f"p{i + 1}" for i in range(n_points)]).to_excel(w, sheet_name="Spectra")
        pd.DataFrame({"H": c[:, 0], "G": c[:, 1]}).to_excel(w, sheet_name="Conc", index=False)
    cfg = {"file_path": path, "spectra_sheet": "Spectra", "conc_sheet": "Conc", "column_names": ["H", "G"],
           "receptor_label": "H", "guest_label": "G", "efa_enabled": False, "efa_eigenvalues": 0,
           "modelo": M.T.tolist(), "non_abs_species": [], "algorithm": "Newton-Raphson", "model_settings": "Free",
           "optimizer": optimizer, "initial_k": [3.0, 5.5], "bounds": [(0.0, 8.0), (0.0, 12.0)],
           "channels_raw": "All", "channels_mode": "all", "channels_resolved": [],
           "show_stability_diagnostics": False, "multi_start_runs": 1, "render_graphs": False,
           "eps_solver_mode": "unconstrained"}
    with contextlib.redirect_stdout(io.StringIO()):
        out = run_spectroscopy(cfg)["export_data"]
    ctx = {"technique": "spectro", "k_hat": out["k"], "C_T": out["C_T"], "Y": out["Y"], "weights": out["weights"],
           "y_fit_hat": out["yfit"], "modelo_solver": out["modelo"], "non_abs_species": [],
           "algorithm": "Newton-Raphson", "model_settings": "Free", "solver_model_settings": "Free",
           "solver_param_transform": out.get("solver_param_transform"), "optimizer": optimizer,
           "bounds": cfg["bounds"], "fixed_mask": [False, False], "eps_solver_mode": "unconstrained",
           "regularization": out.get("regularization"), "mu": 0.0, "delta_mode": "off", "alpha_smooth": 0.0,
           "weight_regularization_mode": out.get("weight_regularization_mode", "legacy")}
    return ctx


def run(ctx, B, strategy, workers, seed=7):
    from hmfit_core.processors.spectroscopy_refit import SpectroscopyRefit
    from hmfit_core.utils.errors import bootstrap_full_refit, make_wild_data_star_fn

    k_hat = np.asarray(ctx["k_hat"], float)
    star = make_wild_data_star_fn(np.asarray(ctx["y_fit_hat"]), np.asarray(ctx["Y"]), point_axis=1,
                                  n_params_total=2 + 4 * np.asarray(ctx["Y"]).shape[0])
    execution = {"policy": "auto"} if workers == "auto" else (
        {"policy": "sequential"} if int(workers) == 1 else {"policy": "manual", "workers": int(workers)})
    opts = {"bounds": ctx["bounds"], "fixed_mask": ctx["fixed_mask"]} if strategy == "robust" else None
    t0 = time.perf_counter()
    out = bootstrap_full_refit(k_hat, star, SpectroscopyRefit(ctx), B, seed=seed, max_iter=100, tol=1e-9,
                               strategy=strategy, strategy_options=opts, execution=execution)
    wall = time.perf_counter() - t0
    ex = out["execution"]
    return out, {"strategy": strategy, "workers_requested": workers, "workers_used": ex["workers"],
                 "plan_reason": (ex.get("plan") or {}).get("reason"), "B": B, "wall_seconds": wall,
                 "seconds_per_replicate": wall / B, "pilot_replicates": ex.get("pilot"),
                 "pilot_estimate_seconds": (ex.get("estimates") or [{}])[0].get("remaining_seconds"),
                 "parallel_startup_seconds": ex.get("parallel_startup_seconds"),
                 "n_valid": out["n_valid"], "n_discarded": out["n_discarded"],
                 "alternative_minima": out.get("n_replicates_with_alternative_minima"),
                 "conditional_start_worse": out.get("n_conditional_start_worse"),
                 "median": np.median(out["samples"], axis=0).tolist() if out["n_valid"] else None,
                 "se": np.std(out["samples"], axis=0, ddof=1).tolist() if out["n_valid"] > 1 else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--B", type=int, default=20)
    ap.add_argument("--optimizer", default="trf")
    ap.add_argument("--runs", default="standard:1")
    args = ap.parse_args()
    from hmfit_core.compute.resources import detect_hardware

    with tempfile.TemporaryDirectory() as tmp:
        ctx = build_context(args.optimizer, tmp)
    results, ref = [], {}
    for spec in args.runs.split(","):
        strategy, workers = spec.split(":")
        out, row = run(ctx, args.B, strategy, workers)
        if strategy in ref:
            row["samples_identical_to_first_run"] = bool(np.array_equal(out["samples"], ref[strategy]))
        else:
            ref[strategy] = out["samples"]
        results.append(row)
        print(json.dumps(row), flush=True)
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        sha = None
    payload = {"benchmark": "bootstrap_full_refit spectroscopy", "optimizer": args.optimizer, "B": args.B,
               "k_hat": ctx["k_hat"], "runs": results, "hardware": detect_hardware().as_dict(),
               "versions": {"python": platform.python_version(), "numpy": np.__version__,
                            "scipy": __import__("scipy").__version__},
               "git_sha": sha, "note": "SHA is the base commit; the measured tree may carry uncommitted changes",
               "env": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}}
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=1)


if __name__ == "__main__":
    main()
