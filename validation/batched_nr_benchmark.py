# SPDX-License-Identifier: GPL-3.0-or-later
"""Batched vs per-point Newton-Raphson speciation (docs/BATCHED_NEWTON_RAPHSON.md).

Usage: python validation/batched_nr_benchmark.py OUT.json [--sizes 10,30,100,300] [--reps 20]

Models (log10 beta): 1:1 (H + G <-> HG), 1:2 (HG, HG2), 2:1 (HG, H2G), self-association with
competition (G, G2 dimer, HG), and a zero-guest first point in every titration. For each model
and size: speciation time per call with batched="off" (reference) and "on"/"auto", max relative
species difference, max relative balance error, points handed to the reference solver.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.environ.get("HMFIT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

MODELS = {
    # components H, G; species columns = free H, free G, complexes
    "1:1": (np.array([[1, 0, 1], [0, 1, 1]], float), np.array([4.0])),
    "1:2": (np.array([[1, 0, 1, 1], [0, 1, 1, 2]], float), np.array([4.0, 7.0])),
    "2:1": (np.array([[1, 0, 1, 2], [0, 1, 1, 1]], float), np.array([5.0, 9.0])),
    "dimer+competition": (np.array([[1, 0, 0, 1], [0, 1, 2, 1]], float), np.array([2.5, 4.5])),
    "1:2 large constants": (np.array([[1, 0, 1, 1], [0, 1, 1, 2]], float), np.array([11.0, 20.0])),
}


def totals(n, model):
    H = np.full(n, 1e-3)
    G = np.linspace(0.0, 4e-3, n)          # first point: zero guest (component reduction)
    return np.column_stack([H, G])


def run(sizes, reps):
    from hmfit_core.solvers import NewtonRaphson
    from hmfit_core.solvers.speciation_core import balance_report

    rows = []
    for name, (M, k) in MODELS.items():
        for n in sizes:
            T = totals(n, M)
            out = {"model": name, "points": n}
            res = {}
            for mode in ("off", "on", "auto"):
                s = NewtonRaphson(T, M, nas=[], model_sett="Free")
                s.batched = mode
                s.concentraciones(k)                      # warm-up
                s.batch_stats = None
                t0 = time.perf_counter()
                for j in range(reps):
                    _C, Co = s.concentraciones(k + 1e-9 * j)  # distinct keys (no cache in use anyway)
                out[f"seconds_per_call_{mode}"] = (time.perf_counter() - t0) / reps
                res[mode] = np.asarray(Co, float)
                rep = balance_report(M, T, res[mode], rtol=1e-8)
                out[f"balance_max_rel_{mode}"] = rep["max_rel_error"]
                if mode != "off":
                    out[f"stats_{mode}"] = s.batch_stats
            ref = res["off"]
            scale = np.maximum(np.abs(ref), 1e-300)
            nz = ref > 0
            out["max_rel_species_diff_on"] = float(np.max(np.abs(res["on"] - ref)[nz] / scale[nz]))
            out["zeros_identical"] = bool(np.array_equal(ref == 0, res["on"] == 0))
            out["speedup_on"] = out["seconds_per_call_off"] / out["seconds_per_call_on"]
            out["speedup_auto"] = out["seconds_per_call_off"] / out["seconds_per_call_auto"]
            rows.append(out)
            print(json.dumps({k2: (float("%.3g" % v) if isinstance(v, float) else v) for k2, v in out.items()
                              if not k2.startswith("stats")}), flush=True)
    return rows


def fit_rows(sizes, optimizers=("trf", "powell"), models=("1:2", "2:1")):
    """Full run_spectroscopy fits with NewtonRaphson.batched = "off" vs "auto"."""
    import contextlib
    import io
    import tempfile

    import pandas as pd

    from hmfit_core import run_spectroscopy
    from hmfit_core.solvers import NewtonRaphson

    rows = []
    for name in models:
        M, k = MODELS[name]
        for n in sizes:
            T = totals(n, M)
            n_lam = 151
            wl = np.linspace(250.0, 550.0, n_lam)
            _, Co = NewtonRaphson(T, M, nas=[], model_sett="Free").concentraciones(k)
            eps = np.vstack([1.2e3 * np.exp(-((wl - c0) ** 2) / (2 * 25.0 ** 2))
                             for c0 in np.linspace(280.0, 480.0, Co.shape[1])])
            y = Co @ eps + np.random.default_rng(11).normal(0.0, 2e-3, (n, n_lam))
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "b.xlsx")
                with pd.ExcelWriter(path, engine="openpyxl") as w:
                    pd.DataFrame(y.T, index=wl, columns=[f"p{i + 1}" for i in range(n)]).to_excel(w, sheet_name="Spectra")
                    pd.DataFrame({"H": T[:, 0], "G": T[:, 1]}).to_excel(w, sheet_name="Conc", index=False)
                for opt in optimizers:
                    out = {"model": name, "points": n, "optimizer": opt}
                    ks = {}
                    for mode in ("off", "auto"):
                        NewtonRaphson.batched = mode
                        cfg = {"file_path": path, "spectra_sheet": "Spectra", "conc_sheet": "Conc",
                               "column_names": ["H", "G"], "receptor_label": "H", "guest_label": "G",
                               "efa_enabled": False, "efa_eigenvalues": 0, "modelo": M.T.tolist(),
                               "non_abs_species": [], "algorithm": "Newton-Raphson", "model_settings": "Free",
                               "optimizer": opt, "initial_k": (k - 0.5).tolist(),
                               "bounds": [(0.0, 12.0)] * k.size, "channels_raw": "All", "channels_mode": "all",
                               "channels_resolved": [], "show_stability_diagnostics": False,
                               "multi_start_runs": 1, "render_graphs": False, "eps_solver_mode": "unconstrained"}
                        t0 = time.perf_counter()
                        with contextlib.redirect_stdout(io.StringIO()):
                            res = run_spectroscopy(cfg)
                        out[f"fit_seconds_{mode}"] = time.perf_counter() - t0
                        ks[mode] = np.asarray(res["export_data"]["k"], float)
                        out[f"k_{mode}"] = ks[mode].tolist()
                    NewtonRaphson.batched = "auto"
                    out["max_abs_logk_diff"] = float(np.max(np.abs(ks["off"] - ks["auto"])))
                    out["speedup"] = out["fit_seconds_off"] / out["fit_seconds_auto"]
                    rows.append(out)
                    print(json.dumps({k2: (float("%.4g" % v) if isinstance(v, float) else v)
                                      for k2, v in out.items()}), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sizes", default="10,30,100,300")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--fit-sizes", default="10,30,100")
    a = ap.parse_args()
    rows = run([int(x) for x in a.sizes.split(",")], a.reps)
    fits = fit_rows([int(x) for x in a.fit_sizes.split(",") if x]) if a.fit_sizes else []
    with open(a.out, "w") as fh:
        json.dump({"benchmark": "batched NR speciation", "rows": rows, "fits": fits,
                   "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS")}, fh, indent=1)


if __name__ == "__main__":
    main()
