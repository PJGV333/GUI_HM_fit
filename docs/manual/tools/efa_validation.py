#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Does the standard error of a fit with EFA describe the real spread? Writes data/results/efa_validation.json.

    python docs/manual/tools/efa_validation.py [experiments] [processes]

Simulated titrations: those of tutorial 2 (H, HG, HG2 absorb; log b 4.80 and 8.60) and a 2:1 system
(H, HG, H2G; 4.60 and 8.90), with independent normal noise. Each one is fitted with the core of HM Fit
without EFA and with 4 and 3 singular values. ``from the reconstruction`` is what the residuals of the
reconstructed spectra would give, the rule used before version 0.3.0-beta.1. The seeds are fixed. With
1000 experiments and 16 processes it takes about 20 s.
"""
import contextlib
import io
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import t as student  # noqa: E402

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[3])]
from make_data import speciate  # noqa: E402

M = Path(__file__).resolve().parents[1]
RANKS = (None, 4, 3)
FREE = [[1, 0], [0, 1]]


def band(x, centre, width, height):
    return height * np.exp(-0.5 * ((x - centre) / width) ** 2)


@lru_cache
def system(name):
    if name == "1:2":
        x = pd.read_excel(M / "data/tutorials/T02_uvvis_1_2.xlsx", sheet_name=None)
        T, nm, Y0 = x["C"][["H", "G"]].to_numpy(float), x["D"].iloc[:, 0].to_numpy(float), x["D"].iloc[:, 1:].to_numpy(float).T
        model, true, sigma = [[1, 1], [1, 2]], [4.80, 8.60], 8e-4
        C = speciate(T, FREE + model, [0, 0] + true)[:, [0, 2, 3]]
        E = np.linalg.lstsq(C, Y0, rcond=None)[0]
    else:
        H = 5e-5 * np.r_[np.linspace(0, 2.5, 11), np.linspace(3, 14, 9)]
        T, nm = np.c_[H, np.full(20, 5e-5)], np.arange(340, 496, 5.0)
        model, true, sigma = [[1, 1], [2, 1]], [4.60, 8.90], 1e-3
        C = speciate(T, FREE + model, [0, 0] + true)[:, [0, 2, 3]]
        E = np.array([band(nm, 350, 16, 2.5e3), band(nm, 385, 18, 1.5e4), band(nm, 420, 20, 2.4e4) + band(nm, 360, 12, 6e3)])
    return T, nm, C @ E, model, true, sigma


def one(job):
    from hmfit_core.run_spectroscopy import run_spectroscopy

    name, i = job
    T, nm, Y, model, _, sigma = system(name)
    Y = Y + np.random.default_rng(np.random.SeedSequence(20261222, spawn_key=(sorted(("1:2", "2:1")).index(name), i))).normal(0, sigma, Y.shape)
    sheets = {"C": pd.DataFrame(T, columns=["H", "G"]), "D": pd.DataFrame(np.c_[nm, Y.T], columns=["nm"] + [f"S{j}" for j in range(len(Y))])}

    def read(_file, sheet=0, index_col=None, **_k):          # the reader of the core, without a file
        d = sheets[sheet].copy()
        return d if index_col is None else d.set_index(d.columns[index_col])

    pd.read_excel = read
    rows = []
    for rank in RANKS:
        cfg = {"file_path": "simulated", "spectra_sheet": "D", "conc_sheet": "C", "column_names": ["H", "G"], "receptor_label": "H", "guest_label": "G",
               "modelo": FREE + model, "non_abs_species": [1], "algorithm": "Newton-Raphson", "model_settings": "Free", "optimizer": "trf",
               "initial_k": [4.0, 8.0], "bounds": [[-2.0, 15.0]] * 2, "fixed_mask": [False] * 2, "multi_start_runs": 1, "render_graphs": False,
               "channels_mode": "all", "channels_raw": "All", "eps_solver_mode": "unconstrained", "weighting_mode": "none",
               "efa_enabled": rank is not None, "efa_eigenvalues": rank or 0}
        with contextlib.redirect_stdout(io.StringIO()):
            r = run_spectroscopy(cfg)
        e = r["export_data"]
        rms = r["statistics"]["RMS"]
        ratio = (e["efa"]["reconstruction"]["RMS"] / rms) if e.get("efa") else 1.0
        rows.append([*e["k"], *e["SE_log10K"], ratio])
    return rows


def main(n=1000, workers=16):
    from concurrent.futures import ProcessPoolExecutor

    out = {"experiments": n, "Monte Carlo SE of a coverage of 95 %": float(np.sqrt(0.95 * 0.05 / n))}
    with ProcessPoolExecutor(workers) as pool:
        for name in ("1:2", "2:1"):
            _, _, Y, _, true, sigma = system(name)
            x = np.array(list(pool.map(one, [(name, i) for i in range(n)], chunksize=10)), float)   # experiment, rank, values
            q = student.ppf(0.975, Y.size - 3 * Y.shape[1] - 2)
            out[name] = {"noise": sigma, "true": true}
            if name == "1:2":                  # first constant of some experiments, without EFA and with 3 values
                out[name]["examples"] = np.round(x[:200, [0, 2], 0], 7).tolist()
            for j, rank in enumerate(RANKS):
                k, se, ratio = x[:, j, :2], x[:, j, 2:4], x[:, j, 4:5]
                err = np.abs(k - true)
                out[name]["off" if rank is None else str(rank)] = {
                    "SD of the constants": k.std(0, ddof=1).tolist(), "mean SE": se.mean(0).tolist(), "coverage": (err <= q * se).mean(0).tolist(),
                    "mean SE from the reconstruction": (se * ratio).mean(0).tolist(),
                    "coverage from the reconstruction": (err <= q * se * ratio).mean(0).tolist(), "bias": (k - true).mean(0).tolist()}
    (M / "data/results/efa_validation.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(main(*map(int, sys.argv[1:3])), indent=1))
