#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""How often does a 95 % interval contain the true constant? Writes data/results/bootstrap_validation.json.

    python docs/manual/tools/bootstrap_validation.py [experiments] [processes]

Simulated 1:2 titrations (log b 4.80 and 8.60, 41 wavelengths). *Spread*: the design of tutorial 2, where
many samples inform about the constants, with 24 and with 12 of its samples. *Concentrated*: 24 samples
in which host and guest grow together from almost zero, so that very few decide the constants. Noise:
independent, or with a correlation of 0.8 between neighbouring wavelengths. Every titration is fitted with
the core of HM Fit; the linearized bootstrap is the function of the program, with 1000 replicates. The
seeds are fixed. With 4000 experiments of each kind and 16 processes it takes about two minutes.
"""
import contextlib
import io
import json
import sys
from functools import lru_cache
from pathlib import Path

import efa_validation as base  # first: it limits the threads of the libraries
import numpy as np
import pandas as pd
from scipy.stats import t as student

M = Path(__file__).resolve().parents[1]
TRUE = np.array([4.80, 8.60])
DESIGNS = ("spread, 24 samples", "spread, 12 samples", "concentrated, 24 samples")
NOISE = ("independent", "correlated between wavelengths")
METHODS = ("analytical", "titration point", "data element")


@lru_cache
def system(design):
    T, _nm, Y, model, _true, sigma = base.system("1:2")
    if design.startswith("spread, 12"):
        return T[::2], Y[::2], model, sigma
    if design.startswith("concentrated"):
        T = np.c_[np.linspace(1.5e-6, 2.5e-4, 24), np.linspace(8e-6, 1.2e-3, 24)]
        nm = np.linspace(340, 500, 41)
        E = np.array([base.band(nm, 352, 15, 2.8e3), base.band(nm, 388, 19, 1.7e4), base.band(nm, 432, 22, 2.6e4)])
        Y = base.speciate(T, base.FREE + model, [0, 0, *TRUE])[:, [0, 2, 3]] @ E
    return T, Y, model, sigma


def one(job):
    from hmfit_core.run_spectroscopy import run_spectroscopy
    from hmfit_core.solvers import NewtonRaphson
    from hmfit_core.utils.errors import bootstrap_linearized_wild, compute_errors_spectro_varpro, effective_units

    d, z, i = job
    T, Y, model, sigma = system(DESIGNS[d])
    rng = np.random.default_rng(np.random.SeedSequence(20261225, spawn_key=(d, z, i)))
    noise = rng.normal(size=Y.shape)
    if z:
        for j in range(1, Y.shape[1]):
            noise[:, j] = 0.8 * noise[:, j - 1] + 0.6 * noise[:, j]
    Y = Y + sigma * noise
    sheets = {"C": pd.DataFrame(T, columns=["H", "G"]),
              "D": pd.DataFrame(np.c_[np.arange(Y.shape[1]), Y.T], columns=["nm"] + [f"S{j}" for j in range(len(Y))])}

    def read(_file, sheet=0, index_col=None, **_k):          # the reader of the core, without a file
        x = sheets[sheet].copy()
        return x if index_col is None else x.set_index(x.columns[index_col])

    pd.read_excel = read
    cfg = {"file_path": "simulated", "spectra_sheet": "D", "conc_sheet": "C", "column_names": ["H", "G"], "receptor_label": "H", "guest_label": "G",
           "modelo": base.FREE + model, "non_abs_species": [1], "algorithm": "Newton-Raphson", "model_settings": "Free", "optimizer": "trf",
           "initial_k": [4.0, 8.0], "bounds": [[-2.0, 15.0]] * 2, "fixed_mask": [False] * 2, "multi_start_runs": 1, "render_graphs": False,
           "channels_mode": "all", "channels_raw": "All", "eps_solver_mode": "unconstrained", "weighting_mode": "none"}
    with contextlib.redirect_stdout(io.StringIO()):
        ed = run_spectroscopy(cfg)["export_data"]
    k, stoich = np.array(ed["k"], float), np.array(ed["modelo"], float)
    e = compute_errors_spectro_varpro(k, NewtonRaphson(pd.DataFrame(T), stoich, [1], "Free"), np.array(ed["Y"], float), stoich, [1])
    sample = np.repeat(np.arange(len(Y)), Y.shape[1])
    rows = [[*k, *e["SE_log10K"], *(k - student.ppf(0.975, e["dof"]) * e["SE_log10K"]), *(k + student.ppf(0.975, e["dof"]) * e["SE_log10K"])]]
    for groups in (sample, None):
        x = bootstrap_linearized_wild(k, e["J"], e["r"], B=1000, seed=i, groups=groups, n_linear=e["n_linear"])["samples"]
        rows.append([*k, *x.std(0, ddof=1), *np.percentile(x, 2.5, axis=0), *np.percentile(x, 97.5, axis=0)])
    return rows, float(np.min(effective_units(e["J"], sample)))


def main(n=4000, workers=16):
    from concurrent.futures import ProcessPoolExecutor

    out = {"experiments": n}
    with ProcessPoolExecutor(workers) as pool:
        jobs = [(d, z, i) for d in range(len(DESIGNS)) for z in range(len(NOISE)) for i in range(n)]
        done = list(pool.map(one, jobs, chunksize=10))
    for d, design in enumerate(DESIGNS):
        for z, noise in enumerate(NOISE):
            part = done[(d * len(NOISE) + z) * n:][:n]
            x = np.array([rows for rows, _ in part], float)
            res = out.setdefault(design, {"effective points": float(np.median([e for _, e in part]))})[noise] = {}
            for m, method in enumerate(METHODS):
                k, se, lo, hi = (x[:, m, 2 * c:2 * c + 2] for c in range(4))
                cover = ((lo <= TRUE) & (TRUE <= hi)).mean(0)
                res[method] = {"coverage": cover.tolist(), "Monte Carlo SE": np.sqrt(cover * (1 - cover) / n).tolist(),
                               "mean SE / real spread": (se.mean(0) / k.std(0, ddof=1)).tolist()}
    (M / "data/results/bootstrap_validation.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(main(*map(int, sys.argv[1:3])), indent=1))
