"""Exploratory survey: does production Powell reach the minimum of 1:2 NMR objectives?

Rebuilds the production unit-weight NMR objective (same Newton-Raphson solver, projection,
rcond/ridge) for four 1:2 designs and compares SciPy Powell (production settings:
default tolerances, bounds [0, 10], start truth + 0.3) with a Nelder-Mead reference
from the same start polished by BFGS.  Diagnostic only; nothing here enters production.

    OPENBLAS_NUM_THREADS=1 python -m validation.stage_powell_12_survey --json OUT
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy import optimize

from hmfit_core.nmr_assignment import build_stoichiometry_map
from hmfit_core.processors.nmr_processor import project_coeffs_block_onp_frac
from hmfit_core.solvers import NewtonRaphson

MODEL = [[1, 0], [0, 1], [1, 1], [1, 2]]
DESIGNS = {
    "lin_3.5_6.5_2sig (campaign)": ([3.5, 6.5], np.linspace(2e-4, 5e-3, 12), [(7.0, 7.3, 7.6), (8.0, 7.75, 7.5)]),
    "geom_3.5_6.0_3sig": ([3.5, 6.0], np.r_[0, np.geomspace(1e-4, 3e-2, 15)[:-1]],
                          [(7.0, 7.5, 7.9), (8.0, 7.6, 7.3), (6.5, 6.9, 6.6)]),
    "lin_3.5_6.0_2sig_20mM": ([3.5, 6.0], np.linspace(0, 2e-2, 15), [(7.0, 7.3, 7.6), (8.0, 7.75, 7.5)]),
    "geom_4.0_6.5_2sig": ([4.0, 6.5], np.r_[0, np.geomspace(1e-4, 2e-2, 14)], [(7.0, 7.5, 7.9), (8.0, 7.6, 7.3)]),
}


def objective(k, guest, shifts, seed, sd=0.002):

    h = np.full(guest.size, 1e-3)
    totals = np.column_stack([h, guest])
    solver = NewtonRaphson(totals, np.asarray(MODEL, float).T, nas=[1], model_sett="Free")
    species = solver.concentraciones(np.asarray(k, float))[1]
    clean = np.column_stack([(species[:, [0, 2, 3]] / h[:, None]) @ np.asarray(s) for s in shifts])
    data = clean + np.random.default_rng(seed).normal(0, sd, clean.shape)
    names = [f"s{i}" for i in range(len(shifts))]
    # production objective: explicit map (every signal on H), observed species only (nas=[1])
    stoich = np.delete(build_stoichiometry_map(MODEL, ["H", "G"], names, ["H"] * len(names)), [1], axis=0)
    d_cols = np.where(np.isfinite(totals).all(axis=1)[:, None], 1.0, np.nan) * np.ones((1, len(names)))
    mask = np.isfinite(data) & np.isfinite(d_cols)

    def f(theta):
        c = solver.concentraciones(np.asarray(theta, float))[0]
        cal = project_coeffs_block_onp_frac(data, c, d_cols, mask, stoichiometry=stoich, rcond=1e-10, ridge=1e-8)
        valid = mask & np.isfinite(cal)
        return float(np.sqrt(np.mean((data - cal)[valid] ** 2)))

    return f


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args(argv)
    out = {}
    for name, (k, guest, shifts) in DESIGNS.items():
        rows = []
        for seed in range(a.seeds):
            f = objective(k, guest, shifts, seed)
            start = np.asarray(k) + 0.3
            pw = optimize.minimize(f, start, method="powell", bounds=[(0, 10)] * 2)
            nm = optimize.minimize(f, start, method="Nelder-Mead",
                                   options={"xatol": 1e-9, "fatol": 1e-15, "maxfev": 5000})
            ref = optimize.minimize(f, nm.x, method="BFGS")
            best = ref if ref.fun <= nm.fun else nm
            rows.append({"seed": seed, "powell_nfev": int(pw.nfev), "powell_success": bool(pw.success),
                         "powell_message": str(pw.message), "powell_x": pw.x.tolist(), "powell_f": float(pw.fun),
                         "ref_x": best.x.tolist(), "ref_f": float(best.fun),
                         "relative_gap": float(pw.fun / best.fun - 1), "max_abs_dx": float(np.max(np.abs(pw.x - best.x)))})
        gaps = np.array([r["relative_gap"] for r in rows])
        dx = np.array([r["max_abs_dx"] for r in rows])
        summary = {"powell_reported_success": sum(r["powell_success"] for r in rows), "n": len(rows),
                   "maxfev_exhausted": sum("Maximum number" in r["powell_message"] for r in rows),
                   "false_success_gap>1e-4": int(sum(r["powell_success"] and g > 1e-4 for r, g in zip(rows, gaps))),
                   "median_gap": float(np.median(gaps)), "max_dx": float(dx.max()), "median_dx": float(np.median(dx))}
        print(name, summary, flush=True)
        out[name] = {"truth": k, "summary": summary, "rows": rows}
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
