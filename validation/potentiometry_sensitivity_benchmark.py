# SPDX-License-Identifier: GPL-3.0-or-later
"""Potentiometry fit with implicit pH sensitivities vs SciPy 2-point differences
(docs/POTENTIOMETRY_SENSITIVITIES.md). Usage: python validation/potentiometry_sensitivity_benchmark.py OUT.json"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))


def main(out):
    from test_potentiometry_sensitivities import _case

    from hmfit_core.potentiometry import fit_potentiometry
    rows = []
    cases = [("2 pKa", None, [9.0, 4.6]),
             ("2 pKa + pKw + C0", ["pKa1", "pKa2", "pKw", "analyte_concentration"], [9.0, 4.6, 13.8, 0.0098]),
             ("2 pKa + E0 + slope (EMF)", ["pKa1", "pKa2", "electrode_e0", "electrode_slope"], [9.0, 4.6, 398.0, -58.5])]
    for label, names, x0 in cases:
        emf = "EMF" in label
        system, exp, opts = _case(emf=emf)
        o = dict(opts, fit_signal="emf" if emf else "auto")
        if names:
            o.update(parameter_names=names, initial_params=x0,
                     bounds=([-5, -5, -1e9, -1e9][:len(x0)] if emf else [-5, -5, 10, 1e-4],
                             [25, 25, 1e9, 1e9][:len(x0)] if emf else [25, 25, 16, 1]))
        row = {"case": label, "points": int(exp.titrant_volumes.size)}
        for mode, extra in (("implicit", {}), ("finite_difference", {"analytic_jacobian": False})):
            ts = []
            for _ in range(5):
                t0 = time.perf_counter()
                r = fit_potentiometry(exp, system, initial_pka=[9.0, 4.6], fit_options=dict(o, **extra))
                ts.append(time.perf_counter() - t0)
            row[mode] = {"seconds": statistics.median(ts), "theta": np.asarray(r.theta_hat).tolist(),
                         "chi_square": float(r.chi_square), "jacobian_source": r.jacobian_source,
                         "jacobian_stats": r.optimizer_stats.get("jacobian")}
        a, b = np.asarray(row["implicit"]["theta"]), np.asarray(row["finite_difference"]["theta"])
        row["max_abs_theta_diff"] = float(np.max(np.abs(a - b)))
        row["speedup"] = row["finite_difference"]["seconds"] / row["implicit"]["seconds"]
        rows.append(row)
        print(label, "FD %.4f s, implicit %.4f s, x%.1f, dtheta %.1e, src %s" % (
            row["finite_difference"]["seconds"], row["implicit"]["seconds"], row["speedup"], row["max_abs_theta_diff"],
            row["implicit"]["jacobian_source"]))
    with open(out, "w") as fh:
        json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
