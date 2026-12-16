# SPDX-License-Identifier: GPL-3.0-or-later
"""Kinetics fit with forward sensitivities vs 2-point differences (docs/KINETIC_SENSITIVITIES.md).
Usage: python validation/kinetic_sensitivity_benchmark.py OUT.json"""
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
    from test_kinetic_sensitivities import MECHS, _objective
    MECHS = dict(MECHS)
    MECHS["A->B->C->D"] = ("species: A, B, C, D\nA -> B ; k1\nB -> C ; k2\nC -> D ; k3\n",
                           {"k1": 1.5, "k2": 0.6, "k3": 0.25}, {"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.0})
    MECHS["A<->B<->C"] = ("species: A, B, C\nA <-> B ; k1, k2\nB <-> C ; k3, k4\n",
                          {"k1": 1.5, "k2": 0.3, "k3": 0.8, "k4": 0.2}, {"A": 1.0, "B": 0.0, "C": 0.0})
    import test_kinetic_sensitivities as T
    T.MECHS.update(MECHS)

    from hmfit.kinetics.fit.optimizer import fit_global
    rows = []
    for key in MECHS:
        obj, x = _objective(key, None, True)
        x = x + 0.3                                  # start 2x away from the truth in k
        row = {"mechanism": key, "parameters": len(x)}
        for mode in ("sensitivity", "finite-difference"):
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                if mode == "sensitivity":
                    import hmfit.kinetics.fit.sensitivities as KS
                    old, KS.MIN_SENSITIVITY_PARAMETERS = KS.MIN_SENSITIVITY_PARAMETERS, 1
                    try:
                        r = fit_global(obj, x, bounds=(-3.0, 3.0), max_nfev=300)
                    finally:
                        KS.MIN_SENSITIVITY_PARAMETERS = old
                else:
                    r = fit_global(obj, x, bounds=(-3.0, 3.0), jacobian=mode, max_nfev=300)
                ts.append(time.perf_counter() - t0)
            row[mode] = {"seconds": statistics.median(ts), "nfev": int(r.nfev), "njev": r.njev,
                         "params": dict(r.params), "ssq": float(r.ssq),
                         "jacobian_source": r.result.jacobian_source, "success": bool(r.result.success),
                         "se": None if r.errors is None else np.asarray(r.errors, float).tolist()}
        pa = np.asarray(list(row["sensitivity"]["params"].values()))
        pb = np.asarray(list(row["finite-difference"]["params"].values()))
        row["max_rel_param_diff"] = float(np.max(np.abs(pa - pb) / np.abs(pb)))
        se = np.asarray(row["finite-difference"]["se"], float)
        row["max_param_diff_over_se"] = float(np.max(np.abs(pa - pb) / se))
        row["speedup"] = row["finite-difference"]["seconds"] / row["sensitivity"]["seconds"]
        rows.append(row)
        print("%-10s p=%d FD %.3f s (nfev %d)  sens %.3f s (nfev %d)  x%.2f  |dk|/SE %.1e" % (
            key, len(x), row["finite-difference"]["seconds"], row["finite-difference"]["nfev"],
            row["sensitivity"]["seconds"], row["sensitivity"]["nfev"], row["speedup"], row["max_param_diff_over_se"]))
    with open(out, "w") as fh:
        json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
