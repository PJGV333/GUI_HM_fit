# SPDX-License-Identifier: GPL-3.0-or-later
"""Focused cProfile of one small fit per module (Phase 7, docs/NUMERICAL_PERFORMANCE.md).

Usage: python validation/profile_modules.py OUT.json [--cases spectro_trf,nmr,acid_base,potentiometry,kinetics]

For each case: wall time, top functions by cumulative and by own time (HM Fit and NumPy/SciPy
entries), and the share of time in a few known blocks (speciation NR, linear solves,
plotting). Single-thread BLAS is expected (set OPENBLAS_NUM_THREADS=1).
"""
from __future__ import annotations

import argparse
import cProfile
import contextlib
import io
import json
import os
import pstats
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

BLOCKS = {
    "speciation (nr_conc / NewtonRaphson)": ("nr_conc.py", "NewtonRaphson"),
    "linear least squares (lstsq / qr / svd)": ("lstsq", "qr", "svd", "_linalg.py"),
    "plotting (matplotlib)": ("matplotlib",),
    "ODE integration (scipy.integrate)": ("scipy/integrate",),
    "spreadsheet I/O (pandas/openpyxl)": ("openpyxl", "pandas/io"),
}


def _case_spectro(optimizer):
    from phase1_cases import _spectro_cfg, _spectro_dataset
    import tempfile
    from hmfit_core import run_spectroscopy

    model = [[1, 0], [0, 1], [1, 1], [1, 2]]
    path = os.path.join(tempfile.mkdtemp(), "s.xlsx")
    _spectro_dataset(path, [4.0, 7.0], model, n_points=15, noise=2e-4, seed=300, g_max=4e-3)
    cfg = _spectro_cfg(path, model, [3.5, 6.5], [(0.0, 8.0), (0.0, 12.0)])
    cfg["optimizer"] = optimizer
    cfg["eps_solver_mode"] = "unconstrained"
    return lambda: run_spectroscopy(cfg)


def _case_nmr():
    from phase1_cases import nmr_case
    return lambda: nmr_case("NMR 1:2", [4.0, 7.0], [3.5, 6.5], [{"min": 0, "max": 8}, {"min": 0, "max": 12}],
                            model=[[1, 0], [0, 1], [1, 1], [1, 2]], n=15)



def _case_potentiometry():
    from phase1_cases import potentiometry_case
    return lambda: potentiometry_case("pot 2 pKa", [7.0, 4.0], [6.5, 4.4])


def _case_kinetics():
    from phase1_cases import FIRST_ORDER, kinetics_case
    t = np.linspace(0.0, 4.0, 40)
    return lambda: kinetics_case("kin", FIRST_ORDER, {"k1": 1.2, "k2": 0.4}, [1.0, 0.5],
                                 {"A": 1.0, "B": 0.0, "C": 0.0}, t, n_wl=50)


def _ab_run():
    sys.path.insert(0, os.path.join(ROOT, "validation"))
    from numerical_performance import AB_PKA, AB_PKA_START_OFFSET, ab_dataset
    from hmfit_core.run_acid_base import run_acid_base
    pH, wl, Y = ab_dataset()
    x0 = np.asarray(AB_PKA) + np.asarray(AB_PKA_START_OFFSET)
    cfg = {"data_type": "spectroscopy", "known_pH": pH.tolist(), "signal_matrix": Y.tolist(),
           "channel_values": wl.tolist(), "pka_initial": ",".join(map(str, x0)), "analyte_concentration": 1e-3,
           "base_charge": -6, "baseline": False}
    return lambda: run_acid_base(cfg, progress_cb=lambda m: None)


CASES = {
    "spectro_trf": lambda: _case_spectro("trf"),
    "spectro_powell": lambda: _case_spectro("powell"),
    "nmr": _case_nmr,
    "acid_base": _ab_run,
    "potentiometry": _case_potentiometry,
    "kinetics": _case_kinetics,
}


def _label(func):
    filename, line, name = func
    short = filename.replace(ROOT + os.sep, "")
    for marker in ("site-packages" + os.sep, "lib/python3"):
        if marker in short:
            short = short.split(marker, 1)[1]
    return f"{short}:{line}({name})"


def profile_case(name):
    fn = CASES[name]()
    with contextlib.redirect_stdout(io.StringIO()):
        fn()                                   # warm-up (imports, caches)
    prof = cProfile.Profile()
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        prof.enable()
        fn()
        prof.disable()
    wall = time.perf_counter() - t0
    st = pstats.Stats(prof)
    total = st.total_tt
    rows = [(func, cc, nc, tt, ct) for func, (cc, nc, tt, ct, _callers) in st.stats.items()]
    top_cum = sorted(rows, key=lambda r: -r[4])[:25]
    top_own = sorted(rows, key=lambda r: -r[3])[:20]
    blocks = {}
    for label, keys in BLOCKS.items():
        own = sum(r[3] for r in rows if any(k in r[0][0] or k in r[0][2] for k in keys))
        blocks[label] = own / total if total else None
    return {"case": name, "wall_seconds": wall, "profiled_seconds": total,
            "own_time_share_by_block": blocks,
            "top_cumulative": [{"function": _label(r[0]), "calls": r[2], "cum_s": r[4], "own_s": r[3]} for r in top_cum],
            "top_own": [{"function": _label(r[0]), "calls": r[2], "own_s": r[3], "share": r[3] / total}
                        for r in top_own]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cases", default="spectro_trf,nmr,acid_base,potentiometry,kinetics")
    args = ap.parse_args()
    out = []
    for name in args.cases.split(","):
        res = profile_case(name)
        out.append(res)
        own = ", ".join(f"{r['function'].split('(')[-1][:-1]} {100 * r['share']:.0f}%" for r in res["top_own"][:5])
        print(f"{name}: {res['wall_seconds']:.3f} s (profiled); top own: {own}", flush=True)
    with open(args.out, "w") as fh:
        json.dump({"profiles": out, "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS")}, fh, indent=1)


if __name__ == "__main__":
    main()
