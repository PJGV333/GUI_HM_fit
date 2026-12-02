"""Cost of one in-memory NMR full-refit IRLS replica (docs/NMR_IRLS_FULL_REFIT.md).

Measures IRLSRefitter.refit on wild replicas of the campaign designs, plus 1:1 designs
with 2, 4 and 8 signals.  Figures are disabled (they never enter the estimate; checked
below on one replica).  Run with single-threaded BLAS:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m validation.irls_refit_perf --json OUT
"""
from __future__ import annotations

import argparse
import json
import platform
import resource
import time
import tracemalloc

import numpy as np

from validation import irls_refit_campaign as camp


def _extra_designs():
    base = camp.DESIGNS["11"]
    for n in (4, 8):
        shifts = [(7.0 + 0.1 * i, 7.6 - 0.15 * i) for i in range(n)]
        camp.DESIGNS[f"11x{n}"] = dict(base, shifts=shifts)


def measure(design, sd, n_rep=12, seed=7):
    from hmfit_core.utils.errors import make_wild_data_star_fn
    from validation.nmr_irls_full_refit import IRLSRefitter

    camp._install_hooks()
    n_sig = len(camp.DESIGNS[design]["shifts"])
    cell = dict(camp.grid()[0], id=f"perf-{design}", design=design,
                noise=dict(kind="indep", sd=list(np.resize(sd, n_sig))))
    data = camp.simulate(cell, np.random.default_rng(seed))
    rec, fit = camp.analytic_fit(cell, data, "irls")
    ed = fit["export_data"]
    fitted = np.asarray(ed["Calculated_Chemical_Shifts"], float)
    maker = make_wild_data_star_fn(fitted, data, block="row", mask=np.isfinite(data) & np.isfinite(fitted))
    prep0 = time.perf_counter()
    refitter = IRLSRefitter(camp.fit_config(cell, "irls"), camp._frames(cell, data))
    prep = time.perf_counter() - prep0
    rng = np.random.default_rng(seed + 1)
    times, cycles, nfev, ok = [], [], [], 0
    for _ in range(n_rep):
        replica = maker(rng)
        t0 = time.perf_counter()
        out = camp._quiet(refitter.refit, replica)
        times.append(time.perf_counter() - t0)
        diag = out.get("irls_diagnostics") or {}
        cycles.append(int(diag.get("cycles") or 0))
        nfev.append(int((out.get("fit") or {}).get("objective_evaluations") or 0))
        ok += int(out["ok"])
    tracemalloc.start()  # separate replica: tracing slows Python and must not enter timings
    camp._quiet(refitter.refit, maker(rng))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    t = np.asarray(times)
    return {"design": design, "signals": n_sig, "free_params": len(ed["k"]), "replicas": n_rep, "ok": ok,
            "prepare_s": prep, "mean_s": float(t.mean()), "median_s": float(np.median(t)),
            "sd_s": float(t.std(ddof=1)), "min_s": float(t.min()), "max_s": float(t.max()),
            "cycles_hist": np.bincount(cycles, minlength=6).tolist(), "nfev_mean": float(np.mean(nfev)),
            "seconds_per_nfev_ms": float(1e3 * t.sum() / max(1, sum(nfev))),
            "python_peak_alloc_mb": peak / 2**20}


def figures_do_not_change_estimate():
    """One replica with and without figure generation: identical estimate and weights."""
    from hmfit_core.api import run_nmr_fit
    from hmfit_core.processors import nmr_processor as proc
    from hmfit_core.processors.spectroscopy_processor import generate_figure_base64, generate_figure2_base64

    cell = camp.grid()[1]
    data = camp.simulate(cell, np.random.default_rng(11))
    camp._install_hooks()
    off = camp._quiet(run_nmr_fit, camp.fit_config(cell, "irls"), progress_cb=lambda _: None,
                      data_frames=camp._frames(cell, data))
    saved = proc.generate_figure_base64, proc.generate_figure2_base64
    proc.generate_figure_base64, proc.generate_figure2_base64 = generate_figure_base64, generate_figure2_base64
    try:
        on = camp._quiet(run_nmr_fit, camp.fit_config(cell, "irls"), progress_cb=lambda _: None,
                         data_frames=camp._frames(cell, data))
    finally:
        proc.generate_figure_base64, proc.generate_figure2_base64 = saved
    a, b = off["export_data"], on["export_data"]
    return {"identical_k": a["k"] == b["k"], "identical_weights": a["weights_used_for_fit"] == b["weights_used_for_fit"],
            "graphs_generated": bool(on.get("graphs", {}).get("fit"))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    ap.add_argument("--n-rep", type=int, default=12)
    a = ap.parse_args(argv)
    _extra_designs()
    cases = [("11", [0.002]), ("11", [0.001, 0.004]), ("11x4", [0.002]), ("11x8", [0.002]),
             ("12", [0.002]), ("12", [0.001, 0.004]), ("12w", [0.002])]
    rows = []
    for design, sd in cases:
        row = dict(measure(design, sd, a.n_rep), sd=sd)
        rows.append(row)
        print(json.dumps(row), flush=True)
    import scipy

    out = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
           "platform": platform.platform(), "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
           "figures_check": figures_do_not_change_estimate(), "rows": rows}
    print(json.dumps(out["figures_check"]), out["maxrss_mb"])
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
