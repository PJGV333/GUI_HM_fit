"""Combined before/after on bootstrap pilots: reference solver without cache vs fast path + cache (outputs compared in binary).

    OPENBLAS_NUM_THREADS=1 nice -n 10 python -m validation.stage_nr_combined_pilot
"""
import contextlib, statistics, sys, time
import numpy as np
from hmfit_core.solvers import NewtonRaphson, nr_conc
from validation import irls_refit_campaign as camp
from validation.stage_nr_fast_benchmark import diff_paths, quiet
camp._install_hooks()
cells = {c["id"]: c for c in camp.grid()}
real_cache = nr_conc.equilibrium_solution_cache
for cid, B in (("p11-hetero", 10), ("p12-hetero", 4)):
    cell = dict(cells[cid], B=B)
    t = {"before": [], "after": []}; outs = {}
    for r in range(3):
        for mode in (("before", "after") if r % 2 == 0 else ("after", "before")):
            NewtonRaphson.fast_path = mode == "after"
            nr_conc.equilibrium_solution_cache = real_cache if mode == "after" else (lambda *a, **k: contextlib.nullcontext())
            t0 = time.perf_counter(); outs[mode] = quiet(camp.run_replicate, cell, 900_004); t[mode].append(time.perf_counter() - t0)
    NewtonRaphson.fast_path = True; nr_conc.equilibrium_solution_cache = real_cache
    b, a = statistics.median(t["before"]), statistics.median(t["after"])
    per = {m: {k: round(v.get("seconds", 0) / max(1, v.get("B", 1)), 3) for k, v in outs[m]["methods"].items() if k.startswith("fr_")} for m in outs}
    print(f"{cid} B={B}: realization before {b:.2f}s after {a:.2f}s x{b/a:.2f}; per-replica s {per}; diffs={diff_paths(outs['before'], outs['after'])[:5]}", flush=True)
