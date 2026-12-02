"""Evaluate (not integrate) an exact-key cache of equilibrium solutions.

``NewtonRaphson.concentraciones`` is wrapped, for the duration of this script only, by a
cache whose key is every input that determines the numerical problem: the numeric
constants after the model-setting transformation (bytes, dtype, shape), the totals, the
model matrix and non-absorbing indices, and the solver settings (tolerance, iteration,
step and backtracking limits).  No rounding.  Hits return copies and still update the
graph's last solution; exceptions are never cached.  Two scopes are compared: per solver
instance and process-wide (bounded LRU), the latter needed to share solutions between
bootstrap replicas because each replica builds a new solver.

Reports hit rates, wall time against the uncached run, bitwise identity of the complete
outputs, mutation of stored arrays and memory.  Uses pilot seeds, not the campaign's.

    OPENBLAS_NUM_THREADS=1 nice -n 10 python -m validation.stage_nr_cache_eval --json OUT
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import tracemalloc
from collections import OrderedDict

import numpy as np

from hmfit_core.solvers import NewtonRaphson
from validation.stage_nr_fast_benchmark import diff_paths, quiet

_ORIGINAL = NewtonRaphson.concentraciones


def _key(solver, K_num):
    parts = [K_num, solver.ctot, solver.modelo, np.asarray(solver.nas)]
    return (tuple((a.dtype.str, a.shape, a.tobytes()) for a in parts)
            + (solver.tol, solver.max_iter, solver.max_step, solver.max_backtrack))


class Cache:
    def __init__(self, scope: str, max_entries: int = 50_000):
        self.scope, self.max_entries = scope, max_entries
        self.store: OrderedDict = OrderedDict()
        self.hits = self.misses = 0

    def table(self, solver):
        if self.scope == "instance":
            if not hasattr(solver, "_eval_cache"):
                solver._eval_cache = OrderedDict()
            return solver._eval_cache
        return self.store

    def install(self):
        cache = self

        def concentraciones(self, k):
            self._recompile_graph_if_needed()
            key = _key(self, self._prepare_K_numeric(k))
            table = cache.table(self)
            hit = table.get(key)
            if hit is not None:
                cache.hits += 1
                table.move_to_end(key)
                C, full, digest = hit
                if self.graph is not None:
                    self.graph.set_last_solution(full.copy())
                return C.copy(), full.copy()
            cache.misses += 1
            C, full = _ORIGINAL(self, k)
            C, full = np.array(C, copy=True), np.array(full, copy=True)
            table[key] = (C, full, hashlib.sha256(C.tobytes() + full.tobytes()).hexdigest())
            if len(table) > cache.max_entries:
                table.popitem(last=False)
            return C.copy(), full.copy()

        NewtonRaphson.concentraciones = concentraciones

    def tables(self):
        return [self.store] if self.scope == "process" else []

    def mutated(self, extra_tables=()):
        bad = 0
        for table in list(self.tables()) + list(extra_tables):
            for C, full, digest in table.values():
                bad += hashlib.sha256(C.tobytes() + full.tobytes()).hexdigest() != digest
        return bad


def workloads():
    from hmfit_core.api import run_nmr_fit
    from validation import irls_refit_campaign as camp

    camp._install_hooks()
    cells = {c["id"]: c for c in camp.grid()}
    rng = np.random.default_rng(515151)
    data = {cid: camp.simulate(cells[cid], rng) for cid in ("p11-hetero", "p12-hetero")}
    for cid in ("p11-hetero", "p12-hetero"):
        cfg = camp.fit_config(cells[cid], "irls")
        frames = camp._frames(cells[cid], data[cid])
        yield f"NMR fit {cid} irls", (lambda c=cfg, f=frames: quiet(run_nmr_fit, c, progress_cb=lambda _m: None,
                                                                         data_frames=f))
    yield "bootstrap pilot p11-hetero (B=10, all methods)", (
        lambda: quiet(camp.run_replicate, dict(cells["p11-hetero"], B=10), 900_002))
    yield "bootstrap pilot p12-hetero (B=4, all methods)", (
        lambda: quiet(camp.run_replicate, dict(cells["p12-hetero"], B=4), 900_002))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    rows = []
    for name, fn in workloads():
        NewtonRaphson.concentraciones = _ORIGINAL
        t0 = time.perf_counter(); base = fn(); t_base = time.perf_counter() - t0
        row = {"name": name, "seconds_uncached": t_base}
        for scope in ("instance", "process"):
            cache = Cache(scope)
            cache.install()
            instances = []
            orig_init = NewtonRaphson.__init__

            def init(self, *x, _orig=orig_init, **k):
                _orig(self, *x, **k)
                instances.append(self)

            NewtonRaphson.__init__ = init
            tracemalloc.start()
            t0 = time.perf_counter(); out = fn(); t = time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
            NewtonRaphson.__init__ = orig_init
            NewtonRaphson.concentraciones = _ORIGINAL
            inst_tables = [s._eval_cache for s in instances if hasattr(s, "_eval_cache")]
            entries = len(cache.store) if scope == "process" else sum(len(tb) for tb in inst_tables)
            calls = cache.hits + cache.misses
            row[scope] = {"hit_rate": cache.hits / max(calls, 1), "calls": calls, "entries": entries,
                          "seconds_traced": t, "tracemalloc_peak_MB": peak / 2**20,
                          "differences_vs_uncached": diff_paths(base, out),
                          "mutated_entries": cache.mutated(inst_tables)}
            # untraced timing (tracemalloc slows Python code)
            cache2 = Cache(scope); cache2.install()
            t0 = time.perf_counter(); fn(); row[scope]["seconds"] = time.perf_counter() - t0
            NewtonRaphson.concentraciones = _ORIGINAL
            row[scope]["speedup_vs_uncached"] = t_base / row[scope]["seconds"]
        rows.append(row)
        print(name, {s: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row[s].items()
                         if k in ("hit_rate", "entries", "speedup_vs_uncached", "tracemalloc_peak_MB",
                                  "mutated_entries", "differences_vs_uncached")}
                     for s in ("instance", "process")}, flush=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=1, default=str)


if __name__ == "__main__":
    main()
