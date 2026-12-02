"""Bounded before/after benchmark of the overhead-reduced Newton-Raphson path.

``NewtonRaphson.fast_path`` is toggled in one process (reference body unchanged), runs
alternate between the two settings to cancel load drift, and every workload compares the
complete outputs bitwise (all keys except timing fields): constants, predictions, standard
errors, weights, IRLS diagnostics and convergence states.  Pilot data use their own seeds
(not the confirmatory campaign's).  Wall time of the whole operation is reported.

    OPENBLAS_NUM_THREADS=1 nice -n 10 python -m validation.stage_nr_fast_benchmark --json OUT
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import statistics
import struct
import tempfile
import time
from pathlib import Path

import numpy as np

from hmfit_core.solvers import NewtonRaphson

TIMING_KEYS = ("time", "timing", "seconds", "elapsed", "stage_times", "perf")


def diff_paths(a, b, path="", out=None, limit=20):
    """Paths where a and b differ in their binary representation (arrays: dtype, shape and
    bytes; floats: IEEE-754 bit pattern, so -0.0 != 0.0 and NaN payloads count)."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if any(t in str(k).lower() for t in TIMING_KEYS):
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k} (missing)")
            else:
                diff_paths(a[k], b[k], f"{path}/{k}", out, limit)
        return out
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path} (length)")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                diff_paths(x, y, f"{path}[{i}]", out, limit)
        return out
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        x, y = np.asarray(a), np.asarray(b)
        if x.shape != y.shape or x.dtype != y.dtype:
            out.append(f"{path} (shape/dtype)")
        elif x.dtype == object:
            diff_paths(x.tolist(), y.tolist(), path, out, limit)
        elif x.tobytes() != y.tobytes():
            out.append(path)
        return out
    if isinstance(a, float) or isinstance(b, float):
        if type(a) is not type(b) or struct.pack("<d", a) != struct.pack("<d", b):
            out.append(path)
        return out
    if callable(a) or callable(b):
        return out
    try:
        if a != b:
            out.append(path)
    except Exception:  # noqa: BLE001 - incomparable objects (figures etc.) are skipped
        pass
    return out


def timed_pair(fn, repeats):
    """Alternate reference/fast runs; return median times and the outputs of the last pair."""
    t = {False: [], True: []}
    outs = {}
    for r in range(repeats):
        for fast in ((False, True) if r % 2 == 0 else (True, False)):
            NewtonRaphson.fast_path = fast
            t0 = time.perf_counter()
            outs[fast] = fn()
            t[fast].append(time.perf_counter() - t0)
    NewtonRaphson.fast_path = True
    ref, fst = statistics.median(t[False]), statistics.median(t[True])
    return {"seconds_reference": ref, "seconds_fast": fst, "speedup": ref / fst,
            "repeats": repeats, "differences": diff_paths(outs[False], outs[True])}, outs


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fn(*a, **k)


def workloads():
    from hmfit_core.api import run_nmr_fit
    from validation import irls_refit_campaign as camp
    from validation import literature_benchmark as lit

    camp._install_hooks()  # figures off, as in the campaign
    cells = {c["id"]: c for c in camp.grid()}
    rng = np.random.default_rng(424242)
    data = {cid: camp.simulate(cells[cid], rng) for cid in ("p11-hetero", "p12-hetero", "c12-weak")}

    # isolated solver at realistic constants (near the optimum, as visited by Powell)
    def solver_job(design, n=300):
        d = camp.DESIGNS[design]
        totals, _ = camp._clean_data(design)
        s = NewtonRaphson(totals, np.asarray(d["model"], float).T, nas=[1], model_sett="Free")
        ks = np.asarray(d["log_beta"]) + np.random.default_rng(1).normal(0, 0.3, (n, len(d["log_beta"])))
        return lambda: [s.concentraciones(k)[1] for k in ks]

    yield "solver 1:1 (300 calls)", solver_job("11"), 5
    yield "solver 1:2 (300 calls)", solver_job("12"), 5

    def nmr_fit(cid, mode):
        cfg = camp.fit_config(cells[cid], mode)
        frames = camp._frames(cells[cid], data[cid])
        return lambda: quiet(run_nmr_fit, cfg, progress_cb=lambda _m: None, data_frames=frames)

    for cid in ("p11-hetero", "p12-hetero", "c12-weak"):
        for mode in ("unit", "irls"):
            yield f"NMR fit {cid} {mode}", nmr_fit(cid, mode), 3

    case = lit.load_case("r09a-r1-5sp")
    yield "NMR literature r09a-r1-5sp (5 constants, IRLS)", lambda: quiet(lit.fit_case, case), 3

    from validation.nmr_irls_full_refit import IRLSRefitter
    from hmfit_core.utils.errors import make_wild_data_star_fn

    def refit_job(cid, n_rep):
        fit = quiet(run_nmr_fit, camp.fit_config(cells[cid], "irls"), progress_cb=lambda _m: None,
                    data_frames=camp._frames(cells[cid], data[cid]))
        ed = fit["export_data"]
        fitted = np.asarray(ed["Calculated_Chemical_Shifts"], float)
        maker = make_wild_data_star_fn(fitted, data[cid], point_axis=0, block="row", n_params_total=len(ed["k"]) + 4,
                                       mask=np.isfinite(data[cid]), kind_default="rademacher")
        refitter = IRLSRefitter(camp.fit_config(cells[cid], "irls"), camp._frames(cells[cid], data[cid]))
        reps = []
        for b in range(n_rep):
            out = maker(np.random.default_rng(1000 + b))
            reps.append(out[0] if isinstance(out, tuple) else out)

        def job():
            res = []
            for r in reps:
                o = quiet(refitter.refit, r)
                res.append({"ok": o["ok"], "k": o["fit"]["export_data"]["k"] if o.get("fit") else None,
                            "diag": o.get("irls_diagnostics")})
            return res
        return job

    yield "IRLS refit replicas p11-hetero (10)", refit_job("p11-hetero", 10), 3
    yield "IRLS refit replicas p12-hetero (4)", refit_job("p12-hetero", 4), 3

    def boot_job(cid, B):
        cell = dict(cells[cid], B=B)
        return lambda: quiet(camp.run_replicate, cell, 900_001)  # pilot realization, outside 0..N-1

    yield "bootstrap pilot p11-hetero (B=10, all methods)", boot_job("p11-hetero", 10), 3

    from hmfit_core.run_spectroscopy import run_spectroscopy
    from tests.test_spectro_golden_regression import _base_config, _build_dataset
    tmp = Path(tempfile.mkdtemp())
    for seed, tail in ((1, 0.0), (3, 0.0015)):
        x = tmp / f"g{seed}.xlsx"
        _build_dataset(x, seed=seed, tail_noise=tail)
        cfg = _base_config(x)
        yield f"UV-Vis golden {seed} (1:1, default)", (lambda c=cfg: quiet(run_spectroscopy, dict(c))), 3
    import tests.test_spectro_absgrp_equivalence as absgrp  # 1:2 step-by-step dataset
    x = tmp / "absgrp.xlsx"
    absgrp._build_shared_group_dataset(x)
    cfg = {"file_path": str(x), "spectra_sheet": "Spectra", "conc_sheet": "Conc", "column_names": ["H", "G"],
           "receptor_label": "H", "guest_label": "G", "efa_enabled": False, "efa_eigenvalues": 0,
           "modelo": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 2.0]], "non_abs_species": [1],
           "species_names": ["H", "G", "HG", "HG2"], "algorithm": "Newton-Raphson", "model_settings": "Step by step",
           "optimizer": "powell", "initial_k": [5.0, 3.0], "bounds": [(0.0, 8.0), (0.0, 6.0)],
           "channels_raw": "All", "channels_mode": "all", "channels_resolved": [], "eps_solver_mode": "nnls_hard"}
    yield "UV-Vis 1:2 step-by-step (36 wavelengths)", lambda: quiet(run_spectroscopy, dict(cfg)), 3


def _summary(name, out):
    """Headline quantities of the fast output for the report."""
    o = out.get(True)
    s = {}
    if isinstance(o, dict) and "export_data" in o:
        ed = o["export_data"]
        s["k"] = np.asarray(ed.get("k"), float).round(6).tolist()
        se = [c.get("SE_log10K") for c in o.get("constants") or []]
        s["se"] = [None if v is None else round(float(v), 6) for v in se]
        d = o.get("irls_diagnostics") or {}
        s["status"] = {k: d.get(k) for k in ("stop_reason", "cycles", "optimizer_success") if k in d}
        s["success"] = o.get("success")
    elif isinstance(o, dict) and "log_beta" in o:
        s["k"] = np.round(o["log_beta"], 6).tolist()
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--quick", action="store_true", help="solver, one 1:2 IRLS fit and IRLS replicas only")
    a = ap.parse_args(argv)
    quick = ("solver 1:1", "solver 1:2", "NMR fit p12-hetero irls", "IRLS refit replicas", "NMR fit p11-hetero irls")
    rows = []
    for name, fn, rep in workloads():
        if a.quick and not name.startswith(quick):
            continue
        r, outs = timed_pair(fn, rep)
        r.update(name=name, headline=_summary(name, outs))
        rows.append(r)
        print(f"{name:52s} ref {r['seconds_reference']:8.3f}s fast {r['seconds_fast']:8.3f}s "
              f"x{r['speedup']:.2f} diffs={r['differences'][:3]}", flush=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump({"rows": rows}, fh, indent=1, default=str)


if __name__ == "__main__":
    main()
