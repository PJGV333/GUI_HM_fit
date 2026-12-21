"""Resumable confirmatory campaign for NMR full-refit IRLS (docs/IRLS_CAMPAIGN_PREREGISTRATION.md).

Each outer realization simulates one synthetic NMR titration with known constants and
compares, on the same data:

* ``unit``  : production fit with unit weights + analytic Student-t interval (A);
* ``irls``  : production IRLS fit + analytic interval conditional on the final weights (B);
* ``fr_el`` / ``fr_row``: full-refit IRLS wild bootstrap, element-wise or row-block
  Rademacher multipliers, percentile interval (C).  Every replica reruns the production
  estimator through ``validation.nmr_irls_full_refit.IRLSRefitter``.

Nothing statistical is re-implemented: fits, weights, SE and wild resampling are the
production functions.  Provenance and resumption reuse ``validation.coverage_campaign``
(``_provenance``, ``_done_reps``, ``wilson``); results are appended per realization.

    python -m validation.irls_refit_campaign run OUT [--select REGEX] [--workers K] [--n-rep N]
    python -m validation.irls_refit_campaign summarize OUT [--json FILE]
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import re
import time
import warnings
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from validation.coverage_campaign import _done_reps, _provenance, wilson

BASE_SEED = 20261202
ALPHA = 0.05
CONTRACT = "irls-fullrefit-v1"
MASK_MISSING = ((2, 0), (7, 1))

DESIGNS = {
    # 1:1, host signals; saturation ~0 -> ~0.94 of host bound.
    "11": dict(model=[[1, 0], [0, 1], [1, 1]], log_beta=[3.5], guest=("lin", 0.0, 5e-3, 12),
               shifts=[(7.00, 7.60), (8.00, 7.50)]),
    # 1:2 identifiable (stepwise log K 3.5 / 3.0), same generator as the repository tests.
    "12": dict(model=[[1, 0], [0, 1], [1, 1], [1, 2]], log_beta=[3.5, 6.5], guest=("lin", 2e-4, 5e-3, 12),
               shifts=[(7.00, 7.30, 7.60), (8.00, 7.75, 7.50)]),
    # 1:2 weakly identified (stepwise log K2 = 1.5): control only.
    "12w": dict(model=[[1, 0], [0, 1], [1, 1], [1, 2]], log_beta=[3.5, 5.0], guest=("lin", 2e-4, 5e-3, 12),
                shifts=[(7.00, 7.30, 7.60), (8.00, 7.75, 7.50)]),
}


def grid() -> list[dict[str, Any]]:
    """Frozen grid; see the preregistration for justification of N and B."""
    cells = []

    def add(cid, design, noise, methods, N, B, role):
        cells.append(dict(id=cid, design=design, noise=noise, methods=methods, N=N, B=B, role=role,
                          bounds=[0.0, 10.0], start_offset=0.3, contract=CONTRACT))

    add("p11-homo", "11", dict(kind="indep", sd=[0.002, 0.002]), ["unit", "irls", "fr_el", "fr_row"], 400, 199, "primary")
    add("p11-hetero", "11", dict(kind="indep", sd=[0.001, 0.004]), ["unit", "irls", "fr_el", "fr_row"], 400, 199, "primary")
    add("p12-homo", "12", dict(kind="indep", sd=[0.002, 0.002]), ["unit", "irls", "fr_row"], 200, 199, "primary")
    add("p12-hetero", "12", dict(kind="indep", sd=[0.001, 0.004]), ["unit", "irls", "fr_row"], 200, 199, "primary")
    add("c11-common", "11", dict(kind="common", sd=[0.001, 0.001], common_sd=0.002),
        ["unit", "irls", "fr_el", "fr_row"], 200, 199, "control-dependence")
    add("c12-weak", "12w", dict(kind="indep", sd=[0.002, 0.002]), ["unit", "irls", "fr_row"], 100, 199, "control-weak-id")
    return cells


def smoke_grid() -> list[dict[str, Any]]:
    cells = []
    for cell in grid():
        if cell["id"] in ("p11-hetero", "p12-homo"):
            cells.append(dict(cell, id="smoke-" + cell["id"], N=2, B=5, role="smoke"))
    return cells


# ------------------------------------------------------------------------ data
def _clean_data(design: str):
    from hmfit_core.solvers import NewtonRaphson

    d = DESIGNS[design]
    kind, lo, hi, n = d["guest"]
    guest = np.linspace(lo, hi, n)
    totals = np.column_stack([np.full(n, 1e-3), guest])
    model = np.asarray(d["model"], dtype=float).T
    _, species = NewtonRaphson(totals, model, nas=[1], model_sett="Free").concentraciones(np.asarray(d["log_beta"], float))
    host = [i for i, row in enumerate(d["model"]) if row[0] > 0]
    frac = species[:, host] * np.asarray([d["model"][i][0] for i in host]) / totals[:, :1]
    clean = np.column_stack([frac @ np.asarray(s, float) for s in d["shifts"]])
    return totals, clean


def simulate(cell: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    _, clean = _clean_data(cell["design"])
    noise = cell["noise"]
    data = clean + rng.normal(size=clean.shape) * np.asarray(noise["sd"], float)[None, :]
    if noise["kind"] == "common":  # one shift per solution shared by every signal
        data = data + rng.normal(0.0, noise["common_sd"], (clean.shape[0], 1))
    elif noise["kind"] != "indep":
        raise ValueError(noise["kind"])
    for i, j in MASK_MISSING:
        data[i, j] = np.nan
    return data


def fit_config(cell: dict[str, Any], mode: str) -> dict[str, Any]:
    d = DESIGNS[cell["design"]]
    truth = np.asarray(d["log_beta"], float)
    names = [f"s{i + 1}" for i in range(len(d["shifts"]))]
    return {"nmr_sheet": "shifts", "conc_sheet": "conc", "column_names": ["H", "G"], "signal_names": names,
            "receptor_label": "H", "guest_label": "G", "modelo": d["model"], "non_abs_species": [1],
            "algorithm": "Newton-Raphson", "model_settings": "Free", "optimizer": "powell",
            "initial_k": (truth + cell["start_offset"]).tolist(), "bounds": [tuple(cell["bounds"])] * truth.size,
            "k_fixed": [False] * truth.size, "weights_mode": mode, "weights_schema_version": 1,
            "multi_start_runs": 1, "signal_parents": ["H"] * len(names)}


# ------------------------------------------------------------------------ fits
_CAPTURED: dict[str, Any] = {}


def _install_hooks():
    """Disable figures and capture the production error analysis (dof, n_linear)."""
    from hmfit_core.processors import nmr_processor as proc

    if getattr(proc, "_irls_campaign_hooked", False):
        return
    proc.generate_figure_base64 = lambda *a, **k: ""
    proc.generate_figure2_base64 = lambda *a, **k: ""
    original = proc.compute_errors_nmr_varpro

    def capture(*args, **kwargs):
        out = original(*args, **kwargs)
        _CAPTURED["last"] = {"dof": out.get("dof"), "n_linear": out.get("n_linear"), "nobs": out.get("nobs")}
        return out

    proc.compute_errors_nmr_varpro = capture
    proc._irls_campaign_hooked = True


def _frames(cell, data):
    import pandas as pd

    totals, _ = _clean_data(cell["design"])
    names = [f"s{i + 1}" for i in range(data.shape[1])]
    return pd.DataFrame(data, columns=names), pd.DataFrame(totals, columns=["H", "G"])


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def _status(diag: dict[str, Any]) -> dict[str, Any]:
    records = diag.get("optimizer_start_records") or []
    return {"cycles": diag.get("cycles"), "stop_reason": diag.get("stop_reason"),
            "max_relative_weight_change": diag.get("max_relative_weight_change"),
            "optimizer_success": diag.get("optimizer_success"),
            "all_optimizer_cycles_success": diag.get("all_optimizer_cycles_success"),
            "failed_start_records": sum(1 for r in records if r.get("status") != "completed" or not r.get("optimizer_success"))}


def local_reference(cell, data, est, weights, objective):
    """Diagnostic only: polish the production objective from Powell's solution.

    Rebuilds the production NMR objective (same solver, projection, mask and weights),
    checks that it reproduces Powell's reported objective, then runs bounded
    Nelder-Mead from Powell's point.  A lower objective at a different point flags a
    premature (not locally optimal) Powell stop.  It never replaces the estimate.
    """
    from scipy import optimize

    from hmfit_core.nmr_assignment import build_stoichiometry_map
    from hmfit_core.processors.nmr_processor import project_coeffs_block_onp_frac
    from hmfit_core.solvers import NewtonRaphson

    totals, _ = _clean_data(cell["design"])
    names = [f"s{i + 1}" for i in range(data.shape[1])]
    model = DESIGNS[cell["design"]]["model"]
    # same explicit map as the fit (fit_config: every signal on H), observed species only
    stoich = np.delete(build_stoichiometry_map(model, ["H", "G"], names, ["H"] * len(names)), [1], axis=0)
    d_cols = np.where(np.isfinite(totals).all(axis=1)[:, None], 1.0, np.nan) * np.ones((1, data.shape[1]))
    mask = np.isfinite(data) & np.isfinite(d_cols)
    solver = NewtonRaphson(totals, np.asarray(model, float).T, nas=[1], model_sett="Free")
    w = np.asarray(weights, float)[None, :]

    def f(theta):
        try:
            c = solver.concentraciones(np.asarray(theta, float))[0]
            cal = project_coeffs_block_onp_frac(data, c, d_cols, mask, stoichiometry=stoich, rcond=1e-10, ridge=1e-8)
            valid = mask & np.isfinite(cal)
            val = np.sqrt(np.mean(((data - cal) ** 2 * np.broadcast_to(w, data.shape))[valid]))
            return float(val) if np.isfinite(val) else 1e9
        except Exception:
            return 1e9

    f0 = f(est)
    if objective is None or not np.isclose(f0, objective, rtol=1e-9, atol=0):
        return {"reference": "objective_mismatch", "f_powell_rebuilt": f0, "f_powell_reported": objective}
    nm = _quiet(optimize.minimize, f, np.asarray(est, float), method="Nelder-Mead",
                bounds=[tuple(cell["bounds"])] * len(est),
                options={"xatol": 1e-7, "fatol": 1e-14, "maxfev": 2000})
    gap = (f0 - nm.fun) / nm.fun if nm.fun > 0 else 0.0
    step = float(np.max(np.abs(nm.x - np.asarray(est, float))))
    return {"reference": "nelder_mead_polish", "ref_est": nm.x.tolist(), "ref_objective": float(nm.fun),
            "relative_objective_gap": float(gap), "max_abs_step": step, "ref_nfev": int(nm.nfev),
            "premature_stop": bool(gap > 1e-6 and step > 1e-3)}


def analytic_fit(cell, data, mode):
    """Production fit + analytic Student-t interval (method A or B)."""
    from hmfit_core.api import run_nmr_fit
    from hmfit_core.utils.errors import t_quantile

    _CAPTURED.pop("last", None)
    t0 = time.perf_counter()
    try:
        fit = _quiet(run_nmr_fit, fit_config(cell, mode), progress_cb=lambda _: None, data_frames=_frames(cell, data))
    except Exception as exc:  # recorded, never dropped
        return {"fit_ok": False, "error": f"{type(exc).__name__}: {exc}"[:300], "seconds": time.perf_counter() - t0}, None
    rec: dict[str, Any] = {"seconds": time.perf_counter() - t0, "nfev": fit.get("objective_evaluations")}
    rec.update(_status(fit.get("irls_diagnostics") or {}))
    if not fit.get("success"):
        rec.update(fit_ok=False, error=str(fit.get("error"))[:300])
        return rec, None
    ed = fit["export_data"]
    est = np.asarray(ed["k"], float)
    se = np.asarray([np.nan if v is None else v for v in ed["SE_log10K"]], float)
    cap = _CAPTURED.get("last") or {}
    q = t_quantile(cap.get("dof"), 1 - ALPHA / 2)
    rec.update(fit_ok=bool(rec["all_optimizer_cycles_success"]), est=est.tolist(), se=se.tolist(),
               lo=(est - q * se).tolist(), hi=(est + q * se).tolist(), dof=cap.get("dof"),
               n_linear=cap.get("n_linear"), t_quantile=q, at_bound=list(ed.get("active_bound_mask") or []),
               weights_used=list(ed.get("weights_used_for_fit") or []))
    records = (fit.get("irls_diagnostics") or {}).get("optimizer_start_records") or []
    last = [r for r in records if r.get("cycle") == rec["cycles"]]
    rec["local_check"] = local_reference(cell, data, est, rec["weights_used"],
                                         last[-1].get("objective") if last else None)
    return rec, fit


def order_stat_interval(samples: np.ndarray, alpha: float = ALPHA):
    """Percentile interval from order statistics: ranks floor((n+1)a/2) and n+1-that."""
    n = samples.shape[0]
    rank = max(1, int(math.floor((n + 1) * alpha / 2)))
    s = np.sort(samples, axis=0)
    return s[rank - 1], s[n - rank]


def full_refit(cell, data, fit, B, seed, block):
    """Method C: production IRLS refit of every wild replica."""
    from hmfit_core.utils.errors import bootstrap_full_refit, make_wild_data_star_fn
    from validation.nmr_irls_full_refit import IRLSRefitter

    ed = fit["export_data"]
    fitted = np.asarray(ed["Calculated_Chemical_Shifts"], float)
    mask = np.isfinite(data) & np.isfinite(fitted)
    n_free = int(np.count_nonzero(~np.asarray(ed["fixed_mask"], bool)))
    n_linear = int((_CAPTURED.get("irls_outer") or {}).get("n_linear") or 0)
    maker = make_wild_data_star_fn(fitted, data, point_axis=0, block=block, n_params_total=n_free + n_linear,
                                   mask=mask, kind_default="rademacher")
    refitter = IRLSRefitter(fit_config(cell, "irls"), _frames(cell, data))
    stats = {"cycles": [], "stop": {}, "weights_stable": 0, "bound_proximity": 0, "nfev": 0, "failed_starts": 0}

    def call(replica, theta0, max_iter=30, tol=1e-8):
        try:
            out = _quiet(refitter.refit, replica)
        except Exception as exc:
            return theta0, False, {"failure_reason": "exception", "error": f"{type(exc).__name__}: {exc}"[:200]}
        diag = out.get("irls_diagnostics") or (out.get("fit") or {}).get("irls_diagnostics") or {}
        s = _status(diag)
        stats["failed_starts"] += s["failed_start_records"]
        if not out["ok"]:
            return theta0, False, {"failure_reason": out.get("failure_reason")}
        e = out["fit"]["export_data"]
        stats["cycles"].append(s["cycles"])
        stats["stop"][s["stop_reason"]] = stats["stop"].get(s["stop_reason"], 0) + 1
        stats["weights_stable"] += int(s["stop_reason"] == "weights_stable")
        stats["bound_proximity"] += int(any(e.get("active_bound_mask") or []))
        stats["nfev"] += int(out["fit"].get("objective_evaluations") or 0)
        return np.asarray(e["k"], float), True, {}

    t0 = time.perf_counter()
    boot = bootstrap_full_refit(ed["k"], maker, call, B, seed=seed, wild="rademacher", fail_policy="skip")
    samples = np.asarray(boot["samples"], float)
    rec = {"B": int(B), "n_success": int(boot["n_success"]), "n_fail": int(boot["n_fail"]),
           "failure_reasons": boot.get("failure_reasons") or {}, "seconds": time.perf_counter() - t0,
           "hc1_params": n_free + n_linear, "cycles_hist": np.bincount(stats["cycles"], minlength=6).tolist() if stats["cycles"] else [],
           "stop_reasons": stats["stop"], "weights_stable": stats["weights_stable"],
           "bound_proximity": stats["bound_proximity"], "nfev_total": stats["nfev"], "failed_starts": stats["failed_starts"],
           "samples": np.round(samples, 8).tolist()}
    if samples.shape[0]:
        lo, hi = order_stat_interval(samples)
        rec.update(lo=lo.tolist(), hi=hi.tolist(), se=np.std(samples, axis=0, ddof=1).tolist() if samples.shape[0] > 1 else None)
    return rec


def seed_for(cell_id: str, rep: int) -> np.random.SeedSequence:
    return np.random.SeedSequence([BASE_SEED, zlib.crc32(cell_id.encode()), int(rep)])


def run_replicate(cell: dict[str, Any], rep: int) -> dict[str, Any]:
    _install_hooks()
    ss = seed_for(cell.get("seed_id", cell["id"]), rep)
    data_ss, el_ss, row_ss = ss.spawn(3)
    data = simulate(cell, np.random.default_rng(data_ss))
    row: dict[str, Any] = {"cell": cell["id"], "rep": int(rep), "contract": CONTRACT, "cell_config": cell,
                           "truth": DESIGNS[cell["design"]]["log_beta"],
                           "data_sha256": hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest(),
                           "threads": {"threadpool": _threads(), "env": {v: os.environ.get(v) for v in
                                       ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}},
                           "methods": {}}
    t0 = time.perf_counter()
    if "unit" in cell["methods"]:
        row["methods"]["unit"], _ = analytic_fit(cell, data, "unit")
    rec, fit = analytic_fit(cell, data, "irls")
    _CAPTURED["irls_outer"] = _CAPTURED.get("last")
    row["methods"]["irls"] = rec
    for key, block, child in (("fr_el", "element", el_ss), ("fr_row", "row", row_ss)):
        if key not in cell["methods"]:
            continue
        if fit is None or not rec.get("fit_ok"):
            row["methods"][key] = {"unavailable": "outer_irls_fit_failed"}
            continue
        seed = int(child.generate_state(1)[0] % (2**31 - 1))
        try:
            row["methods"][key] = dict(full_refit(cell, data, fit, int(cell["B"]), seed, block), seed=seed)
        except Exception as exc:
            row["methods"][key] = {"error": f"{type(exc).__name__}: {exc}"[:300], "seed": seed}
    row["seconds"] = time.perf_counter() - t0
    return row


def _threads():
    try:
        from threadpoolctl import threadpool_info

        return sorted({(i.get("internal_api"), i.get("num_threads")) for i in threadpool_info()})
    except Exception:  # pragma: no cover - optional diagnostic
        return None


def _worker(args):
    cell, rep = args
    try:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            return cell["id"], run_replicate(cell, rep)
    except ImportError:  # pragma: no cover
        return cell["id"], run_replicate(cell, rep)


# ------------------------------------------------------------------------ runner
def _read_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # torn last line: recomputed on resumption
    return rows


def run(cells: list[dict[str, Any]], out: Path, *, workers: int = 1, n_rep: int | None = None,
        progress: bool = True) -> None:
    """Append one JSON row per realization; resumption skips completed realizations.

    The manifest pins provenance (commit, diff hash, versions, threads) and the cell
    contracts; a mismatch or a provenance change during execution is a hard error, so a
    campaign must run from a frozen source tree (e.g. a dedicated git worktree).
    """
    provenance = _provenance()
    contracts = {c["id"]: c for c in cells}
    if len(contracts) != len(cells):
        raise ValueError("duplicate cell identifiers")
    manifest = out / "manifest.jsonl"
    prior = {}
    for entry in _read_rows(manifest):
        if entry.get("contract") != CONTRACT or entry.get("provenance") != provenance:
            raise ValueError("Campaign provenance incompatible; use a new output directory or the frozen tree.")
        for cid, c in entry.get("cells", {}).items():
            if prior.setdefault(cid, c) != c:
                raise ValueError(f"Inconsistent manifest for {cid}.")
    if not manifest.exists() and out.exists() and any(p.name != "manifest.jsonl" for p in out.glob("*.jsonl")):
        raise ValueError("Existing results without manifest.")
    for cid, c in contracts.items():
        if cid in prior and prior[cid] != c:
            raise ValueError(f"Cell contract changed for {cid}.")
        for r in _read_rows(out / f"{cid}.jsonl"):
            if r.get("cell") != cid or r.get("cell_config") != c or r.get("contract") != CONTRACT:
                raise ValueError(f"Existing rows of {cid} do not match the contract.")
    out.mkdir(parents=True, exist_ok=True)
    with manifest.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "contract": CONTRACT,
                             "provenance": provenance, "cells": contracts, "workers": workers,
                             "n_rep": n_rep}) + "\n")
    done = {c["id"]: _done_reps(out / f"{c['id']}.jsonl") for c in cells}
    target = max(int(n_rep if n_rep is not None else c["N"]) for c in cells)
    tasks = [(c, r) for r in range(target) for c in cells
             if r < int(n_rep if n_rep is not None else c["N"]) and r not in done[c["id"]]]
    if progress:
        print(f"{len(tasks)} realizations to run in {len(cells)} cells with {workers} workers", flush=True)
    t0 = time.time()
    handles: dict[str, Any] = {}
    pool = None
    try:
        if workers <= 1:
            iterator = (_worker(t) for t in tasks)
        else:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor, as_completed

            pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))
            iterator = (f.result() for f in as_completed([pool.submit(_worker, t) for t in tasks]))
        for i, (cid, row) in enumerate(iterator, 1):
            if _provenance() != provenance:
                raise ValueError("Campaign provenance changed during execution; realization not written.")
            fh = handles.get(cid)
            if fh is None:
                path = out / f"{cid}.jsonl"
                torn = path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n")
                fh = handles[cid] = path.open("a", encoding="utf-8")
                if torn:  # isolate a torn line left by an interruption
                    fh.write("\n")
            fh.write(json.dumps(row, allow_nan=True) + "\n")
            fh.flush()
            if progress and (i % 10 == 0 or i == len(tasks)):
                print(f"  {i}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)
    finally:
        for fh in handles.values():
            fh.close()
        if pool is not None:
            pool.shutdown(cancel_futures=True)


# ------------------------------------------------------------------------ summary
AVAIL_MAX_FAIL = 0.05  # a bootstrap interval with >5% failed replicas is unavailable


def _interval(row, method, j):
    """(lo, hi, se, status) for parameter j; status in ok/fit_failed/at_bound/boot_failed/unavailable."""
    irls = row["methods"].get("irls") or {}
    rec = row["methods"].get(method) or {}
    if method in ("unit", "irls"):
        if not rec.get("fit_ok"):
            return None, None, None, "fit_failed"
        if (rec.get("at_bound") or [False] * (j + 1))[j]:
            return None, None, None, "at_bound"
        lo, hi, se = rec["lo"][j], rec["hi"][j], rec["se"][j]
        if not all(np.isfinite([lo, hi, se])):
            return None, None, None, "unavailable"
        return lo, hi, se, "ok"
    if not irls.get("fit_ok"):
        return None, None, None, "fit_failed"
    if (irls.get("at_bound") or [False] * (j + 1))[j]:
        return None, None, None, "at_bound"
    if "lo" not in rec or rec.get("n_fail", 0) > AVAIL_MAX_FAIL * rec.get("B", 1):
        return None, None, None, "boot_failed"
    return rec["lo"][j], rec["hi"][j], (rec.get("se") or [np.nan] * (j + 1))[j], "ok"


def summarize_cell(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cell = rows[0]["cell_config"]
    truth = np.asarray(rows[0]["truth"], float)
    out = []
    for method in cell["methods"]:
        est_key = "unit" if method == "unit" else "irls"
        for j, t in enumerate(truth):
            n = len(rows)
            status = {}
            covered = cond_n = 0
            lo_l, hi_l, se_l, miss_l, miss_r = [], [], [], 0, 0
            for r in rows:
                lo, hi, se, st = _interval(r, method, j)
                status[st] = status.get(st, 0) + 1
                if st != "ok":
                    continue
                cond_n += 1
                covered += int(lo <= t <= hi)
                miss_l += int(t < lo)
                miss_r += int(t > hi)
                lo_l.append(lo); hi_l.append(hi); se_l.append(se)
            est = np.asarray([r["methods"][est_key]["est"][j] for r in rows
                              if (r["methods"].get(est_key) or {}).get("fit_ok")], float)
            fit_ok = est.size
            boot = [r["methods"].get(method) or {} for r in rows] if method.startswith("fr_") else []
            att = sum(b.get("B", 0) for b in boot if "B" in b)
            fail = sum(b.get("n_fail", 0) for b in boot if "B" in b)
            secs = [b["seconds"] for b in boot if "seconds" in b] or \
                   [r["methods"][est_key]["seconds"] for r in rows if "seconds" in (r["methods"].get(est_key) or {})]
            u_lo, u_hi = wilson(covered, n)
            c_lo, c_hi = wilson(covered, cond_n)
            sd = float(np.std(est, ddof=1)) if fit_ok > 1 else math.nan
            se_a = np.asarray(se_l, float)
            out.append({
                "cell": cell["id"], "role": cell["role"], "method": method, "param": j, "truth": float(t),
                "n_attempted": n, "fit_ok": int(fit_ok), "interval_status": status,
                "bias": float(est.mean() - t) if fit_ok else math.nan,
                "rmse": float(np.sqrt(np.mean((est - t) ** 2))) if fit_ok else math.nan,
                "sd_empirical": sd,
                "se_mean": float(np.nanmean(se_a)) if se_a.size and np.isfinite(se_a).any() else math.nan,
                "se_over_sd": float(np.nanmean(se_a) / sd) if se_a.size and sd > 0 and np.isfinite(se_a).any() else math.nan,
                "coverage_unconditional": covered / n if n else math.nan, "wilson_unconditional": [u_lo, u_hi],
                "coverage_conditional": covered / cond_n if cond_n else math.nan, "wilson_conditional": [c_lo, c_hi],
                "n_interval": cond_n, "unavailable_fraction": 1 - cond_n / n if n else math.nan,
                "miss_left": miss_l, "miss_right": miss_r,
                "width_median": float(np.median(np.asarray(hi_l) - np.asarray(lo_l))) if lo_l else math.nan,
                "at_bound": status.get("at_bound", 0),
                "replicas_attempted": att, "replicas_failed": fail,
                "seconds_mean": float(np.mean(secs)) if secs else math.nan,
                "seconds_median": float(np.median(secs)) if secs else math.nan,
                "verdict": verdict(covered, n, cond_n),
            })
    return out


def verdict(covered: int, n: int, n_interval: int) -> str:
    """Preregistered rule (unconditional coverage; failures and unavailable intervals miss)."""
    if n == 0:
        return "no_data"
    lo, hi = wilson(covered, n)
    point = covered / n
    if 1 - n_interval / n > 0.05:
        return "fail_availability"
    if hi < 1 - ALPHA:
        return "fail_undercoverage"
    if point < 0.92:
        return "fail_practical_undercoverage"
    if point > 0.99:
        return "pass_conservative_wide"
    return "pass"


def summarize(out: Path) -> list[dict[str, Any]]:
    rows_all = []
    for path in sorted(out.glob("*.jsonl")):
        if path.name == "manifest.jsonl":
            continue
        rows = _read_rows(path)
        if rows:
            rows_all += summarize_cell(rows)
    return rows_all


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m validation.irls_refit_campaign")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--grid", default="primary", choices=["primary", "smoke"])
    r.add_argument("--select", default=None)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--n-rep", type=int, default=None)
    s = sub.add_parser("summarize")
    s.add_argument("out")
    s.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(var, "1")
        cells = grid() if a.grid == "primary" else smoke_grid()
        if a.select:
            cells = [c for c in cells if re.search(a.select, c["id"])]
        run(cells, Path(a.out), workers=a.workers, n_rep=a.n_rep)
    else:
        rows = summarize(Path(a.out))
        text = json.dumps(rows, indent=1)
        if a.json:
            Path(a.json).write_text(text, encoding="utf-8")
        for x in rows:
            print(f"{x['cell']:12s} {x['method']:6s} p{x['param']} n={x['n_attempted']:3d} "
                  f"cov={x['coverage_unconditional']:.3f} [{x['wilson_unconditional'][0]:.3f},{x['wilson_unconditional'][1]:.3f}] "
                  f"cond={x['coverage_conditional']:.3f} unavail={x['unavailable_fraction']:.3f} "
                  f"bias={x['bias']:+.4f} sd={x['sd_empirical']:.4f} se/sd={x['se_over_sd']:.2f} {x['verdict']}")


if __name__ == "__main__":
    main()
