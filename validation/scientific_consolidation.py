# SPDX-License-Identifier: GPL-3.0-or-later
"""Scientific consolidation campaigns (pre-merge validation of the analytic VarPro / TRF work).

    python -m validation.scientific_consolidation <phase> [--workers N]

Phases: optcal, optconf (local-optimality tolerance, calibration / confirmation),
c15profiles, c15design (practical identifiability of C15), c20 (heteroscedastic
uncertainty), bootfail (bootstrap refit failures).

Every row carries the run id of its phase: sha256 of the git SHA, the hashes of the
source files that compute results, the phase configuration and the seed base. A
phase directory whose manifest has another run id is never appended to (the run
stops with an error), so rows of incompatible code, configuration or seeds cannot
mix. Results go to $HMFIT_CONSOLIDATION_OUT (default
validation/results/scientific_consolidation); the definitive run writes outside the
source tree.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from validation import analytical_varpro as V  # noqa: E402
from validation import solver_optimizer_audit as A  # noqa: E402

OUT = Path(os.environ.get("HMFIT_CONSOLIDATION_OUT", ROOT / "validation" / "results" / "scientific_consolidation"))
RAW = OUT / "raw"
SEED_BASE = 7_232_616            # reserved for the consolidation (previous: 7_212_614, 7_222_615)
SEED_POLICY = "SeedSequence([SEED_BASE, phase word, set word, regime index, data set index, ...])"
SOURCE_FILES = (
    "hmfit_core/optimization/validation.py", "hmfit_core/optimization/local.py",
    "hmfit_core/optimization/search.py", "hmfit_core/optimization/spectroscopy.py",
    "hmfit_core/optimization/nmr.py", "hmfit_core/optimization/varpro.py",
    "hmfit_core/optimization/sensitivities.py", "hmfit_core/processors/spectroscopy_processor.py",
    "hmfit_core/processors/nmr_processor.py", "hmfit_core/utils/errors.py", "hmfit_core/solvers/nr_conc.py",
    "validation/scientific_consolidation.py", "validation/analytical_varpro.py",
    "validation/solver_optimizer_audit.py",
)


def rng_of(*parts):
    return np.random.default_rng(np.random.SeedSequence([SEED_BASE, *[int(p) for p in parts]]))


# ---------------------------------------------------------------------------
# provenance, manifests, resumable campaigns
# ---------------------------------------------------------------------------
def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def source_hashes():
    out = {}
    for rel in SOURCE_FILES:
        p = ROOT / rel
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    return out


def provenance():
    import numpy
    import scipy
    dirty = _git("status", "--porcelain")
    try:
        cfg = numpy.show_config(mode="dicts")
        blas = {k: cfg["Build Dependencies"][k].get("name") for k in ("blas", "lapack")}
    except Exception:
        blas = None
    return {"git_sha": _git("rev-parse", "HEAD"), "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "git_dirty": [] if not dirty else dirty.splitlines(), "source_sha256": source_hashes(),
            "python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__,
            "blas_lapack": blas, "platform": platform.platform(), "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
            "seed_base": SEED_BASE, "seed_policy": SEED_POLICY, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                    time.gmtime())}


def run_id(phase, config):
    prov = provenance()
    blob = json.dumps({"git_sha": prov["git_sha"], "dirty": prov["git_dirty"], "sources": prov["source_sha256"],
                       "phase": phase, "config": config, "seed_base": SEED_BASE}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


TASK_FUNCS = {}
PHASES = {}


def task(fn):
    TASK_FUNCS[fn.__name__] = fn
    return fn


def phase(name, config):
    def deco(fn):
        PHASES[name] = (fn, config)
        return fn
    return deco


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else repr(v)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _raw_lines(name):
    lines = []
    gz = RAW / f"{name}.jsonl.gz"
    if gz.exists():
        lines += gzip.decompress(gz.read_bytes()).decode().splitlines()
    plain = RAW / f"{name}.jsonl"
    if plain.exists():
        lines += plain.read_text().splitlines()
    return [ln for ln in lines if ln.strip()]


def manifest(name):
    p = RAW / f"{name}.manifest.json"
    return json.loads(p.read_text()) if p.exists() else None


def load(name):
    man = manifest(name)
    rid = man["run_id"] if man else None
    rows = {}
    for ln in _raw_lines(name):
        r = json.loads(ln)
        if rid is not None and r.get("run_id") != rid:
            raise RuntimeError(f"{name}: row {r.get('key')} belongs to run {r.get('run_id')}, manifest {rid}")
        rows[r["key"]] = r
    return list(rows.values())


def _dispatch(t):
    warnings.simplefilter("ignore")
    t0 = time.perf_counter()
    try:
        row = TASK_FUNCS[t["fn"]](t)
    except Exception as exc:
        import traceback
        row = dict(task_error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-3000:])
    row["key"] = t["key"]
    row["task"] = {k: v for k, v in t.items() if k not in ("key", "run_id")}
    row["run_id"] = t["run_id"]
    row["task_seconds"] = time.perf_counter() - t0
    return row


def run_campaign(name, tasks, workers, config, command):
    RAW.mkdir(parents=True, exist_ok=True)
    rid = run_id(name, config)
    man = manifest(name)
    if man is not None and man["run_id"] != rid:
        raise RuntimeError(f"{name}: existing checkpoint belongs to run {man['run_id']} (git "
                           f"{man['provenance']['git_sha']}); this run is {rid}. Move {RAW} aside to start anew.")
    if man is None:
        man = {"phase": name, "run_id": rid, "config": config, "provenance": provenance(), "n_tasks": len(tasks),
               "commands": [], "sessions": []}
    session = {"command": command, "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "workers": workers}
    man["commands"].append(command)
    path = RAW / f"{name}.jsonl"
    done = {json.loads(ln)["key"] for ln in _raw_lines(name)}
    todo = [dict(t, run_id=rid) for t in tasks if t["key"] not in done]
    print(f"[{name}] run {rid}: {len(tasks)} tasks, {len(done)} done, {len(todo)} to run", flush=True)
    t0 = time.time()
    (RAW / f"{name}.manifest.json").write_text(json.dumps(_clean(man), indent=1) + "\n")
    todo.sort(key=lambda t: -t.get("weight", 1.0))
    n_err = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex, path.open("a") as fh:
        futs = {ex.submit(_dispatch, t): t for t in todo}
        for n, f in enumerate(as_completed(futs), 1):
            t = futs[f]
            try:
                row = f.result()
            except Exception as exc:
                row = {"key": t["key"], "task": t, "run_id": rid, "task_error": f"pool: {type(exc).__name__}: {exc}"}
            n_err += "task_error" in row
            fh.write(json.dumps(_clean(row)) + "\n")
            fh.flush()
            if n % max(1, len(todo) // 20) == 0:
                print(f"[{name}] {n}/{len(todo)} ({time.time() - t0:.0f} s, {n_err} task errors)", flush=True)
    session.update(end_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), seconds=time.time() - t0,
                   tasks_run=len(todo), task_errors=n_err)
    man["sessions"].append(session)
    man["source_sha256_at_end"] = source_hashes()
    if man["source_sha256_at_end"] != man["provenance"]["source_sha256"]:
        man["source_changed_during_run"] = True
    (RAW / f"{name}.manifest.json").write_text(json.dumps(_clean(man), indent=1) + "\n")
    return man


# ---------------------------------------------------------------------------
# data sets
# ---------------------------------------------------------------------------
def scenario_data(name, noise, rng, *, design=None, wl=None, hetero=None):
    """A confirmatory scenario (validation/analytical_varpro.py) with new noise draws.
    design: override of the titration design (points x components); wl: channels."""
    mname, lb, dname, variant, param, rule, fixed = V.CONFIRM_SCENARIOS[name]
    model = V.CONFIRM_MODELS[mname]
    T = V._conf_design(dname) if design is None else np.asarray(design, float)
    C, ok = A.indep_speciation(model["M"], A.species_logbeta(model, lb), T)
    if not ok:
        raise RuntimeError(f"independent speciation failed for {name}")
    keep = [j for j in range(C.shape[1]) if j not in model["nas"]]
    if wl is None:
        E = V._conf_eps(model, variant)
    else:
        rows = []
        for j, sp_name in enumerate(model["species"]):
            if j in model["nas"]:
                continue
            c, a, w = V.CONFIRM_BANDS[sp_name]
            rows.append(A._gauss(c, a, w, wl=np.asarray(wl, float)))
        E = np.vstack(rows)
    signal = C[:, keep] @ E
    sig = 0.0 if noise == "none" else A.NOISE[noise] if isinstance(noise, str) else float(noise)
    hetero = name.startswith("C20") if hetero is None else hetero
    scale = (sig + 0.01 * np.abs(signal)) if (hetero and sig > 0) else np.full_like(signal, sig)
    y = signal + rng.normal(size=signal.shape) * scale
    return dict(scenario=name, model=model, c_tot=T, C_true=C, E_true=E, y=y, signal=signal, sigma=float(sig),
                sigma_matrix=scale, log_beta=np.asarray(lb, float), absorbing=keep, parameterization=param,
                box=V.conf_box(model, rule, param), fixed=fixed)


def spectro_case(data, **est):
    """Production residual model + estimator dof."""
    m = V.prod_model(data, model_settings=data["parameterization"], **est)
    theta_true = V._theta_from_logbeta(data, data["log_beta"])
    fixed = np.zeros(theta_true.size, bool) if data["fixed"] is None else np.asarray(data["fixed"], bool)
    n_obs = int(np.isfinite(data["y"]).sum())
    dof = n_obs - len(data["absorbing"]) * data["y"].shape[1] - int((~fixed).sum())
    from hmfit_core.optimization.search import guided_parameters
    lo, hi = V.box_arrays(data["box"])
    guided = np.clip(guided_parameters(data["model"]["M"], data["c_tot"], model_settings=data["parameterization"],
                                       n_params=theta_true.size), lo, hi)
    guided[fixed] = theta_true[fixed]
    return dict(model=m, box=list(data["box"]), fixed=fixed, dof=dof, theta_true=theta_true, guided=guided)


def nmr_case(rng, sigma=2e-3):
    """1:2 host-guest NMR titration, three host signals with unequal fixed (IRLS-like) weights."""
    from hmfit_core.optimization.nmr import NMRResidualModel
    from hmfit_core.optimization.search import guided_parameters
    from hmfit_core.processors import spectroscopy_processor as sp
    model = V.CONFIRM_MODELS["M2"]
    lb = np.array([4.3, 7.3])
    T = V._conf_design("HG")
    solver = sp._build_equilibrium_solver("Newton-Raphson", T, model["M"], [], "Free")
    C_abs = np.asarray(solver.concentraciones(lb)[0], float)
    Htot = T[:, 0]
    keep = Htot > 0
    T, C_abs, Htot = T[keep], C_abs[keep], Htot[keep]
    solver = sp._build_equilibrium_solver("Newton-Raphson", T, model["M"], [], "Free")
    n_cols = C_abs.shape[1]
    delta = np.zeros((n_cols, 3))
    delta[0] = [7.0, 8.0, 6.5]            # free host
    delta[2] = [7.6, 7.4, 6.9]            # HG
    delta[3] = [8.1, 7.0, 7.3]            # HG2
    w = np.array([1.0, 0.25, 4.0])
    dq = (C_abs / Htot[:, None]) @ delta + rng.normal(size=(Htot.size, 3)) * (sigma / np.sqrt(w))[None, :]
    D = np.repeat(Htot[:, None], 3, axis=1)
    mask = np.ones_like(dq, bool)
    m = NMRResidualModel(solver=solver, dq=dq, d_cols=D, mask=mask, weights_per_signal=w)
    box = [(-1.0, 9.0), (-1.0, 18.0)]
    lo, hi = V.box_arrays(box)
    guided = np.clip(guided_parameters(model["M"], T), lo, hi)
    dof = int(mask.sum()) - 3 * n_cols - 2
    return dict(model=m, box=box, fixed=np.zeros(2, bool), dof=dof, theta_true=lb, guided=guided)


def _negative_component(data):
    """Make the last absorbing species' true spectrum negative (-0.3 x its band)."""
    d = dict(data)
    last = d["absorbing"][-1]
    d["y"] = d["y"] - 1.3 * np.outer(d["C_true"][:, last], d["E_true"][-1])
    return d


OPT_REGIMES = ("R01 OLS", "R02 fixed constant", "R03 active bounds", "R04 weakly identifiable",
               "R05 wavelength weights", "R06 heteroscedastic OLS", "R07 heteroscedastic WLS",
               "R08 soft penalty", "R09 NNLS", "R10 noise-free", "R11 low dof", "R12 NMR IRLS weights")
R01_SCEN = ("C01 1:1", "C02 1:2", "C03 2:1", "C04 HG+HG2+H2G", "C05 self-association",
            "C06 competition (non-absorbing)", "C07 M7a", "C08 M7b (protonation, zero totals)", "C09 five constants",
            "C10 1:2 overlapped spectra", "C11 1:2 correlated spectra", "C13 1:2 Step by step",
            "C14 1:2 Non-cooperative", "C16 dilute scale", "C17 strong binding", "C18 weak binding, concentrated")


def opt_case(regime, set_word, i):
    ri = OPT_REGIMES.index(regime)
    rng = rng_of(1, set_word, ri, i)
    noise = ("low", "moderate")[i % 2]
    if regime == "R01 OLS":
        d = scenario_data(R01_SCEN[i % len(R01_SCEN)], noise, rng)
        return spectro_case(d), d["scenario"]
    if regime == "R02 fixed constant":
        d = scenario_data("C12 M4 with H2G fixed", noise, rng)
        return spectro_case(d), d["scenario"]
    if regime == "R03 active bounds":
        if i % 2 == 0:
            d = scenario_data("C19 M4 physical bounds", noise, rng)
        else:
            d = scenario_data("C04 HG+HG2+H2G", noise, rng)
            d["box"] = [(-1.0, 9.0), (-1.0, 7.2 - 0.5), (-1.0, 18.0)]      # HG2 bound 0.5 below the truth
        return spectro_case(d), d["scenario"]
    if regime == "R04 weakly identifiable":
        d = scenario_data("C15 weakly identifiable M4", noise, rng)
        return spectro_case(d), d["scenario"]
    if regime == "R05 wavelength weights":
        d = scenario_data("C02 1:2", noise, rng)
        return spectro_case(d, weights_row=rng.uniform(0.5, 2.0, (1, d["y"].shape[1]))), d["scenario"]
    if regime == "R06 heteroscedastic OLS":
        d = scenario_data("C20 1:2 heteroscedastic", noise, rng)
        return spectro_case(d), d["scenario"]
    if regime == "R07 heteroscedastic WLS":
        d = scenario_data("C20 1:2 heteroscedastic", noise, rng)
        return spectro_case(d, weights_row=1.0 / d["sigma_matrix"]), d["scenario"]
    if regime == "R08 soft penalty":
        d = _negative_component(scenario_data("C02 1:2", noise, rng))
        return spectro_case(d, eps_mu=1e-2, weight_regularization_mode="absolute"), d["scenario"] + " (negative)"
    if regime == "R09 NNLS":
        d = _negative_component(scenario_data("C02 1:2", noise, rng))
        return spectro_case(d, eps_solver_mode="nnls_hard"), d["scenario"] + " (negative)"
    if regime == "R10 noise-free":
        name = ("C02 1:2", "C04 HG+HG2+H2G", "C07 M7a", "C09 five constants")[i % 4]
        d = scenario_data(name, "none", rng)
        return spectro_case(d), d["scenario"]
    if regime == "R11 low dof":
        nw = 3 + i % 4                                                   # dof = nw - 2 in {1, 2, 3, 4}
        design = np.column_stack([np.full(5, 4e-4), np.linspace(0.0, 3.2e-3, 5)])
        d = scenario_data("C02 1:2", noise, rng, design=design, wl=np.linspace(280.0, 500.0, nw))
        return spectro_case(d), f"C02 1:2, {nw} channels"
    if regime == "R12 NMR IRLS weights":
        return nmr_case(rng, sigma=(2e-4, 2e-3)[i % 2]), "NMR 1:2, weights 1/0.25/4"
    raise ValueError(regime)


# ---------------------------------------------------------------------------
# Phase 2: local-optimality calibration
# ---------------------------------------------------------------------------
TRUNC_NFEV = (2, 3, 5, 8, 13, 21, None)
PERTURB = (1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0)
OPT_SETS = {"optcal": 1, "optconf": 2}
OPT_PER_REGIME = 60


def _stats(case, th):
    """GN chi^2 decrease (analytic J), RSS, residual norm relative to the data."""
    from hmfit_core.optimization.validation import _bounds_arrays, gauss_newton_dchi2
    m = case["model"]
    th = np.asarray(th, float)
    lo, hi = _bounds_arrays(case["box"], th.size)
    free = ~case["fixed"]
    r, J, info = m.residual_jacobian(th)
    rss = float(r @ r)
    from hmfit_core.optimization.validation import gauss_newton_dchi2_bounded
    ok = case["dof"] > 0
    return dict(theta=th.tolist(), rss=rss, rnorm_rel=float(np.sqrt(rss) / m.data_norm) if m.data_norm else None,
                gn=gauss_newton_dchi2(J, r, th, lo, hi, free, case["dof"]) if ok else None,
                gn_bounded=gauss_newton_dchi2_bounded(J, r, th, lo, hi, free, case["dof"]) if ok else None,
                at_bound=bool(np.any(free & ((th - lo <= 1e-8 * np.maximum(1, abs(lo)))
                                             | (hi - th <= 1e-8 * np.maximum(1, abs(hi)))))),
                jac=info.get("jacobian_source"))


EXACT_FIT_REL = 1e-9          # residual norm / data norm of an exact (noise-free) fit, solver precision included


FD_STEPS = (1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6)


def fd_jacobian_selected(m, x, free):
    """Independent Jacobian: 5-point central differences at several steps; for each column
    the step whose estimate agrees best with the next smaller step (the production residual
    can switch rank (rcond) at a scale where a single default step fails)."""
    x = np.asarray(x, float)
    r0 = np.asarray(m.residual(x), float)
    J = np.zeros((r0.size, x.size))
    for j in np.flatnonzero(free):
        ests = []
        for hr in FD_STEPS:
            h = hr * max(1.0, abs(x[j]))
            e = np.zeros_like(x)
            e[j] = h
            try:
                f = [np.asarray(m.residual(x + k * e), float) for k in (2, 1, -1, -2)]
            except Exception:
                ests.append(None)
                continue
            ests.append((-f[0] + 8 * f[1] - 8 * f[2] + f[3]) / (12 * h))
        best, best_d = None, np.inf
        for a, b in zip(ests[:-1], ests[1:]):
            if a is None or b is None:
                continue
            d = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300)
            if d < best_d:
                best, best_d = b, d
        if best is not None:
            J[:, j] = best
    return r0, J


def _ref_first_order(m, xl, lo, hi, free, dof):
    """First-order check (bounded Gauss-Newton subproblem) with the step-selected
    finite-difference Jacobian; columns below the FD resolution (1e-8 of the largest)
    carry no measurable effect and are left out."""
    from hmfit_core.optimization.validation import gauss_newton_dchi2_bounded
    r0, Jfd = fd_jacobian_selected(m, xl, free)
    cn = np.linalg.norm(Jfd, axis=0)
    resolvable = free & (cn > 1e-8 * max(cn[free].max(initial=0.0), 1e-300))
    gn = gauss_newton_dchi2_bounded(Jfd, r0, xl, lo, hi, resolvable, dof) if dof > 0 else None
    return r0, Jfd, resolvable, gn


def _ref_second_order(m, xl, r0, Jfd, lo, hi, cols, dof, exact):
    """+-h along the principal directions (h: predicted delta chi^2 = 0.01, or 1e-5 for an
    exact fit). Returns the most negative change (s^2 units) and the point achieving it."""
    rss0 = float(r0 @ r0)
    s2 = rss0 / dof if dof > 0 else 0.0
    worst, arg, n_dirs = 0.0, None, 0
    if not cols.size:
        return worst, arg, n_dirs
    _, sv, Vt = np.linalg.svd(Jfd[:, cols], full_matrices=False)
    for k in range(len(sv)):
        if sv[k] <= 0:
            continue
        step = 1e-5 if exact or s2 <= 0 else 0.1 * np.sqrt(s2) / sv[k]
        for sgn in (1.0, -1.0):
            xp = xl.copy()
            xp[cols] += sgn * step * Vt[k]
            if np.any(xp < lo) or np.any(xp > hi):
                continue
            try:
                rp = np.asarray(m.residual(xp), float)
            except Exception:
                continue
            n_dirs += 1
            d = float(rp @ rp) - rss0
            d = d / s2 if (s2 > 0 and not exact) else (0.0 if d >= 0 else -np.inf if d < -1e-3 * rss0 else 0.0)
            if d < worst:
                worst, arg = d, xp
    return worst, arg, n_dirs


def _refine(case, x, rounds=6):
    """Independent reference local minimum from x: alternating tight analytic and 3-point TRF,
    a Powell polish, and escape along any descent direction the second-order check finds;
    accepted when the FD first-order check (or an exact fit) and the second-order check pass."""
    from hmfit_core.optimization.local import trf_fit
    from hmfit_core.optimization.validation import _bounds_arrays, _interior_columns
    m, box, fixed, dof = case["model"], case["box"], case["fixed"], case["dof"]
    tight = dict(ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=2000)
    lo, hi = _bounds_arrays(box, len(x))
    free = ~fixed
    xl = np.clip(np.asarray(x, float), lo, hi)
    nfev, escapes, polished = 0, 0, 0
    info = {}
    for rnd in range(rounds):
        a = trf_fit(m, xl, box, fixed_mask=fixed, jac="analytic", **tight)
        b = trf_fit(m, a.x, box, fixed_mask=fixed, jac="analytic", x_scale="jac", **tight)
        c = trf_fit(m, b.x, box, fixed_mask=fixed, jac="3-point", **tight)
        nfev += a.nfev + b.nfev + c.nfev
        xl = np.asarray(min((a, b, c), key=lambda z: z.rms).x, float)
        r0, Jfd, resolvable, gn_fd = _ref_first_order(m, xl, lo, hi, free, dof)
        rss0 = float(r0 @ r0)
        exact = bool(m.data_norm and np.sqrt(rss0) <= EXACT_FIT_REL * m.data_norm)
        cols, _, _ = _interior_columns(Jfd, r0, xl, lo, hi, resolvable)
        worst, arg, n_dirs = _ref_second_order(m, xl, r0, Jfd, lo, hi, cols, dof, exact)
        first_ok = exact or (gn_fd is not None and gn_fd <= 1e-4)
        second_ok = worst >= -1e-4
        info = dict(theta_loc=xl.tolist(), rss_loc=rss0, gn_fd_loc=gn_fd, exact_fit_loc=exact,
                    rnorm_rel_loc=float(np.sqrt(rss0) / m.data_norm) if m.data_norm else None,
                    first_ok=bool(first_ok), second_ok=bool(second_ok), second_worst=worst, second_dirs=n_dirs,
                    unresolvable_columns=int((free & ~resolvable).sum()))
        if first_ok and second_ok:
            break
        if not second_ok and arg is not None:              # saddle or descent direction: follow it
            xl, escapes = arg, escapes + 1
            continue
        # first order not yet reached: derivative-free polish, then another round
        from scipy.optimize import minimize
        z0 = xl[free]

        def f(z):
            v = xl.copy()
            v[free] = z
            try:
                rr = np.asarray(m.residual(v), float)
                return float(rr @ rr)
            except Exception:
                return np.inf
        pr = minimize(f, z0, method="Powell", bounds=list(zip(lo[free], hi[free])),
                      options=dict(xtol=1e-12, ftol=1e-15, maxfev=4000))
        nfev += pr.nfev
        polished += 1
        if pr.fun < rss0:
            xl = xl.copy()
            xl[free] = pr.x
        elif rnd > 0:
            break
    info.update(nfev=int(nfev), rounds=rnd + 1, escapes=escapes, polishes=polished)
    return info


def _scipy_min(case, method, x0):
    from scipy.optimize import minimize
    m, fixed = case["model"], case["fixed"]
    x0 = np.asarray(x0, float)
    free = ~fixed
    lo, hi = V.box_arrays(case["box"])

    def f(z):
        v = x0.copy()
        v[free] = z
        try:
            return m.objective(v)
        except Exception:
            return 1e300
    res = minimize(f, x0[free], method=method, bounds=list(zip(lo[free], hi[free])))
    x = x0.copy()
    x[free] = res.x
    return x, bool(res.success)


@task
def t_opt(t):
    from scipy.stats import qmc

    from hmfit_core.optimization.local import trf_fit
    case, label = opt_case(t["regime"], OPT_SETS[t["set"]], t["i"])
    m, box, fixed = case["model"], case["box"], case["fixed"]
    lo, hi = V.box_arrays(box)
    rng = rng_of(1, OPT_SETS[t["set"]], OPT_REGIMES.index(t["regime"]), t["i"], 7)
    uniform = rng.uniform(lo, hi)
    uniform[fixed] = case["theta_true"][fixed]
    sob = qmc.Sobol(len(lo), scramble=True, seed=rng).random(8) * (hi - lo) + lo
    sob[:, fixed] = case["theta_true"][fixed]
    # reference search (distinct minima)
    minima = []
    for x0 in [case["guided"], uniform, *sob]:
        try:
            res = trf_fit(m, x0, box, fixed_mask=fixed)
        except Exception:
            continue
        minima.append((res.rms ** 2, np.asarray(res.x, float)))
    minima.sort(key=lambda z: z[0])
    distinct = []
    for rss, x in minima:
        if all(np.max(np.abs(x - y)) > 0.01 for _, y in distinct):
            distinct.append((rss, x))
    rss_best, th_best = distinct[0]
    points = []
    for start_name, x0 in (("guided", case["guided"]), ("uniform", uniform)):
        for nf in TRUNC_NFEV:
            try:
                res = trf_fit(m, x0, box, fixed_mask=fixed, max_nfev=nf)
                points.append(dict(kind=f"TRF nfev={nf or 'prod'}|{start_name}", x=res.x, production=nf is None,
                                   success=bool(res.success)))
            except Exception as exc:
                points.append(dict(kind=f"TRF nfev={nf or 'prod'}|{start_name}", error=str(exc)))
    for meth in ("Powell", "Nelder-Mead"):
        try:
            x, ok = _scipy_min(case, meth, case["guided"])
            points.append(dict(kind=f"{meth}|guided", x=x, production=True, success=ok))
        except Exception as exc:
            points.append(dict(kind=f"{meth}|guided", error=str(exc)))
    # perturbations of the best minimum in SE-scaled coordinates
    from hmfit_core.optimization.validation import _interior_columns
    r, J, _ = m.residual_jacobian(th_best)
    free = ~fixed
    cols, _, _ = _interior_columns(J, r, th_best, lo, hi, free)
    if cols.size and case["dof"] > 0:
        s2 = float(r @ r) / case["dof"]
        U, sv, Vt = np.linalg.svd(J[:, cols], full_matrices=False)
        sv = np.maximum(sv, sv[0] * 1e-12)
        for d_i in range(2):
            u = rng.normal(size=cols.size)
            u /= np.linalg.norm(u)
            for delta in PERTURB:
                # covariance s2 (J^T J)^-1 = Vt^T diag(s2/sv^2) Vt: an SE-scaled step of length delta
                step = Vt.T @ (np.sqrt(s2) / sv * (Vt @ u)) * delta / np.linalg.norm(Vt @ u)
                x = th_best.copy()
                x[cols] += step
                x = np.clip(x, lo, hi)
                points.append(dict(kind=f"perturb {delta:g}|dir{d_i}", x=x, production=False))
    elif cols.size:                                    # noise-free or dof <= 0: absolute perturbations
        for d_i in range(2):
            u = rng.normal(size=cols.size)
            u /= np.linalg.norm(u)
            for delta in PERTURB:
                x = th_best.copy()
                x[cols] += 1e-4 * delta * u
                points.append(dict(kind=f"perturb {delta:g}|dir{d_i}", x=np.clip(x, lo, hi), production=False))
    for k, (rss, x) in enumerate(distinct[1:6]):
        points.append(dict(kind=f"suboptimal minimum {k + 1}", x=x, production=False))
    out = []
    for p in points:
        if "error" in p:
            out.append(p)
            continue
        try:
            rec = dict(kind=p["kind"], production=p.get("production", False), success=p.get("success"))
            rec.update(_stats(case, p["x"]))
            rec.update(_refine(case, p["x"]))
            out.append(rec)
        except Exception as exc:
            out.append(dict(kind=p["kind"], error=f"{type(exc).__name__}: {exc}"))
    return dict(label=label, dof=case["dof"], theta_true=case["theta_true"], fixed=case["fixed"],
                data_norm=m.data_norm, best_rss=rss_best, best_theta=th_best,
                n_distinct_minima=len(distinct), distinct=[dict(rss=r_, theta=x_) for r_, x_ in distinct],
                points=out)


def _opt_tasks(set_name):
    return [dict(fn="t_opt", key=f"{set_name}/{reg}/{i}", set=set_name, regime=reg, i=i,
                 weight=5 if reg.startswith(("R04", "R10")) else 1)
            for reg in OPT_REGIMES for i in range(OPT_PER_REGIME)]


OPT_CONFIG = dict(regimes=OPT_REGIMES, per_regime=OPT_PER_REGIME, trunc_nfev=TRUNC_NFEV, perturb=PERTURB,
                  reference="TRF analytic tight, jac-scaled, 3-point; step-selected 5-point FD bounded GN <= 1e-4 "
                            "(or exact fit); 2nd order >= -1e-4 s2; escape along descent; Powell polish",
                  amendment="docs/LOCAL_OPTIMALITY_CALIBRATION.md section 1.6",
                  protocol="docs/LOCAL_OPTIMALITY_CALIBRATION.md section 1")
PHASES["optcal"] = (lambda: _opt_tasks("optcal"), OPT_CONFIG)
PHASES["optconf"] = (lambda: _opt_tasks("optconf"), OPT_CONFIG)


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=sorted(PHASES))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=None, help="run only the first N tasks (smoke test)")
    args = ap.parse_args(argv)
    make, config = PHASES[args.phase]
    tasks = make()
    if args.limit:
        tasks = tasks[:: max(1, len(tasks) // args.limit)][: args.limit]
    command = " ".join(["python -m validation.scientific_consolidation", *(argv or sys.argv[1:])])
    run_campaign(args.phase, tasks, args.workers, config, command)


if __name__ == "__main__":
    main()
