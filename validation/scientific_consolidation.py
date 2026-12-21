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
ORIGINAL_SEED_BASE = 7_232_616   # reserved for the consolidation (previous: 7_212_614, 7_222_615)
# an independent confirmation (docs/REPRODUCIBILITY_PROTOCOL.md) uses a new base, never reused
SEED_BASE = int(os.environ.get("HMFIT_CONSOLIDATION_SEED_BASE", ORIGINAL_SEED_BASE))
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
    # explicit map: the three signals belong to the host (row 0 of M = coefficient of H per
    # species); free G carries no host nucleus and gets no limiting shift
    S = np.repeat(np.asarray(model["M"], float)[0][:, None], 3, axis=1)
    m = NMRResidualModel(solver=solver, dq=dq, d_cols=D, mask=mask, weights_per_signal=w, stoichiometry=S)
    box = [(-1.0, 9.0), (-1.0, 18.0)]
    lo, hi = V.box_arrays(box)
    guided = np.clip(guided_parameters(model["M"], T), lo, hi)
    dof = int(mask.sum()) - 3 * int(np.count_nonzero(S[:, 0])) - 2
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
BALL_RADIUS = 0.1            # log10 units: the neighbourhood of a local minimum (amendment 2, section 1.7)


def _stored_points(set_name):
    out = {}
    with open(RAW / f"{set_name}.jsonl") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                out[row["key"]] = row
    return out


@task
def t_optball(t):
    """Amendment 2: local reference within the ball |theta - x|_inf <= BALL_RADIUS (inside the box)
    for the points whose first reference ended farther than BALL_RADIUS from the point."""
    src = t["set"]
    row = _stored_points(src)[f"{src}/{t['regime']}/{t['i']}"]
    case, _ = opt_case(t["regime"], OPT_SETS[src], t["i"])
    lo, hi = V.box_arrays(case["box"])
    out = []
    for k, p in enumerate(row["points"]):
        if "error" in p or "theta_loc" not in p:
            continue
        x = np.asarray(p["theta"], float)
        if np.max(np.abs(x - np.asarray(p["theta_loc"], float))) <= BALL_RADIUS:
            continue
        blo, bhi = np.maximum(lo, x - BALL_RADIUS), np.minimum(hi, x + BALL_RADIUS)
        bcase = dict(case, box=[(float(a), float(b)) for a, b in zip(blo, bhi)])
        try:
            ref = _refine(bcase, x)
        except Exception as exc:
            out.append(dict(index=k, kind=p["kind"], error=f"{type(exc).__name__}: {exc}"))
            continue
        xb = np.asarray(ref["theta_loc"], float)
        free = ~case["fixed"]
        on_ball_edge = bool(np.any(free & (((np.abs(xb - blo) <= 1e-6) & (blo > lo + 1e-9))
                                           | ((np.abs(xb - bhi) <= 1e-6) & (bhi < hi - 1e-9)))))
        ref.update(index=k, kind=p["kind"], on_ball_edge=on_ball_edge)
        out.append(ref)
    return dict(points=out, dof=row["dof"])


PHASES["optcal"] = (lambda: _opt_tasks("optcal"), OPT_CONFIG)
PHASES["optconf"] = (lambda: _opt_tasks("optconf"), OPT_CONFIG)


def _ball_tasks(set_name):
    return [dict(fn="t_optball", key=f"{set_name}ball/{reg}/{i}", set=set_name, regime=reg, i=i,
                 weight=5 if reg.startswith(("R04", "R10")) else 1)
            for reg in OPT_REGIMES for i in range(OPT_PER_REGIME)]


BALL_CONFIG = dict(radius=BALL_RADIUS, amendment="docs/LOCAL_OPTIMALITY_CALIBRATION.md section 1.7",
                   reference="as OPT_CONFIG, restricted to box & (x +- radius)")
PHASES["optcalball"] = (lambda: _ball_tasks("optcal"), dict(BALL_CONFIG, source="optcal"))
PHASES["optconfball"] = (lambda: _ball_tasks("optconf"), dict(BALL_CONFIG, source="optconf"))


# ---------------------------------------------------------------------------
# Phase 3: practical identifiability of C15 (profiles, design)
# ---------------------------------------------------------------------------
CHI2_95 = 3.841458820694124          # chi^2_1(0.95): profile-likelihood 95 % interval (Wilks)
PROFILE_STOP = 12.0                  # stop a profile branch beyond this delta chi^2
C15 = "C15 weakly identifiable M4"


def _search_minima(case, rng, n_sobol=16, extra=()):
    """Distinct minima from the guided start, extra starts and scrambled Sobol starts."""
    from scipy.stats import qmc

    from hmfit_core.optimization.local import trf_fit
    m, box, fixed = case["model"], case["box"], case["fixed"]
    lo, hi = V.box_arrays(box)
    sob = qmc.Sobol(len(lo), scramble=True, seed=rng).random(n_sobol) * (hi - lo) + lo
    sob[:, fixed] = case["theta_true"][fixed]
    found = []
    for x0 in [case["guided"], *extra, *sob]:
        try:
            r = trf_fit(m, x0, box, fixed_mask=fixed)
            found.append((r.rms ** 2, np.asarray(r.x, float)))
        except Exception:
            pass
    found.sort(key=lambda z: z[0])
    distinct = []
    for rss, x in found:
        if all(np.max(np.abs(x - y)) > 0.01 for _, y in distinct):
            distinct.append((rss, x))
    return distinct


def linearized(case, theta, sigma=None):
    """Linearized covariance at theta: s^2 (J^T J)^-1 over the free constants (s^2 = RSS/dof,
    or the nominal sigma^2 in residual units when ``sigma`` is given)."""
    m, fixed = case["model"], case["fixed"]
    r, J, _ = m.residual_jacobian(np.asarray(theta, float))
    free = ~fixed
    Jf = J[:, free]
    n_data = m.n_data if hasattr(m, "n_data") else r.size
    s2 = float(r @ r) / case["dof"] if sigma is None else float(sigma) ** 2 / n_data
    U, sv, Vt = np.linalg.svd(Jf, full_matrices=False)
    cn = np.linalg.norm(Jf, axis=0)
    _, svs, Vts = np.linalg.svd(Jf / cn, full_matrices=False)
    cov = (Vt.T / sv ** 2) @ Vt * s2 if sv[-1] > 0 else np.full((Jf.shape[1],) * 2, np.inf)
    se = np.sqrt(np.diag(cov))
    corr = cov / np.outer(se, se)
    return dict(se=se, corr=corr, sv=sv, sv_scaled=svs, cond_scaled=float(svs[0] / svs[-1]),
                weakest_direction=Vts[-1], column_sensitivity=cn / np.sqrt(s2), s2=s2)


def profile(case, j, theta_hat, rss_hat, minima, *, h0=0.05, hmin=0.01, hmax=1.0, max_pts=60):
    """Profile of constant j: fix theta_j on an adaptive grid and reoptimize the other free
    constants (warm start + every distinct minimum with theta_j replaced). Returns the grid
    and delta chi^2 = dof (RSS_prof - RSS_min) / RSS_min (RSS_min updated if the profile
    finds a lower value)."""
    from hmfit_core.optimization.local import trf_fit
    m, box, fixed, dof = case["model"], case["box"], case["fixed"].copy(), case["dof"]
    lo, hi = V.box_arrays(box)
    fx = fixed.copy()
    fx[j] = True
    pts = {float(theta_hat[j]): (rss_hat, np.asarray(theta_hat, float))}

    def solve(v, warm):
        best = None
        for x0 in [warm, *[x for _, x in minima]]:
            x0 = np.asarray(x0, float).copy()
            x0[j] = v
            try:
                r = trf_fit(m, x0, box, fixed_mask=fx)
            except Exception:
                continue
            if best is None or r.rms ** 2 < best[0]:
                best = (r.rms ** 2, np.asarray(r.x, float))
        return best

    for direction in (1.0, -1.0):
        v, warm, h = float(theta_hat[j]), np.asarray(theta_hat, float), h0
        prev = 0.0
        for _ in range(max_pts):
            nv = v + direction * h
            edge = hi[j] if direction > 0 else lo[j]
            if (direction > 0 and nv >= edge) or (direction < 0 and nv <= edge):
                nv = edge
            sol = solve(nv, warm)
            if sol is None:
                break
            d = dof * (sol[0] - rss_hat) / rss_hat
            if d - prev > 2.0 and h > hmin:
                h = max(h / 2, hmin)
                continue
            pts[nv] = sol
            v, warm, prev = nv, sol[1], d
            if d - prev < 0.5:
                h = min(h * 2, hmax)
            if d > PROFILE_STOP or nv == edge:
                break
    grid = np.array(sorted(pts))
    rss = np.array([pts[g][0] for g in grid])
    rmin = min(rss.min(), rss_hat)
    dchi2 = dof * (rss - rmin) / rmin
    return grid, dchi2, [pts[g][1].tolist() for g in grid]


def profile_features(grid, dchi2, theta_hat_j, lo, hi, level=CHI2_95):
    """95 % profile interval, open sides, flatness, asymmetry and multimodality."""
    i0 = int(np.argmin(dchi2))
    out = {"profile_min_theta": float(grid[i0]), "profile_min_dchi2": float(dchi2[i0])}

    def cross(idx):
        for a, b in zip(idx[:-1], idx[1:]):
            if dchi2[b] >= level > dchi2[a]:
                t = (level - dchi2[a]) / (dchi2[b] - dchi2[a])
                return float(grid[a] + t * (grid[b] - grid[a]))
        return None
    up = cross(list(range(i0, len(grid))))
    dn = cross(list(range(i0, -1, -1)))
    out["ci95_low"], out["ci95_high"] = dn, up
    out["open_low"], out["open_high"] = dn is None, up is None
    out["flat"] = bool(dn is None and up is None)
    out["asymmetry"] = (float((up - grid[i0]) / (grid[i0] - dn)) if up is not None and dn is not None
                        and grid[i0] - dn > 0 else None)
    out["asymmetric"] = bool(out["asymmetry"] is not None and (out["asymmetry"] > 2 or out["asymmetry"] < 0.5))
    # other local minima of the profile below the 95 % level, separated by a barrier > 0.5
    loc = [k for k in range(1, len(grid) - 1) if dchi2[k] <= dchi2[k - 1] and dchi2[k] <= dchi2[k + 1]
           and dchi2[k] < level and k != i0]
    modes = []
    for k in loc:
        a, b = sorted((k, i0))
        if dchi2[a:b + 1].max() - dchi2[k] > 0.5:
            modes.append(float(grid[k]))
    out["multimodal"] = bool(modes)
    out["other_modes"] = modes
    out["at_box_edge"] = bool(abs(grid[i0] - lo) < 1e-9 or abs(grid[i0] - hi) < 1e-9)
    return out


@task
def t_c15prof(t):
    data = V.conf_dataset(C15, t["noise"], t["rep"])           # the 200 confirmatory C15 data sets
    case = spectro_case(data)
    rng = rng_of(3, 1, V.CONFIRM_NOISES.index(t["noise"]), t["rep"])
    minima = _search_minima(case, rng)
    rss_hat, th_hat = minima[0]
    dof = case["dof"]
    lo, hi = V.box_arrays(case["box"])
    lin_hat = linearized(case, th_hat)
    lin_true = linearized(case, case["theta_true"], sigma=data["sigma"])
    alts = [dict(theta=x, dchi2=dof * (rss - rss_hat) / rss_hat) for rss, x in minima[1:]]
    profiles = []
    for j in range(len(th_hat)):
        g, d, thetas = profile(case, j, th_hat, rss_hat, minima[:6])
        f = profile_features(g, d, th_hat[j], lo[j], hi[j])
        tr = case["theta_true"][j]
        f.update(grid=g, dchi2=d, thetas=thetas,
                 truth_in_profile_ci=bool((f["ci95_low"] is None or tr >= f["ci95_low"])
                                          and (f["ci95_high"] is None or tr <= f["ci95_high"])),
                 truth_in_linear_ci=bool(abs(th_hat[j] - tr) <= 1.959964 * lin_hat["se"][j]),
                 linear_ci=[th_hat[j] - 1.959964 * lin_hat["se"][j], th_hat[j] + 1.959964 * lin_hat["se"][j]])
        profiles.append(f)
    return dict(theta_hat=th_hat, rss_hat=rss_hat, dof=dof, theta_true=case["theta_true"], sigma=data["sigma"],
                alternatives=alts, n_alt_within_1=sum(a["dchi2"] < 1 for a in alts),
                n_alt_within_95=sum(a["dchi2"] < CHI2_95 for a in alts),
                lin_hat={k: v for k, v in lin_hat.items()}, lin_true={k: v for k, v in lin_true.items()},
                profiles=profiles)


def _c15prof_tasks():
    return [dict(fn="t_c15prof", key=f"c15prof/{nz}/{rep}", noise=nz, rep=rep, weight=3)
            for nz in V.CONFIRM_NOISES for rep in range(V.CONFIRM_REPS)]


PHASES["c15profiles"] = (_c15prof_tasks, dict(data="the 200 confirmatory C15 data sets (seed base 7222615, word 40)",
                                              search="guided + 16 Sobol TRF", profile_level=CHI2_95,
                                              profile_stop=PROFILE_STOP, grid="adaptive h 0.05 (0.01-1.0)"))

DESIGN_POINTS = (9, 15, 25, 40)
DESIGN_EQUIV = (0.6, 1.0, 1.5, 2.0, 3.0)
DESIGN_SPACING = ("linear", "geometric")
DESIGN_REPS = 50
DESIGN_PROFILE_REPS = 8


def c15_design(n, equiv, spacing):
    h = 1e-3
    gmax = equiv * h
    if spacing == "linear":
        g = np.linspace(0.0, gmax, n)
    else:                                                    # zero, then log-spaced from 2 % of the maximum
        g = np.concatenate([[0.0], np.geomspace(0.02 * gmax, gmax, n - 1)])
    return np.column_stack([np.full(n, h), g])


@task
def t_c15design(t):
    from hmfit_core.optimization.local import trf_fit
    from hmfit_core.optimization.search import guided_perturbed_starts  # noqa: F401  (documentation)
    di = (DESIGN_POINTS.index(t["n"]), DESIGN_EQUIV.index(t["equiv"]), DESIGN_SPACING.index(t["spacing"]),
          V.CONFIRM_NOISES.index(t["noise"]))
    rng = rng_of(3, 2, *di, t["rep"])
    data = scenario_data(C15, t["noise"], rng, design=c15_design(t["n"], t["equiv"], t["spacing"]))
    case = spectro_case(data)
    m, box, fixed, dof = case["model"], case["box"], case["fixed"], case["dof"]
    lo, hi = V.box_arrays(box)
    lin_true = linearized(case, case["theta_true"], sigma=data["sigma"])
    single = trf_fit(m, case["guided"], box, fixed_mask=fixed)
    # five guided starts: the guided start and four perturbations (+-1 log unit, seeded)
    starts = [case["guided"]] + [np.clip(case["guided"] + rng.uniform(-1, 1, len(lo)), lo, hi) for _ in range(4)]
    multi = min((trf_fit(m, x0, box, fixed_mask=fixed) for x0 in starts), key=lambda z: z.rms)
    minima = _search_minima(case, rng, n_sobol=16, extra=[single.x, multi.x])
    rss_best, th_best = minima[0]
    out = dict(dof=dof, sigma=data["sigma"], theta_true=case["theta_true"], se_pred=lin_true["se"],
               cond_scaled_true=lin_true["cond_scaled"], corr_true=lin_true["corr"], sv_scaled_true=lin_true["sv_scaled"],
               best_theta=th_best, best_rss=rss_best,
               n_minima_within_1=sum(dof * (r - rss_best) / rss_best < 1 for r, _ in minima),
               n_minima_within_95=sum(dof * (r - rss_best) / rss_best < CHI2_95 for r, _ in minima))
    for name, res in (("single", single), ("multi5", multi)):
        dchi2 = dof * (res.rms ** 2 - rss_best) / rss_best
        z = np.abs(np.asarray(res.x) - case["theta_true"]) / lin_true["se"]
        out[name] = dict(theta=res.x, dchi2=dchi2, acceptable=bool(dchi2 < 1), truth_z=z,
                         truth_recovered=bool(np.all(z <= 3)))
    if t["rep"] < DESIGN_PROFILE_REPS:
        out["profiles"] = []
        for j in range(len(th_best)):
            g, d, _ = profile(case, j, th_best, rss_best, minima[:4], h0=0.1, max_pts=40)
            f = profile_features(g, d, th_best[j], lo[j], hi[j])
            f["truth_in_profile_ci"] = bool((f["ci95_low"] is None or case["theta_true"][j] >= f["ci95_low"])
                                            and (f["ci95_high"] is None or case["theta_true"][j] <= f["ci95_high"]))
            out["profiles"].append(f)
    return out


def _c15design_tasks():
    return [dict(fn="t_c15design", key=f"c15design/{n}/{e}/{sp}/{nz}/{rep}", n=n, equiv=e, spacing=sp, noise=nz,
                 rep=rep, weight=4 if rep < DESIGN_PROFILE_REPS else 1)
            for n in DESIGN_POINTS for e in DESIGN_EQUIV for sp in DESIGN_SPACING for nz in V.CONFIRM_NOISES
            for rep in range(DESIGN_REPS)]


PHASES["c15design"] = (_c15design_tasks, dict(points=DESIGN_POINTS, equivalents=DESIGN_EQUIV, spacing=DESIGN_SPACING,
                                              reps=DESIGN_REPS, profile_reps=DESIGN_PROFILE_REPS,
                                              model="M4, log beta [4.0, 7.2, 7.0], H 1e-3 M, distinct spectra",
                                              truth_recovery="max |theta - truth| / SE_pred(truth, nominal sigma) <= 3"))


# ---------------------------------------------------------------------------
# Phase 4: heteroscedastic uncertainty (C20)
# ---------------------------------------------------------------------------
C20 = "C20 1:2 heteroscedastic"
C20_REPS = 500
C20_BOOT = 200
Z = {"68": 0.994457883209753, "95": 1.959963984540054, "99": 2.5758293035489}


def production_se(case, data, theta, weights=None):
    """Standard errors of the production routine (hmfit_core.utils.errors)."""
    from hmfit_core.utils.errors import compute_errors_spectro_varpro
    m = case["model"]
    met = compute_errors_spectro_varpro(k=np.asarray(theta, float), res=m.solver, Y=np.asarray(data["y"]).T,
                                        modelo=data["model"]["M"], nas=list(data["model"]["nas"]),
                                        weights=weights)
    return np.asarray(met["SE_log10K"], float)


def vp_parts(case, theta):
    """VarPro residual r (production units), Jacobian J and the per-observation leverage of the
    full model (linear absorptivities and nonlinear constants)."""
    m = case["model"]
    th = np.asarray(theta, float)
    r, J, _ = m.residual_jacobian(th)
    C = np.asarray(m.solver.concentraciones(th)[0], float)
    n_pts, n_wl = m.YT.shape
    Q, _ = np.linalg.qr(C)
    h_lin = np.repeat(np.sum(Q ** 2, axis=1)[:, None], n_wl, axis=1).ravel()
    Jd = J[: n_pts * n_wl]
    rd = r[: n_pts * n_wl]
    G = np.linalg.pinv(Jd.T @ Jd)
    h_nl = np.einsum("ij,jk,ik->i", Jd, G, Jd)
    return rd, Jd, G, np.clip(h_lin + h_nl, 0.0, 0.999)


def sandwich(case, theta, kind="HC1", omega=None):
    """Heteroscedasticity-consistent covariance of theta for the VarPro estimator:
    (J^T J)^-1 J^T Omega J (J^T J)^-1 with Omega = diag(r^2) (HC1: x n/dof; HC3: r^2/(1-h)^2,
    h the full-model leverage) or a given Omega (true variances, residual units)."""
    rd, Jd, G, h = vp_parts(case, theta)
    if omega is not None:
        om = omega
    elif kind == "HC3":
        om = rd ** 2 / (1.0 - h) ** 2
    else:
        om = rd ** 2 * rd.size / max(case["dof"], 1)
    cov = G @ (Jd.T * om) @ Jd @ G
    return cov


def _cov_lin(case, theta, sigma_resid=None):
    """Homoscedastic linearized covariance (s^2 = RSS/dof, or a known residual-unit variance)."""
    r, J, _ = case["model"].residual_jacobian(np.asarray(theta, float))
    s2 = float(r @ r) / case["dof"] if sigma_resid is None else sigma_resid
    return np.linalg.pinv(J.T @ J) * s2


def _fit(case, x0=None, starts=()):
    from hmfit_core.optimization.local import trf_fit
    m, box, fixed = case["model"], case["box"], case["fixed"]
    best = None
    for s0 in [case["guided"] if x0 is None else x0, *starts]:
        try:
            r = trf_fit(m, s0, box, fixed_mask=fixed)
        except Exception:
            continue
        if best is None or r.rms < best.rms:
            best = r
    return best


@task
def t_c20(t):
    from scipy.optimize import least_squares
    nz = t["noise"]
    rng = rng_of(4, V.CONFIRM_NOISES.index(nz), t["rep"])
    data = scenario_data(C20, nz, rng)
    sig = data["sigma_matrix"]
    truth = V._theta_from_logbeta(data, data["log_beta"])
    out = {"truth": truth, "methods": {}}

    def record(name, theta, cov, seconds, extra=None, se_prod=None):
        rec = dict(theta=theta, cov=cov, se=np.sqrt(np.diag(cov)), seconds=seconds)
        if se_prod is not None:
            rec["se_production"] = se_prod
        if extra:
            rec.update(extra)
        out["methods"][name] = rec

    # 1-2: OLS, production SE and sandwich covariances
    case = spectro_case(data)
    n_data = case["model"].n_data
    t0 = time.perf_counter()
    ols = _fit(case)
    th = np.asarray(ols.x, float)
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    se_p = production_se(case, data, th)
    cov_h = _cov_lin(case, th)
    record("OLS homoscedastic (production)", th, cov_h, t_fit + time.perf_counter() - t0, se_prod=se_p)
    for kind in ("HC1", "HC3"):
        t0 = time.perf_counter()
        record(f"OLS sandwich {kind}", th, sandwich(case, th, kind), t_fit + time.perf_counter() - t0)
    # predicted (truth) standard errors for the recovery criterion
    out["se_pred_nominal"] = np.sqrt(np.diag(_cov_lin(case, truth, sigma_resid=data["sigma"] ** 2 / n_data)))
    om_true = (sig ** 2).ravel() / n_data
    out["se_pred_ols_true_omega"] = np.sqrt(np.diag(sandwich(case, truth, omega=om_true)))
    # 3: WLS with the true variances (weights 1/sigma_ij)
    wcase = spectro_case(data, weights_row=1.0 / sig)
    t0 = time.perf_counter()
    wls = _fit(wcase, starts=[th])
    thw = np.asarray(wls.x, float)
    t_w = time.perf_counter() - t0
    record("WLS true variances (s2 estimated, production)", thw, _cov_lin(wcase, thw), t_w,
           se_prod=production_se(wcase, data, thw, weights=1.0 / sig))
    record("WLS true variances (known)", thw, _cov_lin(wcase, thw, sigma_resid=1.0 / n_data), t_w)
    out["se_pred_wls_known"] = np.sqrt(np.diag(_cov_lin(wcase, truth, sigma_resid=1.0 / n_data)))
    # 4: IRLS with an estimated variance model sigma = a + b |yhat| (weights fixed per cycle)
    t0 = time.perf_counter()
    th_i = th.copy()
    yhat = data["y"] + np.reshape(case["model"].residual(th)[:n_data] * np.sqrt(n_data), data["y"].shape)
    cyc = 0
    for cyc in range(1, 6):
        resid = data["y"] - yhat

        def vm(p):
            return (np.abs(p[0]) + np.abs(p[1]) * np.abs(yhat)).ravel() * np.sqrt(2 / np.pi) - np.abs(resid).ravel()
        p_ab = np.abs(least_squares(vm, [np.median(np.abs(resid)), 0.01]).x)
        sig_hat = np.maximum(p_ab[0] + p_ab[1] * np.abs(yhat), 1e-12)
        icase = spectro_case(data, weights_row=1.0 / sig_hat)
        fit_i = _fit(icase, x0=th_i)
        new = np.asarray(fit_i.x, float)
        r_i = icase["model"].residual(new)[:n_data] * np.sqrt(n_data)
        yhat = data["y"] + np.reshape(r_i, data["y"].shape) * sig_hat
        if np.max(np.abs(new - th_i)) < 1e-6:
            th_i = new
            break
        th_i = new
    record("IRLS estimated variances (sigma = a + b|yhat|)", th_i, _cov_lin(icase, th_i),
           time.perf_counter() - t0, extra=dict(cycles=cyc, variance_model=p_ab),
           se_prod=production_se(icase, data, th_i, weights=1.0 / sig_hat))
    # 4b (added after the development run, which showed that the unfloored model diverges when
    # the intercept a collapses to 0 and sigma_hat -> 0 where yhat ~ 0): the same IRLS with the
    # estimated sigma floored at 10 % of its median, as production IRLS floors its variances
    t0 = time.perf_counter()
    th_f = th.copy()
    yhat = data["y"] + np.reshape(case["model"].residual(th)[:n_data] * np.sqrt(n_data), data["y"].shape)
    cyc_f = 0
    for cyc_f in range(1, 6):
        resid = data["y"] - yhat

        def vmf(p):
            return (np.abs(p[0]) + np.abs(p[1]) * np.abs(yhat)).ravel() * np.sqrt(2 / np.pi) - np.abs(resid).ravel()
        p_f = np.abs(least_squares(vmf, [np.median(np.abs(resid)), 0.01]).x)
        sraw = p_f[0] + p_f[1] * np.abs(yhat)
        sig_f = np.maximum(sraw, 0.1 * np.median(sraw))
        fcase = spectro_case(data, weights_row=1.0 / sig_f)
        new = np.asarray(_fit(fcase, x0=th_f).x, float)
        r_f = fcase["model"].residual(new)[:n_data] * np.sqrt(n_data)
        yhat = data["y"] + np.reshape(r_f, data["y"].shape) * sig_f
        done = np.max(np.abs(new - th_f)) < 1e-6
        th_f = new
        if done:
            break
    record("IRLS estimated variances, floored (sigma >= 0.1 median)", th_f, _cov_lin(fcase, th_f),
           time.perf_counter() - t0, extra=dict(cycles=cyc_f, variance_model=p_f),
           se_prod=production_se(fcase, data, th_f, weights=1.0 / sig_f))
    # 5: wild bootstrap of the OLS fit (Rademacher), percentile and normal intervals
    t0 = time.perf_counter()
    yhat_ols = data["y"] + np.reshape(case["model"].residual(th)[:n_data] * np.sqrt(n_data), data["y"].shape)
    res_ols = data["y"] - yhat_ols
    reps, fails = [], 0
    for b in range(C20_BOOT):
        v = rng.choice([-1.0, 1.0], size=res_ols.shape)
        db = dict(data, y=yhat_ols + res_ols * v)
        bc = spectro_case(db)
        fb = _fit(bc, x0=th)
        if fb is None or not np.all(np.isfinite(fb.x)):
            fails += 1
            continue
        reps.append(np.asarray(fb.x, float))
    reps = np.asarray(reps)
    record("Wild bootstrap (OLS refits)", th, np.cov(reps.T), time.perf_counter() - t0,
           extra=dict(boot_failures=fails, boot_n=len(reps),
                      pct={q: np.percentile(reps, [50 - float(q) / 2, 50 + float(q) / 2], axis=0)
                           for q in ("68", "95", "99")}))
    return out


def _c20_tasks():
    return [dict(fn="t_c20", key=f"c20/{nz}/{rep}", noise=nz, rep=rep, weight=3)
            for nz in V.CONFIRM_NOISES for rep in range(C20_REPS)]


PHASES["c20"] = (_c20_tasks, dict(reps=C20_REPS, bootstrap=C20_BOOT, noise="sigma_ij = s + 0.01 |signal_ij|",
                                  methods=["OLS production", "OLS HC1", "OLS HC3", "WLS true (est/known)",
                                           "IRLS sigma=a+b|yhat|", "IRLS floored (added after the development run)", "wild bootstrap Rademacher"]))


# ---------------------------------------------------------------------------
# Phase 6: full-refit bootstrap failures, exclusion bias, conditional vs full-search refits
# ---------------------------------------------------------------------------
BOOT_SCENARIOS = ("C02 1:2", "C04 HG+HG2+H2G", C15)
BOOT_REPS = 40
BOOT_B = 200


def _powell_refit(case, x0, max_iter=30, tol=1e-8):
    """The production refit of the bootstrap for optimizer 'powell' (hmfit_gui_qt spectroscopy
    tab): scipy Powell on the RMS objective, bounds, options maxiter=max_iter and xtol=ftol=tol;
    a replicate whose optimizer reports no success is discarded."""
    from scipy import optimize
    m, fixed = case["model"], case["fixed"]
    lo, hi = V.box_arrays(case["box"])
    free = np.flatnonzero(~fixed)
    full0 = np.asarray(x0, float)

    def pack(z):
        th = full0.copy()
        th[free] = z
        return th

    def f(z):
        r = m.residual(pack(z))
        return float(np.sqrt(np.mean(r * r)))
    res = optimize.minimize(f, full0[free], method="Powell", bounds=list(zip(lo[free], hi[free])),
                            options=dict(maxiter=max_iter, xtol=tol, ftol=tol))
    return pack(res.x), bool(res.success), str(res.message)


def _guided_perturbed(case, rng, n=5):
    lo, hi = V.box_arrays(case["box"])
    g = np.asarray(case["guided"], float)
    out = [g.copy()]
    for _ in range(n - 1):
        x = np.clip(g + rng.uniform(-1.0, 1.0, g.size), lo, hi)
        x[case["fixed"]] = g[case["fixed"]]
        out.append(x)
    return out


@task
def t_boot(t):
    from hmfit_core.optimization.local import trf_fit
    from hmfit_core.utils.errors import failure_side_test
    sc, nz, rep = t["scenario"], t["noise"], t["rep"]
    rng = rng_of(6, BOOT_SCENARIOS.index(sc), V.CONFIRM_NOISES.index(nz), rep)
    data = scenario_data(sc, nz, rng)
    case = spectro_case(data)
    starts = _guided_perturbed(case, rng)
    fit = _fit(case, starts=starts[1:])
    th = np.asarray(fit.x, float)
    n_data = case["model"].n_data
    yhat = data["y"] + np.reshape(case["model"].residual(th)[:n_data] * np.sqrt(n_data), data["y"].shape)
    res0 = data["y"] - yhat
    n_obs = res0.size
    p_tot = len(data["absorbing"]) * data["y"].shape[1] + int((~case["fixed"]).sum())
    res0 = res0 * np.sqrt(n_obs / max(n_obs - p_tot, 1))         # production HC1-type rescaling
    out = dict(truth=case["theta_true"], theta_hat=th, rss_hat=float(fit.rms ** 2), methods={})
    recs = {k: [] for k in ("powell_conditional", "trf_conditional", "trf_full_search")}
    times = dict.fromkeys(recs, 0.0)
    for b in range(BOOT_B):
        v = rng.choice([-1.0, 1.0], size=(res0.shape[0], 1))   # one multiplier per titration point
        bc = spectro_case(dict(data, y=yhat + res0 * v))
        t0 = time.perf_counter()
        try:
            x, ok, msg = _powell_refit(bc, th)
            rss = float(np.sum(bc["model"].residual(x) ** 2))
        except Exception as exc:                                 # recorded, never substituted
            x, ok, msg, rss = None, False, f"exception: {exc}", np.nan
        times["powell_conditional"] += time.perf_counter() - t0
        recs["powell_conditional"].append(dict(theta=x, ok=ok, reason=None if ok else msg, rss=rss))
        t0 = time.perf_counter()
        try:
            r = trf_fit(bc["model"], th, bc["box"], fixed_mask=bc["fixed"])
            recs["trf_conditional"].append(dict(theta=np.asarray(r.x, float), ok=bool(r.success),
                                                reason=None if r.success else str(r.message), rss=float(r.rms ** 2)))
        except Exception as exc:
            recs["trf_conditional"].append(dict(theta=None, ok=False, reason=f"exception: {exc}", rss=np.nan))
        times["trf_conditional"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        best = None
        for s0 in [th, *_guided_perturbed(bc, rng)]:
            try:
                r = trf_fit(bc["model"], s0, bc["box"], fixed_mask=bc["fixed"])
            except Exception:
                continue
            if r.success and (best is None or r.rms < best.rms):
                best = r
        times["trf_full_search"] += time.perf_counter() - t0
        recs["trf_full_search"].append(
            dict(theta=None if best is None else np.asarray(best.x, float), ok=best is not None,
                 reason=None if best is not None else "no start converged",
                 rss=np.nan if best is None else float(best.rms ** 2)))
    dof = case["dof"]
    for name, rr in recs.items():
        valid = np.array([r["theta"] for r in rr if r["ok"]])
        failed = np.array([r["theta"] for r in rr if not r["ok"] and r["theta"] is not None])
        allx = np.array([r["theta"] for r in rr if r["theta"] is not None])
        reasons = {}
        for r in rr:
            if not r["ok"]:
                key = (r["reason"] or "unspecified")[:60]
                reasons[key] = reasons.get(key, 0) + 1
        rec = dict(n_valid=int(len(valid)), n_failed=int(BOOT_B - len(valid)), reasons=reasons,
                   seconds=times[name], side_test=failure_side_test(valid, failed) if len(failed) else [])
        for tag, xs in (("valid", valid), ("all", allx)):
            if len(xs) >= 2:
                rec[f"sd_{tag}"] = xs.std(axis=0, ddof=1)
                rec[f"pct95_{tag}"] = np.percentile(xs, [2.5, 97.5], axis=0)
                rec[f"pct68_{tag}"] = np.percentile(xs, [16, 84], axis=0)
        # replicate-wise: did the conditional refit stay in a worse minimum than the full search?
        if name != "trf_full_search":
            full = recs["trf_full_search"]
            worse = [dof * (a["rss"] - f["rss"]) / f["rss"] for a, f in zip(rr, full)
                     if a["ok"] and f["ok"] and np.isfinite(a["rss"]) and np.isfinite(f["rss"])]
            rec["n_worse_than_full_dchi2_gt1"] = int(np.sum(np.asarray(worse) > 1.0))
        out["methods"][name] = rec
    return out


def _boot_tasks():
    return [dict(fn="t_boot", key=f"boot/{sc.split()[0]}/{nz}/{rep}", scenario=sc, noise=nz, rep=rep, weight=4)
            for sc in BOOT_SCENARIOS for nz in V.CONFIRM_NOISES for rep in range(BOOT_REPS)]


PHASES["boot"] = (_boot_tasks, dict(scenarios=BOOT_SCENARIOS, reps=BOOT_REPS, B=BOOT_B, wild="Rademacher per point",
                                    refits=["powell conditional (production: maxiter 30, tol 1e-8)",
                                            "trf conditional (production)",
                                            "trf full search (theta_hat + guided + 4 perturbations)"]))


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
