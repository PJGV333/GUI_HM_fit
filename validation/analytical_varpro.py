"""Analytical VarPro optimization campaigns (docs/ANALYTICAL_VARPRO_OPTIMIZATION.md).

Reuses the models, designs, data generator, independent speciation and the
independent VarPro reference (RefModel) of validation/solver_optimizer_audit.py.
New seeds: SEED_BASE below (never reused); seeds are SeedSequence words built
from integers only (no Python ``hash``), recorded in every row.

Data roles (docs/TRF_CONFIRMATORY_VALIDATION.md, "Protocol"):
    development    the 480 multidimensional data sets of the previous audit
                   (8 scenarios x {low, moderate} x 30 reps): reproduction of the
                   LM/TRF review, M7a diagnosis, LM ablations, TRF hyperparameters
    selection      a disjoint 'tune' split (new seeds, same scenarios, 10 reps)
    confirmatory   new scenarios and seeds (phase ``confirm``), registered in
                   CONFIRM_PROTOCOL before running
    regression     historical golden / literature cases (test suite)

Phases (results in validation/results/analytical_varpro/; long phases append
to raw/<phase>.jsonl and resume):

    jacobian     analytic Jacobian validation (inline)
    refmodel     480 x {random, guided}: historical LM, improved-LM ablations,
                 TRF, all on the RefModel engine (independent review reproduction)
    m7a          per-iteration traces, LM vs TRF from the same starts (inline)
    production   480 x {random, guided}: TRF (analytic, 2-point, 3-point),
                 historical and improved LM, Powell, Nelder-Mead on the
                 production residual model
    hparams      TRF x_scale / tolerances on the tune split
    regimes      estimator settings: Jacobian check + TRF vs Powell (inline)
    strategies   initialization / multi-start / profile search / Auto
    confirm      confirmatory campaign
    performance  timing, 31 - 1201 channels (inline)
    nmr          NMR residual model (inline)

Run:  OPENBLAS_NUM_THREADS=1 python -m validation.analytical_varpro <phase> --workers 30
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import argparse  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import subprocess  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from validation import solver_optimizer_audit as A  # noqa: E402

# Output directory and seed base can be redirected for the definitive campaign
# (docs/REPRODUCIBILITY_PROTOCOL.md): results outside the executed tree, and an independent
# confirmation with a new seed base. Defaults reproduce the original campaign.
OUT = Path(os.environ.get("HMFIT_ANALYTICAL_OUT", ROOT / "validation" / "results" / "analytical_varpro"))
RAW = OUT / "raw"
ORIGINAL_SEED_BASE = 7_222_615
SEED_BASE = int(os.environ.get("HMFIT_ANALYTICAL_SEED_BASE", ORIGINAL_SEED_BASE))  # previous audit: 7_212_614
SEED_POLICY = "SeedSequence([SEED_BASE, phase, scenario index, noise index, rep, start index])"
DEV_SCENARIOS = A.STRAT_SCENARIOS        # M2-neg M2-stat-corr M3 M4 M5 M6 M7a M7b
DEV_NOISES = ("low", "moderate")
DEV_REPS = 30
REF_N_SOBOL = 32                         # the previous audit's references used 32 (not 64)


def seed_of(*parts):
    return [SEED_BASE, *[int(p) for p in parts]]


def rng_of(*parts):
    return np.random.default_rng(np.random.SeedSequence(seed_of(*parts)))


def int_seed(*parts):
    return int(np.random.SeedSequence(seed_of(*parts)).generate_state(1)[0])


def box_arrays(box):
    return np.array([b[0] for b in box], float), np.array([b[1] for b in box], float)


# ---------------------------------------------------------------------------
# campaign plumbing (same format as the previous audit; separate directory)
# ---------------------------------------------------------------------------
TASK_FUNCS = {}


def task(fn):
    TASK_FUNCS[fn.__name__] = fn
    return fn


def _raw_lines(phase):
    lines = []
    gz = RAW / f"{phase}.jsonl.gz"
    if gz.exists():
        lines += gzip.decompress(gz.read_bytes()).decode().splitlines()
    plain = RAW / f"{phase}.jsonl"
    if plain.exists():
        lines += plain.read_text().splitlines()
    return [ln for ln in lines if ln.strip()]


def load(phase):
    rows = {}
    for ln in _raw_lines(phase):
        r = json.loads(ln)
        rows[r["key"]] = r
    return list(rows.values())


def _dispatch(task_):
    warnings.simplefilter("ignore")
    try:
        row = TASK_FUNCS[task_["fn"]](task_)
    except Exception as exc:
        import traceback
        row = dict(task_error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-3000:])
    row["key"] = task_["key"]
    row["task"] = {k: v for k, v in task_.items() if k != "key"}
    return row


def _run_identity(phase):
    """Checkpoint identity: code (git SHA and tracked changes), phase and seed base."""
    def git(*a):
        try:
            return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()
        except Exception:
            return None
    ident = dict(git_sha=git("rev-parse", "HEAD"),
                 tracked_changes=(git("status", "--porcelain", "--untracked-files=no") or ""),
                 phase=phase, seed_base=SEED_BASE)
    ident["run_id"] = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:20]
    return ident


def _bind_manifest(phase, n_tasks):
    ident = _run_identity(phase)
    RAW.mkdir(parents=True, exist_ok=True)
    mpath = RAW / f"{phase}.manifest.json"
    if mpath.exists():
        man = json.loads(mpath.read_text())
        if man["run_id"] != ident["run_id"]:
            raise RuntimeError(f"{phase}: checkpoint belongs to run {man['run_id']} (git {man['git_sha']}, seed base "
                               f"{man['seed_base']}); this run is {ident['run_id']}. Use another output directory.")
    elif _raw_lines(phase):
        raise RuntimeError(f"{phase}: rows without a manifest in {RAW}; use another output directory.")
    else:
        man = dict(ident, provenance=provenance(), n_tasks=n_tasks, sessions=[])
    man["sessions"].append(dict(argv=sys.argv, start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    mpath.write_text(json.dumps(A.clean(man), indent=1) + "\n")
    return ident["run_id"]


def run_campaign(phase, tasks, workers):
    RAW.mkdir(parents=True, exist_ok=True)
    rid = _bind_manifest(phase, len(tasks)) if os.environ.get("HMFIT_ANALYTICAL_OUT") else None
    path = RAW / f"{phase}.jsonl"
    done = {json.loads(ln)["key"] for ln in _raw_lines(phase)}
    todo = [t for t in tasks if t["key"] not in done]
    print(f"[{phase}] {len(tasks)} tasks, {len(done)} done, {len(todo)} to run", flush=True)
    if not todo:
        return
    import multiprocessing as mp
    t0 = time.time()
    todo.sort(key=lambda t: -t.get("weight", 1.0))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex, path.open("a") as fh:
        futs = {ex.submit(_dispatch, t): t for t in todo}
        for n, f in enumerate(as_completed(futs), 1):
            t = futs[f]
            try:
                row = f.result()
            except Exception as exc:
                row = {"key": t["key"], "task": t, "task_error": f"pool: {type(exc).__name__}: {exc}"}
            if rid is not None:
                row["run_id"] = rid
            fh.write(json.dumps(A.clean(row)) + "\n")
            fh.flush()
            if n % max(1, len(todo) // 20) == 0:
                print(f"[{phase}] {n}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)


def provenance():
    p = A.provenance()
    p.update(seed_base=SEED_BASE, seed_policy=SEED_POLICY, reference_sobol_starts=REF_N_SOBOL)
    return p


def write_json(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(A.clean(obj), indent=1) + "\n")


# ---------------------------------------------------------------------------
# data sets, starts and the production residual model
# ---------------------------------------------------------------------------
def dev_dataset(scenario, noise, rep):
    return A.model_dataset(scenario, noise, rep)


def random_start(scenario, rep, box):
    """The S0 start of the previous audit (deterministic SeedSequence)."""
    lo, hi = box_arrays(box)
    return np.asarray(A.rng_of(61, A.SCEN_LIST.index(scenario), rep).uniform(lo, hi), float)


def guided_start(model, totals, box):
    """Concentration-guided start; receives the model and the totals only (never the truth)."""
    from hmfit_core.optimization.search import guided_log_beta
    lo, hi = box_arrays(box)
    return np.clip(guided_log_beta(model["M"], totals), lo, hi)


def prod_model(data, jacobian="auto", algorithm="Newton-Raphson", form="golub-pereyra", **est):
    from hmfit_core.optimization.spectroscopy import SpectroscopyResidualModel
    from hmfit_core.processors import spectroscopy_processor as sp
    m = data["model"]
    solver = sp._build_equilibrium_solver(algorithm, data["c_tot"], m["M"], list(m["nas"]),
                                          est.pop("model_settings", "Free"),
                                          solver_param_transform=est.pop("solver_param_transform", None),
                                          solver_model_settings=est.pop("solver_model_settings", None))
    y = np.asarray(data["y"], float)
    opts = {k: v for k, v in A.OLS_SPECTRO.items()}
    opts.update(est)
    W = opts.pop("weights_row", np.ones((1, y.shape[1])))
    return SpectroscopyResidualModel(solver=solver, y_transposed=y, weights_row=W, jacobian=jacobian, form=form,
                                     **opts)


def dev_refs():
    """Independent references of the 480 development data sets (previous audit, 32 Sobol TRF starts)."""
    refs = {}
    for r in A.load("strategies"):
        if r["task"]["fn"] == "t_model_ref" and "task_error" not in r:
            t = r["task"]
            refs[(t["scenario"], t["noise"], t["rep"])] = r
    return refs


# ---------------------------------------------------------------------------
# Phase refmodel: LM / TRF on the independent RefModel engine
# ---------------------------------------------------------------------------
LM_VARIANTS = {
    # name: improved_lm keyword arguments (None = the historical module itself)
    "LM-hist": None,
    "LMi-all": dict(update="gain", scaling="max", bounds_mode="projected", stop="projected", lazy_jac=True),
    "LMi-all-gain": dict(update="historical", scaling="max", bounds_mode="projected", stop="projected", lazy_jac=True),
    "LMi-all-maxscale": dict(update="gain", scaling="current", bounds_mode="projected", stop="projected", lazy_jac=True),
    "LMi-all-projbounds": dict(update="gain", scaling="max", bounds_mode="clip", stop="projected", lazy_jac=True),
    "LMi-all-projstop": dict(update="gain", scaling="max", bounds_mode="projected", stop="historical", lazy_jac=True),
    "LMi-all-lazy": dict(update="gain", scaling="max", bounds_mode="projected", stop="projected", lazy_jac=False),
    "LMi-none": dict(update="historical", scaling="current", bounds_mode="clip", stop="historical", lazy_jac=False),
    "LMi-none+gain": dict(update="gain", scaling="current", bounds_mode="clip", stop="historical", lazy_jac=False),
    "LMi-none+maxscale": dict(update="historical", scaling="max", bounds_mode="clip", stop="historical", lazy_jac=False),
    "LMi-none+projbounds": dict(update="historical", scaling="current", bounds_mode="projected", stop="historical",
                                lazy_jac=False),
    "LMi-none+projstop": dict(update="historical", scaling="current", bounds_mode="clip", stop="projected",
                              lazy_jac=False),
    "LMi-none+lazy": dict(update="historical", scaling="current", bounds_mode="clip", stop="historical",
                          lazy_jac=True),
}


def _ref_fun(ref):
    def fun(x):
        return ref.solve(x)[3].ravel()
    return fun


def run_lm(name, fun, fun_jac, x0, box, residual_scale=0.0):
    from validation.explicit_lm import explicit_lm
    from validation.lm_lab import improved_lm
    t0 = time.perf_counter()
    try:
        if LM_VARIANTS[name] is None:
            r = explicit_lm(fun_jac, x0, box, residual_scale=residual_scale)
            out = dict(theta=r.x.tolist(), cost=r.cost, success=r.success, reason=r.reason, nit=r.nit)
        else:
            r = improved_lm(fun, fun_jac, x0, box, residual_scale=residual_scale, **LM_VARIANTS[name])
            out = dict(theta=r.x.tolist(), cost=r.cost, success=r.success, reason=r.reason, nit=r.nit,
                       nfev=r.nfev, njev=r.njev, rejected=r.rejected)
    except Exception as exc:
        out = dict(error=f"{type(exc).__name__}: {exc}")
    out["seconds"] = time.perf_counter() - t0
    return out


@task
def t_refmodel(t):
    data = dev_dataset(t["scenario"], t["noise"], t["rep"])
    ref = A.RefModel(data)
    box = A._box(data["model"])
    starts = {"random": random_start(t["scenario"], t["rep"], box),
              "guided": guided_start(data["model"], data["c_tot"], box)}
    calls = {"n": 0}

    def fun(x):
        calls["n"] += 1
        return ref.solve(x)[3].ravel()

    def fun_jac(x):
        calls["n"] += 1
        return ref.resid_jac(x)
    out = {"starts": {k: v.tolist() for k, v in starts.items()}, "fits": {}}
    for sname, x0 in starts.items():
        for name in LM_VARIANTS:
            calls["n"] = 0
            res = run_lm(name, fun, fun_jac, x0, box)
            res["calls"] = calls["n"]
            if "theta" in res:
                res["F"] = ref.F(res["theta"])
            out["fits"][f"{name}|{sname}"] = res
        t0 = time.perf_counter()
        try:
            th, F, nfev = ref.local_fit(x0, box)
            out["fits"][f"TRF|{sname}"] = dict(theta=th.tolist(), F=F, nfev=nfev, seconds=time.perf_counter() - t0)
        except Exception as exc:
            out["fits"][f"TRF|{sname}"] = dict(error=str(exc))
    return out


def tasks_refmodel():
    return [dict(fn="t_refmodel", key=f"ref/{sc}/{nz}/{r}", scenario=sc, noise=nz, rep=r,
                 weight=A.MODELS[A.SCENARIOS[sc]["model"]]["n_params"])
            for sc in DEV_SCENARIOS for nz in DEV_NOISES for r in range(DEV_REPS)]


PHASE_TASKS = {"refmodel": tasks_refmodel}
PHASE_INLINE = {}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase")
    ap.add_argument("--workers", type=int, default=30)
    a = ap.parse_args(argv)
    if a.phase in PHASE_TASKS:
        run_campaign(a.phase, PHASE_TASKS[a.phase](), a.workers)
    elif a.phase in PHASE_INLINE:
        if os.environ.get("HMFIT_ANALYTICAL_OUT"):
            _bind_manifest(a.phase, 1)
        PHASE_INLINE[a.phase]()
    else:
        raise SystemExit(f"unknown phase {a.phase}; choose from {sorted(PHASE_TASKS) + sorted(PHASE_INLINE)}")



# ---------------------------------------------------------------------------
# Phase m7a: per-iteration traces, LM vs TRF from the same starts
# ---------------------------------------------------------------------------
def _trf_traced(ref, x0, box):
    """RefModel TRF (same settings as RefModel.local_fit) recording every evaluation; the
    iterates are the points where SciPy asks for the Jacobian (accepted points)."""
    from scipy.optimize import least_squares
    lo, hi = box_arrays(box)
    x0 = np.clip(np.asarray(x0, float), lo + 1e-9, hi - 1e-9)
    evals, its = [], []
    cache = {}

    def fun(x):
        k = x.tobytes()
        if k not in cache:
            cache.clear()
            cache[k] = ref.resid_jac(x)
        r = cache[k][0]
        evals.append({"x": x.tolist(), "cost": float(r @ r / 2)})
        return r

    def jac(x):
        fun(x)
        J = cache[x.tobytes()][1]
        r = cache[x.tobytes()][0]
        sv = np.linalg.svd(J, compute_uv=False)
        g = J.T @ r
        its.append({"x": x.tolist(), "cost": float(r @ r / 2), "gnorm": float(np.linalg.norm(g)),
                    "svals": sv.tolist(), "cond": float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf"),
                    "colnorms": np.linalg.norm(J, axis=0).tolist()})
        return J
    r = least_squares(fun, x0, jac=jac, bounds=(lo, hi), method="trf", x_scale="jac",
                      xtol=1e-12, ftol=1e-14, gtol=1e-12, max_nfev=400)
    return {"theta": r.x.tolist(), "cost": float(r.cost), "status": int(r.status), "message": r.message,
            "nfev": int(r.nfev), "iterates": its, "n_evals": len(evals), "active_mask": r.active_mask.tolist()}


def phase_m7a():
    from validation.lm_lab import historical_lm_traced, improved_lm
    from validation.explicit_lm import explicit_lm
    rows = {(r["task"]["scenario"], r["task"]["noise"], r["task"]["rep"]): r for r in load("refmodel")}
    refs = dev_refs()
    summary, traces = [], {}
    for noise in DEV_NOISES:
        for rep in range(DEV_REPS):
            data = dev_dataset("M7a", noise, rep)
            ref = A.RefModel(data)
            box = A._box(data["model"])
            lo, hi = box_arrays(box)
            for sname in ("guided", "random"):
                x0 = np.asarray(rows[("M7a", noise, rep)]["starts"][sname])
                h = historical_lm_traced(ref.resid_jac, x0, box)
                orig = explicit_lm(ref.resid_jac, x0, box)
                assert np.array_equal(orig.x, h.x) and orig.reason == h.reason, "traced copy diverged"
                fixed = improved_lm(lambda x: ref.solve(x)[3].ravel(), ref.resid_jac, x0, box,
                                    update="historical", scaling="max", bounds_mode="clip", stop="historical",
                                    lazy_jac=False, trace=True)
                trf = _trf_traced(ref, x0, box)
                Fref = refs[("M7a", noise, rep)]["ref_F"]
                dof = refs[("M7a", noise, rep)]["identifiability_truth"]["dof"]
                Fb = min(Fref, 2 * h.cost, 2 * fixed.cost, 2 * trf["cost"])
                s2 = Fb / dof
                Rh, Jh = ref.resid_jac(h.x)
                svh = np.linalg.svd(Jh, compute_uv=False)
                gh = Jh.T @ Rh
                C = ref.C(h.x)
                last = h.trace[-1] if h.trace else {}
                lam_hist = [t["lambda"] for t in h.trace]
                summary.append({
                    "noise": noise, "rep": rep, "start": sname, "x0": x0.tolist(),
                    "lm_theta": h.x.tolist(), "lm_reason": h.reason, "lm_nit": h.nit,
                    "lm_dchi2": (2 * h.cost - Fb) / s2, "lm_fixed_dchi2": (2 * fixed.cost - Fb) / s2,
                    "trf_dchi2": (2 * trf["cost"] - Fb) / s2, "trf_theta": trf["theta"],
                    "lm_at_bound": ((h.x <= lo + 1e-9) | (h.x >= hi - 1e-9)).tolist(),
                    "lm_stop_colnorms": np.linalg.norm(Jh, axis=0).tolist(),
                    "lm_stop_cond": float(svh[0] / svh[-1]) if svh[-1] > 0 else float("inf"),
                    "lm_stop_scaled_grad": float(h.scaled_gradient),
                    "lm_stop_grad": gh.tolist(),
                    "lm_stop_max_species_fraction": (C.max(axis=0) / data["c_tot"].max()).tolist(),
                    "lm_lambda_max": float(max(lam_hist)) if lam_hist else None,
                    "lm_lambda_last": float(last.get("lambda", float("nan"))),
                    "lm_rejected": int(sum(t.get("decision") == "reject" for t in h.trace)),
                    "lm_clipped_steps": int(sum(bool(t.get("clipped")) for t in h.trace)),
                    "lm_last_relative_decrease": (last.get("actual", float("nan")) / max(last.get("cost", 1), 1e-300)),
                })
                if (noise, rep) in (("low", 0), ("moderate", 0), ("low", 7)):
                    traces[f"{noise}/{rep}/{sname}"] = {"lm_hist": h.trace, "lm_maxscale": fixed.trace, "trf": trf}
    write_json("m7a_diagnosis.json", {"provenance": provenance(), "summary": summary, "traces": traces})
    g = [s for s in summary if s["start"] == "guided"]
    fail = [s for s in g if s["lm_dchi2"] >= 1]
    print(f"guided: LM-hist fails {len(fail)}/{len(g)}; with max scaling {sum(s['lm_fixed_dchi2'] >= 1 for s in g)}; "
          f"TRF {sum(s['trf_dchi2'] >= 1 for s in g)}")
    if fail:
        th = np.array([s["lm_theta"] for s in fail])
        print("LM stop theta median", np.median(th, 0), "min", th.min(0), "max", th.max(0))
        print("at bound fraction", np.mean([s["lm_at_bound"] for s in fail], 0))
        print("stop column norms median", np.median([s["lm_stop_colnorms"] for s in fail], 0))
        print("stop species max fraction median", np.median([s["lm_stop_max_species_fraction"] for s in fail], 0))
        print("reasons", {k: sum(s["lm_reason"] == k for s in fail) for k in set(s["lm_reason"] for s in fail)})
        print("scaled grad median", np.median([s["lm_stop_scaled_grad"] for s in fail]),
              "cond median", np.median([s["lm_stop_cond"] for s in fail]),
              "clipped steps median", np.median([s["lm_clipped_steps"] for s in fail]),
              "lambda max median", np.median([s["lm_lambda_max"] for s in fail]))


PHASE_INLINE["m7a"] = phase_m7a



# ---------------------------------------------------------------------------
# shared: independent reference and classification
# ---------------------------------------------------------------------------
TUNE_REPS = 10


def tune_dataset(scenario, noise, rep):
    """Selection split: same scenarios, new noise seeds (disjoint from the development set)."""
    sig = A.NOISE[noise]
    return A.make_data(scenario, sig, seed_of(10, A.SCEN_LIST.index(scenario), A.NOISE_LIST.index(noise), rep))


def reference_fit(data, box, n_sobol, seed):
    ref = A.RefModel(data)
    x, F, sols = ref.multistart(box, n_sobol=n_sobol, seed=seed)
    ident = ref.identifiability(data["log_beta"], max(data["sigma"], 2e-4))
    return {"ref_theta": None if x is None else x.tolist(), "ref_F": F, "ref_n_sobol": n_sobol,
            "ref_seed": seed, "dof": ident["dof"], "jac_cond_truth": ident["jac_cond"],
            "predicted_se_truth": ident["predicted_se"], "ref_solutions": sols}


def classify(F, theta, F_best, th_best, dof, strict_tol=0.01):
    """acceptable_objective: dchi2 < 1 with s2 = F_best / dof (a fit statistically equivalent
    to the best known); strict_parameter_agreement: additionally max|dtheta| <= strict_tol
    and dchi2 < 0.01. Neither is 'recovery of the truth' (reported separately)."""
    if F is None or not np.isfinite(F) or theta is None:
        return dict(acceptable_objective=False, strict_parameter_agreement=False, dchi2=float("nan"))
    s2 = F_best / max(dof, 1)
    d = (F - F_best) / s2 if s2 > 0 else (0.0 if F <= F_best else float("inf"))
    close = th_best is not None and float(np.max(np.abs(np.asarray(theta) - np.asarray(th_best)))) <= strict_tol
    return dict(acceptable_objective=bool(d < 1.0), strict_parameter_agreement=bool(d < 0.01 and close), dchi2=d)


def _running_min_trace(costs):
    """(evaluation index, cost) at every improvement of the running minimum."""
    out, best = [], float("inf")
    for i, c in enumerate(costs, 1):
        if np.isfinite(c) and c < best:
            best = c
            out.append((i, float(c)))
    return out


class CountingModel:
    """Wraps a residual model; records the objective of every residual evaluation."""

    def __init__(self, model):
        self.m = model
        self.costs = []

    def residual(self, x):
        r = self.m.residual(x)
        self.costs.append(float(r @ r))
        return r

    def residual_jacobian(self, x):
        r, J, info = self.m.residual_jacobian(x)
        self.costs.append(float(r @ r))
        return r, J, info

    def __getattr__(self, k):
        return getattr(self.m, k)


TRF_HPARAMS = {
    "scipy-defaults": dict(x_scale=1.0, ftol=1e-8, xtol=1e-8, gtol=1e-8),
    "scipy-defaults+jacscale": dict(x_scale="jac", ftol=1e-8, xtol=1e-8, gtol=1e-8),
    "tight": dict(x_scale=1.0, ftol=1e-12, xtol=1e-12, gtol=1e-10),
    "tight+jacscale": dict(x_scale="jac", ftol=1e-12, xtol=1e-12, gtol=1e-10),
    "very-tight+jacscale": dict(x_scale="jac", ftol=1e-15, xtol=1e-15, gtol=1e-15),
    "tight+jacscale+nfev50": dict(x_scale="jac", ftol=1e-12, xtol=1e-12, gtol=1e-10, max_nfev=50),
}


def trf_run(model, x0, box, jac="analytic", **kw):
    from hmfit_core.optimization.local import trf_fit
    cm = CountingModel(model)
    t0 = time.perf_counter()
    try:
        r = trf_fit(cm, x0, box, jac=jac, **kw)
        out = dict(theta=r.x.tolist(), rms=r.rms, success=r.success, status=r.status, message=r.message,
                   nfev=r.nfev, njev=r.njev, jacobian_source=r.jacobian_source, projected_gradient=r.projected_gradient)
    except Exception as exc:
        out = dict(error=f"{type(exc).__name__}: {exc}")
    out["seconds"] = time.perf_counter() - t0
    out["residual_evaluations"] = len(cm.costs)
    out["trace"] = _running_min_trace(cm.costs)
    out["model_stats"] = {k: v for k, v in model.stats.items() if k != "seconds"}
    out["model_seconds"] = dict(model.stats["seconds"])
    return out


@task
def t_hparams(t):
    data = tune_dataset(t["scenario"], t["noise"], t["rep"])
    box = A._box(data["model"])
    lo, hi = box_arrays(box)
    sc_i, nz_i = A.SCEN_LIST.index(t["scenario"]), A.NOISE_LIST.index(t["noise"])
    starts = {"random": rng_of(11, sc_i, nz_i, t["rep"]).uniform(lo, hi),
              "guided": guided_start(data["model"], data["c_tot"], box)}
    out = reference_fit(data, box, REF_N_SOBOL, int_seed(12, sc_i, nz_i, t["rep"]))
    ref = A.RefModel(data)
    out["fits"] = {}
    for sname, x0 in starts.items():
        for name, kw in TRF_HPARAMS.items():
            res = trf_run(prod_model(data), x0, box, **kw)
            res["F"] = ref.F(res["theta"]) if "theta" in res else None
            res.pop("trace", None)
            out["fits"][f"{name}|{sname}"] = res
    out["starts"] = {k: v.tolist() for k, v in starts.items()}
    return out


def tasks_hparams():
    return [dict(fn="t_hparams", key=f"hp/{sc}/{nz}/{r}", scenario=sc, noise=nz, rep=r,
                 weight=A.MODELS[A.SCENARIOS[sc]["model"]]["n_params"])
            for sc in DEV_SCENARIOS for nz in DEV_NOISES for r in range(TUNE_REPS)]


PHASE_TASKS["hparams"] = tasks_hparams


# ---------------------------------------------------------------------------
# Phase production: the production residual model / production optimizers
# ---------------------------------------------------------------------------
LMI_BEST = dict(update="gain", scaling="max", bounds_mode="clip", stop="projected", lazy_jac=True)


def lm_run(model, x0, box, variant):
    from validation.explicit_lm import explicit_lm
    from validation.lm_lab import improved_lm
    cm = CountingModel(model)
    scale = float(np.linalg.norm(model.YT * model.W) / np.sqrt(model.n_data))
    t0 = time.perf_counter()

    def fj(x):
        r, J, _ = cm.residual_jacobian(x)
        return r, J
    try:
        if variant == "hist":
            r = explicit_lm(fj, x0, box, residual_scale=scale)
        else:
            r = improved_lm(cm.residual, fj, x0, box, residual_scale=scale, **LMI_BEST)
        out = dict(theta=r.x.tolist(), rms=float(np.linalg.norm(r.fun)), success=bool(r.success), message=r.reason,
                   nit=int(r.nit))
    except Exception as exc:
        out = dict(error=f"{type(exc).__name__}: {exc}")
    out["seconds"] = time.perf_counter() - t0
    out["residual_evaluations"] = len(cm.costs)
    out["trace"] = _running_min_trace(cm.costs)
    out["model_stats"] = {k: v for k, v in model.stats.items() if k != "seconds"}
    out["model_seconds"] = dict(model.stats["seconds"])
    return out


def powell_run(data, opt, x0, box):
    row = A.prod_fit(data, opt, list(x0), box, keep_calls=True)
    vals = [v ** 2 for _, v in row.get("calls", [])]
    out = dict(theta=row["theta"], rms=row["rms"], success=row["success"], message=row["message"],
               seconds=row["seconds"], residual_evaluations=row["objective_calls"],
               trace=_running_min_trace(vals), hm_replaced_raw=row["hm_replaced_raw"])
    return out


PROD_METHODS = ("TRF-analytic", "TRF-2point", "TRF-3point", "TRF-analytic-kaufman", "LM-hist-analytic",
                "LMi-analytic", "powell", "nelder-mead")


@task
def t_production(t):
    from hmfit_core.optimization.local import TRF_DEFAULTS
    data = dev_dataset(t["scenario"], t["noise"], t["rep"])
    box = A._box(data["model"])
    ref = A.RefModel(data)
    starts = {"random": random_start(t["scenario"], t["rep"], box),
              "guided": guided_start(data["model"], data["c_tot"], box)}
    out = {"starts": {k: v.tolist() for k, v in starts.items()}, "fits": {}, "trf_options": dict(TRF_DEFAULTS)}
    for sname, x0 in starts.items():
        for meth in t.get("methods", PROD_METHODS):
            if meth == "TRF-analytic":
                res = trf_run(prod_model(data), x0, box)
            elif meth == "TRF-analytic-kaufman":
                res = trf_run(prod_model(data, form="kaufman"), x0, box)
            elif meth == "TRF-2point":
                res = trf_run(prod_model(data), x0, box, jac="2-point")
            elif meth == "TRF-3point":
                res = trf_run(prod_model(data), x0, box, jac="3-point")
            elif meth == "LM-hist-analytic":
                res = lm_run(prod_model(data), x0, box, "hist")
            elif meth == "LMi-analytic":
                res = lm_run(prod_model(data), x0, box, "improved")
            else:
                res = powell_run(data, meth, x0, box)
            res["F"] = ref.F(res["theta"]) if res.get("theta") is not None else None
            out["fits"][f"{meth}|{sname}"] = res
    return out


def tasks_production():
    return [dict(fn="t_production", key=f"prod/{sc}/{nz}/{r}", scenario=sc, noise=nz, rep=r,
                 weight=A.MODELS[A.SCENARIOS[sc]["model"]]["n_params"])
            for sc in DEV_SCENARIOS for nz in DEV_NOISES for r in range(DEV_REPS)]


PHASE_TASKS["production"] = tasks_production



# ---------------------------------------------------------------------------
# Phase jacobian: validation of the analytic Jacobian
# ---------------------------------------------------------------------------
def _decimal_varpro_jacobian(M, T, Y, theta, p_species, digits=50, h="1e-15"):
    """Independent 50-digit reference: Decimal Newton speciation, Decimal normal-equation
    least squares, central differences with h = 1e-15 in log10 beta (truncation ~h^2).
    Returns (R0 = Y - C E, dR0/dtheta) as floats."""
    from decimal import Decimal, getcontext
    getcontext().prec = digits
    M = np.asarray(M, int)
    n, s = M.shape
    LN10 = Decimal(10).ln()
    Yd = [[Decimal(float(v)) for v in row] for row in np.asarray(Y)]

    def speciate(lnK):
        out = []
        for row in np.asarray(T, float):
            keep_c = [i for i in range(n) if row[i] > 0]
            keep_s = [j for j in range(s) if all(M[i, j] == 0 or row[i] > 0 for i in range(n))]
            Td = {i: Decimal(float(row[i])) for i in keep_c}
            u = {i: Td[i].ln() for i in keep_c}
            for _ in range(500):
                c = {j: (lnK[j] + sum(M[i, j] * u[i] for i in keep_c)).exp() for j in keep_s}
                r = {i: Td[i] - sum(M[i, j] * c[j] for j in keep_s) for i in keep_c}
                if max(abs(r[i]) / Td[i] for i in keep_c) < Decimal("1e-45"):
                    break
                H = [[sum(M[i, j] * M[k, j] * c[j] for j in keep_s) for k in keep_c] for i in keep_c]
                b = [r[i] for i in keep_c]
                du = _dsolve(H, b)
                big = max(abs(x) for x in du)
                if big > 1:
                    du = [x / big for x in du]
                u = {i: u[i] + du[q] for q, i in enumerate(keep_c)}
            else:
                raise RuntimeError("decimal speciation did not converge")
            full = [Decimal(0)] * s
            for j in keep_s:
                full[j] = (lnK[j] + sum(M[i, j] * u[i] for i in keep_c)).exp()
            out.append(full)
        return out

    def resid(th):
        lnK = [Decimal(0)] * s
        for q, j in enumerate(p_species):
            lnK[j] = th[q] * LN10
        Cf = speciate(lnK)
        cols = [j for j in range(s) if j in ABS_COLS]
        C = [[row[j] for j in cols] for row in Cf]
        k = len(cols)
        G = [[sum(C[i][a] * C[i][b] for i in range(len(C))) for b in range(k)] for a in range(k)]
        R = []
        E = []
        for w in range(len(Yd[0])):
            rhs = [sum(C[i][a] * Yd[i][w] for i in range(len(C))) for a in range(k)]
            E.append(_dsolve([row[:] for row in G], rhs))
        for i in range(len(C)):
            R.append([Yd[i][w] - sum(C[i][a] * E[w][a] for a in range(k)) for w in range(len(Yd[0]))])
        return R

    th = [Decimal(float(v)) for v in theta]
    hd = Decimal(h)
    R0 = resid(th)
    J = []
    for q in range(len(th)):
        tp = list(th)
        tm = list(th)
        tp[q] += hd
        tm[q] -= hd
        Rp, Rm = resid(tp), resid(tm)
        J.append([float((Rp[i][w] - Rm[i][w]) / (2 * hd)) for i in range(len(R0)) for w in range(len(R0[0]))])
    return np.array([[float(v) for v in row] for row in R0]), np.array(J).T


ABS_COLS = ()


def _dsolve(A, b):
    n = len(b)
    A = [list(row) + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(A[r][c]))
        A[c], A[piv] = A[piv], A[c]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c] / A[c][c]
                A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return [A[i][n] / A[i][i] for i in range(n)]


def _directional_sweep(model, theta, J, rng, hs=tuple(10.0 ** -k for k in range(1, 11))):
    v = rng.normal(size=theta.size)
    v /= np.linalg.norm(v)
    Jv = J @ v
    errs = []
    for h in hs:
        fd = (model.residual(theta + h * v) - model.residual(theta - h * v)) / (2 * h)
        errs.append(float(np.linalg.norm(Jv - fd) / max(np.linalg.norm(Jv), 1e-300)))
    i = int(np.argmin(errs))
    return {"h": list(hs), "rel_err": errs, "min_rel_err": errs[i], "h_at_min": hs[i],
            "abs_Jv_norm": float(np.linalg.norm(Jv))}


def _rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


JAC_SCENARIOS = ("M1-lb3", "M2-neg", "M2-stat-corr", "M2-pos-poor", "M3", "M4", "M4-poor", "M5", "M5-poor",
                 "M6", "M6-poor", "M7a", "M7b")


def _jac_points(data, box):
    lo, hi = box_arrays(box)
    g = guided_start(data["model"], data["c_tot"], box)
    truth = np.asarray(data["log_beta"], float)
    return {"initial(guided)": g, "intermediate": 0.5 * (g + truth), "near-optimum": truth + 0.01,
            "near-lower-bound": lo + 0.05, "near-upper-bound": hi - 0.05}


def phase_jacobian():
    from hmfit_core.optimization.sensitivities import batched_log_sensitivity
    from hmfit_core.optimization.varpro import ols_varpro_jacobian
    from validation.profile_jacobian import spectral_profile_jacobian
    rng = rng_of(20)
    rows = []
    for sc in JAC_SCENARIOS:
        for noise in ("none", "low"):
            data = A.make_data(sc, A.NOISE[noise], seed_of(21, A.SCEN_LIST.index(sc)) if noise != "none" else None)
            box = A._box(data["model"])
            ref = A.RefModel(data)
            sq = math.sqrt(data["y"].size)
            for pname, th in _jac_points(data, box).items():
                row = {"scenario": sc, "noise": noise, "point": pname, "theta": th.tolist()}
                try:
                    m = prod_model(data)
                    r, J, info = m.residual_jacobian(th)
                    row["path"] = info.get("path")
                    Rr, Jr = ref.resid_jac(th)
                    Jr = -Jr / sq
                    row["vs_independent_rel"] = _rel(J, Jr)
                    row["residual_vs_independent_rel"] = _rel(r, -Rr / sq)
                    # same concentrations: isolates the derivative algebra from the speciation tolerance
                    Cf = ref.C(th)
                    B = np.zeros((Cf.shape[1], th.size))
                    B[ref.pspec, np.arange(th.size)] = 1.0
                    dCf, _, cond = batched_log_sensitivity(ref.M, Cf, B)
                    dC = np.moveaxis(dCf[:, ref.keep, :], 2, 0)
                    R0, _, J0, vinfo = ols_varpro_jacobian(Cf[:, ref.keep], dC, ref.y)
                    _, Jr_raw = ref.resid_jac(th)
                    row["same_C_algebra_rel"] = _rel(J0, Jr_raw)
                    row["sensitivity_vs_independent_rel"] = _rel(dCf, A.indep_dspec(ref.M, Cf, ref.pspec))
                    row["sensitivity_condition"] = cond
                    row["rank_deficient"] = vinfo["rank_deficient"]
                    row["C_condition"] = vinfo["condition"]
                    # Kaufman: the term it omits
                    _, _, JK, _ = ols_varpro_jacobian(Cf[:, ref.keep], dC, ref.y, form="kaufman")
                    row["kaufman_vs_full_rel"] = _rel(JK, J0)
                    # historical: finite-difference dC (centered) + validation/profile_jacobian
                    h = np.cbrt(np.finfo(float).eps) * np.maximum(np.abs(th), 1.0)
                    dC_fd = np.stack([(ref.C(th + h[q] * np.eye(th.size)[q])[:, ref.keep]
                                       - ref.C(th - h[q] * np.eye(th.size)[q])[:, ref.keep]) / (2 * h[q])
                                      for q in range(th.size)])
                    Cabs = Cf[:, ref.keep]
                    E = np.linalg.lstsq(Cabs, ref.y, rcond=None)[0]
                    try:
                        Jh = spectral_profile_jacobian(Cabs, dC_fd, ref.y, E, np.ones(ref.y.shape[1]),
                                                       solver_mode="soft_penalty", mu=0.0)
                        row["historical_profile_fdC_vs_analytic_rel"] = _rel(Jh, -J0)
                    except ValueError as exc:
                        row["historical_profile_error"] = str(exc)
                    row["sweep"] = _directional_sweep(m, th, J, rng)
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                rows.append(row)
    # 50-digit references
    global ABS_COLS
    dec = []
    for sc, pts in (("M1-lb3", ("initial(guided)", "near-optimum", "near-lower-bound")),
                    ("M2-neg", ("initial(guided)", "near-optimum")), ("M6", ("intermediate",)),
                    ("M5", ("near-lower-bound",)), ("M2-pos-poor", ("near-lower-bound",))):
        data = A.make_data(sc, A.NOISE["low"], seed_of(21, A.SCEN_LIST.index(sc)))
        box = A._box(data["model"])
        ref = A.RefModel(data)
        ABS_COLS = tuple(ref.keep)
        sq = math.sqrt(data["y"].size)
        for pname in pts:
            th = _jac_points(data, box)[pname]
            t0 = time.perf_counter()
            R0d, Jd = _decimal_varpro_jacobian(ref.M, ref.T, ref.y, th, ref.pspec)
            m = prod_model(data)
            r, J, _ = m.residual_jacobian(th)
            Cf = ref.C(th)
            B = np.zeros((Cf.shape[1], th.size))
            B[ref.pspec, np.arange(th.size)] = 1.0
            dCf, _, _ = batched_log_sensitivity(ref.M, Cf, B)
            _, _, J0, _ = ols_varpro_jacobian(Cf[:, ref.keep], np.moveaxis(dCf[:, ref.keep, :], 2, 0), ref.y)
            dec.append({"scenario": sc, "point": pname, "theta": th.tolist(), "seconds": time.perf_counter() - t0,
                        "production_vs_decimal_rel": _rel(J, -Jd / sq),
                        "algebra_on_float64_C_vs_decimal_rel": _rel(J0, Jd),
                        "independent_refmodel_vs_decimal_rel": _rel(ref.resid_jac(th)[1], Jd),
                        "C_condition": float(np.linalg.cond(Cf[:, ref.keep]))})
    reg = phase_jacobian_regimes()
    write_json("jacobian_validation.json", {"provenance": provenance(), "points": rows, "decimal_reference": dec,
                                            "regimes": reg})
    ok = [r for r in rows if "error" not in r]
    print(f"points {len(rows)}, errors {len(rows) - len(ok)}")
    for k in ("vs_independent_rel", "same_C_algebra_rel", "sensitivity_vs_independent_rel", "kaufman_vs_full_rel",
              "historical_profile_fdC_vs_analytic_rel"):
        v = [r[k] for r in ok if k in r]
        print(f"{k:42s} min {min(v):.2e} median {np.median(v):.2e} max {max(v):.2e}")
    v = [r["sweep"]["min_rel_err"] for r in ok]
    print(f"directional FD sweep best rel err: median {np.median(v):.2e} max {max(v):.2e}")
    for d in dec:
        print(d)
    for g in reg:
        print({k: g[k] for k in g if k not in ("sweep",)})


def phase_jacobian_regimes():
    """Analytic Jacobian of the production residual under estimator settings (vs FD sweeps)."""
    from hmfit_core.processors import spectroscopy_processor as sp
    rng = rng_of(22)
    out = []

    def check(label, data, th, **est):
        m = prod_model(data, **est)
        try:
            r, J, info = m.residual_jacobian(th)
            sw = _directional_sweep(m, th, J, rng)
            # objective identity with the production objective function
            solver = m.solver
            state = sp._new_objective_state(th)
            opts = {k: v for k, v in A.OLS_SPECTRO.items()}
            opts.update({k: v for k, v in est.items() if k not in ("model_settings", "solver_param_transform",
                                                                     "solver_model_settings", "form")})
            W = opts.pop("weights_row", np.ones((1, data["y"].shape[1])))
            f = sp._evaluate_spectro_objective(th, solver=solver, y_transposed=np.asarray(data["y"], float),
                                               weights_row=W, objective_state=state, **opts)
            # FD Jacobian with a moderate step for a matrix-level comparison
            _, Jfd = m._fd_jacobian(th)
            out.append({"regime": label, "jacobian_source": info["jacobian_source"], "path": info.get("path"),
                        "reason": info.get("reason"), "objective_identity_rel": abs(np.linalg.norm(r) - f) / f,
                        "vs_fd_matrix_rel": _rel(J, Jfd), "sweep": sw, "min_sweep_rel": sw["min_rel_err"]})
        except Exception as exc:
            out.append({"regime": label, "error": f"{type(exc).__name__}: {exc}"})

    d2 = A.make_data("M2-neg", A.NOISE["low"], seed_of(23))
    th2 = np.asarray(d2["log_beta"]) + 0.2
    nw = d2["y"].shape[1]
    check("OLS", d2, th2)
    check("wavelength weights", d2, th2, weights_row=rng.uniform(0.5, 2.0, (1, nw)))
    check("per-observation weights", d2, th2, weights_row=rng.uniform(0.5, 2.0, d2["y"].shape))
    check("per-observation weights with zeros", d2, th2,
          weights_row=np.where(rng.uniform(size=d2["y"].shape) < 0.1, 0.0, rng.uniform(0.5, 2.0, d2["y"].shape)))
    check("Kaufman form (OLS)", d2, th2, form="kaufman")
    # negative absorptivities: a species with a zero spectrum plus noise
    d_neg = A.make_data("M2-neg", A.NOISE["moderate"] * 5, seed_of(24))
    d_neg["y"] = d_neg["y"] - 0.3 * np.outer(d_neg["C_true"][:, 3], A.species_eps(A.MODELS["M2"])[3])
    thn = np.asarray(d_neg["log_beta"]) + 0.1
    check("soft penalty legacy mu=1e-2 (negatives)", d_neg, thn, eps_mu=1e-2)
    check("soft penalty legacy mu=1e-2, per-observation weights", d_neg, thn, eps_mu=1e-2,
          weights_row=rng.uniform(0.5, 2.0, d_neg["y"].shape))
    check("soft penalty absolute mu=1e-2", d_neg, thn, eps_mu=1e-2, weight_regularization_mode="absolute")
    check("soft penalty absolute mu=1e-2, wavelength weights", d_neg, thn, eps_mu=1e-2,
          weight_regularization_mode="absolute", weights_row=rng.uniform(0.5, 2.0, (1, nw)))
    check("NNLS hard", d_neg, thn, eps_solver_mode="nnls_hard")
    check("NNLS hard absolute", d_neg, thn, eps_solver_mode="nnls_hard", weight_regularization_mode="absolute")
    L = sp._build_smoothness_laplacian(nw)
    check("smoothing (absolute, alpha=1e-3)", d2, th2, alpha_smooth=1e-3, smooth_matrix=L,
          weight_regularization_mode="absolute")
    check("soft bound (relative lower bound)", d_neg, thn, eps_solver_mode="soft_bound", delta_mode="relative",
          eps_mu=1e-2)
    d4 = A.make_data("M4", A.NOISE["low"], seed_of(25))
    th4 = np.asarray(d4["log_beta"]) + 0.15
    check("grouped absorptivities (HG with HG2)", d4, th4,
          abs_group_map=np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float))
    check("Step by step", d4, np.diff(np.concatenate([[0], th4])), model_settings="Step by step")
    d2s = A.make_data("M2-pos", A.NOISE["low"], seed_of(26))
    check("Non-cooperative (1 parameter)", d2s, np.array([4.2]), model_settings="Non-cooperative")
    T = np.array([[1.0, 0.0], [1.0, 1.0]])
    check("reaction transform (log beta = T theta)", d2, np.array([5.1, 2.6]), solver_param_transform=T)
    d6 = A.make_data("M6", A.NOISE["low"], seed_of(27))
    check("non-absorbing species (M6)", d6, np.asarray(d6["log_beta"]) - 0.3)
    d7 = A.make_data("M7b", A.NOISE["low"], seed_of(28))
    check("zero totals + non-absorbing (M7b)", d7, np.asarray(d7["log_beta"]) + 0.2)
    # trace concentrations: totals x 1e-6, constants +6 per bond (same binding)
    dt = A.make_data("M2-neg", 0.0)
    dt["c_tot"] = dt["c_tot"] * 1e-6
    dt["y"] = dt["y"] * 1e-6 + rng.normal(scale=2e-10, size=dt["y"].shape)
    check("trace totals (x1e-6)", dt, np.asarray(dt["log_beta"]) + np.array([6.0, 12.0]) + 0.1)
    return out


PHASE_INLINE["jacobian"] = phase_jacobian



# ---------------------------------------------------------------------------
# Phase strategies: initialization, multi-start, profile search, Auto
# ---------------------------------------------------------------------------
def _search_problem(data, box, x_manual, seed, jac="analytic", local="trf", guided=True):
    from hmfit_core.optimization.local import trf_local
    from hmfit_core.optimization.search import Candidate, SearchProblem
    model = prod_model(data)
    if local == "trf":
        loc = trf_local(model, box, jac=jac)
    else:
        def loc(x0, label):
            row = A.prod_fit(data, local, list(x0), box)
            return Candidate(np.asarray(row["theta"], float), row["rms"], label,
                             {"success": row["success"], "objective_evaluations": row["objective_calls"],
                              "returned_start": bool(np.allclose(row["theta"], x0, rtol=0, atol=0))})
    g = guided_start(data["model"], data["c_tot"], box) if guided else None
    return SearchProblem(model.objective, loc, box, x_manual, guided=g, seed=seed, n_obs=data["y"].size,
                         n_linear=len(data["absorbing"]) * data["y"].shape[1]), model


def _strategy_record(res, ref):
    return {"theta": res.best.theta.tolist(), "rms": res.best.rms, "F": ref.F(res.best.theta),
            "evals": res.objective_evaluations, "local_runs": res.local_runs, "seconds": res.seconds,
            "alternatives": res.alternatives[:5], "flags": res.flags, "log": res.log[-6:]}


def _lm_multistart(data, starts, box):
    best = None
    ev, sec = 0, 0.0
    for x0 in starts:
        r = lm_run(prod_model(data), x0, box, "hist")
        ev += r["residual_evaluations"]
        sec += r["seconds"]
        if "theta" in r and (best is None or r["rms"] < best["rms"]):
            best = r
    return best, ev, sec


@task
def t_strategies(t):
    from hmfit_core.optimization import search as S
    out = {"strategies": {}}
    if t["family"] == "md":
        data = dev_dataset(t["scenario"], t["noise"], t["rep"])
        box = A._box(data["model"])
        x_manual = random_start(t["scenario"], t["rep"], box)      # an uninformed manual guess
    else:
        noisy = t["rep"] is not None
        data = A._p5_data(t["rep"] if noisy else None)
        data = dict(model=A.MODELS["M1"], c_tot=data["c_tot"], y=data["y"], absorbing=[0, 1, 2],
                    log_beta=np.array([4.0]), sigma=A.P5_SIGMA if noisy else 0.0)
        box = [tuple(t["box"])]
        x_manual = np.array([A._p5_start(t["rep"] if noisy else t["s"], tuple(t["box"]), noisy)])
    seed = int_seed(30, abs(hash_free_key(t["key"])))
    ref = A.RefModel(data)
    out["seed"] = seed
    out["x_manual"] = x_manual.tolist()

    def run(name, fn):
        try:
            out["strategies"][name] = fn()
        except Exception as exc:
            out["strategies"][name] = {"error": f"{type(exc).__name__}: {exc}"}

    def strat(fn, **kw):
        p, _ = _search_problem(data, box, x_manual, seed, **{k: v for k, v in kw.items() if k in ("jac", "local")})
        return _strategy_record(fn(p), ref)
    run("TRF|manual", lambda: strat(lambda p: S.run_local(p, "manual")))
    run("TRF|guided", lambda: strat(lambda p: S.run_local(p, "guided")))
    run("Auto(TRF)", lambda: strat(S.run_auto))
    if t["family"] == "md":
        run("TRF|5 guided", lambda: strat(lambda p: S.run_multistart(p, S.guided_perturbed_starts(p, 5),
                                                                       include_manual=False)))
        run("TRF|5 Sobol", lambda: strat(lambda p: S.run_multistart(p, S.sobol_starts(p, 5), include_manual=False)))
        run("TRF|10 Sobol", lambda: strat(lambda p: S.run_multistart(p, S.sobol_starts(p, 10), include_manual=False)))
        run("TRF|10 random", lambda: strat(lambda p: S.run_multistart(p, S.random_starts(p, 10),
                                                                        include_manual=False)))
        run("TRF|global+local", lambda: strat(S.run_global))

        def lm5():
            p, _ = _search_problem(data, box, x_manual, seed)
            b, ev, sec = _lm_multistart(data, S.guided_perturbed_starts(p, 5), box)
            return {"theta": b["theta"], "rms": b["rms"], "F": ref.F(b["theta"]), "evals": ev, "seconds": sec}
        run("LM-hist|5 guided", lm5)

        def lm1():
            b, ev, sec = _lm_multistart(data, [guided_start(data["model"], data["c_tot"], box)], box)
            return {"theta": b["theta"], "rms": b["rms"], "F": ref.F(b["theta"]), "evals": ev, "seconds": sec}
        run("LM-hist|guided", lm1)
        run("Powell|guided", lambda: strat(lambda p: S.run_local(p, "guided"), local="powell"))
        run("Powell|5 guided", lambda: strat(lambda p: S.run_multistart(p, S.guided_perturbed_starts(p, 5),
                                                                          include_manual=False), local="powell"))
    else:
        for h in (0.5, 0.25, 0.10, 0.05):
            run(f"Profile h={h:g}", lambda h=h: strat(lambda p: S.run_profile(p, h=h)))
        run("Powell|manual", lambda: strat(lambda p: S.run_local(p, "manual"), local="powell"))
        run("Powell|guided", lambda: strat(lambda p: S.run_local(p, "guided"), local="powell"))
        # 1-D reference: dense scan of the independent objective + bounded Brent around each dip
        from scipy.optimize import minimize_scalar
        lo, hi = box[0]
        g = np.linspace(lo, hi, 2001)
        v = np.array([ref.F([x]) for x in g])
        cands = []
        for k in range(1, g.size - 1):
            if v[k] <= v[k - 1] and v[k] <= v[k + 1]:
                r = minimize_scalar(lambda x: ref.F([x]), bounds=(g[k - 1], g[k + 1]), method="bounded",
                                    options={"xatol": 1e-12})
                cands.append((float(r.fun), float(r.x)))
        cands += [(float(v[0]), lo), (float(v[-1]), hi)]
        Fb, xb = min(cands)
        out["ref_F"], out["ref_theta"], out["dof"] = Fb, [xb], data["y"].size - 3 * data["y"].shape[1] - 1
        out["ref_minima"] = sorted(cands)[:6]
    out["truth"] = [float(v) for v in data["log_beta"]]
    return out


def hash_free_key(key):
    import hashlib
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")


def tasks_strategies():
    tasks = []
    for sc in DEV_SCENARIOS:
        for nz in DEV_NOISES:
            for r in range(DEV_REPS):
                tasks.append(dict(fn="t_strategies", key=f"st/md/{sc}/{nz}/{r}", family="md", scenario=sc, noise=nz,
                                  rep=r, weight=3 * A.MODELS[A.SCENARIOS[sc]["model"]]["n_params"]))
    for box in A.P5_NOISY_BOXES:
        for r in range(A.P5_REPS):
            tasks.append(dict(fn="t_strategies", key=f"st/1d/{box}/{r}", family="1d", box=list(box), rep=r, s=None,
                              weight=1.0))
        for s_ in range(8):
            tasks.append(dict(fn="t_strategies", key=f"st/1d-nf/{box}/{s_}", family="1d", box=list(box), rep=None,
                              s=s_, weight=1.0))
    return tasks


PHASE_TASKS["strategies"] = tasks_strategies



# ---------------------------------------------------------------------------
# Phase confirm: confirmatory campaign (protocol registered before running)
# ---------------------------------------------------------------------------
M8 = A._model(("H", "G"), [(1, 1), (1, 2), (2, 1), (2, 2), (1, 3)], ["HG", "HG2", "H2G", "H2G2", "HG3"])
CONFIRM_BANDS = dict(A.BANDS_DISTINCT, HG3=(520, 2200, 38))


def _conf_eps(model, variant="distinct"):
    rows = []
    for j, name in enumerate(model["species"]):
        if j in model["nas"]:
            continue
        c, a, w = CONFIRM_BANDS[name]
        if variant == "overlap" and name in ("HG", "HG2"):
            c, w = (360, 30) if name == "HG" else (378, 32)
        if variant == "correlated" and name == "HG2":
            rows.append(1.8 * A._gauss(*CONFIRM_BANDS["HG"]) + A._gauss(380, 60, 22))
            continue
        rows.append(A._gauss(c, a, w))
    return np.vstack(rows)


def _conf_design(kind):
    tit = lambda h, gmax, n: np.column_stack([np.full(n, h), np.linspace(0.0, gmax, n)])  # noqa: E731
    if kind == "1:1":
        return tit(2e-4, 1e-3, 14)
    if kind == "HG":                    # two-component, forward + reverse titration
        return np.vstack([tit(4e-4, 3.2e-3, 15), np.column_stack([np.linspace(0, 2e-3, 11), np.full(11, 4e-4)])])
    if kind == "HG-poor":
        return tit(1e-3, 6e-4, 9)
    if kind == "dilute":
        return np.vstack([tit(2e-5, 1.6e-4, 15), np.column_stack([np.linspace(0, 1e-4, 11), np.full(11, 2e-5)])])
    if kind == "concentrated":
        return np.vstack([tit(8e-3, 6.4e-2, 15), np.column_stack([np.linspace(0, 4e-2, 11), np.full(11, 8e-3)])])
    if kind == "dimer":
        return np.vstack([np.column_stack([np.geomspace(1e-4, 2e-2, 12), np.zeros(12)]), tit(2e-3, 6e-3, 10)])
    if kind == "competition":
        a = np.column_stack([np.full(12, 3e-4), np.linspace(0, 2e-3, 12), np.zeros(12)])
        b = np.column_stack([np.full(14, 3e-4), np.full(14, 6e-4), np.linspace(0, 6e-3, 14)])
        return np.vstack([a, b])
    if kind == "acid":
        return np.asarray([(4e-4, g, p) for g in (0.0, 8e-4, 3e-3) for p in np.linspace(0, 1.2e-3, 11)])
    raise ValueError(kind)


#: name: (model, true log beta (overall, Free), design, spectral variant, parameterization, box rule, fixed)
CONFIRM_SCENARIOS = {
    "C01 1:1": ("M1", [5.0], "1:1", "distinct", "Free", "wide", None),
    "C02 1:2": ("M2", [4.3, 7.3], "HG", "distinct", "Free", "wide", None),
    "C03 2:1": ("M3", [4.8, 8.5], "HG", "distinct", "Free", "wide", None),
    "C04 HG+HG2+H2G": ("M4", [4.0, 7.2, 7.0], "HG", "distinct", "Free", "wide", None),
    "C05 self-association": ("M5", [3.5, 2.5], "dimer", "distinct", "Free", "wide", None),
    "C06 competition (non-absorbing)": ("M6", [6.0, 4.0], "competition", "distinct", "Free", "wide", None),
    "C07 M7a": ("M7a", [5.0, 9.0, 8.5, 13.0], "HG", "distinct", "Free", "wide", None),
    "C08 M7b (protonation, zero totals)": ("M7b", [5.5, 9.5, 5.0, 10.0], "acid", "distinct", "Free", "wide", None),
    "C09 five constants": ("M8", [4.5, 8.0, 7.5, 12.0, 10.5], "HG", "distinct", "Free", "wide", None),
    "C10 1:2 overlapped spectra": ("M2", [4.5, 8.4], "HG", "overlap", "Free", "wide", None),
    "C11 1:2 correlated spectra": ("M2", [4.5, 8.4], "HG", "correlated", "Free", "wide", None),
    "C12 M4 with H2G fixed": ("M4", [4.0, 7.2, 7.0], "HG", "distinct", "Free", "wide", [False, False, True]),
    "C13 1:2 Step by step": ("M2", [4.3, 7.3], "HG", "distinct", "Step by step", "wide", None),
    "C14 1:2 Non-cooperative": ("M2", [4.6, 4.6 + 4.6 - math.log10(4.0)], "HG", "distinct", "Non-cooperative",
                                "wide", None),
    "C15 weakly identifiable M4": ("M4", [4.0, 7.2, 7.0], "HG-poor", "distinct", "Free", "wide", None),
    "C16 dilute scale": ("M2", [5.6, 9.9], "dilute", "distinct", "Free", "wide", None),
    "C17 strong binding": ("M2", [7.0, 11.0], "HG", "distinct", "Free", "wide", None),
    "C18 weak binding, concentrated": ("M2", [2.5, 4.0], "concentrated", "distinct", "Free", "wide", None),
    "C19 M4 physical bounds": ("M4", [4.0, 7.2, 7.0], "HG", "distinct", "Free", "physical", None),
    "C20 1:2 heteroscedastic": ("M2", [4.3, 7.3], "HG", "distinct", "Free", "wide", None),
}
CONFIRM_MODELS = dict(A.MODELS, M8=M8)
CONFIRM_NOISES = ("low", "moderate")
CONFIRM_REPS = 100
CONFIRM_DETERMINISTIC = ("C04 HG+HG2+H2G", "C07 M7a", "C08 M7b (protonation, zero totals)", "C09 five constants")
CONFIRM_DET_STARTS = 20
CONFIRM_FINALISTS = ("TRF-analytic|guided", "TRF-analytic|manual", "TRF-analytic|5 guided", "Auto(TRF)",
                     "TRF-2point|guided", "LMi-analytic|guided", "Powell|guided", "Powell|manual")
CONFIRM_PROTOCOL = {
    "registered_in": "docs/TRF_CONFIRMATORY_VALIDATION.md (committed before the campaign ran)",
    "seed_base": SEED_BASE, "seed_words": "data 40, manual start 41, strategies 42, reference 43, det. starts 44",
    "reference": f"independent RefModel TRF from {REF_N_SOBOL} scrambled Sobol starts (+ best of all fits)",
    "acceptable_objective": "dchi2 < 1, s2 = F_best / dof",
    "strict_parameter_agreement": "dchi2 < 0.01 and max|theta - theta_best| <= 0.01",
    "truth_recovery": "max |theta - theta_true| / SE_pred(truth) <= 3 (noisy); <= 1e-3 absolute (noise-free)",
    "noise": {"low": 2e-4, "moderate": 2e-3, "heteroscedastic (C20)": "sigma_ij = 2e-4 + 0.01 |signal_ij|"},
    "manual start": "uniform in the box (an uninformed user guess), never the truth",
}


def conf_box(model, rule, parameterization="Free"):
    """Box in the parameterization's own units: overall log beta (Free) scales with the bond
    count; stepwise log K (Step by step) and log K1 (Non-cooperative) do not."""
    bonds = [max(b, 1) for b in model["bonds"]]
    if parameterization == "Non-cooperative":
        bonds = [1]
    elif parameterization == "Step by step":
        bonds = [1] * len(bonds)
    if rule == "physical":
        return [(0.0, 7.0 * b) for b in bonds]
    return [(-1.0, 9.0 * b) for b in bonds]


def conf_dataset(name, noise, rep):
    mname, lb, design, variant, param, rule, fixed = CONFIRM_SCENARIOS[name]
    model = CONFIRM_MODELS[mname]
    T = _conf_design(design)
    C, ok = A.indep_speciation(model["M"], A.species_logbeta(model, lb), T)
    if not ok:
        raise RuntimeError(f"independent speciation failed for {name}")
    keep = [j for j in range(C.shape[1]) if j not in model["nas"]]
    E = _conf_eps(model, variant)
    signal = C[:, keep] @ E
    si = list(CONFIRM_SCENARIOS).index(name)
    rng = rng_of(40, si, CONFIRM_NOISES.index(noise) if noise in CONFIRM_NOISES else 9, rep)
    sig = 0.0 if noise == "none" else A.NOISE[noise]
    if name.startswith("C20") and noise != "none":
        scale = sig + 0.01 * np.abs(signal)
    else:
        scale = sig
    noise_m = rng.normal(size=signal.shape) * scale
    return dict(scenario=name, model=model, c_tot=T, C_true=C, E_true=E, y=signal + noise_m, signal=signal,
                sigma=float(sig), log_beta=np.asarray(lb, float), absorbing=keep, parameterization=param,
                box=conf_box(model, rule, param), fixed=fixed)


def _theta_from_logbeta(data, lb):
    if data["parameterization"] == "Step by step":
        return np.diff(np.concatenate([[0.0], lb]))
    if data["parameterization"] == "Non-cooperative":
        return np.array([lb[0]])
    return np.asarray(lb, float)


def _conf_model(data, jacobian="auto"):
    return prod_model(data, jacobian=jacobian, model_settings=data["parameterization"])


class _ParamRef:
    """RefModel in the scenario's parameterization (Free log beta = L theta + c)."""

    def __init__(self, data):
        self.ref = A.RefModel(data)
        p = data["parameterization"]
        n = len(data["log_beta"])
        if p == "Step by step":
            self.L, self.c = np.tril(np.ones((n, n))), np.zeros(n)
        elif p == "Non-cooperative":
            self.L = np.arange(1, n + 1, dtype=float)[:, None]
            self.c = np.cumsum(np.log10([(n - j + 1.0) / (j * n) for j in range(1, n + 1)]))
        else:
            self.L, self.c = np.eye(n), np.zeros(n)

    def lb(self, th):
        return self.L @ np.asarray(th, float) + self.c

    def F(self, th):
        return self.ref.F(self.lb(th))

    def resid_jac(self, th):
        r, J = self.ref.resid_jac(self.lb(th))
        return r, J @ self.L

    def solve(self, th):
        return self.ref.solve(self.lb(th))


def conf_reference(data, box, fixed, seed, n_sobol=REF_N_SOBOL):
    from scipy.optimize import least_squares
    from scipy.stats import qmc
    pr = _ParamRef(data)
    lo, hi = box_arrays(box)
    th_true = _theta_from_logbeta(data, data["log_beta"])
    free = np.ones(lo.size, bool) if fixed is None else ~np.asarray(fixed, bool)
    starts = qmc.scale(qmc.Sobol(int(free.sum()), scramble=True, seed=seed).random(n_sobol), lo[free], hi[free])
    best, sols = (None, np.inf), []
    for z0 in starts:
        def fun(z):
            th = th_true.copy()
            th[free] = z
            return pr.resid_jac(th)[0]

        def jac(z):
            th = th_true.copy()
            th[free] = z
            return pr.resid_jac(th)[1][:, free]
        try:
            r = least_squares(fun, np.clip(z0, lo[free] + 1e-9, hi[free] - 1e-9), jac=jac,
                              bounds=(lo[free], hi[free]), method="trf", x_scale="jac", xtol=1e-12, ftol=1e-14,
                              gtol=1e-12, max_nfev=400)
        except Exception:
            continue
        th = th_true.copy()
        th[free] = r.x
        F = float(np.sum(r.fun ** 2))
        sols.append((th.tolist(), F))
        if F < best[1]:
            best = (th, F)
    R, J = pr.resid_jac(th_true)
    J = J[:, free]
    sig = max(data["sigma"], 2e-4)
    try:
        se = np.full(lo.size, np.nan)
        se[free] = np.sqrt(np.diag(np.linalg.inv(J.T @ J))) * sig
    except np.linalg.LinAlgError:
        se = np.full(lo.size, np.inf)
    sv = np.linalg.svd(J, compute_uv=False)
    dof = data["y"].size - len(data["absorbing"]) * data["y"].shape[1] - int(free.sum())
    return {"ref_theta": None if best[0] is None else best[0].tolist(), "ref_F": best[1], "dof": dof,
            "se_truth": se.tolist(), "jac_cond_truth": float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf"),
            "n_distinct_ref_minima": len({tuple(np.round(t, 2)) for t, F in sols if F < best[1] * 1.5 + 1e-30})}


def _fit_record(theta, rms, pr, extra):
    out = {"theta": [float(v) for v in theta], "rms": float(rms), "F": pr.F(theta)}
    out.update(extra)
    return out


@task
def t_confirm(t):
    from hmfit_core.optimization import search as S
    from hmfit_core.optimization.local import trf_fit, trf_local
    from hmfit_core.optimization.search import SearchProblem, guided_parameters
    name, noise, rep = t["scenario"], t["noise"], t["rep"]
    si = list(CONFIRM_SCENARIOS).index(name)
    ni = CONFIRM_NOISES.index(noise) if noise in CONFIRM_NOISES else 9
    data = conf_dataset(name, noise, rep)
    box, fixed = data["box"], data["fixed"]
    lo, hi = box_arrays(box)
    pr = _ParamRef(data)
    th_true = _theta_from_logbeta(data, data["log_beta"])
    n = th_true.size
    fmask = np.zeros(n, bool) if fixed is None else np.asarray(fixed, bool)
    manual = rng_of(41, si, ni, rep).uniform(lo, hi)
    manual[fmask] = th_true[fmask]                 # the researcher's fixed value (known externally)
    # guided start: model and totals only (the truth is never passed)
    g = guided_parameters(data["model"]["M"], data["c_tot"], model_settings=data["parameterization"], n_params=n)
    g = np.clip(g, lo, hi)
    g[fmask] = manual[fmask]
    out = {"ref": conf_reference(data, box, fixed, int_seed(43, si, ni, rep)), "fits": {},
           "x_manual": manual.tolist(), "x_guided": g.tolist(), "truth": th_true.tolist(),
           "guided_coincides_with_truth": bool(np.max(np.abs((g - th_true)[~fmask])) < 0.05)}
    seed = int_seed(42, si, ni, rep)
    bounds = [(lo[i], hi[i]) if not fmask[i] else (manual[i], manual[i]) for i in range(n)]

    def problem(local="trf", jac="analytic"):
        model = _conf_model(data)
        if local == "trf":
            loc = trf_local(model, bounds, jac=jac)
        else:
            def loc(x0, label):
                st = A.payload_for(data, local, list(x0), bounds)
                st.update(model_settings=data["parameterization"], solver_model_settings=data["parameterization"])
                from hmfit_core.processors import spectroscopy_processor as sp
                rr = sp._run_spectro_single_start(**st)
                return S.Candidate(np.asarray(rr["run_k"], float), float(rr["run_rms"]), label,
                                   {"success": rr["success"], "objective_evaluations": rr["objective_evaluations"]})
        return SearchProblem(model.objective, loc, bounds, manual, guided=g, seed=seed, n_obs=data["y"].size,
                             n_linear=len(data["absorbing"]) * data["y"].shape[1]), model

    def rec(label, fn):
        t0 = time.perf_counter()
        try:
            out["fits"][label] = fn()
        except Exception as exc:
            out["fits"][label] = {"error": f"{type(exc).__name__}: {exc}"}
        out["fits"][label]["seconds"] = time.perf_counter() - t0

    def strat(fn, **kw):
        p, _ = problem(**kw)
        r = fn(p)
        return _fit_record(r.best.theta, r.best.rms, pr, {"evals": r.objective_evaluations,
                                                          "local_runs": r.local_runs, "flags": r.flags,
                                                          "success": r.best.info.get("success"),
                                                          "n_alternatives": len(r.alternatives),
                                                          "log": r.log[-4:]})
    rec("TRF-analytic|guided", lambda: strat(lambda p: S.run_local(p, "guided")))
    rec("TRF-analytic|manual", lambda: strat(lambda p: S.run_local(p, "manual")))
    rec("TRF-analytic|5 guided", lambda: strat(lambda p: S.run_multistart(p, S.guided_perturbed_starts(p, 5),
                                                                            include_manual=False)))
    rec("Auto(TRF)", lambda: strat(S.run_auto))
    rec("TRF-2point|guided", lambda: strat(lambda p: S.run_local(p, "guided"), jac="2-point"))

    def lmi():
        from validation.lm_lab import improved_lm
        model = _conf_model(data)
        cm = CountingModel(model)
        free = ~fmask

        def full(z):
            x = g.copy()
            x[free] = z
            return x

        def fj(z):
            r, J, _ = cm.residual_jacobian(full(z))
            return r, J[:, free]
        r = improved_lm(lambda z: cm.residual(full(z)), fj, g[free], list(zip(lo[free], hi[free])), **LMI_BEST)
        th = full(r.x)
        return _fit_record(th, float(np.linalg.norm(r.fun)), pr, {"evals": len(cm.costs), "success": r.success})
    rec("LMi-analytic|guided", lmi)
    rec("Powell|guided", lambda: strat(lambda p: S.run_local(p, "guided"), local="powell"))
    rec("Powell|manual", lambda: strat(lambda p: S.run_local(p, "manual"), local="powell"))
    if out["guided_coincides_with_truth"]:
        ctrl = np.clip(g + np.where(fmask, 0, rng_of(45, si, ni, rep).uniform(-0.5, 0.5, n)), lo, hi)
        def control():
            m = _conf_model(data)
            r = trf_fit(m, ctrl, bounds)
            return _fit_record(r.x, r.rms, pr, {"evals": m.stats["residual_evaluations"], "start": ctrl.tolist()})
        rec("TRF-analytic|perturbed-guided control", control)
    return out


@task
def t_confirm_det(t):
    """Noise-free deterministic multi-start: 20 Sobol starts, single-start success per method."""
    from hmfit_core.optimization.local import trf_fit
    from scipy.stats import qmc
    name = t["scenario"]
    si = list(CONFIRM_SCENARIOS).index(name)
    data = conf_dataset(name, "none", 0)
    box = data["box"]
    lo, hi = box_arrays(box)
    pr = _ParamRef(data)
    th_true = _theta_from_logbeta(data, data["log_beta"])
    k = t["start"]
    x0 = qmc.scale(qmc.Sobol(lo.size, scramble=True, seed=int_seed(44, si)).random(CONFIRM_DET_STARTS), lo, hi)[k]
    if np.max(np.abs(x0 - th_true)) < 1e-6:
        x0 = x0 + 1e-3
    out = {"x0": x0.tolist(), "truth": th_true.tolist(), "fits": {}}
    t0 = time.perf_counter()
    m = _conf_model(data)
    r = trf_fit(m, x0, box)
    out["fits"]["TRF-analytic"] = _fit_record(r.x, r.rms, pr, {"evals": m.stats["residual_evaluations"],
                                                                "seconds": time.perf_counter() - t0})
    t0 = time.perf_counter()
    rr = lm_run(_conf_model(data), x0, box, "improved")
    out["fits"]["LMi-analytic"] = _fit_record(rr["theta"], rr["rms"], pr, {"evals": rr["residual_evaluations"],
                                                                            "seconds": time.perf_counter() - t0})
    rr = lm_run(_conf_model(data), x0, box, "hist")
    out["fits"]["LM-hist-analytic"] = _fit_record(rr["theta"], rr["rms"], pr, {"evals": rr["residual_evaluations"]})
    t0 = time.perf_counter()
    row = A.prod_fit(data, "powell", list(x0), box)
    out["fits"]["Powell"] = _fit_record(row["theta"], row["rms"], pr, {"evals": row["objective_calls"],
                                                                       "seconds": time.perf_counter() - t0})
    return out


def tasks_confirm():
    tasks = []
    for name in CONFIRM_SCENARIOS:
        w = CONFIRM_MODELS[CONFIRM_SCENARIOS[name][0]]["n_params"]
        for nz in CONFIRM_NOISES:
            for r in range(CONFIRM_REPS):
                tasks.append(dict(fn="t_confirm", key=f"cf/{name}/{nz}/{r}", scenario=name, noise=nz, rep=r,
                                  weight=w))
    for name in CONFIRM_DETERMINISTIC:
        for k in range(CONFIRM_DET_STARTS):
            tasks.append(dict(fn="t_confirm_det", key=f"cfd/{name}/{k}", scenario=name, start=k, weight=1.0))
    return tasks


PHASE_TASKS["confirm"] = tasks_confirm



# ---------------------------------------------------------------------------
# Phase perf: cost per evaluation and per fit against channels and constants
# (run alone, OPENBLAS_NUM_THREADS=1, one task per worker: no oversubscription)
# ---------------------------------------------------------------------------
PERF_CHANNELS = (31, 121, 481, 1001)
PERF_MODELS = (("M1", "C01 1:1"), ("M2", "C02 1:2"), ("M4", "C04 HG+HG2+H2G"), ("M7a", "C07 M7a"),
               ("M8", "C09 five constants"))
PERF_REPS = 5
PERF_REPEATS = 20


def perf_dataset(scenario, n_wl, rep):
    mname, lb, design, variant, param, rule, fixed = CONFIRM_SCENARIOS[scenario]
    model = CONFIRM_MODELS[mname]
    T = _conf_design(design)
    C, ok = A.indep_speciation(model["M"], A.species_logbeta(model, lb), T)
    if not ok:
        raise RuntimeError(f"independent speciation failed for {scenario}")
    keep = [j for j in range(C.shape[1]) if j not in model["nas"]]
    wl = np.linspace(240.0, 600.0, n_wl)
    E = np.vstack([A._gauss(*CONFIRM_BANDS[model["species"][j]], wl=wl) for j in keep])
    rng = rng_of(50, n_wl, list(CONFIRM_SCENARIOS).index(scenario), rep)
    y = C[:, keep] @ E + rng.normal(size=(C.shape[0], n_wl)) * A.NOISE["low"]
    return dict(scenario=scenario, model=model, c_tot=T, y=y, log_beta=np.asarray(lb, float), absorbing=keep,
                parameterization=param, box=conf_box(model, rule, param), fixed=fixed)


def _median_seconds(fn, repeats=PERF_REPEATS):
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


@task
def t_perf(t):
    data = perf_dataset(t["scenario"], t["n_wl"], t["rep"])
    box = data["box"]
    x0 = guided_start(data["model"], data["c_tot"], box)
    x0 = x0 + 0.3 * rng_of(51, t["n_wl"], t["rep"]).uniform(-1, 1, x0.size)   # not at a fixed point
    lo, hi = box_arrays(box)
    x0 = np.clip(x0, lo, hi)
    out = {"n_params": int(x0.size), "n_points": int(data["y"].shape[0]), "n_wl": int(t["n_wl"]),
           "x0": x0.tolist(), "per_call": {}, "fits": {}}
    m = _conf_model(data)
    th = x0.copy()
    m.residual(th)
    out["per_call"]["residual"] = _median_seconds(lambda: m.residual(th))
    out["per_call"]["speciation"] = _median_seconds(lambda: m.solver.concentraciones(th))
    m2 = _conf_model(data)
    m2.residual(th)
    m2.stats["seconds"] = {k: 0.0 for k in m2.stats["seconds"]}
    out["per_call"]["analytic_jacobian"] = _median_seconds(lambda: m2.residual_jacobian(th))
    out["per_call"]["analytic_breakdown"] = {k: v / PERF_REPEATS for k, v in m2.stats["seconds"].items()}
    m3 = _conf_model(data, jacobian="finite-difference")
    out["per_call"]["fd_jacobian_central"] = _median_seconds(lambda: m3.residual_jacobian(th), repeats=5)
    for name, kw in (("TRF-analytic", dict(jac="analytic")), ("TRF-2point", dict(jac="2-point"))):
        mm = _conf_model(data)
        r = trf_run(mm, x0, box, **kw)
        r["model_seconds"] = dict(mm.stats["seconds"])
        out["fits"][name] = r
    out["fits"]["Powell"] = powell_run(data, "powell", x0, box)
    best = min(f["rms"] ** 2 for f in out["fits"].values() if f.get("rms") is not None)
    dof = data["y"].size - len(data["absorbing"]) * data["y"].shape[1] - x0.size
    s2 = best / dof
    for f in out["fits"].values():
        tr = f.get("trace") or []
        idx = next((i for i, c in tr if (c - best) / s2 < 0.01), None)
        f["evals_to_dchi2_0.01"] = idx
        n = max(f.get("residual_evaluations") or 1, 1)
        f["seconds_to_dchi2_0.01"] = None if idx is None else f["seconds"] * idx / n
        f["dchi2"] = (f["rms"] ** 2 - best) / s2 if f.get("rms") is not None else None
        f.pop("trace", None)
    return out


def tasks_perf():
    return [dict(fn="t_perf", key=f"pf/{m}/{n}/{r}", scenario=sc, n_wl=n, rep=r, weight=n * len(m))
            for m, sc in PERF_MODELS for n in PERF_CHANNELS for r in range(PERF_REPS)]


PHASE_TASKS["perf"] = tasks_perf


if __name__ == "__main__":
    main()
