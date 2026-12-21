"""Comparative audit of concentration solvers, outer optimizers and search strategies.

Brief: docs/SOLVER_OPTIMIZER_COMPARATIVE_AUDIT.md. Diagnostic only: no
production code, default, tolerance, golden reference or acceptance test is
changed. Production code is *instrumented* in-process (wrappers around the
SciPy entry points and the objective that record calls and raw results and
return them unchanged); nothing in hmfit_core is edited.

Building blocks
---------------
* MODELS / SCENARIOS: chemical models M1-M7 and experimental designs.
* indep_speciation: vectorized damped Newton on the convex potential written
  for this audit (no HM Fit code), checked against the 50-digit reference of
  validation/speciation_campaign.py.
* RefModel: independent variable-projection estimator (own speciation,
  analytic implicit derivatives, SVD least squares, TRF multi-start).
* prod_fit: one production single start (``_run_spectro_single_start``, the
  function HM Fit runs for every start) with the OLS payload of the
  unprocessed-spectroscopy audit, instrumented.
* Strategies S0-S6 and the Auto prototype (validation-only).

Phases (results in validation/results/solver_optimizer_audit/; long phases
append to raw/<phase>.jsonl and resume from it):

    inventory    static + probed inventory of solvers / optimizers (Phase 1)
    objective    objective-function equivalence (Phase 2, 4)
    speciation   NR vs LM vs independent references, >= 2000 problems (Phase 3)
    powell1d     the bounded-Powell system with every optimizer (Phase 5)
    models_pilot / models_confirm   M1-M7 (Phase 6)
    strategies   S0-S6 and the Auto prototype (Phase 7, 13)
    performance  default vs equal-condition benchmarks (Phase 8)
    surfaces     profiles, contours, trajectories (Phase 9)
    modules      NMR / potentiometry / acid-base / kinetics probes (Phase 11)

Run:  OPENBLAS_NUM_THREADS=1 python -m validation.solver_optimizer_audit <phase> --workers 28
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "validation" / "results" / "solver_optimizer_audit"
RAW = OUT / "raw"
LN10 = math.log(10.0)
SEED_BASE = 7_212_614      # reserved for this audit (previous: 7_202_612, 1..3, 101..140, 1001..1060)

#: optimizers offered by the Spectroscopy / NMR GUI combo (model_opt_plots.py), in GUI order
OPTIMIZERS = ("powell", "nelder-mead", "trust-constr", "cg", "bfgs", "l-bfgs-b", "tnc", "cobyla", "slsqp",
              "differential_evolution", "dual_annealing", "basinhopping", "global_local")
LOCAL_OPT = OPTIMIZERS[:9]
GLOBAL_OPT = OPTIMIZERS[9:]
NEEDS_FINITE_BOUNDS = ("differential_evolution", "dual_annealing", "global_local")
IGNORES_BOUNDS = ("cg", "bfgs")          # SciPy: RuntimeWarning "cannot handle bounds", bounds dropped
SOLVERS = ("Newton-Raphson", "Levenberg-Marquardt")

OLS_SPECTRO = dict(eps_solver_mode="soft_penalty", eps_mu=0.0, delta_mode="off", delta_rel=0.01,
                   alpha_smooth=0.0, smooth_matrix=None, abs_group_map=None,
                   weight_regularization_mode="legacy")


def seed_of(*parts):
    return [SEED_BASE, *[int(p) for p in parts]]


def rng_of(*parts):
    return np.random.default_rng(np.random.SeedSequence(seed_of(*parts)))


def int_seed(*parts):
    """A reproducible 32-bit integer seed for SciPy's stochastic optimizers."""
    return int(np.random.SeedSequence(seed_of(*parts)).generate_state(1)[0])


#: Seed-policy version recorded with new rows. v1 (historical raw/*.jsonl of this
#: audit) derived the strategies seed from ``hash(task["key"])``; with spawn
#: workers every process has its own string-hash salt, so those seeds are not
#: reproducible. v2 uses a SHA-256 key identifier (process independent).
SEED_POLICY = "v2-sha256-key"


def stable_key_id(key, modulus=100_000):
    """Process-, restart- and worker-independent integer id of a task key.

    Replaces ``hash(key) % modulus`` (Python string hashing is salted per process
    unless PYTHONHASHSEED is fixed). Same range as before, so callers keep their
    seed structure.
    """
    import hashlib
    digest = hashlib.sha256(str(key).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % int(modulus)


# ---------------------------------------------------------------------------
# Chemical models (components x species; free components first)
# ---------------------------------------------------------------------------
def _model(comps, complexes, names, nas=()):
    n = len(comps)
    M = np.column_stack([np.eye(n), np.asarray(complexes, float).T])
    return dict(components=list(comps), species=list(comps) + list(names), M=M,
                n_params=len(complexes), nas=list(nas),
                bonds=[int(sum(c)) - 1 for c in complexes])


MODELS = {
    "M1": _model(("H", "G"), [(1, 1)], ["HG"]),
    "M2": _model(("H", "G"), [(1, 1), (1, 2)], ["HG", "HG2"]),
    "M3": _model(("H", "G"), [(1, 1), (2, 1)], ["HG", "H2G"]),
    "M4": _model(("H", "G"), [(1, 1), (1, 2), (2, 1)], ["HG", "HG2", "H2G"]),
    "M5": _model(("H", "G"), [(1, 1), (2, 0)], ["HG", "H2"]),
    "M6": _model(("H", "G1", "G2"), [(1, 1, 0), (1, 0, 1)], ["HG1", "HG2"], nas=(1, 2)),
    "M7a": _model(("H", "G"), [(1, 1), (1, 2), (2, 1), (2, 2)], ["HG", "HG2", "H2G", "H2G2"]),
    # receptor R, guest G, proton P (added strong acid; no water autoprotolysis)
    "M7b": _model(("R", "G", "P"), [(1, 0, 1), (1, 0, 2), (1, 1, 0), (1, 1, 1)], ["RP", "RP2", "RG", "RGP"],
                  nas=(1, 2)),
}

WL = np.arange(240.0, 600.0 + 1e-9, 12.0)     # 31 channels, as the previous audit


def _gauss(c, a, s, wl=WL):
    return a * np.exp(-((wl - c) ** 2) / (2 * s ** 2))


#: band (center nm, height M^-1 cm^-1, width nm) per species; 'distinct' set
BANDS_DISTINCT = {"H": (265, 1200, 22), "G": (320, 800, 26), "HG": (350, 1600, 30), "HG2": (420, 1900, 34),
                  "H2G": (300, 2100, 28), "H2": (285, 1700, 24), "HG1": (350, 1600, 30),
                  "H2G2": (470, 2400, 36), "R": (270, 1300, 24), "RP": (330, 1500, 28),
                  "RP2": (390, 1700, 30), "RG": (440, 1800, 32), "RGP": (500, 2000, 34), "G1": (0, 0, 1),
                  "G2": (0, 0, 1), "P": (0, 0, 1)}


def species_eps(model, variant="distinct"):
    """Absorptivities (absorbing species x wavelengths)."""
    rows = []
    for j, name in enumerate(model["species"]):
        if j in model["nas"]:
            continue
        c, a, s = BANDS_DISTINCT[name]
        if variant == "overlap" and name in ("HG", "HG2"):
            c, s = (360, 30) if name == "HG" else (375, 32)          # 15 nm apart, same width
        if variant == "correlated" and name == "HG2":
            rows.append(1.9 * _gauss(*BANDS_DISTINCT["HG"]) + _gauss(372, 40, 20))  # ~collinear with HG
            continue
        rows.append(_gauss(c, a, s))
    return np.vstack(rows)


def _titration(h, g_max, n, g0=0.0):
    return np.column_stack([np.full(n, h), np.linspace(g0, g_max, n)])


def _design(model_name, kind):
    """Totals (points x components), in M."""
    if model_name in ("M1",):
        return _titration(1e-3, 2e-3, 10)
    if model_name in ("M2", "M3", "M4", "M7a"):
        if kind == "poor":
            return _titration(1e-3, 0.5e-3, 8)                    # only up to 0.5 equivalent
        a = _titration(5e-4, 4e-3, 16)                             # host titrated to 8 eq
        b = np.column_stack([np.linspace(0.0, 2.5e-3, 12), np.full(12, 5e-4)])   # reverse titration
        return np.vstack([a, b])
    if model_name == "M5":
        if kind == "poor":
            return _titration(1e-3, 2e-3, 10)                      # fixed host: dimer poorly defined
        dil = np.column_stack([np.geomspace(5e-5, 5e-3, 10), np.zeros(10)])     # dilution of H
        tit = _titration(1e-3, 3e-3, 12)
        return np.vstack([dil, tit])
    if model_name == "M6":
        if kind == "poor":
            return np.column_stack([np.full(8, 1e-3), np.full(8, 2e-3), np.linspace(0, 1e-3, 8)])
        a = np.column_stack([np.full(12, 5e-4), np.linspace(0, 3e-3, 12), np.zeros(12)])     # H + G1
        b = np.column_stack([np.full(14, 5e-4), np.full(14, 1e-3), np.linspace(0, 1e-2, 14)])  # displacement
        return np.vstack([a, b])
    if model_name == "M7b":
        # receptor 5e-4; series of added acid at three guest levels
        rows = []
        for gtot in (0.0, 1e-3, 4e-3):
            for p in np.linspace(0.0, 1.5e-3, 10):
                rows.append((5e-4, gtot, p))
        return np.asarray(rows)
    raise ValueError(model_name)


#: scenarios: model, true log beta (overall, Free), design, spectral variant, box per parameter
def _box(model):
    return [(-1.0, 9.0 * max(b, 1)) for b in model["bonds"]]


def _lb_from_steps(*logK):
    return list(np.cumsum(logK))


SCENARIOS = {
    "M1-lb3": dict(model="M1", log_beta=[3.0], design="fav"),
    "M1-lb4": dict(model="M1", log_beta=[4.0], design="fav"),
    "M2-pos": dict(model="M2", log_beta=_lb_from_steps(4.0, 4.5), design="fav"),
    "M2-neg": dict(model="M2", log_beta=_lb_from_steps(5.0, 2.5), design="fav"),
    "M2-stat": dict(model="M2", log_beta=_lb_from_steps(4.0, 4.0 - math.log10(4.0)), design="fav"),
    "M2-diff": dict(model="M2", log_beta=_lb_from_steps(6.0, 2.0), design="fav"),
    "M2-stat-overlap": dict(model="M2", log_beta=_lb_from_steps(4.0, 4.0 - math.log10(4.0)), design="fav",
                            variant="overlap"),
    "M2-stat-corr": dict(model="M2", log_beta=_lb_from_steps(4.0, 4.0 - math.log10(4.0)), design="fav",
                         variant="correlated"),
    "M2-pos-poor": dict(model="M2", log_beta=_lb_from_steps(4.0, 4.5), design="poor"),
    "M3": dict(model="M3", log_beta=[4.0, 7.5], design="fav"),
    "M4": dict(model="M4", log_beta=[4.5, 8.0, 7.5], design="fav"),
    "M4-poor": dict(model="M4", log_beta=[4.5, 8.0, 7.5], design="poor"),
    "M5": dict(model="M5", log_beta=[4.0, 3.0], design="fav"),
    "M5-poor": dict(model="M5", log_beta=[4.0, 3.0], design="poor"),
    "M6": dict(model="M6", log_beta=[5.0, 3.5], design="fav"),
    "M6-poor": dict(model="M6", log_beta=[5.0, 3.5], design="poor"),
    "M7a": dict(model="M7a", log_beta=[4.5, 8.0, 7.5, 12.0], design="fav"),
    "M7b": dict(model="M7b", log_beta=[6.0, 10.0, 4.5, 9.5], design="fav"),
}
NOISE = {"none": 0.0, "low": 2e-4, "moderate": 2e-3}


# ---------------------------------------------------------------------------
# Independent speciation (no HM Fit code)
# ---------------------------------------------------------------------------
def _newton_block(M, lnK, T, tol=1e-14, max_iter=300):
    """All points at once; every component total > 0. Returns species (P x s)."""
    P, n = T.shape
    MT = M.T
    u = np.log(T).copy()
    # a few multiplicative balancing passes (largest stoichiometry), then Newton
    nu = M.max(axis=1)
    for _ in range(30):
        c = np.exp(lnK[None, :] + u @ M)
        g = c @ MT
        gap = np.log(T) - np.log(g)
        if np.max(np.abs(gap)) < 0.5:
            break
        u += gap / nu[None, :]
    lnT = np.log(T)
    done = np.zeros(P, bool)
    for _ in range(max_iter):
        c = np.exp(lnK[None, :] + u @ M)
        g = c @ MT
        rel = np.abs(T - g) / np.maximum(T, g)
        done = np.max(rel, axis=1) < tol
        if done.all():
            break
        H = np.einsum("is,ps,ks->pik", M, c, M)
        rhs = g * (lnT - np.log(g))                     # Newton on ln(g) = ln(T)
        du = np.linalg.solve(H, rhs[..., None])[..., 0]
        big = np.max(np.abs(du), axis=1, keepdims=True)
        du = du * np.minimum(1.0, 4.0 / np.maximum(big, 1e-300))
        F0 = c.sum(1) - (T * u).sum(1)
        alpha = np.ones(P)
        for _ in range(60):
            ut = u + alpha[:, None] * du
            ct = np.exp(lnK[None, :] + ut @ M)
            Ft = ct.sum(1) - (T * ut).sum(1)
            ok = np.isfinite(Ft) & (Ft <= F0 + 1e-12 * np.abs(F0))
            if ok.all():
                break
            alpha = np.where(ok, alpha, alpha * 0.5)
        u = np.where(done[:, None], u, u + alpha[:, None] * du)
    c = np.exp(lnK[None, :] + u @ M)
    return c, bool(done.all())


def indep_speciation(M, log_beta_species, T):
    """Species concentrations (points x species) for overall log10 constants per species."""
    M = np.asarray(M, float)
    T = np.asarray(T, float)
    lnK = np.asarray(log_beta_species, float) * LN10
    P, n = T.shape
    s = M.shape[1]
    out = np.zeros((P, s))
    ok_all = True
    zero = T <= 0.0
    patterns = {}
    for p in range(P):
        patterns.setdefault(tuple(zero[p]), []).append(p)
    for pat, idx in patterns.items():
        absent = np.array(pat)
        keep_s = ~np.any(M[absent, :] > 0, axis=0) if absent.any() else np.ones(s, bool)
        keep_c = ~absent
        if not keep_c.any():
            continue
        c, ok = _newton_block(M[np.ix_(keep_c, keep_s)], lnK[keep_s], T[np.ix_(idx, keep_c)])
        ok_all &= ok
        out[np.ix_(idx, np.flatnonzero(keep_s))] = c
    return out, ok_all


def indep_dspec(M, C, param_species):
    """d C / d log10(beta_j) by the implicit function theorem (points x species x params)."""
    P, s = C.shape
    out = np.zeros((P, s, len(param_species)))
    for p in range(P):
        c = C[p]
        keep = c > 0
        rows = np.any(M[:, keep] != 0, axis=1)
        Mk = M[np.ix_(rows, keep)]
        ck = c[keep]
        H = (Mk * ck) @ Mk.T
        for q, j in enumerate(param_species):
            if not keep[j]:
                continue
            e = np.zeros(keep.sum())
            e[np.flatnonzero(np.flatnonzero(keep) == j)[0]] = LN10
            du = -np.linalg.solve(H, Mk @ (ck * e))
            out[p, keep, q] = ck * (Mk.T @ du + e)
    return out


def species_logbeta(model, theta):
    n = len(model["components"])
    return np.concatenate([np.zeros(n), np.asarray(theta, float)])


def make_data(scenario, sigma=0.0, noise_seed=None, unit_power=0):
    sc = SCENARIOS[scenario]
    model = MODELS[sc["model"]]
    T = _design(sc["model"], sc["design"])
    lb = np.asarray(sc["log_beta"], float)
    C, ok = indep_speciation(model["M"], species_logbeta(model, lb), T)
    if not ok:
        raise RuntimeError(f"independent speciation did not converge for {scenario}")
    keep = [j for j in range(C.shape[1]) if j not in model["nas"]]
    E = species_eps(model, sc.get("variant", "distinct"))
    signal = C[:, keep] @ E
    noise = np.zeros_like(signal)
    if sigma > 0:
        noise = np.random.default_rng(np.random.SeedSequence(noise_seed)).normal(scale=sigma, size=signal.shape)
    return dict(scenario=scenario, model=model, c_tot=T, C_true=C, E_true=E, y=signal + noise, signal=signal,
                noise=noise, sigma=float(sigma), log_beta=lb, absorbing=keep)


def make_data_1to1(log_beta, sigma, noise_seed):
    """The 1:1 data of validation/unprocessed_spectroscopy (same matrices and noise draws)."""
    from validation.unprocessed_spectroscopy import make_dataset
    d = make_dataset(dict(kind="synthetic", design="A", log_beta=log_beta, sigma=sigma,
                          noise_seed=noise_seed if sigma > 0 else None))
    return dict(scenario=f"M1-lb{log_beta:g}", model=MODELS["M1"], c_tot=d["c_tot"], C_true=d["c_true"],
                E_true=d["eps"], y=d["y"], signal=d["signal"], noise=d["noise"], sigma=float(sigma),
                log_beta=np.array([log_beta]), absorbing=[0, 1, 2])


# ---------------------------------------------------------------------------
# Independent variable-projection reference
# ---------------------------------------------------------------------------
class RefModel:
    """min_theta min_E ||Y - C(theta) E||_F^2 with the audit's own speciation."""

    def __init__(self, data):
        self.d = data
        self.M = data["model"]["M"]
        self.T = data["c_tot"]
        self.y = np.asarray(data["y"], float)
        self.keep = data["absorbing"]
        n = len(data["model"]["components"])
        self.pspec = list(range(n, self.M.shape[1]))
        self.nfev = 0

    def C(self, theta):
        C, ok = indep_speciation(self.M, species_logbeta(self.d["model"], theta), self.T)
        return C

    def solve(self, theta):
        Cf = self.C(theta)
        C = Cf[:, self.keep]
        E = np.linalg.lstsq(C, self.y, rcond=None)[0]
        return Cf, C, E, self.y - C @ E

    def F(self, theta):
        self.nfev += 1
        try:
            return float(np.sum(self.solve(theta)[3] ** 2))
        except Exception:
            return float("inf")

    def resid_jac(self, theta):
        Cf, C, E, R = self.solve(theta)
        dCf = indep_dspec(self.M, Cf, self.pspec)[:, self.keep, :]
        U, sv, Vt = np.linalg.svd(C, full_matrices=False)
        r = int(np.sum(sv > sv[0] * max(C.shape) * np.finfo(float).eps))
        U, sv, Vt = U[:, :r], sv[:r], Vt[:r]
        Cp = (Vt.T / sv) @ U.T
        J = []
        for q in range(dCf.shape[2]):
            dC = dCf[:, :, q]
            J1 = -(dC @ E - U @ (U.T @ (dC @ E)))
            J2 = -Cp.T @ (dC.T @ R)
            J.append((J1 + J2).ravel())
        return R.ravel(), np.column_stack(J)

    def local_fit(self, x0, bounds):
        from scipy.optimize import least_squares
        lo = np.array([b[0] for b in bounds], float)
        hi = np.array([b[1] for b in bounds], float)
        x0 = np.clip(np.asarray(x0, float), lo + 1e-9, hi - 1e-9)
        cache = {}

        def fun(x):
            k = x.tobytes()
            if k not in cache:
                self.nfev += 1
                cache.clear()
                cache[k] = self.resid_jac(x)
            return cache[k][0]

        def jac(x):
            fun(x)
            return cache[x.tobytes()][1]

        r = least_squares(fun, x0, jac=jac, bounds=(lo, hi), method="trf", x_scale="jac",
                          xtol=1e-12, ftol=1e-14, gtol=1e-12, max_nfev=400)
        return np.asarray(r.x, float), float(np.sum(r.fun ** 2)), int(r.nfev)

    def multistart(self, bounds, n_sobol=32, seed=0, extra_starts=()):
        from scipy.stats import qmc
        p = len(bounds)
        lo = np.array([b[0] for b in bounds])
        hi = np.array([b[1] for b in bounds])
        starts = qmc.scale(qmc.Sobol(p, scramble=True, seed=seed).random(n_sobol), lo, hi)
        best = (None, float("inf"))
        sols = []
        for x0 in list(starts) + [np.asarray(e, float) for e in extra_starts]:
            try:
                x, F, _ = self.local_fit(x0, bounds)
            except Exception:
                continue
            sols.append((x.tolist(), F))
            if F < best[1]:
                best = (x, F)
        return best[0], best[1], sols

    def identifiability(self, theta, sigma):
        R, J = self.resid_jac(theta)
        sv = np.linalg.svd(J, compute_uv=False)
        nobs = self.y.size
        p = J.shape[1]
        dof = nobs - len(self.keep) * self.y.shape[1] - p
        try:
            cov = np.linalg.inv(J.T @ J) * (sigma ** 2 if sigma > 0 else 1.0)
            se = np.sqrt(np.diag(cov))
            corr = cov / np.outer(se, se)
        except np.linalg.LinAlgError:
            se, corr = np.full(p, np.inf), np.full((p, p), np.nan)
        return dict(jac_singular_values=sv.tolist(), jac_cond=float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf"),
                    predicted_se=se.tolist(), correlation=np.asarray(corr).tolist(), dof=int(dof))


# ---------------------------------------------------------------------------
# Production single start, instrumented
# ---------------------------------------------------------------------------
class _Recorder:
    def __init__(self):
        self.calls = []        # (theta list, value) for every objective call (cache hits included)
        self.raw = []          # raw SciPy results, in call order


def _res_dict(name, method, r):
    d = {"entry": name, "method": method}
    for k in ("x", "fun", "nfev", "nit", "success", "message", "status", "njev"):
        v = getattr(r, k, None) if not isinstance(r, dict) else r.get(k)
        if v is None:
            continue
        if k == "x":
            v = np.atleast_1d(np.asarray(v, float)).tolist()
        elif k == "fun":
            v = float(np.asarray(v, float).ravel()[0]) if np.size(v) else float("nan")
        elif k == "message":
            v = str(v)
        elif k == "success":
            v = bool(v)
        else:
            try:
                v = int(v)
            except Exception:
                v = str(v)
        d[k] = v
    return d


@contextlib.contextmanager
def instrument(rec, module=None):
    """Record objective calls and raw optimizer results of spectroscopy_processor (unchanged values)."""
    from scipy import optimize as _opt
    sp = module
    if sp is None:
        from hmfit_core.processors import spectroscopy_processor as sp
    orig = {k: getattr(sp, k) for k in ("_evaluate_spectro_objective", "optimize", "differential_evolution",
                                         "dual_annealing", "basinhopping")}

    def eval_wrap(k_vec, **kw):
        v = orig["_evaluate_spectro_objective"](k_vec, **kw)
        rec.calls.append((np.atleast_1d(np.asarray(k_vec, float)).tolist(), float(v)))
        return v

    class _OptProxy:
        def __getattr__(self, name):
            return getattr(_opt, name)

        def minimize(self, *a, **kw):
            r = _opt.minimize(*a, **kw)
            rec.raw.append(_res_dict("minimize", kw.get("method"), r))
            return r

    def wrap(name):
        f = orig[name]

        def g(*a, **kw):
            r = f(*a, **kw)
            rec.raw.append(_res_dict(name, None, r))
            return r
        return g

    try:
        sp._evaluate_spectro_objective = eval_wrap
        sp.optimize = _OptProxy()
        for name in ("differential_evolution", "dual_annealing", "basinhopping"):
            setattr(sp, name, wrap(name))
        yield rec
    finally:
        for k, v in orig.items():
            setattr(sp, k, v)


def processed_bounds(bounds):
    return [(-np.inf if lo is None else float(lo), np.inf if hi is None else float(hi)) for lo, hi in bounds]


def payload_for(data, optimizer, x0, bounds, algorithm="Newton-Raphson", seed=None):
    model = data["model"]
    return dict(optimizer=optimizer, algorithm=algorithm, c_t_array=np.asarray(data["c_tot"], float),
                modelo=np.asarray(model["M"], float), non_abs_species=list(model["nas"]), model_settings="Free",
                solver_param_transform=None, solver_model_settings="Free",
                start_k=np.atleast_1d(np.asarray(x0, float)), processed_bounds=processed_bounds(bounds),
                seed=seed, y_transposed=np.asarray(data["y"], float),
                weights_row=np.ones((1, np.asarray(data["y"]).shape[1])), **OLS_SPECTRO)


def prod_objective(data, algorithm="Newton-Raphson"):
    """The production objective (RMS) with a fresh state, as each single start builds it."""
    from hmfit_core.processors import spectroscopy_processor as sp
    model = data["model"]
    solver = sp._build_equilibrium_solver(algorithm, data["c_tot"], model["M"], list(model["nas"]), "Free")
    y = np.asarray(data["y"], float)
    W = np.ones((1, y.shape[1]))
    state = sp._new_objective_state(np.zeros(model["n_params"]))
    counter = {"n": 0}

    def f(theta):
        counter["n"] += 1
        return sp._evaluate_spectro_objective(np.atleast_1d(np.asarray(theta, float)), solver=solver, y_transposed=y,
                                              weights_row=W, objective_state=state, **OLS_SPECTRO)
    f.counter = counter
    f.state = state
    return f


def prod_fit(data, optimizer, x0, bounds, algorithm="Newton-Raphson", seed=None, keep_calls=False):
    """One production single start; returns raw optimizer result, HM selection and call statistics."""
    from hmfit_core.processors import spectroscopy_processor as sp
    rec = _Recorder()
    payload = payload_for(data, optimizer, x0, bounds, algorithm, seed)
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as wlist, instrument(rec, sp):
        warnings.simplefilter("always")
        out = sp._run_spectro_single_start(**payload)
    sec = time.perf_counter() - t0
    vals = np.array([v for _, v in rec.calls], float) if rec.calls else np.array([np.inf])
    ib = int(np.argmin(vals)) if rec.calls else -1
    row = {
        "ok": bool(out.get("ok")), "error": out.get("error", ""),
        "theta": [float(v) for v in out.get("run_k", [])], "rms": float(out.get("run_rms", np.inf)),
        "success": bool(out.get("success")), "message": str(out.get("message", "")),
        "nfev_reported": int(out.get("nfev", 0) or 0), "nit": int(out.get("nit", 0) or 0),
        "objective_evaluations": int(out.get("objective_evaluations", 0)),
        "objective_errors": int(out.get("objective_errors", 0)),
        "objective_calls": len(rec.calls),
        "best_evaluated_rms": float(vals[ib]) if rec.calls else float("inf"),
        "best_evaluated_theta": rec.calls[ib][0] if rec.calls else None,
        "raw": rec.raw,
        "seconds": sec,
        "warnings": sorted({str(w.message)[:120] for w in wlist}),
    }
    last_raw = rec.raw[-1] if rec.raw else {}
    row["raw_theta"] = last_raw.get("x")
    row["raw_fun"] = last_raw.get("fun")
    row["raw_success"] = last_raw.get("success")
    row["raw_message"] = last_raw.get("message")
    row["hm_replaced_raw"] = bool(row["raw_theta"] is not None and
                                 np.any(np.asarray(row["raw_theta"]) != np.asarray(row["theta"])))
    if keep_calls:
        row["calls"] = rec.calls
    return row


def hm_status_proxy(row, bounds):
    """The status HM Fit derives from a single start (optimizer flag + bound proximity rule)."""
    at = []
    for v, (lo, hi) in zip(row["theta"], processed_bounds(bounds)):
        hit = any(np.isfinite(e) and abs(v - e) <= 1e-4 * max(1.0, abs(e)) for e in (lo, hi))
        at.append(hit)
    status = "valid"
    if not row["success"] or any(at):
        status = "valid_with_warnings"
    return status, at


# ---------------------------------------------------------------------------
# Campaign runner with checkpoints
# ---------------------------------------------------------------------------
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


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, np.floating):
        o = float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and not math.isfinite(o):
        return repr(o)
    return o


def _dispatch(task):
    warnings.simplefilter("ignore")
    fn = TASK_FUNCS[task["fn"]]
    try:
        row = fn(task)
    except Exception as exc:  # recorded, never dropped
        import traceback
        row = dict(task_error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-2000:])
    row["key"] = task["key"]
    row["task"] = {k: v for k, v in task.items() if k not in ("key",)}
    return row


def run_campaign(phase, tasks, workers):
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"{phase}.jsonl"
    done = {json.loads(ln)["key"] for ln in _raw_lines(phase)}
    todo = [t for t in tasks if t["key"] not in done]
    print(f"[{phase}] {len(tasks)} tasks, {len(done)} done, {len(todo)} to run", flush=True)
    if not todo:
        return
    t0 = time.time()
    import multiprocessing as mp
    # heaviest first (global optimizers) for load balance
    todo.sort(key=lambda t: -t.get("weight", 1.0))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex, path.open("a") as fh:
        futs = {ex.submit(_dispatch, t): t for t in todo}
        for n, f in enumerate(as_completed(futs), 1):
            t = futs[f]
            try:
                row = f.result()
            except Exception as exc:
                row = {"key": t["key"], "task": t, "task_error": f"pool: {type(exc).__name__}: {exc}"}
            fh.write(json.dumps(clean(row)) + "\n")
            fh.flush()
            if n % max(1, len(todo) // 25) == 0:
                print(f"[{phase}] {n}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)


def provenance():
    def git(*a):
        try:
            return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()
        except Exception:
            return None
    import scipy
    try:
        cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), None)
    except Exception:
        cpu = None
    blas = None
    try:
        from numpy import show_config
        import io as _io
        buf = _io.StringIO()
        with contextlib.redirect_stdout(buf):
            show_config()
        blas = [ln.strip() for ln in buf.getvalue().splitlines() if "name" in ln][:4]
    except Exception:
        pass
    return {"git_head": git("rev-parse", "HEAD"), "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "git_dirty_files": (git("status", "--porcelain") or "").count("\n") + bool(git("status", "--porcelain")),
            "python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(), "cpu": cpu, "cpu_count": os.cpu_count(),
            "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
            "blas": blas, "seed_base": SEED_BASE, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def write_json(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(clean(obj), indent=1) + "\n")


TASK_FUNCS = {}


def task(fn):
    TASK_FUNCS[fn.__name__] = fn
    return fn


# ===========================================================================
# Phase 3: speciation (NR vs LM vs independent references)
# ===========================================================================
SPEC_FAMILIES = {
    # complexes (stoichiometry over the components), names
    "1:1": (2, [[1, 1]]),
    "1:2": (2, [[1, 1], [1, 2]]),
    "2:1": (2, [[1, 1], [2, 1]]),
    "HG+HG2+H2G": (2, [[1, 1], [1, 2], [2, 1]]),
    "self-assoc": (2, [[1, 1], [2, 0]]),
    "competition": (3, [[1, 1, 0], [1, 0, 1]]),
    "three-comp": (3, [[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 1, 1]]),
    "2:2": (2, [[1, 1], [2, 1], [1, 2], [2, 2]]),
    # L, H, M: HL, H2L, OH- (nu_H = -1), ML  (signed proton balance)
    "protonation": (3, [[1, 1, 0], [1, 2, 0], [0, -1, 0], [1, 0, 1]]),
}
SPEC_REGIMES = {"weak": (-2, 2), "moderate": (2, 6), "strong": (6, 10), "extreme": (10, 14)}
SPEC_CONC = {"trace": (-12, -8), "dilute": (-8, -5), "mM": (-5, -2), "concentrated": (-2, 0), "mixed": (-12, 0)}
SPEC_COOP = ("none", "positive", "negative", "noncooperative")
N_SPEC_PROBLEMS = 2160      # 9 families x 4 regimes x 5 concentration classes x 12


def spec_model(name):
    n, cx = SPEC_FAMILIES[name]
    return np.column_stack([np.eye(n), np.asarray(cx, float).T])


def draw_spec_problem(i):
    """Stratified draw: family x regime x concentration class are balanced by construction."""
    fams = list(SPEC_FAMILIES)
    fam = fams[i % len(fams)]
    regime = list(SPEC_REGIMES)[(i // len(fams)) % 4]
    conc = list(SPEC_CONC)[(i // (len(fams) * 4)) % 5]
    rng = rng_of(30, i)
    M = spec_model(fam)
    n, s = M.shape
    lo, hi = SPEC_REGIMES[regime]
    coop = "none"
    cx = np.asarray(SPEC_FAMILIES[fam][1], float)
    bonds = np.maximum(cx.sum(axis=1) - 1, 1)
    if fam == "protonation":
        lk = np.array([rng.uniform(4, 11), 0.0, -14.0, rng.uniform(lo, hi)])
        lk[1] = lk[0] + rng.uniform(2, 6)
    elif fam in ("1:2", "2:1", "HG+HG2+H2G", "2:2"):
        coop = SPEC_COOP[(i // 7) % 4]
        k1 = rng.uniform(lo, hi)
        step = {"none": rng.uniform(-1, 1), "positive": rng.uniform(0.5, 2.0), "negative": -rng.uniform(1.0, 3.0),
                "noncooperative": -math.log10(4.0)}[coop]
        lk = k1 * bonds + step * (bonds - 1) + rng.uniform(-0.3, 0.3, len(bonds)) * (coop == "none")
    else:
        lk = rng.uniform(lo, hi) * bonds + rng.uniform(-1, 1, len(bonds))
    clo, chi = SPEC_CONC[conc]
    n_pts = 6
    T = 10.0 ** rng.uniform(clo, chi, (n_pts, n))
    if fam == "protonation":
        T[:, 1] = T[:, 0] * rng.uniform(-1.5, 2.5, n_pts)
    zero = (i // 3) % 3 == 0
    if zero:
        cand = [k for k in range(n) if (M[k] >= 0).all()]
        k = cand[int(rng.integers(len(cand)))]
        T[rng.random(n_pts) < 0.5, k] = 0.0
    return dict(id=i, family=fam, regime=regime, conc=conc, coop=coop, zero_totals=bool(zero), M=M,
                logk=np.asarray(lk, float), T=T)


def _count_solves(module_name):
    """Wrap ``solve_point`` of a solver module so that linear solves and iterations are counted."""
    import importlib
    mod = importlib.import_module(module_name)
    from hmfit_core.solvers import speciation_core as core
    orig = mod.solve_point
    stats = {"linear_solves": 0, "iterations": 0, "points": 0, "sweeps": 0, "polished": 0}

    def wrapped(*a, **kw):
        base = kw.get("solve", core._robust_solve)

        def counting(A_, b_):
            stats["linear_solves"] += 1
            return base(A_, b_)
        kw["solve"] = counting
        free, species, info = orig(*a, **kw)
        stats["points"] += 1
        stats["iterations"] += int(info.get("iterations", 0))
        stats["sweeps"] += int(info.get("coordinate_sweeps", 0))
        stats["polished"] += int(bool(info.get("polished")))
        return free, species, info
    return mod, orig, wrapped, stats


def _alt_root(M, K, T):
    """Independent float64 alternative: MINPACK hybrd on the log balances (not HM Fit code)."""
    from scipy.optimize import root
    out = np.zeros((T.shape[0], M.shape[1]))
    ok = True
    lnK = np.log(K)
    for p, row in enumerate(T):
        absent = np.all(M >= 0, axis=1) & (row == 0)
        keep_s = ~np.any(M[absent] > 0, axis=0) if absent.any() else np.ones(M.shape[1], bool)
        keep_c = ~absent
        if not keep_c.any():
            continue
        Mr, lk, Tr = M[np.ix_(keep_c, keep_s)], lnK[keep_s], row[keep_c]
        u0 = np.log(np.where(Tr > 0, Tr, np.where(Tr < 0, -Tr, np.max(np.abs(Tr)))))
        S = np.maximum(np.abs(Tr), 1e-300)

        def f(u):
            c = np.exp(lk + Mr.T @ u)
            return (Tr - Mr @ c) / np.maximum(S, np.abs(Mr) @ c), None

        sol = root(lambda u: f(u)[0], u0, method="hybr", options={"xtol": 1e-14, "maxfev": 4000})
        c = np.exp(lk + Mr.T @ sol.x)
        ok &= bool(sol.success) and np.max(np.abs(f(sol.x)[0])) < 1e-8
        out[p, np.flatnonzero(keep_s)] = c
    return out, ok


@task
def t_speciation(task):
    """One problem x 3 units: NR (fast path, reference path), LM, ALT (hybrd), INDEP (audit Newton)."""
    import tracemalloc
    from decimal import Decimal
    from validation.speciation_campaign import reference, species_error, analytic_11
    from hmfit_core.solvers import NewtonRaphson, LevenbergMarquardt, nr_conc
    from hmfit_core.solvers.speciation_core import balance_report
    prob = draw_spec_problem(task["i"])
    M, logk, T0 = prob["M"], prob["logk"], prob["T"]
    n, s = M.shape
    nu = M.sum(axis=0)
    out = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in prob.items()}
    res = []
    for p in (0, 3, 6):
        sc = 10.0 ** p
        lK = np.concatenate([np.zeros(n), logk])
        lK_unit = lK + (1.0 - nu) * p
        T = T0 * sc
        t0 = time.perf_counter()
        refs = [analytic_11(r[0], r[1], 10.0 ** lK_unit[2]) if prob["family"] == "1:1" else
                reference(M, 10.0 ** lK_unit, r) for r in T]
        ref_sec = time.perf_counter() - t0
        variants = []
        for label in ("NR", "NR-reference-path", "LM", "ALT-hybrd", "INDEP-newton"):
            rec = {"unit": p, "solver": label}
            stats = None
            try:
                if label in ("NR", "NR-reference-path", "LM"):
                    modname = "hmfit_core.solvers.lm_conc" if label == "LM" else "hmfit_core.solvers.nr_conc"
                    mod, orig, wrapped, stats = _count_solves(modname)
                    mod.solve_point = wrapped
                    try:
                        cls = LevenbergMarquardt if label == "LM" else NewtonRaphson
                        solver = cls(T, M, nas=[], model_sett="Free")
                        if label == "NR-reference-path":
                            solver.fast_path = False
                        _, full = solver.concentraciones(lK_unit[n:])
                    finally:
                        mod.solve_point = orig
                    full = np.asarray(full, float)
                    # timing without instrumentation: cold (new object) and repeated, median of 5
                    times = []
                    for _ in range(5):
                        sv = cls(T, M, nas=[], model_sett="Free")
                        if label == "NR-reference-path":
                            sv.fast_path = False
                        t1 = time.perf_counter()
                        sv.concentraciones(lK_unit[n:])
                        times.append(time.perf_counter() - t1)
                    rec["seconds_median"] = float(np.median(times))
                    rec["seconds_first"] = float(times[0])
                    if label == "NR":
                        with nr_conc.equilibrium_solution_cache() as cache:
                            sv = NewtonRaphson(T, M, nas=[], model_sett="Free")
                            sv.concentraciones(lK_unit[n:])
                            t1 = time.perf_counter()
                            _, again = sv.concentraciones(lK_unit[n:])
                            rec["seconds_cache_hit"] = time.perf_counter() - t1
                            rec["cache_hits"] = cache.hits
                            rec["cache_identical"] = bool(np.array_equal(np.asarray(again), full))
                    if task["i"] % 10 == 0:
                        tracemalloc.start()
                        sv = cls(T, M, nas=[], model_sett="Free")
                        sv.concentraciones(lK_unit[n:])
                        rec["peak_bytes"] = int(tracemalloc.get_traced_memory()[1])
                        tracemalloc.stop()
                elif label == "ALT-hybrd":
                    t1 = time.perf_counter()
                    full, ok = _alt_root(M, 10.0 ** lK_unit, T)
                    rec["seconds_median"] = time.perf_counter() - t1
                    rec["converged_flag"] = bool(ok)
                else:
                    if (M < 0).any():
                        rec.update(status="not_applicable", error="signed balance (audit solver needs T > 0)")
                        variants.append((rec, None))
                        continue
                    t1 = time.perf_counter()
                    full, ok = indep_speciation(M, lK_unit, T)
                    rec["seconds_median"] = time.perf_counter() - t1
                    rec["converged_flag"] = bool(ok)
            except Exception as exc:  # classified
                rec.update(status="raised", error=f"{type(exc).__name__}: {str(exc)[:200]}")
                if stats:
                    rec.update(stats)
                variants.append((rec, None))
                continue
            if stats:
                rec.update(stats)
            variants.append((rec, full))
        for rec, full in variants:
            if full is None:
                res.append(rec)
                continue
            errs, zeros = [], True
            eq_err = 0.0
            for c, r in zip(full, refs):
                if r is None:
                    continue
                e, z = species_error(c, r, T)
                errs.append(e)
                zeros &= z
            # equilibrium relations: ln c_j - ln K_j - sum_i M_ij ln c_i (free components = first n species)
            pos = (full > 0).all(axis=1)
            if pos.any():
                lc = np.log(full[pos])
                eq = lc[:, n:] - lK_unit[n:] * LN10 - lc[:, :n] @ M[:, n:]
                eq_err = float(np.max(np.abs(eq))) if eq.size else 0.0
            bal = balance_report(M, T, full, rtol=1e-8)
            worst = max(errs) if errs else float("nan")
            ok = bool(errs) and worst <= 1e-8 and zeros and bal["valid"]
            rec.update(status="ok" if ok else "wrong", max_species_rel_error=worst, exact_zeros=bool(zeros),
                       max_rel_balance_error=bal["max_rel_error"], balance_valid=bool(bal["valid"]),
                       negative=bool((full < 0).any()), nonfinite=bool((~np.isfinite(full)).any()),
                       max_equilibrium_log_error=eq_err,
                       reference_failed=any(r is None for r in refs))
            res.append(rec)
        # bitwise agreement between NR and LM on this unit
        fulls = {rec["solver"]: f for rec, f in variants if f is not None}
        if "NR" in fulls and "LM" in fulls:
            a, b = fulls["NR"], fulls["LM"]
            rel = np.abs(a - b) / np.maximum(np.abs(a), 1e-300)
            res.append({"unit": p, "solver": "NR_vs_LM", "bitwise_equal_fraction": float(np.mean(a == b)),
                        "max_rel_diff": float(np.max(np.where((a == 0) & (b == 0), 0.0, rel)))})
        if "NR" in fulls and "NR-reference-path" in fulls:
            res.append({"unit": p, "solver": "NR_fast_vs_reference_path",
                        "bitwise_equal_fraction": float(np.mean(fulls["NR"] == fulls["NR-reference-path"]))})
        res.append({"unit": p, "solver": "decimal_reference", "seconds": ref_sec})
    # start sensitivity (unit M): the shared core from perturbed warm starts
    from hmfit_core.solvers.speciation_core import newton_log, reduce_point
    lK = np.concatenate([np.zeros(n), logk])
    rng = rng_of(31, task["i"])
    spread = 0.0
    n_starts = 0
    for row in T0[:3]:
        keep_c, keep_s = reduce_point(M, row)
        if not keep_c.all() or not keep_s.all():
            continue
        try:
            u_ref, c_ref, _ = newton_log(M, lK * LN10, row, rtol=1e-10, max_iter=200, max_step=2.0, max_backtrack=8)
        except Exception:
            continue
        for lam in (0.0, 1e-2):
            for _ in range(4):
                hint = u_ref + rng.uniform(-0.4, 0.4, u_ref.size)
                try:
                    _, c2, _ = newton_log(M, lK * LN10, row, rtol=1e-10, max_iter=200, max_step=2.0,
                                          max_backtrack=8, damping=lam, u_hint=hint)
                except Exception:
                    spread = float("inf")
                    continue
                n_starts += 1
                spread = max(spread, float(np.max(np.abs(c2 - c_ref) / np.maximum(c_ref, 1e-300))))
    out["start_sensitivity_max_rel"] = spread
    out["start_sensitivity_n"] = n_starts
    out["results"] = res
    return out


def tasks_speciation():
    return [dict(fn="t_speciation", key=f"spec/{i}", i=i, weight=1.0) for i in range(N_SPEC_PROBLEMS)]


# ===========================================================================
# Phase 5: the bounded-Powell system with every optimizer (end to end)
# ===========================================================================
P5_BOXES = ((-1.0, 9.0), (0.0, 6.0), (0.0, 9.0), (-1.0, 7.0), (2.0, 6.0), (None, None))
P5_NOISY_BOXES = ((-1.0, 9.0), (0.0, 6.0))
P5_REPS = 300
P5_SIGMA = 2e-4


def _p5_data(rep):
    """Design A, log beta 4, 10 points, 31 channels; rep None = noise-free. Same draws as the previous audit."""
    from validation import unprocessed_spectroscopy as U
    if rep is None:
        spec = dict(kind="synthetic", design="A", log_beta=4.0, sigma=0.0, noise_seed=None)
    else:
        spec = dict(kind="synthetic", design="A", log_beta=4.0, sigma=P5_SIGMA, noise_seed=U._seed(4, 0, 4, rep))
    return U.make_dataset(spec)


def _p5_start(s_or_rep, box, noisy):
    from validation import unprocessed_spectroscopy as U
    lo, hi = (-1.0, 9.0) if box[0] is None else box
    parts = U._seed(6, 0, 4, s_or_rep) if noisy else U._seed(5, 0, 4, s_or_rep)
    return U._uniform_start(parts, lo, hi, 4.0)


def e2e_fit(d_unproc, optimizer, x0, bounds, algorithm="Newton-Raphson", seed=None):
    """HM Fit end to end (XLSX -> run_spectroscopy, OLS configuration), with raw optimizer results."""
    import tempfile
    from validation import unprocessed_spectroscopy as U
    from hmfit_core import run_spectroscopy
    rec = _Recorder()
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "case.xlsx"
        U.write_xlsx(d_unproc, path)
        extra = {"optimizer": optimizer, "algorithm": algorithm}
        if seed is not None:
            extra["multi_start_seeds"] = [int(seed)]
        cfg = U.hm_config(path, x0, bounds, extra)
        t0 = time.perf_counter()
        try:
            with warnings.catch_warnings(record=True) as wl, instrument(rec):
                warnings.simplefilter("always")
                out = U._quiet(run_spectroscopy, cfg)
        except Exception as exc:
            return {"hm_ok": False, "hm_error": f"{type(exc).__name__}: {str(exc)[:300]}",
                    "seconds_total": time.perf_counter() - t0}
        sec = time.perf_counter() - t0
    if not out.get("success"):
        return {"hm_ok": False, "hm_error": str(out.get("error"))[:300], "seconds_total": sec,
                "raw": rec.raw, "objective_calls": len(rec.calls)}
    ed, st, opt = out["export_data"], out["statistics"], out.get("optimizer_result") or {}
    status = ed.get("scientific_status") or {}
    vals = np.array([v for _, v in rec.calls], float)
    ib = int(np.argmin(vals)) if vals.size else -1
    last = rec.raw[-1] if rec.raw else {}
    k = [float(v) for v in np.ravel(ed["k"])]
    return {
        "hm_ok": True, "theta": k, "rms": float(st["RMS"]), "se": [float(v) for v in np.ravel(ed.get("SE_log10K", []))],
        "optimizer_success": bool(opt.get("success")), "optimizer_message": str(opt.get("message")),
        "nfev_reported": int(opt.get("nfev") or 0), "objective_evaluations": int(opt.get("objective_evaluations") or 0),
        "scientific_status": status.get("scientific_status"), "status_warnings": status.get("warnings"),
        "uncertainty_status": ed.get("uncertainty_status"), "at_bound": [bool(b) for b in (ed.get("active_bound_mask") or [])],
        "warnings_hm": [str(w)[:160] for w in (out.get("warnings") or ed.get("warnings") or [])],
        "objective_calls": len(rec.calls), "best_evaluated_rms": float(vals[ib]) if vals.size else None,
        "best_evaluated_theta": rec.calls[ib][0] if vals.size else None,
        "raw": rec.raw, "raw_theta": last.get("x"), "raw_fun": last.get("fun"), "raw_success": last.get("success"),
        "raw_message": last.get("message"), "raw_nfev": last.get("nfev"),
        "python_warnings": sorted({str(w.message)[:120] for w in wl}),
        "seconds_total": sec, "stage_times": out.get("stage_times") or ed.get("stage_times"),
    }


@task
def t_p5(task):
    noisy = task["rep"] is not None
    d = _p5_data(task["rep"])
    box = tuple(task["box"])
    x0 = _p5_start(task["rep"] if noisy else task["s"], box, noisy)
    bounds = (None, None) if box[0] is None else box
    seed = int_seed(51, task["rep"] if noisy else task["s"]) if task["opt"] in GLOBAL_OPT else None
    row = e2e_fit(d, task["opt"], x0, bounds, task["alg"], seed)
    row["x0"] = x0
    row["seed"] = seed
    # objective at the start (production objective, fresh state) and the box
    data = make_data_1to1(4.0, d["noise"].std() if noisy else 0.0, None)
    data["y"] = d["y"]
    f = prod_objective(data, task["alg"])
    row["f_x0"] = float(f([x0]))
    return row


@task
def t_p5_ref(task):
    """Independent reference for one data set (grid 0.01 + Brent + Gauss-Newton; previous audit's estimator)."""
    from validation.unprocessed_spectroscopy import Reference
    d = _p5_data(task["rep"])
    ref = Reference(d["y"], d["c_tot"])
    out = {}
    for lo, hi in ((-1.0, 9.0), (0.0, 6.0)):
        r = ref.fit(lo, hi)
        out[f"{lo:g},{hi:g}"] = {k: r[k] for k in ("log_beta", "F", "rms", "grid_interior_minima", "at_bound", "se_full")}
    grid = np.linspace(-1.0, 9.0, 1001)
    F = np.array([ref.F(x) for x in grid])
    mins = [i for i in range(1, grid.size - 1) if F[i] < F[i - 1] and F[i] < F[i + 1]]
    from scipy.optimize import minimize_scalar
    loc = []
    for i in mins:
        r = minimize_scalar(ref.F, bounds=(grid[i - 1], grid[i + 1]), method="bounded", options={"xatol": 1e-10})
        loc.append([float(r.x), float(r.fun), float(math.sqrt(r.fun / d["y"].size))])
    out["local_minima"] = loc
    out["F_edges"] = {"-1": float(F[0]), "9": float(F[-1])}
    return out


def tasks_p5():
    tasks = []
    for alg in SOLVERS:
        for opt in OPTIMIZERS:
            for box in P5_BOXES:
                for s in range(8):
                    tasks.append(dict(fn="t_p5", key=f"p5/nf/{alg}/{opt}/{box}/{s}", alg=alg, opt=opt,
                                      box=list(box), s=s, rep=None, weight=10.0 if opt in GLOBAL_OPT else 1.0))
    for opt in OPTIMIZERS:
        for box in P5_NOISY_BOXES:
            for r in range(P5_REPS):
                tasks.append(dict(fn="t_p5", key=f"p5/noisy/Newton-Raphson/{opt}/{box}/{r}", alg="Newton-Raphson",
                                  opt=opt, box=list(box), s=None, rep=r, weight=10.0 if opt in GLOBAL_OPT else 1.0))
    for box in P5_NOISY_BOXES:
        for r in range(P5_REPS):
            tasks.append(dict(fn="t_p5", key=f"p5/noisy/Levenberg-Marquardt/powell/{box}/{r}",
                              alg="Levenberg-Marquardt", opt="powell", box=list(box), s=None, rep=r, weight=1.0))
    for r in [None] + list(range(P5_REPS)):
        tasks.append(dict(fn="t_p5_ref", key=f"p5/ref/{r}", rep=r, weight=1.0))
    return tasks


# ===========================================================================
# Phase 6: chemical models M1-M7
# ===========================================================================
SCEN_LIST = list(SCENARIOS)
NOISE_LIST = list(NOISE)
START_LABELS = ("manual", "far_low", "far_high", "near_lower", "near_upper", "conc_guided", "unfavorable",
                "random0", "random1", "random2", "random3", "random4")
GLOBAL_START_LABELS = ("manual", "conc_guided", "random0")


def conc_guided_start(model, T):
    """Scale heuristic log beta_ref = -(sum(nu) - 1) log10(C_ref): C_ref = geometric mean of the
    positive totals of the components in the species. Not a thermodynamic prediction."""
    out = []
    n = len(model["components"])
    M = model["M"]
    for j in range(n, M.shape[1]):
        comps = np.flatnonzero(M[:, j] != 0)
        vals = np.concatenate([T[:, i][T[:, i] > 0] for i in comps]) if len(comps) else np.array([1.0])
        cref = float(np.exp(np.mean(np.log(vals)))) if vals.size else 1.0
        nu = float(np.sum(M[:, j]))
        out.append(-(nu - 1.0) * math.log10(cref))
    return np.asarray(out)


def start_vectors(scenario):
    sc = SCENARIOS[scenario]
    m = MODELS[sc["model"]]
    box = np.asarray(_box(m), float)
    lo, hi = box[:, 0], box[:, 1]
    b = np.maximum(np.asarray(m["bonds"], float), 1.0)
    T = _design(sc["model"], sc["design"])
    v = {"manual": 3.0 * b, "far_low": 0.5 * b, "far_high": np.minimum(8.0 * b, hi - 0.5),
         "near_lower": lo + 0.1, "near_upper": hi - 0.1, "conc_guided": conc_guided_start(m, T),
         "unfavorable": 3.0 * (b.max() - b + 1.0)}
    rng = rng_of(60, SCEN_LIST.index(scenario))
    for i in range(5):
        v[f"random{i}"] = rng.uniform(lo, hi)
    truth = np.asarray(sc["log_beta"], float)
    for k, x in v.items():
        x = np.clip(np.asarray(x, float), lo, hi)
        if np.any(x == truth):        # never start exactly at the truth (recorded)
            x = x + 1e-3
        v[k] = x
    return {k: [float(t) for t in x] for k, x in v.items()}


def model_dataset(scenario, noise, rep):
    sig = NOISE[noise]
    return make_data(scenario, sig, seed_of(70, SCEN_LIST.index(scenario), NOISE_LIST.index(noise), rep)
                     if sig > 0 else None)


@task
def t_model(task):
    data = model_dataset(task["scenario"], task["noise"], task["rep"])
    model = data["model"]
    box = _box(model)
    x0 = task.get("x0") or start_vectors(task["scenario"])[task["start"]]
    sidx = START_LABELS.index(task["start"]) if task["start"] in START_LABELS else 100 + int(task.get("seed_index", 0))
    seed = int_seed(71, SCEN_LIST.index(task["scenario"]), task["rep"], sidx) if task["opt"] in GLOBAL_OPT else None
    row = prod_fit(data, task["opt"], x0, box, task.get("alg", "Newton-Raphson"), seed)
    row.pop("raw", None) if len(json.dumps(clean(row.get("raw", [])))) > 4000 else None
    row["x0"] = list(x0)
    row["seed"] = seed
    st, at = hm_status_proxy(row, box)
    row["hm_status_proxy"] = st
    row["at_bound"] = at
    f = prod_objective(data, task.get("alg", "Newton-Raphson"))
    row["f_x0"] = float(f(x0))
    ref = RefModel(data)
    row["ref_F_at_theta"] = ref.F(row["theta"]) if row["ok"] else None
    row["err"] = (np.asarray(row["theta"]) - data["log_beta"]).tolist() if row["ok"] else None
    return row


@task
def t_model_ref(task):
    data = model_dataset(task["scenario"], task["noise"], task["rep"])
    model = data["model"]
    box = _box(model)
    ref = RefModel(data)
    t0 = time.perf_counter()
    x, F, sols = ref.multistart(box, n_sobol=task.get("n_sobol", 32), seed=int_seed(72, SCEN_LIST.index(task["scenario"]),
                                                                                   NOISE_LIST.index(task["noise"]), task["rep"]))
    sec = time.perf_counter() - t0
    out = {"ref_n_sobol": int(task.get("n_sobol", 32)), "ref_theta": None if x is None else x.tolist(), "ref_F": F, "ref_seconds": sec, "ref_nfev": ref.nfev,
           "ref_solutions": sols, "n_obs": int(data["y"].size), "n_abs": len(data["absorbing"]),
           "n_params": model["n_params"], "sigma": data["sigma"],
           "F_truth": ref.F(data["log_beta"]),
           "identifiability_truth": ref.identifiability(data["log_beta"], max(data["sigma"], 2e-4))}
    if x is not None:
        out["identifiability_best"] = ref.identifiability(x, max(data["sigma"], 2e-4))
    return out


def tasks_models_pilot():
    tasks = []
    for sc in SCEN_LIST:
        for noise in NOISE_LIST:
            tasks.append(dict(fn="t_model_ref", key=f"m6/ref/{sc}/{noise}/0", scenario=sc, noise=noise, rep=0, weight=3.0))
            for opt in OPTIMIZERS:
                labels = GLOBAL_START_LABELS if opt in GLOBAL_OPT else START_LABELS
                for lab in labels:
                    w = (30.0 if opt in GLOBAL_OPT else 1.0) * MODELS[SCENARIOS[sc]["model"]]["n_params"]
                    tasks.append(dict(fn="t_model", key=f"m6/pilot/{sc}/{noise}/0/{opt}/{lab}", scenario=sc, noise=noise,
                                      rep=0, opt=opt, start=lab, weight=w))
    return tasks


# ===========================================================================
# Phase 2 / 4: objective-function equivalence (inline)
# ===========================================================================
def _prod_pieces(data, theta, algorithm):
    from hmfit_core.processors import spectroscopy_processor as sp
    model = data["model"]
    solver = sp._build_equilibrium_solver(algorithm, data["c_tot"], model["M"], list(model["nas"]), "Free")
    C, Cfull = solver.concentraciones(np.atleast_1d(np.asarray(theta, float)))
    y = np.asarray(data["y"], float)
    W = np.ones((1, y.shape[1]))
    fit = sp._solve_spectral_model(np.asarray(C), y, weights_row=W, **{k: v for k, v in OLS_SPECTRO.items()
                                                                       if k not in ("eps_mu", "abs_group_map")},
                                   mu=0.0)
    rms = sp._spectral_profile_objective(fit, y, W, 0.0, 0.0, None, "legacy")
    R = np.asarray(fit["yfit"]) - y
    return dict(C=np.asarray(Cfull, float), A=np.asarray(fit["E_group"], float), yfit=np.asarray(fit["yfit"], float),
                R=R, ssq=float(np.sum(R ** 2)), rms=float(rms))


def _rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    nb = float(np.linalg.norm(b))
    return float(np.linalg.norm(a - b) / nb) if nb > 0 else float(np.linalg.norm(a - b))


def phase_objective():
    out = {"provenance": provenance()}
    # 1) pieces at common constants: NR, LM and the independent reference
    pieces = []
    rng = rng_of(80)
    for sc, noise in (("M1-lb3", "low"), ("M2-neg", "low"), ("M4", "low"), ("M6", "low"), ("M7b", "low"),
                      ("M2-pos-poor", "none")):
        data = model_dataset(sc, noise, 0)
        ref = RefModel(data)
        for q in range(5):
            theta = np.asarray(data["log_beta"]) + rng.uniform(-1.0, 1.0, len(data["log_beta"]))
            nr = _prod_pieces(data, theta, "Newton-Raphson")
            lm = _prod_pieces(data, theta, "Levenberg-Marquardt")
            Cf, C, E, R = ref.solve(theta)
            pieces.append({
                "scenario": sc, "noise": noise, "theta": theta.tolist(),
                "C_rel_NR_vs_ref": _rel(nr["C"], Cf), "C_rel_LM_vs_ref": _rel(lm["C"], Cf),
                "C_rel_NR_vs_LM": _rel(nr["C"], lm["C"]),
                "A_rel_NR_vs_ref": _rel(nr["A"], E), "yfit_rel_NR_vs_ref": _rel(nr["yfit"], C @ E),
                "ssq_rel_NR_vs_ref": abs(nr["ssq"] - float(np.sum(R ** 2))) / float(np.sum(R ** 2)),
                "ssq_rel_NR_vs_LM": abs(nr["ssq"] - lm["ssq"]) / nr["ssq"],
                "rms_equals_sqrt_ssq_over_N": abs(nr["rms"] - math.sqrt(nr["ssq"] / nr["R"].size)) / nr["rms"],
                "A_negative_entries": int(np.sum(nr["A"] < 0)),
            })
    out["pieces"] = pieces
    # 2) every optimizer evaluates the same function: re-evaluate the points each one visited
    data = model_dataset("M2-neg", "low", 0)
    x0 = start_vectors("M2-neg")["manual"]
    box = _box(data["model"])
    ident = []
    for opt in OPTIMIZERS:
        r = prod_fit(data, opt, x0, box, seed=int_seed(81, OPTIMIZERS.index(opt)), keep_calls=True)
        f = prod_objective(data)
        idx = np.linspace(0, len(r["calls"]) - 1, min(8, len(r["calls"]))).astype(int)
        same = [float(f(r["calls"][i][0])) == r["calls"][i][1] for i in idx]
        outside = [any(v < lo or v > hi for v, (lo, hi) in zip(c[0], box)) for c in r["calls"]]
        ident.append({"optimizer": opt, "n_calls": len(r["calls"]), "rechecked": len(same),
                      "bitwise_identical": bool(all(same)), "calls_outside_box": int(sum(outside)),
                      "parameterization": "log10 beta (overall)", "objective": "RMS = sqrt(SSR / N)",
                      "python_warnings": r["warnings"]})
    out["optimizer_objective_identity"] = ident
    # 3) direct single start == run_spectroscopy (seeded), and reported RMS == objective at the result
    from validation import unprocessed_spectroscopy as U
    d1 = U.make_dataset(dict(kind="synthetic", design="A", log_beta=3.0, sigma=2e-4, noise_seed=seed_of(82)))
    import tempfile
    import pandas as pd
    with tempfile.TemporaryDirectory() as td:          # the matrices exactly as HM Fit reads them
        pth = Path(td) / "c.xlsx"
        U.write_xlsx(d1, pth)
        y_rt = pd.read_excel(pth, "Spectra", header=0, index_col=0).to_numpy().T
        c_rt = pd.read_excel(pth, "Conc").to_numpy()
    data1 = make_data_1to1(3.0, 2e-4, None)
    data1["y"], data1["c_tot"] = y_rt, c_rt
    data_nort = make_data_1to1(3.0, 2e-4, None)
    data_nort["y"] = d1["y"]
    out["xlsx_roundtrip_max_ulp"] = float(np.max(np.abs(y_rt - d1["y"]) / np.spacing(np.abs(d1["y"]))))
    e2e = []
    for opt in OPTIMIZERS:
        seed = int_seed(83, OPTIMIZERS.index(opt))
        a = e2e_fit(d1, opt, 1.7, (0.0, 6.0), seed=seed)
        b = prod_fit(data1, opt, [1.7], [(0.0, 6.0)], seed=seed)
        c = prod_fit(data_nort, opt, [1.7], [(0.0, 6.0)], seed=seed)
        f = prod_objective(data1)
        e2e.append({"optimizer": opt, "e2e_theta": a.get("theta"), "direct_theta": b["theta"],
                    "identical": a.get("theta") == b["theta"], "e2e_calls": a.get("objective_calls"),
                    "direct_calls": b["objective_calls"],
                    "theta_change_from_ulp_perturbation": float(c["theta"][0] - b["theta"][0]),
                    "reported_rms": a.get("rms"), "objective_at_theta": float(f(a["theta"])) if a.get("hm_ok") else None,
                    "reported_minus_objective_rel": (abs(a["rms"] - float(f(a["theta"]))) / a["rms"]) if a.get("hm_ok") else None,
                    "scientific_status": a.get("scientific_status"), "hm_error": a.get("hm_error")})
    out["e2e_vs_direct"] = e2e
    # 4) bounds: truth (log beta 4) outside the box [0, 3.5]
    data4 = make_data_1to1(4.0, 0.0, None)
    bnd = []
    for opt in OPTIMIZERS:
        r = prod_fit(data4, opt, [1.0], [(0.0, 3.5)], seed=int_seed(84, OPTIMIZERS.index(opt)), keep_calls=True)
        xs = np.array([c[0][0] for c in r["calls"]])
        bnd.append({"optimizer": opt, "theta": r["theta"], "inside_box": bool(0.0 <= r["theta"][0] <= 3.5),
                    "calls_outside_box": int(np.sum((xs < 0.0) | (xs > 3.5))), "min_x": float(xs.min()),
                    "max_x": float(xs.max()), "success": r["success"], "warnings": r["warnings"]})
    out["bounds_respected"] = bnd
    # 5) numerical noise floor of the objective near a minimum (finite-difference gradients)
    data = model_dataset("M2-neg", "low", 0)
    f = prod_objective(data)
    xs_best = prod_fit(data, "powell", x0, box)["theta"]
    noise = []
    for h in (1e-9, 1e-8, 1e-7, 1e-6, 1e-5):
        ts = np.linspace(-1, 1, 41) * h
        vals = np.array([f(np.asarray(xs_best) + np.array([t, 0.0])) for t in ts])
        coef = np.polyfit(ts, vals, 2)
        resid = vals - np.polyval(coef, ts)
        noise.append({"half_width": h, "objective_range": float(np.ptp(vals)), "quadratic_misfit_sd": float(np.std(resid)),
                      "fd_gradient_noise_estimate": float(np.std(resid) / h)})
    hess = (f(np.asarray(xs_best) + [1e-4, 0]) - 2 * f(xs_best) + f(np.asarray(xs_best) - [1e-4, 0])) / 1e-8
    out["objective_noise_floor"] = {"theta": xs_best, "rms": float(f(xs_best)), "curvature_d2_rms": float(hess),
                                    "scan": noise}
    write_json("objective.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "pieces"}, indent=1, default=str)[:6000])


CONFIRM_SCEN = ("M2-neg", "M2-stat-corr", "M3", "M4", "M5", "M6", "M7a", "M7b")
CONFIRM_REPS = 100


def tasks_models_confirm(local=("powell", "nelder-mead", "l-bfgs-b", "trust-constr", "tnc", "cobyla", "slsqp"),
                         glob=("differential_evolution", "global_local"), slow_glob=("dual_annealing", "basinhopping"),
                         slow_reps=30):
    """Confirmatory protocol fixed after the pilot (docs, section 6.4). Same data and start for every algorithm."""
    tasks = []
    for sc in CONFIRM_SCEN:
        si = SCEN_LIST.index(sc)
        m = MODELS[SCENARIOS[sc]["model"]]
        lo = np.array([b[0] for b in _box(m)])
        hi = np.array([b[1] for b in _box(m)])
        for r in range(CONFIRM_REPS):
            x0 = [float(v) for v in rng_of(61, si, r).uniform(lo, hi)]
            tasks.append(dict(fn="t_model_ref", key=f"m6c/ref/{sc}/low/{r}", scenario=sc, noise="low", rep=r, weight=3.0))
            for opt in local + glob + (slow_glob if r < slow_reps else ()):
                tasks.append(dict(fn="t_model", key=f"m6c/{sc}/low/{r}/{opt}", scenario=sc, noise="low", rep=r, opt=opt,
                                  start=f"rep{r}", x0=x0, weight=(30.0 if opt in GLOBAL_OPT else 1.0) * m["n_params"]))
        # deterministic controls: noise-free, 20 truth-independent starts (12 pilot + 8 extra random)
        tasks.append(dict(fn="t_model_ref", key=f"m6c/ref/{sc}/none/0", scenario=sc, noise="none", rep=0, weight=3.0))
        extra = rng_of(62, si).uniform(lo, hi, (8, len(lo)))
        starts = dict(start_vectors(sc))
        starts.update({f"extra{i}": [float(v) for v in extra[i]] for i in range(8)})
        for lab, x0 in starts.items():
            for opt in local:
                tasks.append(dict(fn="t_model", key=f"m6c/{sc}/none/0/{opt}/{lab}", scenario=sc, noise="none", rep=0,
                                  opt=opt, start=lab, x0=x0, weight=m["n_params"]))
        # stochastic optimizers: 10 independent seeds on the noise-free data
        for opt in glob + slow_glob:
            for k in range(10):
                tasks.append(dict(fn="t_model", key=f"m6c/{sc}/none/0/{opt}/seed{k}", scenario=sc, noise="none", rep=0,
                                  opt=opt, start=f"seed{k}", x0=starts["manual"], seed_index=k,
                                  weight=30.0 * m["n_params"]))
    return tasks


# ===========================================================================
# Phase 7 / 13: search strategies and the Auto prototype (validation only)
# ===========================================================================
class Budget:
    """Counts production-objective evaluations and seconds spent by one strategy."""

    def __init__(self):
        self.evals = 0
        self.seconds = 0.0
        self.local_runs = 0

    def add_fit(self, row):
        self.evals += int(row.get("objective_calls", 0))
        self.seconds += float(row.get("seconds", 0.0))
        self.local_runs += 1


def _best(cands):
    """cands: list of (theta, rms); lowest rms wins (ties: first)."""
    ok = [c for c in cands if c[0] is not None and np.isfinite(c[1])]
    return min(ok, key=lambda c: c[1]) if ok else (None, float("inf"))


def strat_local(data, opt, x0, box, budget, seed=None):
    r = prod_fit(data, opt, x0, box, seed=seed)
    budget.add_fit(r)
    return r["theta"], r["rms"], r


def strat_multistart(data, opt, starts, box, budget):
    cands = []
    for x0 in starts:
        th, rms, _ = strat_local(data, opt, x0, box, budget)
        cands.append((th, rms))
    return cands


def sobol_starts(box, k, seed):
    from scipy.stats import qmc
    lo = np.array([b[0] for b in box])
    hi = np.array([b[1] for b in box])
    m = int(math.ceil(math.log2(max(k, 2))))
    pts = qmc.Sobol(len(box), scramble=True, seed=seed).random_base2(m)[:k]
    return qmc.scale(pts, lo, hi)


def lhs_starts(box, k, seed):
    from scipy.stats import qmc
    lo = np.array([b[0] for b in box])
    hi = np.array([b[1] for b in box])
    return qmc.scale(qmc.LatinHypercube(len(box), seed=seed).random(k), lo, hi)


def profile_scan(f, box, h, offset, budget, refine=True):
    """S4: grid with step h (shifted by offset), local minima + both bounds, bounded Brent refinement."""
    from scipy.optimize import minimize_scalar
    lo, hi = box[0]
    grid = np.concatenate([[lo], np.arange(lo + offset, hi, h), [hi]])
    grid = np.unique(grid)
    t0 = time.perf_counter()
    vals = np.array([f([x]) for x in grid])
    n_eval = grid.size
    cand = [i for i in range(grid.size)
            if (i == 0 or vals[i] <= vals[i - 1]) and (i == grid.size - 1 or vals[i] <= vals[i + 1])]
    out = []
    for i in cand:
        a, b = grid[max(i - 1, 0)], grid[min(i + 1, grid.size - 1)]
        if refine and b > a:
            r = minimize_scalar(lambda x: f([x]), bounds=(a, b), method="bounded", options={"xatol": 1e-10})
            n_eval += int(r.nfev)
            xs, fs = float(r.x), float(r.fun)
            if vals[i] < fs:
                xs, fs = float(grid[i]), float(vals[i])
        else:
            xs, fs = float(grid[i]), float(vals[i])
        out.append(([xs], fs))
    budget.evals += n_eval
    budget.seconds += time.perf_counter() - t0
    return out, {"grid_points": int(grid.size), "candidates": len(cand)}


def de_then_local(data, local_opt, box, budget, seed):
    """S5: production DE settings of 'global_local' (no polish), then a production local start."""
    from scipy.optimize import differential_evolution
    f = prod_objective(data)
    t0 = time.perf_counter()
    r = differential_evolution(f, box, maxiter=200, popsize=10, tol=0.05, seed=seed, polish=False)
    budget.evals += f.counter["n"]
    budget.seconds += time.perf_counter() - t0
    th, rms, _ = strat_local(data, local_opt, r.x, box, budget)
    return _best([(list(map(float, r.x)), float(r.fun)), (th, rms)])


def local_optimality_check(data, theta, box, budget):
    """Polish with Nelder-Mead (tight) and a finite-difference gradient / curvature check (no change to theta)."""
    from scipy import optimize
    f = prod_objective(data)
    t0 = time.perf_counter()
    th = np.asarray(theta, float)
    f0 = float(f(th))
    p = th.size
    h = 1e-4
    g = np.zeros(p)
    curv = np.zeros(p)
    lo = np.array([b[0] for b in box])
    hi = np.array([b[1] for b in box])
    interior = (th - lo > 2 * h) & (hi - th > 2 * h)
    for i in range(p):
        e = np.zeros(p)
        e[i] = h
        fp, fm = float(f(np.clip(th + e, lo, hi))), float(f(np.clip(th - e, lo, hi)))
        g[i] = (fp - fm) / (2 * h)
        curv[i] = (fp - 2 * f0 + fm) / h ** 2
    pol = optimize.minimize(f, th, method="Nelder-Mead", bounds=box,
                            options={"xatol": 1e-7, "fatol": 1e-15, "maxfev": 200 * p,
                                     "initial_simplex": np.vstack([th] + [th + 0.05 * np.eye(p)[i] for i in range(p)])})
    budget.evals += f.counter["n"]
    budget.seconds += time.perf_counter() - t0
    gap = (f0 - float(pol.fun)) / f0 if f0 > 0 else 0.0
    step = float(np.max(np.abs(np.asarray(pol.x) - th)))
    return {"f": f0, "grad": g.tolist(), "curvature": curv.tolist(), "interior": interior.tolist(),
            "polish_theta": np.asarray(pol.x, float).tolist(), "polish_f": float(pol.fun),
            "relative_gap": gap, "step": step, "improved": bool(gap > 1e-8 and step > 1e-4)}


def auto_prototype(data, x0, box, budget, seed):
    """Staged Auto: single start -> optimality check -> exploration sized by the problem -> refine -> report."""
    log = []
    p = len(box)
    th, rms, r0 = strat_local(data, "powell", x0, box, budget)
    log.append(f"single start (Powell) -> rms {rms:.6g}")
    flags = {"returned_start": bool(np.all(np.asarray(th) == np.asarray(x0, float))),
             "optimizer_success": bool(r0["success"])}
    chk = local_optimality_check(data, th, box, budget)
    flags["optimality_check_improved"] = chk["improved"]
    cands = [(th, rms), (chk["polish_theta"], chk["polish_f"])]
    finite = all(np.isfinite(b[0]) and np.isfinite(b[1]) for b in box)
    if p == 1 and finite:
        f = prod_objective(data)
        sc, info = profile_scan(f, box, 0.25, float(rng_of(90, seed).uniform(0, 0.25)), budget)
        cands += sc
        log.append(f"profile scan h=0.25: {info['candidates']} candidate minima")
    elif finite:
        k = 2 * p + 2
        starts = sobol_starts(box, k, seed)
        cands += strat_multistart(data, "powell", starts, box, budget)
        log.append(f"Sobol multi-start with {k} Powell starts")
    best_th, best_rms = _best(cands)
    if best_rms < rms * (1 - 1e-6):
        th2, rms2, _ = strat_local(data, "nelder-mead", best_th, box, budget)
        best_th, best_rms = _best([(best_th, best_rms), (th2, rms2)])
    # alternatives: distinct minima within a chi-square-like margin
    sigma2 = best_rms ** 2 * data["y"].size / max(data["y"].size - len(data["absorbing"]) * data["y"].shape[1] - p, 1)
    alts = []
    for c_th, c_rms in cands:
        if c_th is None or not np.isfinite(c_rms):
            continue
        if np.max(np.abs(np.asarray(c_th) - np.asarray(best_th))) > 0.05:
            dchi = (c_rms ** 2 - best_rms ** 2) * data["y"].size / max(sigma2, 1e-300)
            if dchi < 4.0:
                alts.append({"theta": c_th, "rms": c_rms, "delta_chi2": dchi})
    flags["alternative_solutions"] = len(alts)
    flags["improved_over_single_start"] = bool(best_rms < rms * (1 - 1e-6))
    return best_th, best_rms, {"log": log, "flags": flags, "alternatives": alts[:5]}


STRAT_SCENARIOS = ("M2-neg", "M2-stat-corr", "M3", "M4", "M5", "M6", "M7a", "M7b")


@task
def t_strategies(task):
    """All strategies on one data set; each strategy's best (theta, rms) and cost."""
    if task["family"] == "1d":
        noisy = task["rep"] is not None
        if task["lb"] == 4.0:
            from validation import unprocessed_spectroscopy as U
            data = make_data_1to1(4.0, P5_SIGMA if noisy else 0.0, U._seed(4, 0, 4, task["rep"]) if noisy else None)
            x0 = [_p5_start(task["rep"] if noisy else task["s"], tuple(task["box"]), noisy)]
        else:
            data = make_data_1to1(task["lb"], P5_SIGMA, seed_of(91, task["rep"]))
            lo, hi = task["box"]
            x0 = [float(rng_of(92, task["rep"]).uniform(lo, hi))]
        box = [tuple(task["box"])]
    else:
        data = model_dataset(task["scenario"], task["noise"], task["rep"])
        box = _box(data["model"])
        lo = np.array([b[0] for b in box])
        hi = np.array([b[1] for b in box])
        x0 = list(rng_of(61, SCEN_LIST.index(task["scenario"]), task["rep"]).uniform(lo, hi))
    sid = int_seed(93, stable_key_id(task["key"]))
    res = {}

    def run(name, fn):
        b = Budget()
        t0 = time.perf_counter()
        try:
            out = fn(b)
            th, rms = out[0], out[1]
            extra = out[2] if len(out) > 2 else None
        except Exception as exc:
            res[name] = {"error": f"{type(exc).__name__}: {exc}"}
            return
        res[name] = {"theta": None if th is None else [float(v) for v in th], "rms": float(rms), "evals": b.evals,
                     "local_runs": b.local_runs, "seconds": time.perf_counter() - t0}
        if extra is not None:
            res[name]["info"] = extra

    p = len(box)
    run("S0-powell", lambda b: strat_local(data, "powell", x0, box, b)[:2])
    run("S0-nelder-mead", lambda b: strat_local(data, "nelder-mead", x0, box, b)[:2])
    run("S0-l-bfgs-b", lambda b: strat_local(data, "l-bfgs-b", x0, box, b)[:2])
    rnd = rng_of(94, sid).uniform([b_[0] for b_ in box], [b_[1] for b_ in box], (10, p))
    sob = sobol_starts(box, 10, sid)
    lhs = lhs_starts(box, 10, sid)
    for k in (5, 10):
        run(f"S1-random{k}-powell", lambda b, k=k: _best(strat_multistart(data, "powell", rnd[:k], box, b)))
        run(f"S2-sobol{k}-powell", lambda b, k=k: _best(strat_multistart(data, "powell", sob[:k], box, b)))
    run("S2-lhs10-powell", lambda b: _best(strat_multistart(data, "powell", lhs, box, b)))
    run("S2-sobol10-l-bfgs-b", lambda b: _best(strat_multistart(data, "l-bfgs-b", sob, box, b)))
    run("S2-sobol10-nelder-mead", lambda b: _best(strat_multistart(data, "nelder-mead", sob, box, b)))
    cg = np.clip(conc_guided_start(data["model"], data["c_tot"]), [b_[0] for b_ in box], [b_[1] for b_ in box])
    bonds = np.maximum(np.asarray(data["model"]["bonds"], float), 1.0)
    pert = [cg] + [np.clip(cg + rng_of(95, sid, i).uniform(-1, 1, p) * bonds, [b_[0] for b_ in box],
                           [b_[1] for b_ in box]) for i in range(4)]
    run("S3-conc-single-powell", lambda b: strat_local(data, "powell", cg, box, b)[:2])
    run("S3-conc5-powell", lambda b: _best(strat_multistart(data, "powell", pert, box, b)))
    if p == 1 and all(np.isfinite(box[0])):
        f = prod_objective(data)
        for h in (0.5, 0.25, 0.10, 0.05):
            off = float(rng_of(96, sid, int(h * 100)).uniform(0, h))
            run(f"S4-grid{h:g}", lambda b, h=h, off=off: (lambda o: (*_best(o[0]), o[1]))(profile_scan(f, box, h, off, b)))

        def adaptive(b):
            c1, _ = profile_scan(f, box, 0.5, float(rng_of(97, sid).uniform(0, 0.5)), b, refine=False)
            c1 = sorted(c1, key=lambda c: c[1])[:2]
            cands = []
            for th, _ in c1:
                sub = [(max(box[0][0], th[0] - 0.5), min(box[0][1], th[0] + 0.5))]
                cc, _ = profile_scan(f, sub, 0.05, float(rng_of(98, sid).uniform(0, 0.05)), b)
                cands += cc
            return _best(cands)
        run("S4-adaptive0.5-0.05", adaptive)
    finite = all(np.isfinite(b_[0]) and np.isfinite(b_[1]) for b_ in box)
    if finite:
        for lo_ in ("powell", "nelder-mead", "l-bfgs-b"):
            run(f"S5-DE+{lo_}", lambda b, lo_=lo_: de_then_local(data, lo_, box, b, sid))

    def cross(b, second):
        th, rms, _ = strat_local(data, "powell", x0, box, b)
        if second == "reference-trf":
            ref = RefModel(data)
            t0 = time.perf_counter()
            x2, F2, nf = ref.local_fit(th, box)
            b.evals += nf
            b.seconds += time.perf_counter() - t0
            f = prod_objective(data)
            return _best([(th, rms), (list(map(float, x2)), float(f(x2)))])
        th2, rms2, _ = strat_local(data, second, th, box, b)
        return _best([(th, rms), (th2, rms2)])
    for second in ("nelder-mead", "l-bfgs-b", "reference-trf"):
        run(f"S6-powell->{second}", lambda b, second=second: cross(b, second))
    run("AUTO", lambda b: auto_prototype(data, x0, box, b, sid))
    return {"x0": [float(v) for v in x0], "box": [list(b_) for b_ in box], "strategies": res,
            "truth": [float(v) for v in data["log_beta"]], "n_obs": int(data["y"].size),
            "seed_policy": SEED_POLICY, "strategy_seed": int(sid)}


def tasks_strategies(reps_1d=300, reps_md=30):
    tasks = []
    for box in P5_NOISY_BOXES:
        for r in range(reps_1d):
            tasks.append(dict(fn="t_strategies", key=f"s7/1d/lb4/{box}/{r}", family="1d", lb=4.0, box=list(box),
                              rep=r, s=None, weight=1.0))
        for s_ in range(8):
            tasks.append(dict(fn="t_strategies", key=f"s7/1d/lb4-nf/{box}/{s_}", family="1d", lb=4.0, box=list(box),
                              rep=None, s=s_, weight=1.0))
    for r in range(100):
        tasks.append(dict(fn="t_strategies", key=f"s7/1d/lb3/(-1.0, 9.0)/{r}", family="1d", lb=3.0, box=[-1.0, 9.0],
                          rep=r, weight=1.0))
    for sc in STRAT_SCENARIOS:
        for noise in ("low", "moderate"):
            for r in range(reps_md):
                tasks.append(dict(fn="t_strategies", key=f"s7/md/{sc}/{noise}/{r}", family="md", scenario=sc,
                                  noise=noise, rep=r, weight=20.0 * MODELS[SCENARIOS[sc]["model"]]["n_params"]))
                tasks.append(dict(fn="t_model_ref", key=f"s7/ref/{sc}/{noise}/{r}", scenario=sc, noise=noise, rep=r,
                                  weight=3.0))
    return tasks


# ===========================================================================
# Phase 11: other modules
# ===========================================================================
NMR_OPTS_NOISY = ("powell", "nelder-mead", "l-bfgs-b", "differential_evolution")


def _nmr_file(path, rep, sigma):
    """1:1 NMR titration (design A, log beta 4) from the audit's closed-form speciation; two host signals."""
    import pandas as pd
    from validation.unprocessed_spectroscopy import conc_1to1
    H = np.full(10, 1e-3)
    G = np.linspace(0.0, 2e-3, 10)
    C = conc_1to1(H, G, 4.0)
    frac = C[:, 2] / H
    s1 = 7.0 + 0.6 * frac
    s2 = 8.0 - 0.5 * frac
    if sigma > 0:
        rng = np.random.default_rng(np.random.SeedSequence(seed_of(110, rep)))
        s1 = s1 + rng.normal(0, sigma, 10)
        s2 = s2 + rng.normal(0, sigma, 10)
    pd.DataFrame({"H": H, "G": G, "s1": s1, "s2": s2}).to_excel(path, index=False, sheet_name="S")


@task
def t_nmr(task):
    import io
    import tempfile
    from hmfit_core.processors.nmr_processor import process_nmr_data
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "n.xlsx"
        _nmr_file(path, task["rep"], task["sigma"])
        lo, hi = task["box"]
        x0 = float(rng_of(111, task["s"]).uniform(lo, hi))
        seed = int_seed(112, task["s"]) if task["opt"] in GLOBAL_OPT else None
        t0 = time.perf_counter()
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                out = process_nmr_data(str(path), "S", "S", ["H", "G"], ["s1", "s2"], "H", "G",
                                       [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], [x0], [{"min": lo, "max": hi}],
                                       "Newton-Raphson", task["opt"], "Free", [1], k_fixed=None,
                                       multi_start_runs=1, multi_start_seeds=[seed] if seed is not None else None,
                                       weights_mode="unit", signal_parents=["H", "H"])
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}", "x0": x0}
    ed = out.get("export_data") or {}
    st = ed.get("scientific_status") or out.get("scientific_status") or {}
    return {"ok": bool(out.get("success", True)), "x0": x0, "theta": [float(v) for v in np.ravel(ed.get("k", [np.nan]))],
            "scientific_status": st.get("scientific_status") if isinstance(st, dict) else st,
            "local_optimality": ed.get("local_optimality") or out.get("local_optimality"),
            "optimizer_success": (out.get("optimizer_result") or {}).get("success"),
            "seconds": time.perf_counter() - t0}


AB_STARTS = ([2.0, 3.0], [3.0, 9.0], [6.0, 6.5], [9.0, 10.0], [1.0, 12.0], [5.0, 5.2], [11.0, 3.0], [0.0, 14.0])


@task
def t_acid_base(task):
    import tempfile
    from validation import ph_experiment as PH
    from hmfit_core.run_acid_base import run_acid_base
    scen = json.loads((ROOT / "validation" / "configs" / "ph" / f"{task['scen']}.json").read_text())
    scen = dict(scen, pka0=AB_STARTS[task["s"]])
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "d.csv"
        PH._dataset(path, PH.seed_for(scen["base_seed"], task["rep"]), scen)
        t0 = time.perf_counter()
        try:
            res = run_acid_base(PH._cfg(scen, path), progress_cb=lambda _m: None)
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    fit = res.get("fit_result") or res
    theta = None
    for key in ("pka", "pka_values", "theta"):
        if key in res:
            theta = res[key]
            break
    ctx = res.get("errors_context") or {}
    if theta is None:
        theta = ctx.get("theta_hat")
    resid = None
    try:
        resid = float(np.sum(np.square(np.asarray(ctx.get("residuals"), float))))
    except Exception:
        pass
    st = res.get("scientific_status")
    return {"ok": True, "theta": [float(v) for v in np.ravel(theta)] if theta is not None else None,
            "ssq": resid, "truth": scen["pka_true"], "x0": scen["pka0"],
            "success": res.get("success"), "scientific_status": st.get("scientific_status") if isinstance(st, dict) else st,
            "message": str(res.get("message", ""))[:200], "seconds": time.perf_counter() - t0,
            "keys": sorted(res.keys())[:40]}


KIN_STARTS = ([1.0, 0.5], [0.1, 0.1], [5.0, 5.0], [0.4, 1.2], [10.0, 0.01], [0.01, 10.0], [2.0, 2.0], [0.05, 3.0])


@task
def t_kinetics(task):
    from hmfit.kinetics.data.dataset import KineticsDataset
    from hmfit.kinetics.fit.objective import GlobalKineticsObjective
    from hmfit.kinetics.fit.optimizer import fit_global
    from hmfit.kinetics.mechanism_editor.parser import parse_mechanism
    from hmfit.kinetics.model.kinetics_model import KineticsModel
    from validation.kinetics_experiment import seed_for
    scen = json.loads((ROOT / "validation" / "configs" / "kin" / "kin_consec.json").read_text())
    t = np.asarray(scen["t"], float)
    y0 = {k: float(v) for k, v in scen["y0"].items()}
    k_true = {k: float(v) for k, v in scen["k_true"].items()}
    names = list(k_true)
    model = KineticsModel(parse_mechanism(scen["mech"]))
    C = model.solve_concentrations(t, y0, k_true)
    A = np.random.default_rng(1).random((C.shape[1], int(scen.get("n_wl", 12))))
    D = C @ A + np.random.default_rng(seed_for(scen["base_seed"], task["rep"])).normal(0.0, scen["noise"], (t.size, A.shape[1]))
    obj = GlobalKineticsObjective(model, [KineticsDataset(t=t, y0=y0, D=D)], param_names=names)
    t0 = time.perf_counter()
    try:
        res = fit_global(obj, np.asarray(KIN_STARTS[task["s"]], float), bounds=(0.0, np.inf), fixed_mask=None)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    return {"ok": True, "theta": [float(res.params[n]) for n in names], "ssq": float(res.ssq),
            "success": bool(res.result.success), "message": str(res.result.message), "nfev": int(res.nfev),
            "x0": KIN_STARTS[task["s"]], "truth": [k_true[n] for n in names], "notes": list(res.notes),
            "seconds": time.perf_counter() - t0}


def tasks_modules():
    tasks = []
    for opt in OPTIMIZERS:
        for box in ((-1.0, 9.0), (0.0, 6.0)):
            for s_ in range(8):
                tasks.append(dict(fn="t_nmr", key=f"m11/nmr/nf/{opt}/{box}/{s_}", opt=opt, box=list(box), s=s_, rep=0,
                                  sigma=0.0, weight=10.0 if opt in GLOBAL_OPT else 1.0))
    for opt in NMR_OPTS_NOISY:
        for box in ((-1.0, 9.0), (0.0, 6.0)):
            for r in range(50):
                tasks.append(dict(fn="t_nmr", key=f"m11/nmr/noisy/{opt}/{box}/{r}", opt=opt, box=list(box), s=100 + r,
                                  rep=r, sigma=2e-3, weight=5.0 if opt in GLOBAL_OPT else 1.0))
    for sc in ("ph_nmr_2pka", "ph_nmr_close", "ph_pot_2pka"):
        for r in range(5):
            for s_ in range(len(AB_STARTS)):
                tasks.append(dict(fn="t_acid_base", key=f"m11/ab/{sc}/{r}/{s_}", scen=sc, rep=r, s=s_, weight=1.0))
    for r in range(10):
        for s_ in range(len(KIN_STARTS)):
            tasks.append(dict(fn="t_kinetics", key=f"m11/kin/{r}/{s_}", rep=r, s=s_, weight=1.0))
    return tasks


# ===========================================================================
# Phase 1: inventory (static facts from the code, plus probes)
# ===========================================================================
def _scipy_defaults():
    import inspect
    from scipy.optimize import _optimize, _lbfgsb_py, _tnc, _cobyla_py, _slsqp_py
    from scipy.optimize._trustregion_constr.minimize_trustregion_constr import _minimize_trustregion_constr as minimize_trustregion_constr
    funcs = {"powell": _optimize._minimize_powell, "nelder-mead": _optimize._minimize_neldermead,
             "cg": _optimize._minimize_cg, "bfgs": _optimize._minimize_bfgs, "l-bfgs-b": _lbfgsb_py._minimize_lbfgsb,
             "tnc": _tnc._minimize_tnc, "cobyla": _cobyla_py._minimize_cobyla, "slsqp": _slsqp_py._minimize_slsqp,
             "trust-constr": minimize_trustregion_constr}
    out = {}
    for k, f in funcs.items():
        sig = inspect.signature(f)
        out[k] = {n: (repr(p.default) if p.default is not inspect.Parameter.empty else None)
                  for n, p in sig.parameters.items() if n not in ("fun", "x0", "args", "callback", "jac", "hess",
                                                                    "hessp", "bounds", "constraints")}
    from scipy.optimize import differential_evolution, dual_annealing, basinhopping
    for k, f in (("differential_evolution", differential_evolution), ("dual_annealing", dual_annealing),
                 ("basinhopping", basinhopping)):
        sig = inspect.signature(f)
        out[k] = {n: repr(p.default) for n, p in sig.parameters.items() if p.default is not inspect.Parameter.empty}
    return out


INVENTORY_OPTIMIZERS = [
    # gui, internal, implementation, algorithm, derivatives, bounds, notes
    ("powell", "powell", "scipy.optimize.minimize(method='Powell')", "Powell conjugate directions + Brent line search",
     "none", "yes (line search spans the feasible segment)", "default xtol=ftol=1e-4; bounded variant has the false-minimum defect"),
    ("nelder-mead", "nelder-mead", "minimize(method='Nelder-Mead')", "downhill simplex", "none", "yes (clipping)",
     "xatol=fatol=1e-4; initial simplex 5% of x0 (0.00025 if x0=0)"),
    ("trust-constr", "trust-constr", "minimize(method='trust-constr')", "trust-region SQP / interior point",
     "2-point FD gradient, BFGS Hessian", "yes (interior point barrier)", "gtol=xtol=1e-8, maxiter=1000"),
    ("cg", "cg", "minimize(method='CG')", "nonlinear conjugate gradient (Polak-Ribiere)", "2-point FD gradient",
     "NO: bounds dropped with a RuntimeWarning", "gtol=1e-5"),
    ("bfgs", "bfgs", "minimize(method='BFGS')", "quasi-Newton BFGS", "2-point FD gradient",
     "NO: bounds dropped with a RuntimeWarning", "gtol=1e-5"),
    ("l-bfgs-b", "l-bfgs-b", "minimize(method='L-BFGS-B')", "limited-memory BFGS with box projection",
     "2-point FD gradient (eps=1e-8)", "yes (projection)", "ftol=2.2e-9, gtol=1e-5"),
    ("tnc", "tnc", "minimize(method='TNC')", "truncated Newton (Hessian-free CG)", "2-point FD gradient",
     "yes (active set + scaling)", ""),
    ("cobyla", "cobyla", "minimize(method='COBYLA')", "linear approximations in a trust region", "none",
     "yes (as constraints)", "rhobeg=1, tol=1e-4 (final trust radius)"),
    ("slsqp", "slsqp", "minimize(method='SLSQP')", "sequential least-squares QP", "2-point FD gradient",
     "yes", "ftol=1e-6; can stop at the start (observed)"),
    ("differential_evolution", "differential_evolution", "scipy.optimize.differential_evolution",
     "population evolution (best1bin), latin hypercube init, L-BFGS-B polish", "none (polish: FD)",
     "required finite", "maxiter=1000, popsize=15, tol=0.01, x0 added to population; seed=None unless a seed list"),
    ("dual_annealing", "dual_annealing", "scipy.optimize.dual_annealing", "generalized simulated annealing + local search",
     "local search FD", "required finite", "x0 NOT used; maxiter=1000; seed=None unless a seed list"),
    ("basinhopping", "basinhopping", "scipy.optimize.basinhopping", "random perturbation + L-BFGS-B local minimizations",
     "FD in L-BFGS-B", "only inside the local minimizer (steps may leave the box)", "niter=100, stepsize 0.5"),
    ("global_local", "global_local", "differential_evolution + minimize(L-BFGS-B)",
     "DE (maxiter=200, popsize=10, tol=0.05, polish) then L-BFGS-B", "FD", "required finite", "no seed unless list"),
]


def phase_inventory():
    out = {"provenance": provenance(), "scipy_defaults": _scipy_defaults(),
           "optimizers": [dict(zip(("gui_name", "internal_id", "implementation", "algorithm", "derivatives", "bounds",
                                    "notes"), r)) for r in INVENTORY_OPTIMIZERS]}
    # NR vs LM: the same core? probe on one problem: iterations and bitwise results
    from hmfit_core.solvers import NewtonRaphson, LevenbergMarquardt
    from hmfit_core.solvers import nr_conc, lm_conc, speciation_core
    out["nr_lm_shared_core"] = {
        "nr_solve_point_is_core": nr_conc.solve_point is speciation_core.solve_point,
        "lm_solve_point_is_core": lm_conc.solve_point is speciation_core.solve_point,
        "nr_damping": NewtonRaphson._damping, "lm_default_lam0": 1e-2,
        "nr_fast_path_available": bool(nr_conc._FAST_SOLVE1 is not None),
        "algorithm_id": speciation_core.SPECIATION_ALGORITHM}
    write_json("inventory.json", out)
    print(json.dumps(out["nr_lm_shared_core"], indent=1))


# ===========================================================================
# Phase 8: performance under default and equal conditions (inline, sequential)
# ===========================================================================
PERF_SCEN = (("M1-lb3", "low"), ("M2-neg", "low"), ("M4", "low"), ("M7a", "low"))
TIGHT = {"powell": {"xtol": 1e-10, "ftol": 1e-14}, "nelder-mead": {"xatol": 1e-10, "fatol": 1e-16, "maxfev": 20000},
         "trust-constr": {"gtol": 1e-12, "xtol": 1e-12}, "l-bfgs-b": {"ftol": 1e-15, "gtol": 1e-12},
         "tnc": {"xtol": 1e-10, "ftol": 1e-15, "gtol": 1e-12}, "cobyla": {"tol": 1e-10, "maxiter": 20000},
         "slsqp": {"ftol": 1e-15}, "cg": {"gtol": 1e-12}, "bfgs": {"gtol": 1e-12}}


def phase_performance():
    from scipy import optimize
    out = {"provenance": provenance(), "per_eval": [], "runs": []}
    # per-evaluation cost: speciation vs inner linear problem, NR vs LM, cache
    from hmfit_core.processors import spectroscopy_processor as sp
    from hmfit_core.solvers import nr_conc
    for sc, noise in PERF_SCEN:
        data = model_dataset(sc, noise, 0)
        th = np.asarray(SCENARIOS[sc]["log_beta"]) + 0.1
        for alg in SOLVERS:
            solver = sp._build_equilibrium_solver(alg, data["c_tot"], data["model"]["M"], list(data["model"]["nas"]), "Free")
            reps = 200
            t0 = time.perf_counter()
            for _ in range(reps):
                C = solver.concentraciones(th)[0]
            t_spec = (time.perf_counter() - t0) / reps
            W = np.ones((1, data["y"].shape[1]))
            t0 = time.perf_counter()
            for _ in range(reps):
                sp._solve_spectral_model(np.asarray(C), data["y"], weights_row=W, eps_solver_mode="soft_penalty", mu=0.0,
                                         delta_mode="off", alpha_smooth=0.0)
            t_lin = (time.perf_counter() - t0) / reps
            rec = {"scenario": sc, "solver": alg, "points": int(data["c_tot"].shape[0]),
                   "speciation_ms": 1e3 * t_spec, "inner_ls_ms": 1e3 * t_lin}
            if alg == "Newton-Raphson":
                with nr_conc.equilibrium_solution_cache():
                    solver.concentraciones(th)
                    t0 = time.perf_counter()
                    for _ in range(reps):
                        solver.concentraciones(th)
                    rec["speciation_cache_hit_ms"] = 1e3 * (time.perf_counter() - t0) / reps
            out["per_eval"].append(rec)
    # equal-condition runs: default / tight / fixed budget, from 3 truth-independent starts
    for sc, noise in PERF_SCEN:
        data = model_dataset(sc, noise, 0)
        box = _box(data["model"])
        ref = RefModel(data)
        th_ref, F_ref, _ = ref.multistart(box, n_sobol=16, seed=int_seed(120, SCEN_LIST.index(sc)))
        f0 = prod_objective(data)
        f_ref = float(f0(th_ref))
        starts = [start_vectors(sc)[k] for k in ("manual", "conc_guided", "random0")]
        for opt in LOCAL_OPT:
            for mode in ("default", "tight", "budget200"):
                for si, x0 in enumerate(starts):
                    calls = []
                    f = prod_objective(data)

                    def g(x):
                        v = f(x)
                        calls.append((np.asarray(x, float).copy(), v, time.perf_counter()))
                        return v
                    opts = {} if mode == "default" else (dict(TIGHT.get(opt, {})) if mode == "tight" else {})
                    if mode == "budget200":
                        key = {"powell": "maxfev", "nelder-mead": "maxfev", "tnc": "maxfun", "cobyla": "maxiter",
                               "l-bfgs-b": "maxfun", "slsqp": "maxiter", "trust-constr": "maxiter", "cg": "maxiter",
                               "bfgs": "maxiter"}[opt]
                        opts[key] = 200 if key in ("maxfev", "maxfun", "maxiter") and opt in ("powell", "nelder-mead", "tnc", "cobyla", "l-bfgs-b") else 40
                    kw = {} if opt in IGNORES_BOUNDS else {"bounds": box}
                    t0 = time.perf_counter()
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        try:
                            r = optimize.minimize(g, np.asarray(x0, float), method=opt, options=opts, **kw)
                            msg, succ, nit, njev = str(r.message), bool(r.success), int(getattr(r, "nit", 0) or 0), getattr(r, "njev", None)
                        except Exception as exc:
                            msg, succ, nit, njev = f"{type(exc).__name__}: {exc}", False, 0, None
                    sec = time.perf_counter() - t0
                    vals = np.array([c[1] for c in calls])
                    ib = int(np.argmin(vals))
                    best_th = calls[ib][0]

                    def first_hit(tol):
                        for i, (x, v, tt) in enumerate(calls):
                            if np.max(np.abs(x - th_ref)) <= tol:
                                return i + 1, tt - t0
                        return None, None
                    e4, s4 = first_hit(1e-4)
                    e6, s6 = first_hit(1e-6)
                    out["runs"].append({"scenario": sc, "optimizer": opt, "mode": mode, "start": si, "options": opts,
                                        "n_calls": len(calls), "nit": nit, "njev": njev, "seconds": sec,
                                        "seconds_per_call": sec / max(len(calls), 1), "success": succ, "message": msg[:120],
                                        "best_err_vs_ref": float(np.max(np.abs(best_th - th_ref))),
                                        "best_rel_obj_gap": float((vals[ib] - f_ref) / f_ref),
                                        "calls_to_1e-4": e4, "seconds_to_1e-4": s4, "calls_to_1e-6": e6, "seconds_to_1e-6": s6})
        print(sc, "done", flush=True)
    write_json("performance.json", out)


# ===========================================================================
# Phase 9: profiles, surfaces, trajectories (inline)
# ===========================================================================
def phase_surfaces():
    from scipy import optimize
    out = {"provenance": provenance()}
    # 1-D: noise-free design A log beta 4, every trajectory from the failing start of the previous audit
    data = make_data_1to1(4.0, 0.0, None)
    f = prod_objective(data)
    grid = np.linspace(-1.0, 9.0, 2001)
    out["profile_1d"] = {"x": grid.tolist(), "rms": [float(f([x])) for x in grid]}
    traj = {}
    x0 = _p5_start(6, (-1.0, 9.0), False)
    for name, opt, box in (("powell[-1,9]", "powell", [(-1.0, 9.0)]), ("powell[0,6]", "powell", [(0.0, 6.0)]),
                           ("powell-unbounded", "powell", [(None, None)]), ("nelder-mead[-1,9]", "nelder-mead", [(-1.0, 9.0)]),
                           ("l-bfgs-b[-1,9]", "l-bfgs-b", [(-1.0, 9.0)]), ("cobyla[-1,9]", "cobyla", [(-1.0, 9.0)]),
                           ("differential_evolution[-1,9]", "differential_evolution", [(-1.0, 9.0)])):
        r = prod_fit(data, opt, [x0], box, seed=int_seed(130), keep_calls=True)
        traj[name] = {"calls": [[c[0][0], c[1]] for c in r["calls"]], "theta": r["theta"], "raw_theta": r["raw_theta"],
                      "x0": x0}
    out["trajectories_1d"] = traj
    # 2-D: contour maps with trajectories
    surf = {}
    for sc, noise in (("M2-neg", "low"), ("M2-stat-corr", "low"), ("M5-poor", "low"), ("M2-pos-poor", "low"), ("M6-poor", "low")):
        data = model_dataset(sc, noise, 0)
        box = _box(data["model"])
        f = prod_objective(data)
        ref = RefModel(data)
        th_ref, F_ref, _ = ref.multistart(box, n_sobol=16, seed=int_seed(131, SCEN_LIST.index(sc)))
        c = np.asarray(th_ref)
        xs = np.linspace(max(box[0][0], c[0] - 3), min(box[0][1], c[0] + 3), 81)
        ys = np.linspace(max(box[1][0], c[1] - 4), min(box[1][1], c[1] + 4), 81)
        Z = [[float(f([x, y])) for x in xs] for y in ys]
        tr = {}
        for opt in ("powell", "nelder-mead", "l-bfgs-b", "trust-constr", "cobyla"):
            for lab in ("manual", "far_low", "random1"):
                r = prod_fit(data, opt, start_vectors(sc)[lab], box, keep_calls=True)
                tr[f"{opt}/{lab}"] = {"calls": [c_[0] for c_ in r["calls"]][::max(1, len(r["calls"]) // 300)],
                                      "theta": r["theta"], "rms": r["rms"]}
        surf[sc] = {"x": xs.tolist(), "y": ys.tolist(), "rms": Z, "ref_theta": list(map(float, th_ref)),
                    "truth": SCENARIOS[sc]["log_beta"], "trajectories": tr,
                    "identifiability": ref.identifiability(th_ref, max(data["sigma"], 2e-4))}
        print(sc, flush=True)
    out["surfaces_2d"] = surf
    # 3+ parameters: slices (others fixed) and profiles (others re-optimized)
    prof = {}
    for sc in ("M4", "M7a"):
        data = model_dataset(sc, "low", 0)
        box = _box(data["model"])
        ref = RefModel(data)
        th_ref, F_ref, _ = ref.multistart(box, n_sobol=16, seed=int_seed(132, SCEN_LIST.index(sc)))
        th_ref = np.asarray(th_ref)
        p = th_ref.size
        rows = {}
        for i in range(p):
            ts = th_ref[i] + np.linspace(-1.0, 1.0, 31)
            sl, pr = [], []
            prev = th_ref.copy()
            for t in ts:
                x = th_ref.copy()
                x[i] = t
                sl.append(ref.F(x))
                sub = [b for j, b in enumerate(box) if j != i]
                free = [j for j in range(p) if j != i]

                def resid(z, t=t, i=i, free=free):
                    xx = np.empty(p)
                    xx[i] = t
                    xx[free] = z
                    return ref.resid_jac(xx)[0]

                def jac(z, t=t, i=i, free=free):
                    xx = np.empty(p)
                    xx[i] = t
                    xx[free] = z
                    return ref.resid_jac(xx)[1][:, free]
                r = optimize.least_squares(resid, prev[free], jac=jac, method="trf", x_scale="jac",
                                           bounds=([b[0] for b in sub], [b[1] for b in sub]))
                prev = np.empty(p)
                prev[i] = t
                prev[free] = r.x
                pr.append(float(np.sum(r.fun ** 2)))
            rows[i] = {"t": ts.tolist(), "slice_F": sl, "profile_F": pr}
        idf = ref.identifiability(th_ref, max(data["sigma"], 2e-4))
        prof[sc] = {"ref_theta": th_ref.tolist(), "F_ref": F_ref, "params": rows, "identifiability": idf}
        print(sc, flush=True)
    out["profiles_nd"] = prof
    write_json("surfaces.json", out)


# ===========================================================================
# Phase 2 (cont.): invariance to the absorbance scale (stopping rules vs objective units)
# ===========================================================================
def phase_scaling():
    out = {"provenance": provenance(), "rows": []}
    for sc, noise in (("M1-lb3", "low"), ("M2-neg", "low"), ("M4", "low")):
        base = model_dataset(sc, noise, 0)
        box = _box(base["model"])
        for lab in ("manual", "random0", "random1"):
            x0 = start_vectors(sc)[lab]
            for opt in OPTIMIZERS:
                res = {}
                for scale in (1e-3, 1.0, 1e3):
                    d = dict(base, y=np.asarray(base["y"]) * scale)
                    r = prod_fit(d, opt, x0, box, seed=int_seed(140, OPTIMIZERS.index(opt)))
                    res[f"{scale:g}"] = {"theta": r["theta"], "calls": r["objective_calls"], "success": r["success"],
                                         "rms_over_scale": r["rms"] / scale}
                th = np.array([res[k]["theta"] for k in res])
                out["rows"].append({"scenario": sc, "start": lab, "optimizer": opt, "by_scale": res,
                                    "max_theta_spread": float(np.max(np.ptp(th, axis=0)))})
        print(sc, flush=True)
    write_json("scaling.json", out)


# ===========================================================================
# CLI
# ===========================================================================
PHASE_TASKS = {"speciation": lambda: tasks_speciation(), "powell1d": lambda: tasks_p5(), "models_pilot": lambda: tasks_models_pilot(), "strategies": lambda: tasks_strategies(), "modules": lambda: tasks_modules(), "models_confirm": lambda: tasks_models_confirm()}
PHASE_INLINE = {"objective": phase_objective, "inventory": phase_inventory, "performance": phase_performance, "surfaces": phase_surfaces, "scaling": phase_scaling}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase")
    ap.add_argument("--workers", type=int, default=28)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.phase in PHASE_TASKS:
        run_campaign(a.phase, PHASE_TASKS[a.phase](), a.workers)
    elif a.phase in PHASE_INLINE:
        PHASE_INLINE[a.phase]()
    else:
        raise SystemExit(f"unknown phase {a.phase}")


if __name__ == "__main__":
    main()
