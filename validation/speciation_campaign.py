"""P1.5: speciation campaign over random systems against independent references.

Every system is solved by NewtonRaphson and LevenbergMarquardt and compared
with a reference computed independently of the float code:

* 1:1 systems: the cancellation-free quadratic at 50 digits (decimal);
* every system: Newton in u = ln c carried out in 50-digit decimal arithmetic
  with its own Gaussian elimination. The positive solution is unique (strict
  convexity of the potential), so a reference that converges is the solution;
  it is accepted only when its own balances hold to 1e-30 relative.

A result passes when every species agrees with the reference to 1e-8
relative (absolute floor 1e-8 x the largest total for species far below the
other terms of their balances), every exact zero is an exact zero, and the
independent balance check of speciation_core accepts it. Failures are
recorded with their class: "raised" (the solver refused; acceptable only if
the reference also fails) or "wrong" (a returned result that is not the
solution: the class that must be empty).

Families: 1:1, 1:2, 2:1, 1:1+1:2 (simultaneous), competition (H + G1 + G2),
2:2 family, three components, protonation (L, H+ with HL, H2L, OH- and a
metal complex; signed proton balance), with model settings Free, Step by
step and Non-cooperative (the latter two through the solvers' own constant
transforms), traces, exact zero totals, weak and strong binding, totals from
1e-12 to 1 M, and the units M, mM and uM with
log beta' = log beta + (1 - sum nu) log10 s.

    OPENBLAS_NUM_THREADS=1 python -m validation.speciation_campaign [--n 1200] [--seed 20261214]
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np

from hmfit_core.solvers import LevenbergMarquardt, NewtonRaphson
from hmfit_core.solvers.speciation_core import balance_report

ROOT = Path(__file__).resolve().parents[1]
getcontext().prec = 50
SPECIES_RTOL = 1e-8

# complexes only (columns appended after the identity of the free components)
FAMILIES = {
    "1:1": (2, [[1, 1]]),
    "1:2": (2, [[1, 1], [1, 2]]),
    "2:1": (2, [[1, 1], [2, 1]]),
    "1:1+1:2": (2, [[1, 1], [1, 2]]),
    "competition": (3, [[1, 1, 0], [1, 0, 1]]),
    "2:2": (2, [[1, 1], [2, 1], [1, 2], [2, 2]]),
    "three": (3, [[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 1, 1]]),
    # components L, H, M: HL, H2L, OH- (nu_H = -1), ML
    "protonation": (3, [[1, 1, 0], [1, 2, 0], [0, -1, 0], [1, 0, 1]]),
}
NONCOOP = {"1:2", "1:1+1:2"}  # one stepwise series (1:1, 1:2) of the same host


def model_matrix(name):
    n, cx = FAMILIES[name]
    return np.column_stack([np.eye(n), np.asarray(cx, float).T])


# ---------------------------------------------------------------- reference
def _d(x):
    return Decimal(repr(float(x)))


def reference(M, K, T, *, max_iter=400):
    """50-digit Newton in u = ln c; returns species as Decimals or None."""
    n, s = M.shape
    Md = [[Decimal(int(M[i, j])) for j in range(s)] for i in range(n)]
    lk = [_d(k).ln() for k in K]
    Td = [_d(t) for t in T]
    absent = [all(M[i, j] >= 0 for j in range(s)) and T[i] == 0.0 for i in range(n)]
    keep_s = [not any(absent[i] and M[i, j] > 0 for i in range(n)) for j in range(s)]
    rows = [i for i in range(n) if not absent[i]]
    cols = [j for j in range(s) if keep_s[j]]
    ref_scale = max((abs(t) for t in Td), default=Decimal(1)) or Decimal(1)
    u = {i: (Td[i] if Td[i] > 0 else (-Td[i] if Td[i] < 0 else ref_scale)).ln() for i in rows}

    def species(uu):
        return {j: (lk[j] + sum(Md[i][j] * uu[i] for i in rows)).exp() for j in cols}

    def residual(c):
        return {i: Td[i] - sum(Md[i][j] * c[j] for j in cols) for i in rows}

    def scale(c):
        return {i: max(abs(Td[i]), sum(abs(Md[i][j]) * c[j] for j in cols)) for i in rows}

    for _ in range(max_iter):
        c = species(u)
        r = residual(c)
        S = scale(c)
        err = max((abs(r[i]) / S[i] for i in rows), default=Decimal(0))
        if err < Decimal("1e-30"):
            out = [Decimal(0)] * s
            for j in cols:
                out[j] = c[j]
            return out
        A = [[sum(Md[i][j] * Md[k][j] * c[j] for j in cols) for k in rows] for i in rows]
        b = [r[i] for i in rows]
        du = _gauss(A, b)
        if du is None:
            return None
        big = max(abs(x) for x in du)
        if big > 2:
            du = [x * 2 / big for x in du]
        merit = sum((r[i] / S[i]) ** 2 for i in rows)
        alpha = Decimal(1)
        for _ in range(60):
            ut = {i: u[i] + alpha * du[k] for k, i in enumerate(rows)}
            rt = residual(species(ut))
            if sum((rt[i] / S[i]) ** 2 for i in rows) < merit:
                break
            alpha /= 2
        else:
            return None
        u = ut
    return None


def _gauss(A, b):
    n = len(b)
    A = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(A[r][col]))
        if A[piv][col] == 0:
            return None
        A[col], A[piv] = A[piv], A[col]
        for r in range(col + 1, n):
            f = A[r][col] / A[col][col]
            for k in range(col, n + 1):
                A[r][k] -= f * A[col][k]
    x = [Decimal(0)] * n
    for r in range(n - 1, -1, -1):
        x[r] = (A[r][n] - sum(A[r][k] * x[k] for k in range(r + 1, n))) / A[r][r]
    return x


def analytic_11(H, G, K):
    H, G, K = _d(H), _d(G), _d(K)
    if G == 0 or H == 0:
        return [H, G, Decimal(0)]
    b = H + G + 1 / K
    hg = 2 * H * G / (b + ((H - G) ** 2 + (2 * (H + G) + 1 / K) / K).sqrt())
    return [H - hg, G - hg, hg]


# ---------------------------------------------------------------- systems
def draw_system(rng, idx):
    name = list(FAMILIES)[idx % len(FAMILIES)]
    M = model_matrix(name)
    n, s = M.shape
    n_cx = s - n
    setting = "Free"
    if name in NONCOOP and rng.random() < 0.3:
        setting = "Non-cooperative"
    elif name not in ("protonation", "competition") and rng.random() < 0.2:
        setting = "Step by step"
    regime = rng.choice(["weak", "moderate", "strong", "extreme"])
    lo, hi = {"weak": (-2, 2), "moderate": (2, 6), "strong": (6, 10), "extreme": (10, 14)}[regime]
    if name == "protonation":
        logk = np.array([rng.uniform(4, 11), 0.0, -14.0, rng.uniform(lo, hi)])
        logk[1] = logk[0] + rng.uniform(2, 6)  # overall beta of H2L
    elif setting == "Non-cooperative":
        logk = np.array([rng.uniform(lo, hi)])
    elif setting == "Step by step":
        logk = rng.uniform(lo, hi, n_cx)
    else:
        # overall betas: roughly additive in the number of bonds
        bonds = np.asarray(FAMILIES[name][1], float).sum(axis=1) - 1
        logk = rng.uniform(lo, hi) * np.maximum(bonds, 1) + rng.uniform(-1, 1, n_cx)
    conc = rng.choice(["trace", "dilute", "mM", "concentrated", "mixed"])
    clo, chi = {"trace": (-12, -8), "dilute": (-8, -5), "mM": (-5, -2), "concentrated": (-2, 0),
                "mixed": (-12, 0)}[conc]
    n_pts = 6
    T = 10.0 ** rng.uniform(clo, chi, (n_pts, n))
    if name == "protonation":
        # proton total: added acid (+) or base (-) relative to L, any sign
        T[:, 1] = T[:, 0] * rng.uniform(-1.5, 2.5, n_pts)
    zero = rng.random() < 0.35
    if zero:  # exact zeros of a component in some points (never a signed row)
        cand = [i for i in range(n) if (M[i] >= 0).all()]
        i = int(rng.choice(cand))
        T[rng.random(n_pts) < 0.5, i] = 0.0
    return {"id": idx, "family": name, "setting": setting, "regime": str(regime), "conc": str(conc),
            "zero_totals": bool(zero), "M": M, "logk": logk, "T": T}


def species_error(c, ref, T):
    """Max relative error, with an absolute floor for species far below their balances."""
    floor = SPECIES_RTOL * float(np.max(np.abs(T))) * 1e-6
    worst = 0.0
    zeros_ok = True
    for x, r in zip(c, ref):
        if r == 0:
            zeros_ok &= x == 0.0
            continue
        rf = float(r)
        e = abs(Decimal(repr(float(x))) - r) / max(abs(r), Decimal(repr(floor)))
        worst = max(worst, float(e))
    return worst, zeros_ok


def run_system(sys_, units=(0, 3, 6), solvers=(NewtonRaphson, LevenbergMarquardt)):
    M, logk, T0, setting = sys_["M"], sys_["logk"], sys_["T"], sys_["setting"]
    n, s = M.shape
    out = []
    for p in units:
        sc = 10.0 ** p
        nu = M.sum(axis=0)
        probe = NewtonRaphson(T0[:1], M, nas=[], model_sett=setting)
        K_M = np.asarray(probe._prepare_K_numeric(logk), float)  # beta in M (overall)
        logK_unit = np.log10(K_M) + (1.0 - nu) * p
        T = T0 * sc
        refs = []
        for row in T:
            if sys_["family"] == "1:1":
                refs.append(analytic_11(row[0], row[1], 10.0 ** logK_unit[2]))
            else:
                refs.append(reference(M, 10.0 ** logK_unit, row))
        for cls in solvers:
            rec = {"id": sys_["id"], "unit": p, "solver": cls.__name__}
            if any(r is None for r in refs):
                rec["reference"] = "failed"
            # the solver receives the constants in the unit (Free, overall log beta)
            solver = cls(T, M, nas=[], model_sett="Free")
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _, full = solver.concentraciones(logK_unit[n:])
                full = np.asarray(full, float)
            except Exception as exc:  # noqa: BLE001 - classified
                rec.update(status="raised", error=f"{type(exc).__name__}: {exc}")
                out.append(rec)
                continue
            errs, zeros = [], True
            for c, r in zip(full, refs):
                if r is None:
                    continue
                e, z = species_error(c, r, T)
                errs.append(e)
                zeros &= z
            bal = balance_report(M, T, full, rtol=1e-8)
            worst = max(errs) if errs else float("nan")
            ok = bool(errs) and worst <= SPECIES_RTOL and zeros and bal["valid"]
            rec.update(status="ok" if ok else "wrong", max_species_rel_error=worst, exact_zeros=bool(zeros),
                       balance_valid=bool(bal["valid"]), max_rel_balance_error=bal["max_rel_error"])
            out.append(rec)
        # the model settings path itself, in M with the user's constants
        if p == 0 and setting != "Free":
            for cls in solvers:
                try:
                    _, full = cls(T, M, nas=[], model_sett=setting).concentraciones(logk)
                    e = max(species_error(c, r, T)[0] for c, r in zip(np.asarray(full, float), refs)
                            if r is not None)
                    out.append({"id": sys_["id"], "unit": 0, "solver": cls.__name__ + "/" + setting,
                                "status": "ok" if e <= SPECIES_RTOL else "wrong", "max_species_rel_error": e})
                except Exception as exc:  # noqa: BLE001
                    out.append({"id": sys_["id"], "unit": 0, "solver": cls.__name__ + "/" + setting,
                                "status": "raised", "error": f"{type(exc).__name__}: {exc}"})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--out", default=str(ROOT / "validation/results/speciation_campaign.json"))
    ap.add_argument("--rev", default=None, help="test the solvers of a git revision (control run)")
    a = ap.parse_args(argv)
    solvers = (NewtonRaphson, LevenbergMarquardt)
    if a.rev:
        from validation.p0_speciation_cases import load_solvers
        solvers = load_solvers(a.rev)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    systems, rows = [], []
    for i in range(a.n):
        sys_ = draw_system(rng, i)
        systems.append({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in sys_.items()})
        rows += run_system(sys_, solvers=solvers)
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{a.n} systems  {time.time() - t0:.0f}s", flush=True)
    summary = {}
    for r in rows:
        key = r["solver"]
        d = summary.setdefault(key, {"ok": 0, "wrong": 0, "raised": 0, "reference_failed": 0})
        d[r["status"]] += 1
        d["reference_failed"] += r.get("reference") == "failed"
    by_class = {}
    sysmap = {s["id"]: s for s in systems}
    for r in rows:
        if r["status"] != "ok":
            s_ = sysmap[r["id"]]
            key = f"{r['solver']}|{r['status']}|{s_['family']}|{s_['regime']}|{s_['conc']}"
            by_class[key] = by_class.get(key, 0) + 1
    result = {"n_systems": a.n, "seed": a.seed, "revision": a.rev or "worktree", "species_rtol": SPECIES_RTOL, "seconds": time.time() - t0,
              "summary": summary, "failures_by_class": by_class,
              "failures": [r for r in rows if r["status"] != "ok"], "systems": systems}
    Path(a.out).write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(json.dumps({"summary": summary, "failures_by_class": by_class}, indent=1))


if __name__ == "__main__":
    main()
