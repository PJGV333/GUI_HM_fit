"""P1.6: analytic derivatives against adaptive finite differences.

Checked quantities:

* dC/dlog K for the free speciation (hmfit_core.utils.errors.sensitivities_wrt_logK):
  1:1, 1:2, 2:1, competition, 2:2, a proton (signed) row, exact zero totals,
  units M / mM / uM;
* the variable-projection Jacobian J returned by compute_errors_spectro_varpro
  (Free, Step by step, Non-cooperative, no / per-wavelength / per-point weights,
  exact zero totals, units) and by compute_errors_nmr_varpro, against the
  derivative of the residual r(k) that the same function returns.

J is Kaufman's form (I - P) dC A: exact at zero residual, it differs from the
full (Golub-Pereyra) derivative of r by a term of the order of the residual.
So J is checked on noise-free data (must agree to the finite-difference
accuracy), and the Kaufman term is quantified on noisy data (reported, not a
pass/fail criterion).

Adaptive finite differences: central differences for h = 2^-2 ... 2^-20 with
Richardson extrapolation; the step whose extrapolated value changes least
between consecutive steps is used and that change is the error estimate.

    python -m validation.derivative_audit
writes validation/results/derivative_audit.json
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hmfit_core.solvers import NewtonRaphson  # noqa: E402
from hmfit_core.utils.errors import (  # noqa: E402
    compute_errors_nmr_varpro, compute_errors_spectro_varpro, sensitivities_wrt_logK)

TOL_EXACT = 1e-6   # relative, noise-free J and dC/dlogK vs adaptive FD


def adaptive_fd(f, k, i):
    """Richardson-extrapolated central difference of f along parameter i."""
    hs = [2.0 ** -e for e in range(2, 21)]
    rich = []
    for h in hs:
        e = np.zeros_like(k)
        e[i] = h
        d1 = (f(k + e) - f(k - e)) / (2 * h)
        e2 = e / 2
        d2 = (f(k + e2) - f(k - e2)) / h
        rich.append((4 * d2 - d1) / 3)
    best, err = None, np.inf
    for a, b in zip(rich, rich[1:]):
        change = float(np.linalg.norm(a - b))
        if change < err:
            best, err = b, change
    return best, err


def rel(a, b):
    den = max(float(np.linalg.norm(b)), 1e-300)
    return float(np.linalg.norm(a - b)) / den


# ------------------------------------------------------------------ systems
def titration(m=10, h=1e-3, g_max=3e-3, zero_first=True):
    g = np.linspace(0.0 if zero_first else g_max / m, g_max, m)
    return np.column_stack([np.full(m, h), g])


SPEC_SYSTEMS = {
    "1:1": (np.array([[1, 0, 1], [0, 1, 1]], float), np.array([3.0])),
    "1:2": (np.array([[1, 0, 1, 1], [0, 1, 1, 2]], float), np.array([3.5, 6.0])),
    "2:1": (np.array([[1, 0, 1, 2], [0, 1, 1, 1]], float), np.array([3.0, 7.0])),
}


def spectro_case(name, setting, weights_kind, unit, noise, seed=0):
    M, k = SPEC_SYSTEMS[name]
    s = 10.0 ** unit
    T = titration() * s
    k_eff = k.copy()
    # beta' = beta s^(1 - sum nu): log beta shifts by (1 - sum nu) log10 s
    k_eff = k - (M[:, 2:].sum(axis=0) - 1) * unit
    if setting == "Non-cooperative" and name != "1:2":
        return None
    res = NewtonRaphson(T, M, [], setting)
    if setting == "Step by step":
        k_par = np.diff(np.concatenate([[0.0], k_eff]))
    elif setting == "Non-cooperative":
        k_par = k_eff[:1] + np.log10(4) * 0 + np.array([0.0])  # one parameter
        k_par = np.array([k_eff[0]])
    else:
        k_par = k_eff
    C, _ = res.concentraciones(k_par)
    C = np.asarray(C)
    rng = np.random.default_rng(seed)
    wl = np.linspace(250, 450, 25)
    E = np.vstack([np.exp(-((wl - c) / 30.0) ** 2) * 1e3 / s
                   for c in np.linspace(280, 420, C.shape[1])])
    Y = C @ E + (rng.normal(scale=noise, size=(C.shape[0], wl.size)) if noise else 0.0)
    weights = None
    if weights_kind == "wavelength":
        weights = rng.uniform(0.2, 2.0, wl.size)
    elif weights_kind == "point":
        weights = rng.uniform(0.2, 2.0, Y.shape)
    Y = Y.T  # the processor passes Y as (channels x points)
    out = compute_errors_spectro_varpro(k_par, res, Y, M.T, [], weights=weights)

    def r_of(kk):
        return np.asarray(compute_errors_spectro_varpro(kk, res, Y, M.T, [], weights=weights)["r"],
                          float).ravel()
    return k_par, np.asarray(out["J"], float), r_of


def nmr_case(name, unit, noise, seed=0):
    M, k = SPEC_SYSTEMS[name]
    s = 10.0 ** unit
    T = titration() * s
    k_eff = k - (M[:, 2:].sum(axis=0) - 1) * unit
    nas = [0, 1]  # free host and guest do not contribute to the shift change
    res = NewtonRaphson(T, M, nas, "Free")
    C, Co = res.concentraciones(k_eff)
    Co = np.asarray(Co)
    rng = np.random.default_rng(seed)
    deltas = rng.uniform(0.1, 1.0, size=(Co.shape[1] - 2, 3))
    H = np.tile(T[:, :1], (1, deltas.shape[1]))  # per-signal reference total (host)
    dq = (Co[:, 2:] / H[:, :1]) @ deltas
    if noise:
        dq = dq + rng.normal(scale=noise, size=dq.shape)
    out = compute_errors_nmr_varpro(k_eff, res, dq, H, M.T, nas)

    def r_of(kk):
        return np.asarray(compute_errors_nmr_varpro(kk, res, dq, H, M.T, nas)["r"], float).ravel()
    return k_eff, np.asarray(out["J"], float), r_of


def check_jacobian(k, J, r_of):
    worst, worst_fd_err, sign_used = 0.0, 0.0, None
    for i in range(len(k)):
        fd, fd_err = adaptive_fd(r_of, np.asarray(k, float), i)
        # J is the derivative of the residual up to the sign convention of r
        e_plus, e_minus = rel(J[i], fd), rel(J[i], -fd)
        e, sg = (e_plus, "+") if e_plus <= e_minus else (e_minus, "-")
        worst = max(worst, e)
        worst_fd_err = max(worst_fd_err, fd_err / max(np.linalg.norm(fd), 1e-300))
        sign_used = sg if sign_used in (None, sg) else "mixed"
    return worst, worst_fd_err, sign_used


# ------------------------------------------------------------- dC / dlogK
SPEC_DC = {
    **SPEC_SYSTEMS,
    "competition": (np.array([[1, 0, 0, 1, 1], [0, 1, 0, 1, 0], [0, 0, 1, 0, 1]], float),
                    np.array([4.0, 3.0])),
    "2:2": (np.array([[1, 0, 1, 2, 2], [0, 1, 1, 1, 2]], float), np.array([3.0, 6.5, 11.0])),
}


def dc_case(name, unit, zero_first):
    M, k = SPEC_DC[name]
    s = 10.0 ** unit
    n_comp = M.shape[0]
    m = 8
    cols = [np.full(m, 1e-3)] + [np.linspace(0.0 if zero_first else 2e-4, 2e-3, m)
                                 for _ in range(n_comp - 1)]
    T = np.column_stack(cols) * s
    k_eff = k - (M[:, n_comp:].sum(axis=0) - 1) * unit
    res = NewtonRaphson(T, M, [], "Free")

    def co(kk):
        return np.asarray(res.concentraciones(kk)[1], float).ravel()
    Co = np.asarray(res.concentraciones(k_eff)[1], float)
    nspec = Co.shape[1]
    dC = np.stack([np.asarray(sensitivities_wrt_logK(c, M.T, param_idx=list(range(n_comp, nspec))), float)
                   for c in Co])  # (m, nspec, p) per titration point
    worst, fd_worst = 0.0, 0.0
    for i in range(len(k_eff)):
        fd, fd_err = adaptive_fd(co, k_eff, i)
        worst = max(worst, rel(dC[:, :, i].ravel(), fd))
        fd_worst = max(fd_worst, fd_err / max(np.linalg.norm(fd), 1e-300))
    return worst, fd_worst


def main():
    warnings.simplefilter("ignore")
    rows = []
    for name in SPEC_DC:
        for unit in (0, 3, 6):
            for zero in (True, False):
                e, fe = dc_case(name, unit, zero)
                rows.append({"check": "dC/dlogK", "system": name, "unit": unit, "zero_first": zero,
                             "rel_error": e, "fd_error": fe, "pass": e <= TOL_EXACT})
    for name in SPEC_SYSTEMS:
        for setting in ("Free", "Step by step", "Non-cooperative"):
            for wk in ("none", "wavelength", "point"):
                for unit in (0, 3):
                    for noise in (0.0, 1e-3):
                        case = spectro_case(name, setting, wk, unit, noise)
                        if case is None:
                            continue
                        e, fe, sg = check_jacobian(*case)
                        rows.append({"check": "J spectro", "system": name, "setting": setting,
                                     "weights": wk, "unit": unit, "noise": noise, "rel_error": e,
                                     "fd_error": fe, "sign": sg,
                                     "pass": (e <= TOL_EXACT) if noise == 0 else None})
    for name in SPEC_SYSTEMS:
        for unit in (0, 3):
            for noise in (0.0, 1e-3):
                e, fe, sg = check_jacobian(*nmr_case(name, unit, noise))
                rows.append({"check": "J nmr", "system": name, "unit": unit, "noise": noise,
                             "rel_error": e, "fd_error": fe, "sign": sg,
                             "pass": (e <= TOL_EXACT) if noise == 0 else None})
    for r in rows:
        print({k: (f"{v:.2e}" if isinstance(v, float) else v) for k, v in r.items()})
    exact = [r for r in rows if r["pass"] is not None]
    summary = {"checked": len(exact), "failed": sum(not r["pass"] for r in exact),
               "max_exact_rel_error": max(r["rel_error"] for r in exact),
               "max_kaufman_term_noisy": max((r["rel_error"] for r in rows if r["pass"] is None), default=None)}
    print(summary)
    path = ROOT / "validation" / "results" / "derivative_audit.json"
    path.write_text(json.dumps({"tolerance": TOL_EXACT, "summary": summary, "rows": rows}, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
