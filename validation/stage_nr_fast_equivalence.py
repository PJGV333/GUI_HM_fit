"""Equivalence of the overhead-reduced Newton-Raphson path with the reference solver.

For every case the same ``NewtonRaphson`` problem is solved twice, with
``fast_path=False`` (reference) and ``fast_path=True``, and the following must be
*bitwise* identical (dtype, shape and bytes of arrays; IEEE-754 bit pattern of floats): free and complex concentrations (both returned arrays), the final
balance-residual norm and iteration count of every titration point, the exception type
and message, and whether the point needed the reference fallback.  The balance residual
relative to the totals is also recorded.  Identity on these inputs is evidence, not a
proof for all inputs.

    OPENBLAS_NUM_THREADS=1 python -m validation.stage_nr_fast_equivalence --json OUT [--n 200]
"""
from __future__ import annotations

import argparse
import json
import struct
import time

import numpy as np

from hmfit_core.solvers import NewtonRaphson

# species x components (as in the GUI); complexes after the free components
M11 = [[1, 0], [0, 1], [1, 1]]
M12 = [[1, 0], [0, 1], [1, 1], [1, 2]]
M21 = [[1, 0], [0, 1], [1, 1], [2, 1]]
M13 = [[1, 0], [0, 1], [1, 1], [1, 2], [1, 3]]
M22 = [[1, 0], [0, 1], [1, 1], [2, 1], [1, 2], [2, 2]]
# three reagents R, Q, X (literature receptor 1 final model: RQX, RX, R2, R2X, QX)
M3R = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [1, 0, 1], [2, 0, 0], [2, 0, 1], [0, 1, 1]]
# For a valid model each component's free species contributes 1 to the Jacobian diagonal,
# so an exactly singular Jacobian is not reachable from these inputs; the LinAlgError
# fallback is exercised by fault injection in tests/test_nr_fast_path.py.


def _totals(n_comp, scale, n, zero_first=True, rng=None):
    host = np.full(n, scale)
    guest = np.linspace(0.0 if zero_first else 0.05 * scale, 5 * scale, n)
    cols = [host, guest]
    for _ in range(n_comp - 2):
        cols.append(np.linspace(0.5 * scale, 2 * scale, n))
    return np.column_stack(cols[:n_comp])


def cases(n_k: int, rng: np.random.Generator):
    out = []
    shift = {1.0: -3.0, 1e-3: 0.0, 1e-6: 3.0}  # keep binding in range across scales
    for name, model, n_cx in (("1:1", M11, 1), ("1:2", M12, 2), ("2:1", M21, 2), ("1:3", M13, 3),
                              ("2:2-family", M22, 4)):
        for scale in (1.0, 1e-3, 1e-6):
            for setting in ("Free", "Step by step", "Non-cooperative"):
                if setting == "Non-cooperative" and name in ("2:1", "2:2-family"):
                    continue  # no single non-cooperative series for these models
                base = np.array([3.5 * (j + 1) for j in range(n_cx)]) + np.array(
                    [shift[scale] * (j + 1) for j in range(n_cx)])
                if setting == "Step by step":
                    base = np.diff(np.r_[0.0, base])
                if setting == "Non-cooperative":
                    base = base[:1]
                ks = [base + rng.normal(0, 2.5, base.size) for _ in range(n_k)]  # weak..strong
                ks += [base + 8.0, base - 8.0, np.full(base.size, 14.0), np.full(base.size, -6.0)]
                out.append((f"{name} {setting} scale={scale:g}", model, setting, _totals(2, scale, 12), ks))
    # three reagents (literature-type model), mM
    base = np.array([6.1, 2.9, 0.8, 4.5, 4.1])
    ks = [base + rng.normal(0, 1.5, base.size) for _ in range(n_k)]
    out.append(("R,Q,X 5 complexes Free scale=1e-3", M3R, "Free", _totals(3, 1e-3, 20), ks))
    # all-zero totals in one row and zero host
    t = _totals(2, 1e-3, 12)
    t[3] = 0.0
    t[5, 0] = 0.0
    out.append(("1:2 Free zero totals rows", M12, "Free", t, [np.array([3.5, 6.5]) + rng.normal(0, 2, 2)
                                                          for _ in range(n_k)]))
    # ill-conditioned: very strong binding at equivalence, tiny excess
    t = np.column_stack([np.full(15, 1e-3), np.linspace(0.995e-3, 1.005e-3, 15)])
    out.append(("1:1 Free ill-conditioned equivalence", M11, "Free", t,
                 [np.array([v]) for v in np.linspace(8, 16, n_k)]))
    # non-finite constants
    out.append(("1:1 non-finite K", M11, "Free", _totals(2, 1e-3, 12), [np.array([np.inf]), np.array([np.nan]),
                                                                          np.array([400.0])]))
    return out


def same_bits(a, b) -> bool:
    """Binary identity: dtype, shape and bytes for arrays; IEEE-754 bit pattern for floats."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    if isinstance(a, float) or isinstance(b, float):
        return type(a) is type(b) and struct.pack("<d", a) == struct.pack("<d", b)
    return a == b


def _run(solver, k):
    solver.solve_log = []
    try:
        C, full = solver.concentraciones(k)
        res = ("ok", np.asarray(C), np.asarray(full))
    except Exception as exc:  # noqa: BLE001 - recorded and compared
        res = ("exc", type(exc).__name__, str(exc))
    log = solver.solve_log
    solver.solve_log = None
    return res, log


def compare_case(name, model, setting, totals, ks):
    M = np.asarray(model, float).T
    ref = NewtonRaphson(totals, M, nas=[1], model_sett=setting)
    fast = NewtonRaphson(totals, M, nas=[1], model_sett=setting)
    ref.fast_path = False
    fast.fast_path = True
    row = {"case": name, "setting": setting, "n_k": len(ks), "mismatch": 0, "exceptions": {},
           "points": 0, "fast_points": 0, "fallback_points": 0, "iterations_max": 0,
           "max_rel_balance_residual": 0.0, "first_mismatch": None}
    t_ref = t_fast = 0.0
    for k in ks:
        t0 = time.perf_counter(); a, la = _run(ref, k); t_ref += time.perf_counter() - t0
        t0 = time.perf_counter(); b, lb = _run(fast, k); t_fast += time.perf_counter() - t0
        same = a[0] == b[0]
        if same and a[0] == "ok":
            same = same_bits(a[1], b[1]) and same_bits(a[2], b[2])
        elif same:
            same = a[1:] == b[1:]
        # per-point trace up to the first exception: iterations and residual bitwise equal
        same = same and len(la) == len(lb) and all(
            x["iterations"] == y["iterations"] and same_bits(x["residual"], y["residual"]) for x, y in zip(la, lb))
        if not same:
            row["mismatch"] += 1
            row["first_mismatch"] = row["first_mismatch"] or {"k": np.asarray(k).tolist()}
        if a[0] == "exc":
            key = f"{a[1]}: {a[2]}"
            row["exceptions"][key] = row["exceptions"].get(key, 0) + 1
        else:
            balance = np.abs(a[2] @ np.asarray(model, float) - totals)
            rel = balance / np.where(totals > 0, totals, 1.0)
            row["max_rel_balance_residual"] = max(row["max_rel_balance_residual"], float(rel.max()))
        row["points"] += len(lb)
        row["fast_points"] += sum(x["path"] == "fast" for x in lb)
        row["fallback_points"] += sum(x["path"] == "reference" for x in lb)
        row["iterations_max"] = max([row["iterations_max"]] + [x["iterations"] for x in lb])
    row["seconds_reference"], row["seconds_fast"] = t_ref, t_fast
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args(argv)
    rows = []
    for c in cases(a.n, np.random.default_rng(20261202)):
        r = compare_case(*c)
        rows.append(r)
        print(f"{r['case']:42s} mism={r['mismatch']:3d}/{r['n_k']:3d} pts fast/fallback={r['fast_points']}/{r['fallback_points']} "
              f"exc={sum(r['exceptions'].values())} it_max={r['iterations_max']} bal={r['max_rel_balance_residual']:.1e} "
              f"speed={r['seconds_reference'] / max(r['seconds_fast'], 1e-12):.2f}x", flush=True)
    total = sum(r["mismatch"] for r in rows)
    print("TOTAL mismatches:", total)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump({"total_mismatches": total, "rows": rows}, fh, indent=1)
    return 0 if total == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
