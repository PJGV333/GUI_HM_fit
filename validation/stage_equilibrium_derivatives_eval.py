"""Stage 2.5: do the experimental equilibrium sensitivities help a production route?

Compares ``newton_stoichiometric_sensitivity`` with centred differences of the production
``NewtonRaphson.concentraciones`` for 1:1 and 1:2 designs, three concentration scales,
cumulative ('Free'), successive ('Step by step') and non-cooperative transformations, a
fixed column and the common titration point without guest.  Reports agreement, mass
conservation of the derivatives, rejections and cost per call.  Diagnostic only.

    OPENBLAS_NUM_THREADS=1 python -m validation.stage_equilibrium_derivatives_eval --json OUT
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from hmfit_core.derivatives.equilibrium import newton_stoichiometric_sensitivity
from hmfit_core.solvers import NewtonRaphson

M11 = [[1, 0], [0, 1], [1, 1]]
M12 = [[1, 0], [0, 1], [1, 1], [1, 2]]


def cases():
    out = []
    for scale in (1e-6, 1e-3, 1e-1):
        g = np.linspace(0.2, 5.0, 12) * scale
        shift = -np.log10(scale / 1e-3)  # keep binding regime comparable across scales
        out += [
            (f"11_Free_scale{scale:g}", M11, "Free", [3.5 + shift], g, scale, None),
            (f"12_Free_scale{scale:g}", M12, "Free", [3.5 + shift, 6.5 + 2 * shift], g, scale, None),
            (f"12_Step_scale{scale:g}", M12, "Step by step", [3.5 + shift, 3.0 + shift], g, scale, None),
        ]
    g = np.linspace(0.2, 5.0, 12) * 1e-3
    out += [("12_NonCoop_1param", M12, "Non-cooperative", [3.5], g, 1e-3, None),
            ("12_Free_fixed_second", M12, "Free", [3.5, 6.5], g, 1e-3, [False, True]),
            ("11_Free_with_zero_guest", M11, "Free", [3.5], np.r_[0.0, g[1:]], 1e-3, None)]
    return out


def central(solver, theta, h=1e-5):
    cols = []
    for j in range(len(theta)):
        e = np.zeros(len(theta)); e[j] = h
        cols.append((solver.concentraciones(theta + e)[1] - solver.concentraciones(theta - e)[1]) / (2 * h))
    return np.stack(cols, axis=-1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    rows = []
    for name, model, setting, theta, guest, h0, fixed in cases():
        totals = np.column_stack([np.full(guest.size, h0), guest])
        M = np.asarray(model, float).T
        solver = NewtonRaphson(totals, M, nas=[], model_sett=setting)
        theta = np.asarray(theta, float)
        row = {"case": name, "setting": setting, "theta": theta.tolist(), "scale_M": h0}
        try:
            t0 = time.perf_counter()
            for _ in range(20):
                d, reports = newton_stoichiometric_sensitivity(solver, theta, fixed_mask=fixed)
            t_an = (time.perf_counter() - t0) / 20
        except ValueError as exc:
            row["rejected"] = str(exc)
            c = solver.concentraciones(theta)[1]
            row["production_relative_balance_error"] = float(np.max(np.abs(c @ M.T - totals) / np.maximum(totals, 1e-300)))
            row["production_nr_tolerance_absolute"] = float(solver.tol)
            rows.append(row); print(row, flush=True)
            continue
        t0 = time.perf_counter()
        for _ in range(20):
            fd = central(solver, theta)
        t_fd = (time.perf_counter() - t0) / 20
        if fixed is not None:
            fd[..., np.asarray(fixed, bool)] = 0.0
        scale = np.maximum(np.abs(fd).max(axis=(0, 1)), 1e-300)
        conservation = np.einsum("cs,psk->pck", M, d)  # totals fixed -> zero
        row.update(max_rel_error=float(np.max(np.abs(d - fd).max(axis=(0, 1)) / scale)),
                   max_conservation_rel=float(np.abs(conservation).max() / np.abs(d).max()),
                   max_condition=float(max(r.get("condition_number", np.nan) for r in reports)),
                   seconds_analytic=t_an, seconds_central_fd=t_fd)
        rows.append(row)
        print(row, flush=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
