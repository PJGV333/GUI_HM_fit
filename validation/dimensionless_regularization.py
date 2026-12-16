"""P1.1 / P1.2: resolution and invariance study of the regularization conventions.

Design: the golden 1:1 system (log beta 3, 10 points, three Gaussian bands on
240-600 nm), no drift and no preprocessing (soft_penalty, no baseline, no
weighting), so that only the regularization differs between runs.

A. Discretization effect (noise-free data): for a fixed regularization the
   estimate should not depend on the number of channels when the penalty is
   a discretization of a resolution-independent functional. 31, 61, 121, 241,
   481 regular channels and 121 irregular channels; absolute (index D2,
   alpha fixed) vs dimensionless_v1 (continuous operator, alpha~ fixed).
B. Information gain (noise 2e-4, 20 replicates per resolution): the
   spread of log beta should shrink with more channels while the mean
   (the regularization bias) stays put.
C. Invariances (noisy data, 121 channels): concentration unit M / mM / uM
   and a global weight scale x1 / x25.

    python -m validation.dimensionless_regularization [--quick]
writes validation/results/dimensionless_regularization.json
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hmfit_core import run_spectroscopy  # noqa: E402
from hmfit_core.solvers import NewtonRaphson  # noqa: E402

RESOLUTIONS = [31, 61, 121, 241, 481]
NOISE = 2e-4
ABSOLUTE_ALPHA = [1e-9, 1e-7]           # absolute numbers (M), index operator
DIMENSIONLESS_ALPHA = [1e-12, 1e-10]    # alpha~


def channels(n, irregular=False, seed=0):
    if not irregular:
        return np.linspace(240.0, 600.0, n)
    x = np.sort(np.random.default_rng(seed).uniform(240.0, 600.0, n - 2))
    return np.concatenate([[240.0], x, [600.0]])


def generate(wl, noise, seed, unit_power=0):
    m = 10
    c_tot = np.column_stack([np.full(m, 1e-3), np.linspace(0.0, 2e-3, m)])
    model = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    c, _ = NewtonRaphson(c_tot, model, nas=[], model_sett="Free").concentraciones(np.array([3.0]))
    eps = np.vstack([1.2e3 * np.exp(-((wl - 265.0) ** 2) / (2 * 22.0 ** 2)),
                     0.8e3 * np.exp(-((wl - 320.0) ** 2) / (2 * 26.0 ** 2)),
                     1.6e3 * np.exp(-((wl - 350.0) ** 2) / (2 * 30.0 ** 2))])
    y = np.asarray(c) @ eps
    if noise > 0:
        y = y + np.random.default_rng(seed).normal(scale=noise, size=y.shape)
    s = 10.0 ** unit_power
    return wl, y, c_tot * s


def fit(wl, y, c_tot, unit_power, mode, mu, alpha, tmp, weights=None):
    path = Path(tmp) / "d.xlsx"
    spec = pd.DataFrame(y.T, index=wl, columns=[f"p{i + 1}" for i in range(y.shape[0])])
    conc = pd.DataFrame({"H": c_tot[:, 0], "G": c_tot[:, 1]})
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        spec.to_excel(w, sheet_name="Spectra", index=True)
        conc.to_excel(w, sheet_name="Conc", index=False)
    cfg = {"file_path": str(path), "spectra_sheet": "Spectra", "conc_sheet": "Conc",
           "column_names": ["H", "G"], "receptor_label": "H", "guest_label": "G",
           "efa_enabled": False, "efa_eigenvalues": 0,
           "modelo": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], "non_abs_species": [],
           "algorithm": "Newton-Raphson", "model_settings": "Free", "optimizer": "powell",
           "initial_k": [3.0 - unit_power], "bounds": [(0.0 - unit_power, 6.0 - unit_power)],
           "channels_raw": "All", "channels_mode": "all", "channels_resolved": [],
           "render_graphs": False, "multi_start_runs": 1,
           "eps_solver_mode": "soft_penalty", "weight_regularization_mode": mode,
           "mu": mu, "alpha_smooth": alpha}
    if weights is not None:
        cfg["weights_matrix"] = weights
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        out = run_spectroscopy(cfg)
    if not out.get("success"):
        return {"error": str(out.get("error"))}
    ed = out["export_data"]
    sc = ed.get("regularization_scale") or {}
    return {"log_beta": float(ed["k"][0]) + unit_power,
            "inner": (ed.get("inner_optimality") or {}).get("status"),
            "rho_alpha": sc.get("rho_alpha"),
            "spectral_attenuation_species": sc.get("spectral_attenuation_species"),
            "regularization": ed.get("regularization")}


def conventions():
    for a in ABSOLUTE_ALPHA:
        yield "absolute", 0.0, a
    for a in DIMENSIONLESS_ALPHA:
        yield "dimensionless_v1", 0.0, a


def main(argv):
    quick = "--quick" in argv
    replicates = 5 if quick else 20
    out = {"noise": NOISE, "replicates": replicates, "A_noise_free": [], "B_noisy": [], "C_invariance": []}
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        meshes = [(n, False) for n in RESOLUTIONS] + [(121, True)]
        for n, irr in meshes:
            wl = channels(n, irr)
            for mode, mu, a in conventions():
                r = fit(*generate(wl, 0.0, 0), 0, mode, mu, a, tmp)
                out["A_noise_free"].append(dict(r, n=n, irregular=irr, mode=mode, alpha=a))
                print(f"A n={n}{' irr' if irr else ''} {mode} {a:g}: {r.get('log_beta')}", flush=True)
        for n, irr in meshes:
            wl = channels(n, irr)
            for mode, mu, a in conventions():
                ks = [fit(*generate(wl, NOISE, 1000 + r), 0, mode, mu, a, tmp).get("log_beta", np.nan)
                      for r in range(replicates)]
                ks = np.asarray(ks, float)
                row = {"n": n, "irregular": irr, "mode": mode, "alpha": a, "log_beta": ks.tolist(),
                       "mean": float(np.nanmean(ks)), "sd": float(np.nanstd(ks, ddof=1)),
                       "failures": int(np.isnan(ks).sum())}
                out["B_noisy"].append(row)
                print(f"B n={n}{' irr' if irr else ''} {mode} {a:g}: mean {row['mean']:.4f} sd {row['sd']:.4f}",
                      flush=True)
        wl = channels(121)
        for mode, mu, a in [("dimensionless_v1", 1e-2, 1e-10), ("absolute", 1e-2, 1e-7)]:
            for p in (0, 3, 6):
                w_, y, ct = generate(wl, NOISE, 7, unit_power=p)
                r = fit(w_, y, ct, p, mode, mu, a, tmp)
                out["C_invariance"].append(dict(r, test="unit", unit_power=p, mode=mode, alpha=a))
            for scale in (1.0, 25.0):
                w_, y, ct = generate(wl, NOISE, 7)
                r = fit(w_, y, ct, 0, mode, mu, a, tmp, weights=np.full(y.shape, scale))
                out["C_invariance"].append(dict(r, test="weights", scale=scale, mode=mode, alpha=a))
        for mode in ("dimensionless_v1", "absolute"):
            u = [r["log_beta"] for r in out["C_invariance"] if r["mode"] == mode and r["test"] == "unit"]
            w = [r["log_beta"] for r in out["C_invariance"] if r["mode"] == mode and r["test"] == "weights"]
            out[f"C_{mode}_unit_spread"] = float(max(u) - min(u))
            out[f"C_{mode}_weight_spread"] = float(max(w) - min(w))
            print(f"C {mode}: unit spread {out[f'C_{mode}_unit_spread']:.2e} "
                  f"weight spread {out[f'C_{mode}_weight_spread']:.2e}")
    out["seconds"] = time.perf_counter() - t0
    path = ROOT / "validation" / "results" / "dimensionless_regularization.json"
    path.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv)
