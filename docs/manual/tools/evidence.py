#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Small calculations quoted in the manual, all with the HM Fit core. Writes data/results/evidence.json.

    python docs/manual/tools/evidence.py
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE)]
from gui import DATA, equilibrium  # noqa: E402

M = HERE.parent
OUT = {}


def fit(kind, cfg, file=None):
    from hmfit_core.run_nmr import run_nmr
    from hmfit_core.run_spectroscopy import run_spectroscopy

    cfg = dict(cfg, file_path=str(file or DATA / Path(cfg["file_path"]).name), render_graphs=False)
    cfg["k_fixed"] = cfg["fixed_mask"]
    cfg["bounds"] = [[b["min"], b["max"]] for b in cfg["bounds"]]
    cfg.setdefault("channels_resolved", [])
    cfg.setdefault("efa_enabled", False)
    cfg.setdefault("efa_eigenvalues", 0)
    with contextlib.redirect_stdout(io.StringIO()):
        return (run_nmr if kind == "nmr" else run_spectroscopy)(cfg, progress_cb=lambda _m: None)


def brief(out):
    e = out["export_data"]
    st = {str(r[0]): r[1] for r in (e.get("stats_table") or []) if len(r) >= 2}
    rms = out.get("rms", out.get("RMS", st.get("RMS")))
    return {"logK": [float(v) for v in e["k"]], "SE": [None if v is None or not np.isfinite(v) else float(v) for v in np.atleast_1d(e["SE_log10K"])], "RMS": rms}


SIG = [("NH", "H"), ("ArH 1", "H"), ("ArH 2", "H")]


def f01():
    """Estimator of the responses and the constant (F01, fluorescence; H active, G silent)."""
    rows = []
    for mode in ("unconstrained", "soft_penalty", "soft_bound", "nnls_hard"):
        for mu in ((0.01,) if mode != "soft_penalty" else (1e-4, 1e-3, 0.01, 0.1, 1.0)):
            cfg = equilibrium("F01_fluorescence.xlsx", ["H", "G"], [[1, 1]], [4.0], silent=[1], estimator=mode, mu=mu, alpha_smooth=0.0)
            if mode == "soft_bound":
                cfg.update(delta_mode="relative", delta_rel=0.01)
            o = fit("uv", cfg)
            e = o["export_data"]
            rows.append({"mode": mode, "mu": mu if mode == "soft_penalty" else None, **brief(o),
                         "A": np.asarray(e.get("A_solver", e.get("A"))).tolist() if e.get("A_solver", e.get("A")) is not None else None})
    OUT["F01"] = rows


def assignment():
    """The same shifts with the right and a wrong parent component."""
    rows = []
    for name, file, sig in (("T05", "T05_nmr_2_1.xlsx", ["NH", "ArH"]), ("T03", "T03_nmr_musketeer_H1.xlsx", ["NH", "ArH 1", "ArH 2"]), ("T04b", "T04_nmr_musketeer_P31.xlsx", ["31P ppm"])):
        for parent in ("H", "G"):
            for model, start in (([[1, 1]], [3.0]), ([[1, 1], [1, 2]], [3.0, 4.0]), ([[1, 1], [2, 1]], [3.0, 6.0])):
                try:
                    b = brief(fit("nmr", equilibrium(file, ["H", "G"], model, start, signals=[(s, parent) for s in sig])))
                except Exception as exc:
                    b = {"error": str(exc)[:160]}
                rows.append({"data": name, "parent": parent, "model": model, **b})
    OUT["assignment"] = rows


def units_and_layout():
    """T03 with concentrations written in mM as if they were M, and with the guest diluted twice."""
    x = pd.read_excel(DATA / "T03_nmr_musketeer_H1.xlsx", sheet_name=None)
    rows = {}
    for tag, f in (("M", lambda c: c), ("mM", lambda c: c * 1000)):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.xlsx"
            with pd.ExcelWriter(p) as w:
                f(x["C"]).to_excel(w, sheet_name="C", index=False)
                x["D"].to_excel(w, sheet_name="D", index=False)
            rows[tag] = brief(fit("nmr", equilibrium(p.name, ["H", "G"], [[1, 1]], [0.0 if tag == "mM" else 3.0], signals=SIG, bounds=[{"min": -6.0, "max": 12.0}]), p))
    OUT["units"] = rows


def silent():
    """S03 with the product silent and with the product allowed to respond."""
    from hmfit.kinetics.data.fit_dataset import KineticsFitDataset
    from hmfit.kinetics.fit.objective import GlobalKineticsObjective
    from hmfit.kinetics.fit.optimizer import fit_global
    from hmfit.kinetics.mechanism_editor.parser import parse_mechanism
    from hmfit.kinetics.model.kinetics_model import KineticsModel

    df = pd.read_csv(DATA / "T10_soil_S03.csv")
    model = KineticsModel(parse_mechanism("species: A, B\nA -> B ; k1"))
    rows = {}
    for tag, kw in (("A only", dict(observation_mode="common", observed_species=["A"])), ("all species", dict(observation_mode="all"))):
        ds = KineticsFitDataset(t=df.time_d.to_numpy(), y0={"A": 1.0, "B": 0.0}, D=df[["parent_pct"]].to_numpy(), technique="scalar", channel_labels=["parent"], name="S03", time_unit="day", **kw)
        r = fit_global(GlobalKineticsObjective(model, [ds], ["k1"], log_params={"k1"}), np.array([-0.3]))
        k = float(r.params["k1"])
        F = np.c_[np.exp(-k * ds.t), 1 - np.exp(-k * ds.t)][:, : 1 if tag == "A only" else 2]
        amp = np.linalg.lstsq(F, ds.D[:, 0], rcond=None)[0]
        rows[tag] = {"k1": k, "SE": float(r.errors[0]), "SSQ": float(r.ssq), "RMS": float(np.sqrt(r.ssq / 9)), "amplitudes": amp.tolist()}
    OUT["S03"] = rows


def out_of_range():
    """A pKa of 10.4 measured only up to pH 9, and up to pH 12."""
    from hmfit_core.acid_base_errors import compute_errors_acid_base_from_context
    from hmfit_core.run_acid_base import run_acid_base

    rows = {}
    for tag, x in (("pH 2-9", np.linspace(2.0, 9.0, 22)), ("pH 5-12", np.linspace(5.0, 12.0, 22))):
        rng = np.random.default_rng(12)
        y = 0.20 + 0.60 / (1 + 10 ** (10.4 - x)) + rng.normal(0, 2e-3, x.size)
        with contextlib.redirect_stdout(io.StringIO()):
            o = run_acid_base({"data_type": "spectroscopy", "known_pH": x.tolist(), "signal_matrix": y[:, None].tolist(), "channel_labels": ["400 nm"], "pka_initial": [8.5], "base_charge": -1, "defer_graphs": True}, progress_cb=lambda _m: None)
            core = compute_errors_acid_base_from_context(o["export_data"]["errors_context"])["core_metrics"]
        prof, X = [], None
        for pk in np.linspace(6, 16, 161):
            X = np.c_[1 / (1 + 10 ** (pk - x)), np.ones(x.size)]
            prof.append(float(np.sum((X @ np.linalg.lstsq(X, y, rcond=None)[0] - y) ** 2)))
        rows[tag] = {"pH": x.tolist(), "y": y.tolist(), "pKa": float(core["theta_hat"][0]), "SE": None if not np.isfinite(core["se"][0]) else float(core["se"][0]),
                     "SE_table": o["export_data"]["parameter_table"][0].get("stderr"), "profile": prof, "notes": [str(n) for n in core.get("notes") or o["export_data"].get("uncertainty_notes") or []][:4]}
    OUT["out_of_range"] = rows


def coverage():
    """Coverage of nominal 95 % intervals of log K in a 1:1 titration (plain NumPy, 1000 data sets each)."""
    from scipy.stats import t as student

    H, G = np.full(16, 1e-3), np.linspace(0, 8e-3, 16)

    def frac(lk):
        b = H + G + 10.0 ** -lk
        return (b - np.sqrt(b * b - 4 * H * G)) / (2 * H)

    f0 = frac(2.8)
    y0 = 7.2 + 0.45 * f0
    grid = np.linspace(1.8, 3.8, 401)
    X = np.array([np.c_[np.ones(16), frac(g)] for g in grid])
    P = np.eye(16) - np.einsum("gij,gjk->gik", X, np.linalg.pinv(X))
    rng = np.random.default_rng(10)
    rows = {}
    for tag, make in (("independent, constant", lambda n: rng.normal(0, 3e-3, (n, 16))),
                      ("independent, growing with [G]", lambda n: rng.normal(0, 1, (n, 16)) * np.linspace(5e-4, 8e-3, 16)),
                      ("correlated along the titration", None)):
        n = 1000
        if make is None:
            e = np.zeros((n, 16)); z = rng.normal(0, 1, (n, 16)); e[:, 0] = z[:, 0]
            for i in range(1, 16):
                e[:, i] = 0.8 * e[:, i - 1] + 0.6 * z[:, i]
            e *= 3e-3
        else:
            e = make(n)
        Y = y0 + e
        ss = np.einsum("ni,gij,nj->ng", Y, P, Y)
        i = np.clip(ss.argmin(1), 1, grid.size - 2)
        h = grid[1] - grid[0]
        r = np.arange(n)
        c2 = (ss[r, i + 1] - 2 * ss[r, i] + ss[r, i - 1]) / h**2
        est = grid[i] - (ss[r, i + 1] - ss[r, i - 1]) / (2 * h) / c2
        se = np.sqrt(ss[r, i] / 13 / (c2 / 2))
        t = student.ppf(0.975, 13)
        rows[tag] = {"coverage": float(np.mean(np.abs(est - 2.8) <= t * se)), "sd": float(est.std()), "mean_se": float(se.mean()), "mean": float(est.mean()),
                     "first": [[float(a), float(t * b)] for a, b in zip(est[:40], se[:40])]}
    OUT["coverage"] = rows


if __name__ == "__main__":
    for f in (f01, assignment, units_and_layout, silent, out_of_range, coverage):
        f()
    (M / "data/results/evidence.json").write_text(json.dumps(OUT, indent=1))
    print(OUT["S03"])
    print({k: {a: b for a, b in v.items() if a in ("pKa", "SE", "SE_table", "notes")} for k, v in OUT["out_of_range"].items()})
    print({k: {a: b for a, b in v.items() if a != "first"} for k, v in OUT["coverage"].items()})
