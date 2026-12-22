#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Numbers of the solved exercises and of the worked examples. Writes data/results/solutions.json.

    python docs/manual/tools/solutions.py [part ...]

The fits use the core of HM Fit. `null_f`, `profile` and `hand` are plain NumPy, because the
program has no such function: the manual says so where it quotes them.
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence import SIG, brief, fit  # noqa: E402
from gui import DATA, equilibrium as eq  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data/results/solutions.json"
HG, HG2, H2G = [[1, 1]], [[1, 1], [1, 2]], [[1, 1], [2, 1]]
PART = {}


def part(f):
    PART[f.__name__] = f
    return f


def sub(file, rows):
    """Copy of a file without some samples."""
    x = pd.read_excel(DATA / file, sheet_name=None)
    p = Path(tempfile.mkdtemp()) / file
    with pd.ExcelWriter(p) as w:
        x["C"][rows].to_excel(w, sheet_name="C", index=False)
        x["D"][rows].to_excel(w, sheet_name="D", index=False)
    return p


def go(kind, cfg, file=None):
    try:
        return brief(fit(kind, cfg, file))
    except Exception as exc:
        return {"error": str(exc)[:200]}


@part
def equilibria():
    t1 = lambda **k: eq("T01_uvvis_musketeer.xlsx", ["H", "G"], HG, [3.0], **k)
    t2 = lambda m, s, **k: eq("T02_uvvis_1_2.xlsx", ["H", "G"], m, s, silent=[1], **k)
    t4 = lambda m, s, **k: eq("T03_nmr_musketeer_H1.xlsx", ["H", "G"], m, s, signals=SIG, **k)
    t4b = lambda s, **k: eq("T04_nmr_musketeer_P31.xlsx", ["H", "G"], HG2, s, signals=[("31P ppm", "H")], **k)
    t5 = eq("T05_nmr_2_1.xlsx", ["H", "G"], H2G, [3.0, 6.0], signals=[("NH", "H"), ("ArH", "H")])
    c5 = pd.read_excel(DATA / "T05_nmr_2_1.xlsx", sheet_name="C")
    r = {"T01": go("uv", t1()), "T01 G silent": go("uv", t1(silent=[1])),
         "T01 250-300": go("uv", t1(channels_mode="custom", channels_raw="250-300", channels_resolved=[str(i) for i in range(300, 249, -1)])),
         "T02 Free": go("uv", t2(HG2, [4, 8])), "T02 Step by step": go("uv", t2(HG2, [4, 4], setting="Step by step")),
         "T02 Non-cooperative": go("uv", t2(HG2, [4], setting="Non-cooperative")), "T02 HG": go("uv", t2(HG, [4])),
         **{f"T03 {s}": go("nmr", eq("T03_nmr_musketeer_H1.xlsx", ["H", "G"], HG, [3.0], signals=[(s, "H")])) for s, _ in SIG},
         "T03": go("nmr", t4(HG, [3])), "T04 Free": go("nmr", t4(HG2, [3, 4])), "T04 Step by step": go("nmr", t4(HG2, [3, 1], setting="Step by step")),
         "T04 Non-cooperative": go("nmr", t4(HG2, [2.5], setting="Non-cooperative")), "T04 Non-cooperative from 3": go("nmr", t4(HG2, [3], setting="Non-cooperative")), "T04 K1 fixed": go("nmr", t4(HG2, [2.467, 4], fixed_mask=[True, False])),
         "T04 H2G": go("nmr", t4(H2G, [3, 6])), "T04b Free": go("nmr", t4b([3, 4])), "T04b Step by step": go("nmr", t4b([3, 1], setting="Step by step")),
         "T05": go("nmr", t5), "T05 from 1 eq": go("nmr", t5, sub("T05_nmr_2_1.xlsx", (c5.G >= c5.H).to_numpy())),
         "T06 K2 fixed": go("nmr", eq("T06_nmr_competition.xlsx", ["H", "G", "X"], [[1, 1, 0], [1, 0, 1]], [3.5, 3.0], fixed_mask=[False, True],
                                      signals=[("H_NH", "H"), ("X_CH3", "X")], bounds=[{"min": 0.0, "max": 8.0}] * 2, multi_start_runs=10))}
    return r


@part
def efa():
    """Rank-k reconstruction of T01 (real) and T02 (simulated; true values 4.80 and 8.60)."""
    def run(cfg):
        out = fit("uv", cfg)
        e = out["export_data"].get("efa")
        return {**brief(out), "RMS": out["statistics"]["RMS"], **({"RMS of the reconstruction": e["reconstruction"]["RMS"]} if e else {})}

    r = {}
    for tag, file, model, start, silent in (("T01", "T01_uvvis_musketeer.xlsx", HG, [3.0], []), ("T02", "T02_uvvis_1_2.xlsx", HG2, [4.0, 8.0], [1])):
        Y = pd.read_excel(DATA / file, sheet_name="D").iloc[:, 1:].to_numpy(float)
        r[tag] = {"singular values": np.linalg.svd(Y, compute_uv=False)[:8].tolist(),
                  "off": run(eq(file, ["H", "G"], model, start, silent=silent)),
                  **{str(k): run(eq(file, ["H", "G"], model, start, silent=silent, efa_enabled=True, efa_eigenvalues=k)) for k in (1, 2, 3, 4)}}
    return r


@part
def dimer():
    c = eq("T24_dimer.xlsx", ["D", "-"], [[1, 1]], [4.0])
    c.update(column_names=["D"], modelo=[[1.0], [2.0]], receptor_label="D", guest_label="")
    return {"fit": go("uv", c)}


@part
def kinetics():
    from hmfit.kinetics.data.fit_dataset import KineticsFitDataset
    from hmfit.kinetics.fit.objective import GlobalKineticsObjective
    from hmfit.kinetics.fit.optimizer import fit_global
    from hmfit.kinetics.mechanism_editor.parser import parse_mechanism
    from hmfit.kinetics.model.kinetics_model import KineticsModel

    def data(file, y0, n=None, assign=None, **kw):
        d = pd.read_csv(DATA / file)[: n]
        if assign:
            kw.update(observation_mode="per_channel", signal_assignment=[{"species": [s], "mode": "known", "coefficients": [1.0]} for s in assign])
        return KineticsFitDataset(t=d.iloc[:, 0].to_numpy(float), y0=y0, D=d.iloc[:, 1:].to_numpy(float), technique=kw.pop("technique", "scalar"), channel_labels=list(d.columns[1:]), name=file, **kw)

    def run(mech, sets, start, fixed=()):
        names, x0 = list(start), np.log10(list(start.values()))
        lo, hi = np.full(len(names), -9.0), np.full(len(names), 6.0)
        mask = [n in fixed for n in names]
        lo[mask] = hi[mask] = x0[mask]
        r = fit_global(GlobalKineticsObjective(KineticsModel(parse_mechanism(mech)), sets, names, log_params=set(names)), x0, bounds=(lo, hi), fixed_mask=mask)
        se = [None if v is None or not np.isfinite(v) else float(v) for v in np.asarray(r.errors, float)]
        res = np.asarray(r.residuals, float).tolist() if getattr(r, "residuals", None) is not None else None
        return {"k": {k: float(v) for k, v in r.params.items()}, "SE": se, "SSQ": float(r.ssq), "residuals": res}

    ab, abc = "species: A, B\nA -> B ; k1", "species: A, B, C\nA -> B ; k1\nB -> C ; k2"
    d10 = lambda n=None: [data("T10_soil_S03.csv", {"A": 1.0, "B": 0.0}, n, time_unit="day", observation_mode="common", observed_species=["A"])]
    d11 = [data("T11_consecutive.csv", {"A": 1e-3, "B": 0.0, "C": 0.0}, technique="spec_channels", concentration_unit="M", observation_mode="all")]
    r = {"T10": run(ab, d10(), {"k1": 0.5}), "T10 6 points": run(ab, d10(6), {"k1": 0.5})}
    for tag, s in (("T11", (0.1, 0.01)), ("T11 exchanged", (0.004, 0.05))):
        q = run(abc, d11, dict(zip(("k1", "k2"), s)))
        k1, k2, t = q["k"]["k1"], q["k"]["k2"], d11[0].t
        a = 1e-3 * np.exp(-k1 * t)
        b = 1e-3 * k1 / (k2 - k1) * (np.exp(-k1 * t) - np.exp(-k2 * t))
        q["spectrum of B"] = np.linalg.lstsq(np.c_[a, b, 1e-3 - a - b], d11[0].D, rcond=None)[0][1].tolist()
        q["residuals"] = None
        r[tag] = q
    y12 = {"An": 21.57, "Ac": 4.42, "I": 0.0}
    d12 = [data("T12_anhydride_nmr.csv", y12, assign=["An", "Ac"], technique="nmr_integrals", concentration_unit="mM", time_unit="min")]
    m2 = "species: An, Ac, I\nAn -> Ac + I ; k1\nI + Ac -> An ; kr\nI -> Ac ; k3"
    for k3 in (100.0, 1000.0):
        r[f"T12 k3={k3:g}"] = run(m2, d12, {"k1": 0.005, "kr": 0.1 * k3, "k3": k3}, ["k3"])
    r["T12 k3 free"] = run(m2, d12, {"k1": 0.005, "kr": 10.0, "k3": 100.0})
    y13 = {"P": 100.75, "M": 0.0, "S": 0.0}
    d13 = [data(f"T13_focus_D_{f}.csv", y13, assign=[s], time_unit="day") for f, s in (("parent", "P"), ("m1", "M"))]
    r["T13"] = run("species: P, M, S\nP -> M ; k1\nP -> S ; k2\nM -> S ; k3", d13, {"k1": 0.05, "k2": 0.05, "k3": 0.01})
    r["T13 without P -> S"] = run("species: P, M, S\nP -> M ; k1\nM -> S ; k3", d13, {"k1": 0.05, "k3": 0.01})
    r["T21 only P"] = run("species: P, M, S\nP -> M ; k1\nP -> S ; k2", d13[:1], {"k1": 0.05, "k2": 0.05})
    r["T21 other start"] = run("species: P, M, S\nP -> M ; k1\nP -> S ; k2", d13[:1], {"k1": 0.09, "k2": 0.02})
    return r


@part
def acid_base():
    from hmfit_core.run_acid_base import run_acid_base

    def ab(file, start, rows=slice(None), charge=-1, **k):
        d = pd.read_csv(DATA / file).iloc[rows]
        sig = [c for c in d if c not in ("pH", "volume_mL", "Sample")]
        with contextlib.redirect_stdout(io.StringIO()):
            o = run_acid_base({"data_type": "spectroscopy", "known_pH": d.pH.tolist(), "signal_matrix": d[sig].values.tolist(), "channel_labels": sig, "pka_initial": start,
                               "base_charge": charge, "defer_graphs": True, **k}, progress_cb=lambda _m: None)
        n = len(start)
        return {"pKa": [float(p["value"]) for p in o["export_data"]["parameter_table"][:n]], "SE": [p.get("stderr") for p in o["export_data"]["parameter_table"][:n]], "samples": len(d)}

    ph = pd.read_csv(DATA / "T07_pka_uvvis.csv").pH
    r = {"T07": ab("T07_pka_uvvis.csv", [6.0]), "T07 to pH 7": ab("T07_pka_uvvis.csv", [6.0], slice(0, int((ph <= 7).sum()))),
         "T07 to pH 5.5": ab("T07_pka_uvvis.csv", [6.0], slice(0, int((ph <= 5.5).sum()))), "T08 one pKa": ab("T08_pka_diprotic.csv", [5.0]), "T08": ab("T08_pka_diprotic.csv", [5.0, 9.0], charge=-2)}
    v = pd.read_csv(DATA / "T22_pka_dilution.csv").volume_mL.tolist()
    r["T22 undeclared"] = ab("T22_pka_dilution.csv", [7.0])
    r["T22 volumes"] = ab("T22_pka_dilution.csv", [7.0], sample_concentrations={"mode": "volumes", "initial_volume": 2.0, "added_volume": v, "initial": {"L": 1e-4}, "titrant": {}})
    for c in (r["T07 to pH 5.5"],):
        c["SE"] = [None if s is None or not np.isfinite(s) or s > 100 else s for s in c["SE"]]
    return r


@part
def potentiometry():
    """T09 with other values of pKw."""
    from hmfit_core.run_acid_base import run_acid_base

    d = pd.read_csv(DATA / "T09_germanic_acid.csv")
    r = {}
    for pkw in (13.70, 13.78, 14.00):
        cfg = {"data_type": "potentiometry", "titrant_volume": d.volume_mL.tolist(), "observed_signal": d.pH.tolist(), "signal_type": "pH", "initial_volume": 114.0,
               "analyte_concentration": 0.00842053, "initial_strong_charge": 0.0326422, "titrant_type": "acid", "titrant_concentration": 0.5022, "pkw": pkw,
               "pka_initial": [9.5], "base_charge": -1, "defer_graphs": True}
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                o = run_acid_base(cfg, progress_cb=lambda _m: None)
            p = o["export_data"]["parameter_table"][0]
            r[f"{pkw:.2f}"] = {"pKa": float(p["value"]), "SE": p.get("stderr"), "RMS": (o.get("statistics") or {}).get("RMS")}
        except Exception as exc:
            r[f"{pkw:.2f}"] = {"error": str(exc)[:300]}
    return r


# ------------------------------------------------------------------ plain NumPy
def fractions(H, G, l1, l2=None):
    """[H, HG, HG2]/H_t of a 1:1 or 1:2 model; free G by bisection on the monotone balance."""
    b1, b2 = 10.0 ** np.asarray(l1, float)[..., None], 0.0 if l2 is None else 10.0 ** np.asarray(l2, float)[..., None]
    lo, hi = np.zeros(np.broadcast(b1, b2, H).shape), np.broadcast_to(G, np.broadcast(b1, b2, H).shape).copy()
    for _ in range(60):
        g = (lo + hi) / 2
        q = 1 + b1 * g + b2 * g * g
        up = g + H * (b1 * g + 2 * b2 * g * g) / q > G
        hi, lo = np.where(up, g, hi), np.where(up, lo, g)
    q = 1 + b1 * g + b2 * g * g
    F = np.stack([1 / q, b1 * g / q] + ([] if l2 is None else [b2 * g * g / q]), -1)
    return F


def load_t03():
    x = pd.read_excel(DATA / "T03_nmr_musketeer_H1.xlsx", sheet_name=None)
    return x["C"].H.to_numpy(float), x["C"].G.to_numpy(float), x["D"].to_numpy(float)


def projector(F):
    return np.eye(F.shape[-2]) - F @ np.linalg.pinv(F)


@part
def null_f():
    """Distribution of the F ratio HG -> HG + HG2 when only HG exists (T03; 2000 data sets of each kind)."""
    from scipy.stats import f as fdist

    H, G, Y = load_t03()
    K = np.arange(2.15, 2.80, 0.0065)
    B = np.r_[-1.0, np.arange(0.0, 6.01, 0.15)]
    P1 = projector(fractions(H, G, K))
    kk, bb = np.meshgrid(K, B, indexing="ij")
    P2 = projector(fractions(H, G, kk.ravel(), bb.ravel()))
    rss = lambda P, y: np.stack([np.einsum("nis,gij,njs->ng", y[i : i + 100], P, y[i : i + 100], optimize=True) for i in range(0, len(y), 100)]).reshape(len(y), -1).min(1)
    ratio = lambda y: (lambda a, b: ((a - b) / 4) / (b / 28))(rss(P1, y), rss(P2, y))
    i = int(np.argmin(np.einsum("is,gij,js->g", Y, P1, Y)))
    fitted = Y - P1[i] @ Y
    rng = np.random.default_rng(15)
    s = np.sqrt(1.0337e-3 / 32)
    n = 2000
    e = rng.normal(0, 1, (n, 13, 3))
    ar = e.copy()
    for j in range(1, 13):
        ar[:, j] = 0.8 * ar[:, j - 1] + 0.6 * e[:, j]
    out = {"theory 95": float(fdist.ppf(0.95, 4, 28)), "theory 99": float(fdist.ppf(0.99, 4, 28)), "simulations": n}
    for tag, noise in (("independent", e), ("correlated", ar)):
        F = ratio(fitted + s * noise)
        out[tag] = {"95": float(np.quantile(F, 0.95)), "99": float(np.quantile(F, 0.99)), "max": float(F.max()), "hist": np.histogram(F, np.linspace(0, 80, 161))[0].tolist()}
    N, r1, r2 = 39, 1.0337e-3, 9.593e-5
    aicc = lambda rss, k: N * np.log(rss / N) + 2 * k + 2 * k * (k + 1) / (N - k - 1)
    out["AICc difference"] = float(aicc(r2, 12) - aicc(r1, 8))
    out["F observed"] = (r1 - r2) / 4 / (r2 / 28)
    return out


@part
def profile():
    """Profiles of RSS for T03/T04: log K1 (HG), log b12 and log K2 (HG + HG2)."""
    from scipy.optimize import minimize_scalar
    from scipy.stats import f as fdist

    H, G, Y = load_t03()
    rss = lambda l1, l2: float(np.sum(Y * (projector(fractions(H, G, np.array([l1]), None if l2 is None else np.array([l2])))[0] @ Y)))
    x = np.linspace(3.9, 5.1, 61)
    b12 = [minimize_scalar(lambda a: rss(a, b), bounds=(1.5, 3.5), method="bounded", options={"xatol": 1e-7}).fun for b in x]
    x2 = np.linspace(1.4, 2.6, 61)
    k2 = [minimize_scalar(lambda a: rss(a, a + q), bounds=(1.5, 3.5), method="bounded", options={"xatol": 1e-7}).fun for q in x2]
    lim = 9.5927e-5 * (1 + fdist.ppf(0.95, 1, 28) / 28)
    ends = lambda u, v: [float(np.interp(lim, v[: np.argmin(v) + 1][::-1], u[: np.argmin(v) + 1][::-1])), float(np.interp(lim, v[np.argmin(v) :], u[np.argmin(v) :]))]
    return {"b12": {"x": x.tolist(), "rss": b12, "interval": ends(x, np.array(b12))}, "K2": {"x": x2.tolist(), "rss": k2, "interval": ends(x2, np.array(k2))}, "limit": float(lim)}


@part
def hand():
    """The two examples of Part IX that can be followed with a calculator."""
    H, G = np.full(5, 1.0), np.array([0.0, 1, 2, 4, 8])                  # mM
    y = np.array([7.00, 7.39, 7.58, 7.77, 7.87])
    rows = []
    for l in (2.8, 3.0, 3.2):
        k = 10 ** (l - 3)                                                # 1/mM
        b = H + G + 1 / k
        x = (b - np.sqrt(b * b - 4 * H * G)) / 2
        slope = ((x - x.mean()) @ (y - y.mean())) / ((x - x.mean()) @ (x - x.mean()))
        d0 = y.mean() - slope * x.mean()
        rows.append({"logK": l, "x": x.tolist(), "slope": slope, "d0": d0, "RSS": float(np.sum((y - d0 - slope * x) ** 2))})
    a, b, c = (r["RSS"] for r in rows)
    curv = (a - 2 * b + c) / 0.04
    best = 3.0 - (c - a) / 0.4 / curv
    low = b - (c - a) ** 2 / (8 * (a - 2 * b + c))
    p = Path(tempfile.mkdtemp()) / "hand.xlsx"
    with pd.ExcelWriter(p) as w:
        pd.DataFrame({"H": H / 1e3, "G": G / 1e3}).to_excel(w, sheet_name="C", index=False)
        pd.DataFrame({"d": y}).to_excel(w, sheet_name="D", index=False)
    out = {"equilibrium": {"rows": rows, "curvature": curv, "logK": best, "RSS": low, "s2": low / 2, "SE": float(np.sqrt(low / 2 / (curv / 2))),
                           "HM Fit": go("nmr", eq("hand.xlsx", ["H", "G"], HG, [3.0], signals=[("d", "H")]), p)}}
    from hmfit.kinetics.data.fit_dataset import KineticsFitDataset
    from hmfit.kinetics.fit.objective import GlobalKineticsObjective
    from hmfit.kinetics.fit.optimizer import fit_global
    from hmfit.kinetics.mechanism_editor.parser import parse_mechanism
    from hmfit.kinetics.model.kinetics_model import KineticsModel

    t, z = np.array([0.0, 1, 2, 4, 6]), np.array([1.00, 0.62, 0.36, 0.14, 0.04])
    line = np.polyfit(t, np.log(z), 1)
    k, steps = 0.5, []
    for _ in range(3):
        e = np.exp(-k * t)
        A = float(e @ z / (e @ e))
        r = z - A * e
        J = np.c_[e, -A * t * e]                                         # derivatives of the model with a and k
        d = np.linalg.solve(J.T @ J, J.T @ r)
        steps.append({"k": k, "a": A, "RSS": float(r @ r), "JtJ": (J.T @ J).tolist(), "Jtr": (J.T @ r).tolist(), "dk": float(d[1])})
        k += float(d[1])
    e = np.exp(-k * t); A = float(e @ z / (e @ e)); r = z - A * e; J = np.c_[e, -A * t * e]
    s2 = float(r @ r) / 3
    ds = KineticsFitDataset(t=t, y0={"A": 1.0, "B": 0.0}, D=z[:, None], technique="scalar", channel_labels=["y"], name="h", time_unit="min", observation_mode="common", observed_species=["A"])
    q = fit_global(GlobalKineticsObjective(KineticsModel(parse_mechanism("species: A, B\nA -> B ; k1")), [ds], ["k1"]), np.array([0.5]))
    out["kinetics"] = {"log line": [float(-line[0]), float(np.exp(line[1]))], "steps": steps, "k": k, "a": A, "RSS": float(r @ r), "s2": s2,
                       "SE": float(np.sqrt(s2 * np.linalg.inv(J.T @ J)[1, 1])), "HM Fit": {"k": float(q.params["k1"]), "SE": float(q.errors[0]), "SSQ": float(q.ssq)}}
    return out


@part
def bootstrap():
    """Tutorial 14 and its exercise: the Errors tab with both resampling units, for one and two complexes."""
    import gui
    import tutorials as T

    out = {}
    for name, model, start in (("T03", HG, [3.0]), ("T04", HG2, [3.0, 4.0])):
        a = gui.App()
        t = a.module(1)
        t.load_config(gui.equilibrium("T03_nmr_musketeer_H1.xlsx", ["H", "G"], model, start, signals=T.H11))
        a.run(t)
        m = t.model_opt_plots
        m.tabs.setCurrentIndex(3)
        e = m.errors_panel
        e.combo_error_method.setCurrentIndex(e.combo_error_method.findData("bootstrap_full_refit_audit"))
        e.edit_error_seed.setText("1")
        for unit in ("row", "element"):
            e.combo_error_block.setCurrentIndex(e.combo_error_block.findData(unit))
            e._errors_last_output = None
            e.btn_error_compute.click()
            a.pump(0.5)
            while e._errors_worker is not None or e._errors_last_output is None:
                a.pump(0.2)
            tb = e.table_error_results
            out[f"{name} {unit}"] = [{tb.horizontalHeaderItem(c).text(): tb.item(r, c).text() for c in range(tb.columnCount()) if tb.item(r, c)} for r in range(tb.rowCount())]
    return out


if __name__ == "__main__":
    want = sys.argv[1:] or list(PART)
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    for w in want:
        old[w] = PART[w]()
    OUT.write_text(json.dumps(old, indent=1, ensure_ascii=False))
    show = lambda o: {k: show(v) for k, v in o.items() if k not in ("residuals", "hist", "x", "rss")} if isinstance(o, dict) else ([show(v) for v in o] if isinstance(o, list) else float(f"{o:.5g}") if isinstance(o, float) else o)
    for w in want:
        for k, v in old[w].items():
            print(w, "|", k, "|", show(v))
