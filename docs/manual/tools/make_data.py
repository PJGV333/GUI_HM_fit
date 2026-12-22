#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Data files of the tutorials.

    python docs/manual/tools/make_data.py                  # synthetic files and the example copies
    python docs/manual/tools/make_data.py --sources DIR    # also the files taken from published data

Synthetic files are computed here, from independent closed or numerical solutions (not from the
HM Fit solver), with fixed seeds. The published files are copied from the local folder of
sources; docs/manual/data/PROVENANCE.md gives origin and licence of each one.
"""
import argparse
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs/manual/data/tutorials"


def book(name, **sheets):
    with pd.ExcelWriter(OUT / name) as xl:
        for sheet, df in sheets.items():
            df.to_excel(xl, sheet_name=sheet, index=False)


def speciate(totals, stoich, logb):
    """Free component concentrations of each sample (log variables, SciPy root), then species."""
    totals, stoich, beta = np.atleast_2d(totals), np.asarray(stoich, float), 10.0 ** np.asarray(logb, float)
    rows = []
    for t in totals:
        on = t > 0
        sp = np.all((stoich[:, ~on] == 0), axis=1) if (~on).any() else np.ones(len(stoich), bool)
        S, b = stoich[sp][:, on], beta[sp]
        x = np.log(t[on])
        for scale in np.linspace(-8, 0, 17):                     # continuation in the constants
            lb = np.log(b) + np.where(S.sum(axis=1) > 1, scale * np.log(10), 0)
            f = lambda u: (S.T @ np.exp(lb + S @ u)) / t[on] - 1
            x = root(f, x, tol=1e-13).x
        c = np.zeros(len(stoich))
        c[sp] = np.exp(np.log(b) + S @ x)
        assert np.allclose(stoich.T @ c, t, rtol=1e-9)
        rows.append(c)
    return np.array(rows)


def band(nm, centre, width, height):
    return height * np.exp(-0.5 * ((nm - centre) / width) ** 2)


def uv_two_steps():
    """T02: H + G = HG (log b11 = 4.80), H + 2 G = HG2 (log b12 = 8.60); G does not absorb."""
    rng = np.random.default_rng(102)
    H, G = np.full(24, 5e-5), 5e-5 * np.r_[np.linspace(0, 3, 13), np.linspace(3.5, 20, 11)]
    c = speciate(np.c_[H, G], [[1, 0], [0, 1], [1, 1], [1, 2]], [0, 0, 4.8, 8.6])
    nm = np.arange(300, 501, 5.0)
    eps = np.array([band(nm, 345, 17, 1.7e4), 0 * nm, band(nm, 385, 20, 1.4e4) + band(nm, 330, 14, 4e3), band(nm, 430, 22, 1.9e4)])
    A = c @ eps + rng.normal(0, 8e-4, (24, nm.size))
    book("T02_uvvis_1_2.xlsx", C=pd.DataFrame({"H": H, "G": G}),
         D=pd.DataFrame({"nm": nm, **{f"S{i + 1:02d}": a for i, a in enumerate(A)}}))


def nmr_two_to_one():
    """T05: H + G = HG (log b11 = 3.40), 2 H + G = H2G (log b21 = 6.10); two protons of H."""
    rng = np.random.default_rng(105)
    H = np.full(22, 2e-3)
    G = 2e-3 * np.r_[0, np.linspace(0.05, 1, 12), np.linspace(1.3, 6, 9)]
    c = speciate(np.c_[H, G], [[1, 0], [0, 1], [1, 1], [2, 1]], [0, 0, 3.4, 6.1])
    f = np.c_[c[:, 0], c[:, 2], 2 * c[:, 3]] / H[:, None]
    d = f @ np.array([[8.120, 7.450], [8.910, 7.260], [8.480, 7.020]]) + rng.normal(0, 1e-3, (22, 2))
    book("T05_nmr_2_1.xlsx", C=pd.DataFrame({"H": H, "G": G}), D=pd.DataFrame({"NH": d[:, 0], "ArH": d[:, 1]}))


def competition():
    """T06: G and X compete for H. log K(HG) = 4.20, log K(HX) = 3.00; signals of H and of X."""
    rng = np.random.default_rng(106)
    H, G, X = np.full(20, 1e-3), 1e-3 * np.linspace(0, 4, 20), np.full(20, 2e-3)
    c = speciate(np.c_[H, G, X], [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1]], [0, 0, 0, 4.2, 3.0])
    h = np.c_[c[:, 0], c[:, 3], c[:, 4]] / H[:, None] @ np.array([7.900, 9.150, 8.450])
    x = np.c_[c[:, 2], c[:, 4]] / X[:, None] @ np.array([2.300, 1.650])
    book("T06_nmr_competition.xlsx", C=pd.DataFrame({"H": H, "G": G, "X": X}),
         D=pd.DataFrame({"H_NH": h + rng.normal(0, 1e-3, 20), "X_CH3": x + rng.normal(0, 1e-3, 20)}))


def pka_uvvis():
    """T07: monoprotic acid, pKa 6.80, 5e-5 M."""
    rng = np.random.default_rng(107)
    ph = np.round(np.linspace(3.6, 10.2, 23), 2)
    nm = np.arange(300, 481, 10.0)
    f = 1 / (1 + 10 ** (6.8 - ph))
    A = 5e-5 * ((1 - f)[:, None] * band(nm, 330, 20, 9.5e3) + f[:, None] * band(nm, 402, 22, 1.75e4)) + rng.normal(0, 1.5e-3, (23, nm.size))
    pd.DataFrame({"pH": ph, **{f"{w:.0f}": np.round(A[:, j], 5) for j, w in enumerate(nm)}}).to_csv(OUT / "T07_pka_uvvis.csv", index=False)


def consecutive():
    """T11: A -> B -> C, k1 = 0.050, k2 = 0.0040 1/s, 1 mM, six wavelengths."""
    rng = np.random.default_rng(111)
    t = np.r_[np.linspace(0, 120, 25), np.linspace(140, 900, 20)]
    k1, k2, a0 = 0.05, 0.004, 1e-3
    a = a0 * np.exp(-k1 * t)
    b = a0 * k1 / (k2 - k1) * (np.exp(-k1 * t) - np.exp(-k2 * t))
    eps = np.array([[820, 640, 250, 90, 30, 10], [140, 420, 780, 560, 210, 60], [60, 90, 160, 380, 690, 520]])
    D = np.c_[a, b, a0 - a - b] @ eps + rng.normal(0, 2e-3, (t.size, 6))
    pd.DataFrame({"time_s": np.round(t, 3), **{f"{w}": np.round(D[:, j], 6) for j, w in enumerate((320, 360, 400, 440, 480, 520))}}).to_csv(OUT / "T11_consecutive.csv", index=False)


def pka_dilution():
    """T22: monoprotic acid, pKa 7.20, 1.00e-4 M in 2.00 mL; base without analyte added up to 0.86 mL (dilution to 0.70)."""
    rng = np.random.default_rng(122)
    v = np.round(np.linspace(0, 0.86, 20), 3)
    ph = np.round(np.linspace(4.6, 9.8, 20) + rng.normal(0, 0.04, 20), 2)
    nm = np.arange(300, 461, 10.0)
    f, c = 1 / (1 + 10 ** (7.2 - ph)), 1e-4 * 2.0 / (2.0 + v)
    A = c[:, None] * ((1 - f)[:, None] * band(nm, 325, 18, 7.2e3) + f[:, None] * band(nm, 392, 21, 9.6e3)) + rng.normal(0, 1.2e-3, (20, nm.size))
    pd.DataFrame({"volume_mL": v, "pH": ph, **{f"{w:.0f}": np.round(A[:, j], 5) for j, w in enumerate(nm)}}).to_csv(OUT / "T22_pka_dilution.csv", index=False)


def dimer():
    """T24: a dye D that dimerizes, 2 D = D2, log beta = 4.50; dilution series, spectra in a 1 cm cell."""
    rng = np.random.default_rng(124)
    D = np.geomspace(2e-6, 4e-4, 18)
    c = speciate(D[:, None], [[1], [2]], [0, 4.5])
    nm = np.arange(440, 621, 5.0)
    eps = np.array([band(nm, 560, 15, 5.2e4) + band(nm, 525, 16, 1.6e4), 2 * (band(nm, 515, 17, 3.9e4) + band(nm, 562, 14, 6e3))])
    path = np.where(D > 4e-5, 0.1, 1.0)                              # a shorter cell for the concentrated samples, already divided out
    A = c @ eps + rng.normal(0, 8e-4, (D.size, nm.size)) / path[:, None]
    book("T24_dimer.xlsx", C=pd.DataFrame({"D": D}), D=pd.DataFrame({"nm": nm, **{f"S{i + 1:02d}": a for i, a in enumerate(A)}}))


def published(src):
    import openpyxl

    wb = openpyxl.load_workbook(src / "Musketeer_originales/HMFit_Musketeer.xlsx", data_only=True)
    df = lambda s: pd.DataFrame(list(wb[s].iter_rows(min_row=2, values_only=True)), columns=[c.value for c in wb[s][1]])
    book("T01_uvvis_musketeer.xlsx", C=df("C_UV"), D=df("D_UV"))
    book("T03_nmr_musketeer_H1.xlsx", C=df("C_H1"), D=df("D_H1"))
    book("T04_nmr_musketeer_P31.xlsx", C=df("C_P31"), D=df("D_P31"))
    bank = src / "auditoria_qwen4/ronda1_qwen4/datos_112/HMFit_Validacion"
    wb = openpyxl.load_workbook(bank / "Spectroscopy/F01.xlsx", data_only=True)
    book("F01_fluorescence.xlsx", C=df("C"), D=df("D"))
    shutil.copy(bank / "Kinetics/S03.csv", OUT / "T10_soil_S03.csv")
    z = src / "validacion_final_opus/fuentes"
    rows = [r.split(",") for r in (z / "zenodo_16922296/No_pyridine_an_hyd.csv").read_text(encoding="utf-8-sig").splitlines()[2:] if r.strip(", ")]
    pd.DataFrame([[float(v) for v in r[:3]] for r in rows], columns=["time_min", "anhydride_mM", "acid_mM"]).to_csv(OUT / "T12_anhydride_nmr.csv", index=False)
    txt = re.sub("<[^>]*>", "", (z / "mkin/FOCUS_D.html").read_text())
    obs = re.findall(r"^##\s+(\d+)\s+(parent|m1)\s+([\d.]+)\s+([\d.]+)\s+\S+$", txt, re.M)
    T = sorted({float(t) for t, *_ in obs})
    # the kinetics module accepts no empty cells and the two compounds were not measured at the same times: one file each
    for sp in ("parent", "m1"):
        v = {t: [float(y) for tt, q, y, _ in obs if float(tt) == t and q == sp] for t in T}
        pd.DataFrame({"time_d": [t for t in T if v[t]], sp: [np.mean(v[t]) for t in T if v[t]]}).to_csv(OUT / f"T13_focus_D_{sp}.csv", index=False)
    import json

    cfg = json.loads((src / "validacion_final_opus/resultados/potenciometria/only_ionic_strength01_file_3_Ge.config.json").read_text())
    pd.DataFrame({"volume_mL": cfg["titrant_volume"], "pH": cfg["observed_signal"]}).to_csv(OUT / "T09_germanic_acid.csv", index=False)
    print({k: v for k, v in cfg.items() if k not in ("titrant_volume", "observed_signal")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=Path)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (uv_two_steps, nmr_two_to_one, competition, pka_uvvis, consecutive, pka_dilution, dimer):
        f()
    shutil.copy(ROOT / "examples/acid_base/uvvis_diprotic_pKa1_4.20_pKa2_8.10.csv", OUT / "T08_pka_diprotic.csv")
    if a.sources:
        published(a.sources)
