#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scientific figures of the manual (SVG).

    python docs/manual/tools/figures.py [name ...]

They use the tutorial data, data/results/*.json (made by tutorials.py and evidence.py) and small
simulations computed here; the caption of each figure says which.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_data import speciate  # noqa: E402

M = Path(__file__).resolve().parents[1]
DATA, RES, OUT = M / "data/tutorials", M / "data/results", M / "images/fig"
# Okabe-Ito, without the yellow (too pale on white)
BLUE, ORANGE, GREEN, RED, PURPLE, SKY, INK, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#22262b", "#7a828c"
C = [BLUE, ORANGE, GREEN, RED, PURPLE, SKY]
plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.8, "lines.linewidth": 1.6,
                     "legend.frameon": False, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "svg.hashsalt": "hmfit",
                     "mathtext.fontset": "dejavusans", "figure.constrained_layout.use": True})
FIG = {}


def figure(f):
    FIG[f.__name__] = f
    return f


def ev(k):
    return json.loads((RES / "evidence.json").read_text())[k]


def res(tag):
    d = json.loads((RES / f"{tag}.json").read_text())
    return [p["Refined value"] for p in d["Parameters"] if p["Status"] == "Free"]


def cd(name):
    x = pd.read_excel(DATA / name, sheet_name=None)
    return x["C"].to_numpy(float), x["D"]


def box(ax, x, y, w, h, text, fc="#eef3f8", ec=BLUE, size=8.5, **k):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.06", fc=fc, ec=ec, lw=1.1))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, **k)


def arrow(ax, a, b, text="", color=INK, rad=0.0, dx=0, dy=0, size=8, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, color=color, lw=1.2, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))
    if text:
        ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy, text, fontsize=size, ha="center", va="center")


def blank(w, h, xl, yl):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set(xlim=xl, ylim=yl)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


# ------------------------------------------------------------------ equilibrium
def blob(ax, x, y, kind, s=0.3):
    col = {"H": BLUE, "G": ORANGE, "X": GREEN}[kind]
    ax.add_patch(Ellipse((x, y), 2 * s, 2 * s, fc=col, ec="white", lw=1.2) if kind != "G" else Rectangle((x - s * .85, y - s * .85), 1.7 * s, 1.7 * s, fc=col, ec="white", lw=1.2))
    ax.text(x, y, kind, ha="center", va="center", color="white", fontsize=9, fontweight="bold")


@figure
def equilibria():
    fig, ax = blank(6.6, 3.5, (0, 11.4), (0, 6.1))
    rows = [("H", "G", "HG", r"$\beta_{11}$", "M$^{-1}$"), ("H", "GG", "HGG", r"$\beta_{12}$", "M$^{-2}$"), ("HH", "G", "HHG", r"$\beta_{21}$", "M$^{-2}$"),
            ("HH", "", "HH", r"$\beta_{20}$", "M$^{-1}$"), ("H", "GX", "HGX", r"$\beta_{111}$", "M$^{-2}$")]
    names = ["H + G ⇌ HG", "H + 2 G ⇌ HG₂", "2 H + G ⇌ H₂G", "2 H ⇌ H₂", "H + G + X ⇌ HGX"]
    for i, (a, b, c, k, u) in enumerate(rows):
        y = 5.5 - 1.2 * i
        ax.text(0.05, y, names[i], va="center", fontsize=9)
        x = 3.7
        for j, q in enumerate(a + b):
            blob(ax, x, y, q)
            if j < len(a + b) - 1:
                ax.text(x + 0.5, y, "+", ha="center", va="center")
            x += 1.0
        arrow(ax, (6.75, y + 0.07), (7.75, y + 0.07))
        arrow(ax, (7.75, y - 0.07), (6.75, y - 0.07))
        ax.text(7.25, y + 0.36, k, ha="center", fontsize=9)
        for j, q in enumerate(c):
            blob(ax, 8.35 + 0.5 * j, y, q)
        ax.text(10.75, y, u, va="center", ha="center", fontsize=8.5)
    return fig


@figure
def matrix_anatomy():
    fig, ax = blank(6.6, 2.9, (0, 11.4), (0, 5.0))
    ax.text(0.1, 4.6, "Reactions", fontweight="bold")
    for i, t in enumerate(["H", "G", "H + G ⇌ HG", "H + 2 G ⇌ HG₂"]):
        ax.text(0.1, 3.55 - 0.85 * i, t, va="center", color=GREY if i < 2 else INK)
        arrow(ax, (2.75, 3.55 - 0.85 * i), (3.6, 3.55 - 0.85 * i), color=GREY)
    ax.text(5.45, 4.6, "C1 = H", ha="center", fontweight="bold", color=BLUE)
    ax.text(6.95, 4.6, "C2 = G", ha="center", fontweight="bold", color=ORANGE)
    A = [[1, 0], [0, 1], [1, 1], [1, 2]]
    for i in range(4):
        ax.text(4.2, 3.55 - 0.85 * i, f"Sp{i + 1}", va="center", ha="center", fontweight="bold")
        for j in range(2):
            ax.add_patch(Rectangle((4.7 + 1.5 * j, 3.13 - 0.85 * i), 1.5, 0.85, fc="#f3f5f7" if i < 2 else "#e3eef7", ec="white", lw=2))
            ax.text(5.45 + 1.5 * j, 3.55 - 0.85 * i, str(A[i][j]), ha="center", va="center", fontsize=11)
        ax.text(8.0, 3.55 - 0.85 * i, ["free H: c₁ = [H]", "free G: c₂ = [G]", "c₃ = β₁₁[H][G]", "c₄ = β₁₂[H][G]²"][i], va="center")
    ax.text(5.45, -0.05, "[H]ₜ = c₁ + c₃ + c₄", ha="center", va="bottom", color=BLUE, fontsize=8.5)
    ax.text(8.0, -0.05, "[G]ₜ = c₂ + c₃ + 2 c₄", va="bottom", color="#a86f00", fontsize=8.5)
    return fig


def spec_panel(ax, x, F, labels, xlabel, title):
    for j, l in enumerate(labels):
        ax.plot(x, F[:, j], color=C[j], ls=["-", "--", "-.", ":"][j % 4])
        i = int(np.argmax(F[:, j] - np.max(np.delete(F, j, 1), axis=1)))
        ax.annotate(l, (x[i], F[i, j]), textcoords="offset points", xytext=(0, 4), ha="center", color=C[j], fontweight="bold")
    ax.set(xlabel=xlabel, ylabel="Fraction of H", ylim=(0, 1.12), title=title)


@figure
def speciation_binding():
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
    H = 1e-3
    r = np.linspace(0, 6, 80)
    T = np.c_[np.full(80, H), r * H]
    f = speciate(T, [[1, 0], [0, 1], [1, 1]], [0, 0, 4.0]) / H
    spec_panel(ax[0], r, f[:, [0, 2]], ["H", "HG"], "[G]ₜ/[H]ₜ", "1:1")
    f = speciate(T, [[1, 0], [0, 1], [1, 1], [1, 2]], [0, 0, 4.0, 7.2]) / H
    spec_panel(ax[1], r, f[:, [0, 2, 3]], ["H", "HG", "HG₂"], "[G]ₜ/[H]ₜ", "1:1 and 1:2")
    f = speciate(T, [[1, 0], [0, 1], [1, 1], [2, 1]], [0, 0, 3.6, 7.4]) / H * np.array([1, 1, 1, 2])
    spec_panel(ax[2], r, f[:, [0, 2, 3]], ["H", "HG", "H₂G"], "[G]ₜ/[H]ₜ", "1:1 and 2:1")
    return fig


@figure
def speciation_ph():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ph = np.linspace(0, 14, 400)
    for a, pk, lab, t in ((ax[0], [8.10, 4.20], ["L²⁻", "HL⁻", "H₂L"], "Two well separated steps"), (ax[1], [5.0, 4.4], ["L²⁻", "HL⁻", "H₂L"], "Two close steps")):
        lb = np.r_[0, np.cumsum(pk)]
        w = 10 ** (lb - np.outer(ph, np.arange(3)))
        w /= w.sum(1, keepdims=True)
        for j in range(3):
            a.plot(ph, w[:, j], color=C[j], ls=["-", "--", "-."][j])
        for j, x in enumerate(((max(pk) + 12) / 2 + 1, np.mean(pk), min(pk) / 2)):
            a.text(x, 1.04 if j != 1 else w[:, 1].max() + 0.04, lab[j], color=C[j], ha="center", fontweight="bold")
        for i, p in enumerate(pk):
            a.axvline(p, color=GREY, lw=0.8, ls=":")
            a.annotate(f"pKa{"₂₁"[i]} = {p:.2f}", (p, 0.5), textcoords="offset points", xytext=(12 if i == 0 else -14, 24), ha="left" if i == 0 else "right", fontsize=8, color=GREY)
        a.set(xlabel="pH", ylabel="Fraction", ylim=(0, 1.15), xlim=(0, 14), title=t)
    return fig


@figure
def dilution():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
    v = np.linspace(0, 1, 50)
    ax[0].plot(v, 1 / (1 + v), color=BLUE)
    ax[0].plot(v, 2 * v / (1 + v), color=ORANGE, ls="--")
    ax[0].text(0.02, 0.62, "H, only in\nthe cell", color=BLUE)
    ax[0].text(0.42, 0.33, "G, only in the titrant", color="#a86f00")
    ax[0].set(xlabel="V added / V₀", ylabel="Total concentration / C₀(H)", title="Totals along a titration", ylim=(0, 1.1))
    d = ev("units")
    ax[1].bar(["M", "mM read as M"], [d["M"]["logK"][0], d["mM"]["logK"][0]], color=[BLUE, RED], width=0.5)
    for i, k in enumerate(("M", "mM")):
        val = d[k]["logK"][0]
        ax[1].text(i, max(val, 0) + 0.08, f"log K = {val:.3f}\nRMS = {d[k]['RMS'] * 1e3:.2f}·10⁻³ ppm" if d[k]["RMS"] else f"log K = {val:.3f}", ha="center", fontsize=8)
    ax[1].axhline(0, color=GREY, lw=0.8)
    ax[1].set(ylabel="Fitted log K", title="Wrong unit, same residuals", ylim=(-1, 3.4))
    return fig


# ------------------------------------------------------------------ data layout
@figure
def layouts():
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8))
    grids = [("Signals sheet: correct", [["nm", "S1", "S2", "S3"], ["300", ".412", ".405", ".391"], ["305", ".455", ".449", ".437"], ["310", ".470", ".466", ".459"]], GREEN, "one row per wavelength,\none column per sample"),
             ("Concentration sheet: correct", [["H", "G"], ["2.0e-5", "0"], ["2.0e-5", "1.0e-5"], ["2.0e-5", "2.0e-5"]], GREEN, "one row per sample, in the\norder S1, S2, S3; totals in M"),
             ("Signals sheet: transposed", [["sample", "300", "305", "310"], ["S1", ".412", ".455", ".470"], ["S2", ".405", ".449", ".466"], ["S3", ".391", ".437", ".459"]], RED, "samples in rows: the axis is\nread as names, not nm")]
    for ax, (t, g, col, note) in zip(axes, grids):
        n, m = len(g), len(g[0])
        ax.set(xlim=(0, 4), ylim=(-1.35, 4.1))
        ax.axis("off")
        w = min(4 / m, 1.4)
        for i in range(n):
            for j in range(m):
                ax.add_patch(Rectangle((j * w, 3 - i * 0.8), w, 0.8, fc="#e7ebef" if i == 0 else "white", ec=GREY, lw=0.7))
                ax.text((j + .5) * w, 3.4 - i * 0.8, g[i][j], ha="center", va="center", fontsize=8, fontweight="bold" if i == 0 else None)
        ax.set_title(("✓ " if col == GREEN else "✗ ") + t, color=col, fontsize=9, fontfamily=["DejaVu Sans"])
        ax.text(0, -0.25, note, va="top", fontsize=8)
    return fig


# ------------------------------------------------------------------ spectroscopy
@figure
def beer_blocks():
    fig, ax = blank(6.8, 2.3, (0, 13), (0, 4.4))
    def block(x, w, h, name, dims, col):
        ax.add_patch(Rectangle((x, 2.2 - h / 2), w, h, fc=col, ec="white", alpha=.9))
        ax.text(x + w / 2, 2.2, name, ha="center", va="center", color="white", fontsize=13, fontweight="bold")
        ax.text(x + w / 2, 2.2 - h / 2 - 0.28, dims, ha="center", fontsize=8)
    block(0.3, 3.0, 2.6, "Y", "samples × channels", INK)
    ax.text(3.9, 2.2, "=", fontsize=15, ha="center", va="center")
    block(4.5, 1.0, 2.6, "C", "samples × species", BLUE)
    block(6.2, 3.0, 1.0, "E", "species × channels", RED)
    ax.text(9.7, 2.2, "+", fontsize=15, ha="center", va="center")
    block(10.0, 2.7, 2.6, "R", "samples × channels", GREY)
    ax.text(5.0, 3.85, "from K and the totals", ha="center", fontsize=8, color=BLUE)
    ax.text(7.7, 3.05, "linear least squares", ha="center", fontsize=8, color=RED)
    return fig


def lin(Cx, Y):
    B = np.linalg.lstsq(Cx, Y, rcond=None)[0]
    return B, Y - Cx @ B


@figure
def t01_fit():
    c, D = cd("T01_uvvis_musketeer.xlsx")
    nm, Y = D.iloc[:, 0].to_numpy(float), D.iloc[:, 1:].to_numpy(float).T
    S = speciate(c, [[1, 0], [0, 1], [1, 1]], [0, 0, res("T01")[0]])
    B, R = lin(S, Y)
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6))
    cm = plt.get_cmap("viridis")
    for i in range(len(Y)):
        ax[0].plot(nm, Y[i], color=cm(i / len(Y) * .9), lw=0.9)
    ax[0].set(xlabel="Wavelength (nm)", ylabel="Absorbance", title="17 measured spectra")
    for w, col in ((np.argmin(abs(nm - 300)), BLUE), (np.argmin(abs(nm - 270)), RED)):
        ax[1].plot(c[:, 1] * 1e3, Y[:, w], "o", ms=4, color=col)
        ax[1].plot(c[:, 1] * 1e3, (S @ B)[:, w], color=col, label=f"{nm[w]:.0f} nm")
    ax[1].set(xlabel="[G]ₜ (mM)", ylabel="Absorbance", title="Measured and fitted")
    ax[1].legend()
    for j, l in enumerate(("H", "G", "HG")):
        ax[2].plot(nm, B[j] / 1e3, color=C[j], ls=["-", "--", "-."][j], label=l)
    ax[2].axhline(0, color=GREY, lw=.7)
    ax[2].set(xlabel="Wavelength (nm)", ylabel="ε (10³ M⁻¹ cm⁻¹)", title="Resolved spectra")
    ax[2].legend()
    return fig


@figure
def f01_constraint():
    rows = ev("F01")
    c, D = cd("F01_fluorescence.xlsx")
    Y = D.iloc[:, 1:].to_numpy(float).T
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), width_ratios=[1.2, 1.2, 1])
    for tag, col, ls in (("unconstrained", BLUE, "-"), ("nnls_hard", RED, "--")):
        r = next(r for r in rows if r["mode"] == tag)
        S = speciate(c, [[1, 0], [0, 1], [1, 1]], [0, 0, r["logK"][0]])[:, [0, 2]]
        B = np.array(r["A"])[0]
        lab = "unconstrained" if tag[0] == "u" else "non-negative"
        x = c[:, 1] * 1e6
        ax[0].plot(x, S @ B, color=col, ls=ls, label=lab)
        ax[1].plot(x, (Y[:, 0] - S @ B) * 1e3, "o-" if col == BLUE else "s--", ms=4, lw=1, color=col)
    ax[0].plot(x, Y[:, 0], "o", ms=4, mfc="none", color=INK)
    ax[0].set(xlabel="[G]ₜ (µM)", ylabel="Signal, first channel", title="Fit")
    ax[0].legend()
    ax[1].axhline(0, color=GREY, lw=.7)
    ax[1].set(xlabel="[G]ₜ (µM)", ylabel="Residual × 10³", title="Residuals")
    names = [("unconstrained", "none"), ("soft_penalty", "soft penalty"), ("soft_bound", "soft bound"), ("nnls_hard", "NNLS")]
    for i, (m, l) in enumerate(names):
        r = next(r for r in rows if r["mode"] == m and r["mu"] in (None, 0.01))
        ax[2].errorbar(r["logK"][0], 3 - i, xerr=r["SE"][0], fmt="o", color=BLUE if i == 0 else RED, capsize=3)
    ax[2].set(yticks=[3, 2, 1, 0], yticklabels=[l for _, l in names], xlabel="log K ± SE", title="Constraint", ylim=(-.5, 3.5))
    return fig


# ------------------------------------------------------------------ NMR
@figure
def exchange():
    """Two-site Bloch-McConnell line shapes, equal populations."""
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.3), sharey=False)
    x = np.linspace(-150, 150, 1500)
    dw, R2 = 2 * np.pi * 100, 8.0
    for a, k, t in zip(ax, (10, 600, 20000), ("Slow: two signals", "Intermediate: broad", "Fast: one averaged signal")):
        y = []
        for f in x:
            w = 2 * np.pi * f
            L = np.array([[1j * (w - dw / 2) + R2 + k, -k], [-k, 1j * (w + dw / 2) + R2 + k]])
            y.append(np.real(np.sum(np.linalg.solve(L, np.array([.5, .5])))))
        a.plot(x, np.array(y), color=BLUE)
        a.set(xlabel="Offset (Hz)", title=t, yticks=[])
        a.spines["left"].set_visible(False)
        a.text(0.98, 0.9, f"k = {k} s⁻¹", transform=a.transAxes, ha="right", fontsize=8)
    return fig


def nmr_fit(c, d, model, logb, parent=0):
    S = speciate(c, [[1, 0], [0, 1], *model], [0, 0, *logb])
    nu = np.array([[1, 0], [0, 1], *model])[:, parent]
    use = nu > 0
    F = S[:, use] * nu[use] / c[:, [parent]]
    ok = np.isfinite(F).all(1)
    B = np.linalg.lstsq(F[ok], d[ok], rcond=None)[0]
    return F @ B, B


@figure
def t03_t04():
    c, D = cd("T03_nmr_musketeer_H1.xlsx")
    d = D.to_numpy(float)
    f1, _ = nmr_fit(c, d, [[1, 1]], res("T03"))
    f2, _ = nmr_fit(c, d, [[1, 1], [1, 2]], res("T04"))
    fig, ax = plt.subplots(2, 3, figsize=(7.4, 3.9), height_ratios=[1.6, 1], sharex=True)
    x = c[:, 1] * 1e3
    for j, n in enumerate(D.columns):
        ax[0, j].plot(x, d[:, j], "o", ms=4, mfc="none", color=INK)
        ax[0, j].plot(x, f1[:, j], color=RED, ls="--", label="HG")
        ax[0, j].plot(x, f2[:, j], color=BLUE, label="HG + HG₂")
        ax[0, j].set_title(n)
        ax[1, j].plot(x, (d - f1)[:, j] * 1e3, "s--", ms=3.5, lw=1, color=RED)
        ax[1, j].plot(x, (d - f2)[:, j] * 1e3, "o-", ms=3.5, lw=1, color=BLUE)
        ax[1, j].axhline(0, color=GREY, lw=.7)
        ax[1, j].set(xlabel="[G]ₜ (mM)", ylim=(-16, 16))
    ax[0, 0].set_ylabel("δ (ppm)")
    ax[1, 0].set_ylabel("Residual (10⁻³ ppm)")
    ax[0, 0].legend(loc="lower right")
    return fig


@figure
def t04b_fit():
    c, D = cd("T04_nmr_musketeer_P31.xlsx")
    d = D.to_numpy(float)
    f, _ = nmr_fit(c, d, [[1, 1], [1, 2]], res("T04b"))
    x = c[:, 1] / c[:, 0]
    o = np.argsort(x)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax[0].plot(x, d[:, 0], "o", ms=3.5, mfc="none", color=INK)
    ax[0].plot(x[o], f[o, 0], color=BLUE)
    ax[0].set(xlabel="[G]ₜ/[H]ₜ", ylabel="δ(³¹P) (ppm)", title="52 points, HG + HG₂", xscale="symlog")
    ax[1].plot(np.arange(1, 53), (d - f)[:, 0], "o", ms=3.5, color=BLUE)
    ax[1].axhline(0, color=GREY, lw=.7)
    ax[1].set(xlabel="Point", ylabel="Residual (ppm)", title="Residuals")
    return fig


@figure
def h2g_factor():
    c, D = cd("T05_nmr_2_1.xlsx")
    d = D.to_numpy(float)
    S = speciate(c, [[1, 0], [0, 1], [1, 1], [2, 1]], [0, 0, *res("T05")])
    r = c[:, 1] / c[:, 0]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6))
    for j, (k, m, l) in enumerate(((0, 1, "H"), (2, 1, "HG"), (3, 2, "H₂G"))):
        ax[0].plot(r, m * S[:, k] / c[:, 0], color=C[j], ls=["-", "--", "-."][j], label=l)
    ax[0].plot(r, S[:, 3] / c[:, 0], color=GREY, lw=1, ls=":", label="H₂G without the 2")
    ax[0].set(xlabel="[G]ₜ/[H]ₜ", ylabel="Fraction of H nuclei", title="Weights of the shifts")
    ax[0].legend(fontsize=7.5)
    ff, _ = nmr_fit(c, d, [[1, 1], [2, 1]], res("T05"))
    for a, j in ((ax[1], 0), (ax[2], 1)):
        a.plot(r, d[:, j], "o", ms=4, mfc="none", color=INK)
        a.plot(r, ff[:, j], color=BLUE)
        a.set(xlabel="[G]ₜ/[H]ₜ", ylabel="δ (ppm)", title=D.columns[j])
    return fig


@figure
def wrong_parent():
    rows = [r for r in ev("assignment") if r["data"] == "T03" and [2, 1] not in r["model"]]
    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    lab = {"H": "H (correct)", "G": "G (wrong)"}
    y = 0
    ticks = []
    for model, t in (([[1, 1]], "HG"), ([[1, 1], [1, 2]], "HG + HG₂")):
        for p in ("H", "G"):
            r = next(r for r in rows if r["parent"] == p and r["model"] == model)
            ax.barh(y, r["RMS"] * 1e3, color=BLUE if p == "H" else RED, height=.65)
            ax.text(r["RMS"] * 1e3 + .06, y, f"{r['RMS'] * 1e3:.2f}    log β = " + ", ".join(f"{v:.2f}" for v in r["logK"]), va="center", fontsize=8)
            ticks.append((y, f"{t}, signals of {lab[p]}"))
            y -= 1
    ax.set(yticks=[a for a, _ in ticks], yticklabels=[b for _, b in ticks], xlabel="RMS (10⁻³ ppm)", xlim=(0, 8))
    return fig


# ------------------------------------------------------------------ acid-base
def ph_curve(v, v0, c0, ct, pkas, z0, kw=14.0, strong=0.0, base=True):
    out = []
    lb = np.r_[0, np.cumsum(pkas)]
    n = np.arange(lb.size)
    for x in v:
        vt = v0 + x
        ca, q = c0 * v0 / vt, strong * v0 / vt + (1 if base else -1) * ct * x / vt
        lo, hi = -1.0, 15.0
        for _ in range(60):
            m = (lo + hi) / 2
            w = 10 ** (lb - n * m)
            nb = np.sum(n * w) / np.sum(w)
            f = 10 ** -m - 10 ** (m - kw) + q + ca * (z0 + nb)
            lo, hi = (m, hi) if f > 0 else (lo, m)
        out.append((lo + hi) / 2)
    return np.array(out)


@figure
def titration_curves():
    v = np.linspace(0, 30, 400)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for pk, col, ls in ((3.0, BLUE, "-"), (4.76, ORANGE, "--"), (7.0, GREEN, "-."), (9.5, RED, ":")):
        ax[0].plot(v, ph_curve(v, 20, .01, .02, [pk], -1), color=col, ls=ls, label=f"pKa {pk:g}")
    ax[0].axvline(10, color=GREY, lw=.8, ls=":")
    ax[0].set(xlabel="Volume of 0.02 M base (mL)", ylabel="pH", title="0.01 M acid, 20 mL")
    ax[0].legend()
    d = pd.read_csv(DATA / "T09_germanic_acid.csv")
    p = ph_curve(d.volume_mL.to_numpy(), 114.0, .00842053, .5022, [res("T09")[0]], -1, 13.78, .0326422, base=False)
    ax[1].plot(d.volume_mL, d.pH, "o", ms=3, mfc="none", color=INK)
    ax[1].plot(d.volume_mL, p, color=BLUE, lw=1.2)
    a = ax[1].inset_axes([.12, .14, .42, .34])
    a.plot(d.volume_mL, d.pH - p, "o-", ms=2, lw=.7, color=BLUE)
    a.axhline(0, color=GREY, lw=.6)
    a.set_title("Residuals (pH)", fontsize=7.5, fontweight="normal")
    a.tick_params(labelsize=7)
    ax[1].set(xlabel="Volume of 0.5022 M acid (mL)", ylabel="pH", title="Germanic acid, measured and fitted")
    return fig


@figure
def pka_out_of_range():
    d = ev("out_of_range")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    grid = np.linspace(6, 16, 161)
    for tag, col, mk in (("pH 2-9", RED, "s"), ("pH 5-12", BLUE, "o")):
        r = d[tag]
        x, y = np.array(r["pH"]), np.array(r["y"])
        X = lambda q: np.c_[1 / (1 + 10 ** (r["pKa"] - q)), np.ones(np.size(q))]
        B = np.linalg.lstsq(X(x), y, rcond=None)[0]
        g = np.linspace(x[0], x[-1], 200)
        ax[0].plot(x, y, mk, ms=4, mfc="none", color=col)
        ax[0].plot(g, X(g) @ B, color=col, label=f"{tag.replace('-', '–')}: pKa = {r['pKa']:.2f}")
        prof = np.array(r["profile"])
        ax[1].plot(grid, (prof - prof.min()) / (prof.min() / 19), color=col)
    ax[0].axvline(10.4, color=GREY, ls=":", lw=.9)
    ax[0].text(10.3, .72, "true pKa", ha="right", fontsize=8, color=GREY)
    ax[0].set(xlabel="pH", ylabel="Absorbance", title="Both curves look right")
    ax[0].legend(loc="center left", fontsize=8)
    ax[1].axhline(4.4, color=GREY, lw=.8, ls="--")
    ax[1].text(15.9, 5.3, "95 % level", ha="right", fontsize=8, color=GREY)
    ax[1].set(xlabel="pKa tried", ylabel="Increase of SSE / s²", ylim=(0, 25), title="Profile: open on one side")
    return fig


# ------------------------------------------------------------------ kinetics
@figure
def mechanisms():
    fig, ax = blank(7.0, 2.6, (0, 14), (0, 5.2))
    def node(x, y, t, col=BLUE):
        ax.add_patch(Ellipse((x, y), .8, .8, fc=col, ec="white"))
        ax.text(x, y, t, color="white", ha="center", va="center", fontweight="bold")
    node(.6, 4.3, "A"); node(3.0, 4.3, "B", ORANGE); arrow(ax, (1.1, 4.3), (2.5, 4.3), "k₁", dy=.3)
    ax.text(1.8, 3.45, "first order", ha="center", fontsize=8)
    node(5.2, 4.3, "A"); node(7.6, 4.3, "B", ORANGE); arrow(ax, (5.7, 4.4), (7.1, 4.4), "k₁", dy=.28); arrow(ax, (7.1, 4.2), (5.7, 4.2), "k₋₁", dy=-.32)
    ax.text(6.4, 3.35, "reversible", ha="center", fontsize=8)
    node(9.4, 4.3, "A"); node(11.4, 4.3, "B", ORANGE); node(13.4, 4.3, "C", GREEN); arrow(ax, (9.9, 4.3), (10.9, 4.3), "k₁", dy=.3); arrow(ax, (11.9, 4.3), (12.9, 4.3), "k₂", dy=.3)
    ax.text(11.4, 3.45, "consecutive", ha="center", fontsize=8)
    node(2.2, 1.6, "A"); node(4.8, 2.4, "B", ORANGE); node(4.8, .8, "C", GREEN); arrow(ax, (2.65, 1.75), (4.3, 2.3), "k₁", dy=.32); arrow(ax, (2.65, 1.45), (4.3, .9), "k₂", dy=-.32)
    ax.text(3.4, .1, "parallel", ha="center", fontsize=8)
    node(8.0, 2.2, "A"); node(8.0, 1.0, "B", ORANGE); node(11.2, 1.6, "C", GREEN); arrow(ax, (8.6, 1.6), (10.7, 1.6), "k₁ [A][B]", dy=.3)
    ax.plot([8.4, 8.6, 8.4], [2.05, 1.6, 1.15], color=INK, lw=1.2)
    ax.text(9.6, .1, "second order", ha="center", fontsize=8)
    return fig


@figure
def profiles():
    from scipy.integrate import solve_ivp

    t = np.linspace(0, 60, 200)
    k1, k2 = .10, .04
    cases = [("A → B", lambda _t, c: [-k1 * c[0], k1 * c[0]], [1, 0], "AB"), ("A ⇌ B", lambda _t, c: [-k1 * c[0] + k2 * c[1], k1 * c[0] - k2 * c[1]], [1, 0], "AB"),
             ("A → B → C", lambda _t, c: [-k1 * c[0], k1 * c[0] - k2 * c[1], k2 * c[1]], [1, 0, 0], "ABC"), ("A → B and A → C", lambda _t, c: [-(k1 + k2) * c[0], k1 * c[0], k2 * c[0]], [1, 0, 0], "ABC"),
             ("A + B → C", lambda _t, c: [-k1 * c[0] * c[1]] * 2 + [k1 * c[0] * c[1]], [1, .6, 0], "ABC")]
    fig, ax = plt.subplots(1, 5, figsize=(7.6, 2.1), sharey=True)
    for a, (n, f, y0, L) in zip(ax, cases):
        y = solve_ivp(f, (0, 60), y0, t_eval=t, rtol=1e-9, atol=1e-12).y
        for j, l in enumerate(L):
            a.plot(t, y[j], color=C[j], ls=["-", "--", "-."][j], label=l)
        a.set_title(n, fontsize=8.5)
        a.set_xlabel("Time")
    ax[0].set_ylabel("Concentration")
    ax[2].legend(fontsize=7.5, loc="center right")
    return fig


@figure
def s03_silent():
    d = pd.read_csv(DATA / "T10_soil_S03.csv")
    r = ev("S03")
    t = np.linspace(0, 26, 300)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax[0].plot(d.time_d, d.parent_pct, "o", ms=4.5, mfc="none", color=INK)
    for tag, col, ls, l in (("A only", BLUE, "-", "only A observed"), ("all species", RED, "--", "A and B observed")):
        k, am = r[tag]["k1"], r[tag]["amplitudes"]
        f = lambda q: am[0] * np.exp(-k * q) + (am[1] * (1 - np.exp(-k * q)) if len(am) > 1 else 0)
        ax[0].plot(t, f(t), color=col, ls=ls, label=f"{l}: k = {k:.3f} d⁻¹")
        ax[1].plot(d.time_d, d.parent_pct - f(d.time_d.to_numpy()), "o-" if col == BLUE else "s--", ms=4, lw=1, color=col)
    ax[0].axhline(r["all species"]["amplitudes"][1], color=RED, lw=.7, ls=":")
    ax[0].text(26, r["all species"]["amplitudes"][1] + 2.5, "response given to B: 3.0", ha="right", fontsize=8, color=RED)
    ax[0].set(xlabel="Time (d)", ylabel="2,4-D (% applied)", title="Two observation models")
    ax[0].legend()
    ax[1].axhline(0, color=GREY, lw=.7)
    ax[1].set(xlabel="Time (d)", ylabel="Residual (% applied)", title="Residuals")
    return fig


@figure
def t12_models():
    from scipy.integrate import solve_ivp

    d = pd.read_csv(DATA / "T12_anhydride_nmr.csv")
    p1, p2 = res("T12"), res("T12b")
    kr = p2[1]
    t = np.linspace(0, d.time_min.max(), 200)
    y0 = [21.57, 4.42]
    f1 = lambda _t, c: [-p1[0] * c[0], 2 * p1[0] * c[0]]
    f2 = lambda _t, c: [-p2[0] * c[0] + kr * c[2] * c[1], p2[0] * c[0] - kr * c[2] * c[1] + 100 * c[2], p2[0] * c[0] - kr * c[2] * c[1] - 100 * c[2]]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for f, y, col, ls, l in ((f1, y0, RED, "--", "first order"), (f2, y0 + [0], BLUE, "-", "reversible first step")):
        s = solve_ivp(f, (0, t[-1]), y, method="BDF", rtol=1e-9, atol=1e-11, dense_output=True).sol
        ax[0].plot(t, s(t)[0], color=col, ls=ls, label=l)
        ax[0].plot(t, s(t)[1], color=col, ls=ls)
        for col_name, j, mk in (("anhydride_mM", 0, "o"), ("acid_mM", 1, "s")):
            ax[1].plot(d.time_min, d[col_name] - s(d.time_min.to_numpy())[j], mk + ls, ms=4, lw=.9, color=col, mfc="none" if j else col)
    ax[0].plot(d.time_min, d.anhydride_mM, "o", ms=4, color=INK, mfc="none")
    ax[0].plot(d.time_min, d.acid_mM, "s", ms=4, color=INK, mfc="none")
    ax[0].text(150, 19.8, "acid", ha="right")
    ax[0].text(150, 12.2, "anhydride", ha="right")
    ax[0].set(xlabel="Time (min)", ylabel="Concentration (mM)", title="Two mechanisms")
    ax[0].legend(fontsize=8)
    ax[1].axhline(0, color=GREY, lw=.7)
    ax[1].set(xlabel="Time (min)", ylabel="Residual (mM)", title="Residuals (○ anhydride, □ acid)")
    return fig


# ------------------------------------------------------------------ numerics
@figure
def newton():
    """Free H of a 1:1 equilibrium: the potential of one component after eliminating G, and its Newton steps."""
    Ht, Gt, b = 1e-3, 2e-3, 1e4
    u = np.linspace(-14, -5.2, 400)
    h = np.exp(u)
    g = Gt / (1 + b * h)
    F = h + b * h * g - Ht * u + (g - Gt * np.log(g))
    res_ = h + b * h * g - Ht
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax[0].plot(u, F * 1e3, color=BLUE)
    i = np.argmin(F)
    ax[0].plot(u[i], F[i] * 1e3, "o", color=RED)
    ax[0].annotate("the only minimum:\nmass balances hold", (u[i], F[i] * 1e3), textcoords="offset points", xytext=(-8, 34), ha="center", fontsize=8)
    ax[0].set(xlabel="u = ln[H]", ylabel="Potential F (10⁻³ M)", title="A convex function")
    x, tr = -6.0, []
    for _ in range(9):
        hh = np.exp(x); gg = Gt / (1 + b * hh)
        r = hh + b * hh * gg - Ht
        tr.append(max(abs(r) / Ht, 1e-17))
        J = hh + b * hh * gg / (1 + b * hh)
        x -= np.clip(r / J, -2, 2)
    ax[1].semilogy(range(9), tr, "o-", color=BLUE, ms=4)
    ax[1].axhline(1e-10, color=GREY, ls="--", lw=.8)
    ax[1].text(8, 2.2e-10, "tolerance 10⁻¹⁰", ha="right", fontsize=8, color=GREY)
    ax[1].set(xlabel="Iteration", ylabel="Relative mass-balance error", title="Quadratic convergence")
    return fig


def flow(steps, w=4.4, loop=None, side=None, width=4.6, gap=1.0):
    n = len(steps)
    fig, ax = blank(width, .62 * n + .2, (0, 8.6), (0, n * gap + .1))
    y = [n * gap - .45 - gap * i for i in range(n)]
    for i, s in enumerate(steps):
        dec = s.startswith("?")
        box(ax, 3.4, y[i], 5.6, .62, s.lstrip("?"), fc="#fdf3e2" if dec else "#eef3f8", ec=ORANGE if dec else BLUE)
        if i:
            arrow(ax, (3.4, y[i - 1] - .33), (3.4, y[i] + .33))
    for a, b, t in loop or []:
        ax.plot([6.25, 7.1, 7.1], [y[a], y[a], y[b]], color=INK, lw=1.2)
        arrow(ax, (7.1, y[b]), (6.25, y[b]))
        ax.text(7.2, (y[a] + y[b]) / 2, t, fontsize=8, va="center")
    return fig


@figure
def flow_speciation():
    return flow(["Totals of one sample, constants", "Start: u = ln of a guess of the free concentrations", "Species c = exp(ln β + M u), mass-balance error r",
                 "?|r| ≤ 10⁻¹⁰ of the terms of each balance?   yes ↓", "Independent check of the balances; concentrations"], loop=[(3, 2, "no:\nNewton step,\ntrust region")])


@figure
def flow_varpro():
    return flow(["Trial constants θ (log scale)", "Speciation of every sample: C(θ)", "Linear least squares: responses E and residuals r",
                 "Jacobian of r with E eliminated", "?Gradient, step or change below tolerance?   yes ↓", "Rank, covariance, checks, report"], loop=[(4, 0, "no:\ntrust-region\nstep")])


@figure
def flow_decision():
    return flow(["Data and model processed", "?Optimizer converged, balances hold?   yes ↓", "?Residuals without pattern?   yes ↓", "?Every constant located (finite SE)?   yes ↓",
                 "?Same minimum from other starts?   yes ↓", "?Responses and constants reasonable?   yes ↓", "Report value, SE, conditions and settings"],
                loop=None)


@figure
def two_minima():
    """Residual sum of squares of T06: map, and profile over log K(HX)."""
    from scipy.optimize import minimize_scalar

    c, D = cd("T06_nmr_competition.xlsx")
    d = D.to_numpy(float)
    St = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1]]

    def sse(a, b):
        S = speciate(c, St, [0, 0, 0, a, b])
        return sum(np.sum(lin(S[:, i] / t[:, None], d[:, j])[1] ** 2) for j, i, t in ((0, (0, 3, 4), c[:, 0]), (1, (2, 4), c[:, 2])))

    g1, g2 = np.linspace(3.2, 5.0, 26), np.linspace(1.6, 4.0, 26)
    Z = np.array([[sse(a, b) for a in g1] for b in g2])
    p2 = np.linspace(1.4, 4.0, 40)
    prof, guess = [], 3.72
    for b in p2:
        m = minimize_scalar(sse, bounds=(guess - .15, guess + .25), args=(b,), method="bounded", options={"xatol": 1e-4})
        guess = m.x
        prof.append((m.x, m.fun))
    prof = np.array(prof)
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0))
    ax[0].contourf(g1, g2, np.log10(Z), levels=14, cmap="Blues_r")
    ax[0].plot(prof[:, 0], p2, color="white", lw=1, ls="--")
    a, b = res("T06"), res("T06b")
    ax[0].plot(3.5, 2.5, "^", color=ORANGE, ms=8, mec=INK)
    ax[0].annotate("start", (3.5, 2.5), textcoords="offset points", xytext=(0, 9), ha="center", fontweight="bold", fontsize=8)
    ax[0].plot(*a, "s", color=RED, ms=7, mec="white")
    ax[0].plot(*b, "o", color=GREEN, ms=8, mec="white")
    ax[0].plot(4.2, 3.0, "*", color=INK, ms=10, mec="white")
    ax[0].set(xlabel="log K (HG)", ylabel="log K (HX)", title="Dark valley: good fits")
    ax[1].plot(p2, prof[:, 1] * 1e5, color=BLUE)
    ax[1].plot(a[1], sse(*a) * 1e5, "s", color=RED, ms=7, label="found from the start")
    ax[1].plot(b[1], sse(*b) * 1e5, "o", color=GREEN, ms=8, label="found by multi-start")
    ax[1].axvline(3.0, color=INK, lw=.8, ls=":")
    ax[1].text(2.97, 3.58, "true", ha="right", fontsize=8)
    ax[1].set(xlabel="log K (HX)", ylabel="Best SSE (10⁻⁵ ppm²)", title="Along the valley", ylim=(2.6, 3.7))
    ax[1].legend(fontsize=8, loc="lower left")
    return fig


@figure
def projection():
    fig, ax = blank(4.6, 2.7, (-.3, 7.4), (-.4, 4.1))
    ax.fill([0, 5.2, 7.0, 1.8], [0, 0, 1.6, 1.6], color="#e3eef7")
    ax.text(5.6, .22, "all signals C(θ)E", fontsize=8.5, color=BLUE)
    arrow(ax, (1.2, .5), (4.4, 3.7), color=INK)
    ax.text(2.4, 2.35, "data y", ha="right")
    arrow(ax, (1.2, .5), (4.4, 1.0), color=BLUE)
    ax.text(3.0, .5, "C Ê", color=BLUE)
    arrow(ax, (4.4, 1.0), (4.4, 3.7), color=RED)
    ax.text(4.55, 2.4, "residual r(θ),\nperpendicular", color=RED, va="center")
    ax.plot([4.4, 4.15, 4.15], [1.28, 1.24, .97], color=GREY, lw=.8)
    return fig


# ------------------------------------------------------------------ statistics
@figure
def delta_method():
    from scipy.stats import norm

    m, s = 2.3781, .1179
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
    x = np.linspace(m - 4 * s, m + 4 * s, 300)
    ax[0].plot(x, norm.pdf(x, m, s), color=BLUE)
    ax[0].axvline(m, color=INK, lw=.9)
    q = np.array([m - 1.96 * s, m + 1.96 * s])
    ax[0].fill_between(x, norm.pdf(x, m, s), where=(x > q[0]) & (x < q[1]), color=BLUE, alpha=.18)
    ax[0].set(xlabel="log₁₀ K", ylabel="Density", title="Symmetric in log K")
    k = np.linspace(60, 620, 500)
    ax[1].plot(k, norm.pdf(np.log10(k), m, s) / (k * np.log(10)), color=RED)
    lo, hi = 10 ** q
    ax[1].fill_between(k, norm.pdf(np.log10(k), m, s) / (k * np.log(10)), where=(k > lo) & (k < hi), color=RED, alpha=.18)
    ax[1].axvline(10 ** m, color=INK, lw=.9)
    ax[1].annotate(f"K = {10 ** m:.0f}", (10 ** m, .0002), textcoords="offset points", xytext=(4, 0), fontsize=8)
    ax[1].text(lo, .0004, f"{lo:.0f}", ha="right", fontsize=8)
    ax[1].text(hi, .0010, f"{hi:.0f}", ha="left", fontsize=8)
    ax[1].set(xlabel="K (M⁻¹)", ylabel="Density", title="Not symmetric in K")
    return fig


@figure
def coverage():
    d = ev("coverage")
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.8), sharex=True, sharey=True)
    for a, (k, v), t in zip(ax, d.items(), ("Independent, constant noise", "Noise growing with [G]", "Correlated noise")):
        for i, (m, h) in enumerate(v["first"]):
            a.plot([m - h, m + h], [i, i], color=BLUE if abs(m - 2.8) <= h else RED, lw=1.2)
        a.axvline(2.8, color=INK, lw=.8)
        a.set(xlabel="log K", yticks=[], title=t)
        a.set_title(t, fontsize=8.5)
        a.text(.02, -.33, f"coverage {100 * v['coverage']:.0f} %   SE/SD {v['mean_se'] / v['sd']:.2f}", transform=a.transAxes, fontsize=8.5, fontweight="bold")
    ax[0].set_ylabel("Simulated titration")
    return fig


@figure
def correlation():
    rng = np.random.default_rng(5)
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), sharex=True, sharey=True)
    for a, r, t in zip(ax, (0, .8, .99), ("r = 0", "r = 0.80", "r = 0.99")):
        L = np.linalg.cholesky([[1, r], [r, 1]])
        p = rng.normal(size=(250, 2)) @ L.T
        a.plot(p[:, 0], p[:, 1], ".", ms=3, color=SKY)
        w, V = np.linalg.eigh([[1, r], [r, 1]])
        a.add_patch(Ellipse((0, 0), *(2 * np.sqrt(5.99 * w)), angle=np.degrees(np.arctan2(V[1, 0], V[0, 0])), fill=False, ec=BLUE, lw=1.4))
        a.set(title=t, xlabel="(θ₁ − θ̂₁)/SE", xlim=(-3.6, 3.6), ylim=(-3.6, 3.6))
    ax[0].set_ylabel("(θ₂ − θ̂₂)/SE")
    return fig


# ------------------------------------------------------------------ interpretation
@figure
def residual_gallery():
    rng = np.random.default_rng(8)
    x = np.linspace(0, 1, 40)
    e = rng.normal(0, 1, 40)
    cases = [("Acceptable: no pattern", e, GREEN), ("Curvature: missing species", 2.6 * (np.sin(1.6 * np.pi * x) - .35) + .5 * e, RED),
             ("Drift: baseline or volume", 5 * (x - .5) + .7 * e, RED), ("Funnel: noise grows", e * (.2 + 2.6 * x), ORANGE),
             ("One bad point", np.where(np.arange(40) == 27, 6.5, .7 * e), ORANGE), ("Correlated neighbours", np.convolve(rng.normal(0, 1.1, 47), np.ones(8) / 3, "valid"), ORANGE)]
    fig, ax = plt.subplots(2, 3, figsize=(7.4, 3.5), sharex=True, sharey=True)
    for a, (t, y, col) in zip(ax.flat, cases):
        a.axhline(0, color=GREY, lw=.8)
        a.vlines(x, 0, y, color=col, lw=.8, alpha=.6)
        a.plot(x, y, "o", ms=3.2, color=col)
        a.set_title(t, fontsize=8.5)
        a.set(xticks=[], ylim=(-8, 8))
    for a in ax[:, 0]:
        a.set_ylabel("Residual / σ")
    for a in ax[1]:
        a.set_xlabel("Titration point")
    return fig


@figure
def overfit():
    """The 1:1 data of T03 cut to three kinds of model: SSE always falls, the constants stop being located."""
    rng = np.random.default_rng(3)
    H, G = np.full(14, 1e-3), np.linspace(0, 8e-3, 14)
    f = speciate(np.c_[H, G], [[1, 0], [0, 1], [1, 1]], [0, 0, 3.0])[:, 2] / H
    d = 7.2 + .4 * f + rng.normal(0, 3e-3, 14)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    from scipy.optimize import least_squares

    def r(p, model):
        return nmr_fit(np.c_[H, G], d[:, None], model, p)[0][:, 0] - d

    out = []
    for model, p0, l in (([[1, 1]], [2.8], "HG"), ([[1, 1], [1, 2]], [2.8, 5.0], "HG + HG₂"), ([[1, 1], [1, 2], [2, 1]], [2.8, 5.0, 5.5], "HG + HG₂ + H₂G")):
        s = least_squares(r, p0, args=(model,), bounds=(-3, 12), diff_step=1e-4, x_scale=.3)
        sv = np.linalg.svd(s.jac, full_matrices=False)
        dof = max(14 - len(p0) - len(p0) - 1, 1)
        cov = (sv[2].T / np.maximum(sv[1], 1e-12) ** 2) @ sv[2] * 2 * s.cost / dof
        out.append((l, 2 * s.cost, np.sqrt(np.diag(cov))[0]))
    x = np.arange(3)
    ax[0].bar(x, [o[1] * 1e4 for o in out], color=BLUE, width=.55)
    ax[0].set(xticks=x, ylabel="SSE (10⁻⁴ ppm²)", title="The fit always improves")
    ax[1].bar(x, [o[2] for o in out], color=RED, width=.55)
    ax[1].set(xticks=x, ylabel="SE of log K₁₁", title="The constant is lost", yscale="log")
    for a in ax:
        a.set_xticklabels([o[0] for o in out], fontsize=8)
    json.dump([[a, float(b), float(c)] for a, b, c in out], open(RES / "overfit.json", "w"))
    return fig


@figure
def identifiers():
    fig, ax = blank(6.8, 2.5, (0, 13), (0, 4.8))
    for i, (a, b) in enumerate((("C1", "H"), ("C2", "G"))):
        box(ax, 1.4, 3.6 - 1.6 * i, 2.2, .9, f"{a}  ({b})", ec=BLUE)
    for i, (a, b) in enumerate((("Sp1", "H"), ("Sp2", "G"), ("Sp3", "HG"), ("Sp4", "HG₂"))):
        box(ax, 5.8, 4.2 - 1.15 * i, 2.4, .8, f"{a}  ({b})", fc="#e9f5f0", ec=GREEN)
    for i, t in enumerate(("K1 → log β of Sp3", "K2 → log β of Sp4")):
        box(ax, 10.7, 1.9 - 1.15 * i, 3.8, .8, t, fc="#fdf3e2", ec=ORANGE)
        arrow(ax, (7.05, 1.9 - 1.15 * i), (8.75, 1.9 - 1.15 * i), color=GREY)
    for a, b in ((3.6, 4.2), (2.0, 3.05), (3.6, 1.9), (2.0, 1.9), (3.6, .75), (2.0, .75)):
        ax.plot([2.55, 4.55], [a, b], color=GREY, lw=.9)
    ax.text(1.4, 4.65, "Components", ha="center", fontweight="bold")
    ax.text(5.8, 4.75, "Species", ha="center", fontweight="bold")
    ax.text(10.7, 2.6, "Parameters", ha="center", fontweight="bold")
    return fig


# ------------------------------------------------------------------ tutorials: numbers read back from the results workbooks
def sol(k):
    return json.loads((RES / "solutions.json").read_text())[k]


def sheet(tag, name, skip=1):
    x = pd.read_excel(RES / f"{tag}_result.xlsx", sheet_name=name, header=None).iloc[skip:]
    x = x.dropna(how="all").reset_index(drop=True)
    head = [str(v) for v in x.iloc[0]]
    return head, x.iloc[1:].apply(pd.to_numeric, errors="coerce").to_numpy(float)


def panels(name, x, xlabel, unit, obs, fit, labels, species=None, sx=None, sxlabel=None, sylabel="Fraction", factor=1.0, many=None):
    """Three panels: data and fit, residuals, species. ``obs`` and ``fit``: points x signals."""
    fig, ax = plt.subplots(1, 3 if species else 2, figsize=(7.4, 2.65))
    for j, lab in enumerate(labels):
        c = C[j % len(C)]
        ok = np.isfinite(obs[:, j]) & np.isfinite(fit[:, j])
        o = np.argsort(x[ok])
        ax[0].plot(x[ok], obs[ok, j], "o", ms=3.6, mfc="white", mec=c, mew=1.1)
        ax[0].plot(x[ok][o], fit[ok, j][o], "-", color=c, lw=1.3, label=lab)
        if many is None:
            ax[1].plot(x[ok][o], factor * (obs - fit)[ok, j][o], "o-", ms=3.2, lw=0.7, color=c)
    if many is not None:
        r = factor * many
        ax[1].plot(x, r[:, :: max(1, r.shape[1] // 80)], "-", color=SKY, lw=0.35, alpha=0.5)
        ax[1].plot(x, np.sqrt((r**2).mean(1)), color=INK, lw=1.4)
        ax[1].plot(x, -np.sqrt((r**2).mean(1)), color=INK, lw=1.4)
    ax[1].axhline(0, color=GREY, lw=0.8)
    ax[0].set(xlabel=xlabel, ylabel=unit[0], title="Data and fit")
    ax[1].set(xlabel=xlabel, ylabel=unit[1], title="Observed − calculated")
    if len(labels) > 1:
        ax[0].legend(fontsize=7, handlelength=1.2)
    if species:
        for j, (lab, y) in enumerate(species.items()):
            ax[2].plot(x if sx is None else sx, y, color=C[j % len(C)], label=lab)
        ax[2].set(xlabel=sxlabel or xlabel, ylabel=sylabel, title="Species")
        ax[2].legend(fontsize=7, handlelength=1.2)
    return fig


def eq_panels(tag, species, per=0, waves=None, xcol=1, xlabel="G total / mM", silent=()):
    """``species``: {label: (column of All_species, units of the component ``per``)}."""
    _h, c = sheet(tag, "Exp_C", 0)
    _h, sp = sheet(tag, "All_species")
    x = 1e3 * c[:, xcol]
    frac = {k: n * sp[:, j + 1] / c[:, per] for k, (j, n) in species.items()}
    if waves:
        _h, o = sheet(tag, "Y_observed")
        _h, f = sheet(tag, "Y_calculated")
        i = [int(np.argmin(abs(o[:, 0] - w))) for w in waves]
        return panels(tag, x, xlabel, ("Absorbance", "10³ × residual"), o[i, 1:].T, f[i, 1:].T, [f"{w} nm" for w in waves], frac, factor=1e3, many=(o[:, 1:] - f[:, 1:]).T)
    h, o = sheet(tag, "Chemical_Shifts")
    _h, f = sheet(tag, "Calculated_Chemical_Shifts")
    o, f = o[:, 1:], f[:, 1:]
    ref = o[0]
    return panels(tag, x, xlabel, ("δ − δ of the first sample / ppm", "10³ × residual / ppm"), o - ref, f - ref, h[1:], frac, factor=1e3)


def kin_panels(tag, xlabel, unit, signals, labels, species, run=0, ncol=None):
    h, d = sheet(tag, "FitData", 0)
    n = len(signals)
    obs = np.column_stack([d[:, [i for i, c in enumerate(h) if "obs_" in c][j]] for j in signals])
    fit = np.column_stack([d[:, [i for i, c in enumerate(h) if "fit_" in c][j]] for j in signals])
    hc, c = sheet(tag, "Concentrations_Ct", 0)
    cols = {lab: c[:, 1 + run * len(species) + j] for j, lab in enumerate(species)}
    return panels(tag, d[:, 0], xlabel, unit, obs, fit, labels, cols, sylabel="Calculated amount")


@figure
def p_t01():
    return eq_panels("T01", {"H": (0, 1), "HG": (2, 1)}, waves=(260, 290))


@figure
def p_t02():
    return eq_panels("T02", {"H": (0, 1), "HG": (2, 1), "HG₂": (3, 1)}, waves=(345, 385, 430))


@figure
def p_t03():
    return eq_panels("T03", {"H": (0, 1), "HG": (2, 1)})


@figure
def p_t04():
    return eq_panels("T04", {"H": (0, 1), "HG": (2, 1), "HG₂": (3, 1)})


@figure
def p_t04b():
    return eq_panels("T04b", {"H": (0, 1), "HG": (2, 1), "HG₂": (3, 1)})


@figure
def p_t05():
    return eq_panels("T05", {"H": (0, 1), "HG": (2, 1), "H₂G (as H)": (3, 2)})


@figure
def p_t06():
    return eq_panels("T06b", {"H": (0, 1), "HG": (3, 1), "HX": (4, 1)})


@figure
def p_t18():
    return eq_panels("T18", {"H": (0, 1), "HG": (2, 1)})


@figure
def p_t24():
    _h, c = sheet("T24", "Exp_C", 0)
    _h, sp = sheet("T24", "All_species")
    _h, o = sheet("T24", "Y_observed")
    _h, f = sheet("T24", "Y_calculated")
    t = c[:, 0]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.65))
    for i in range(0, t.size, 3):
        ax[0].plot(o[:, 0], o[:, 1 + i] / t[i] / 1e4, color=plt.cm.viridis(i / t.size), lw=1.1, label=f"{1e6 * t[i]:.0f} µM")
    ax[0].set(xlabel="Wavelength / nm", ylabel="A / total (10⁴ M⁻¹ cm⁻¹)", title="Data per mole of dye")
    ax[0].legend(fontsize=6.5, handlelength=1)
    ax[1].semilogx(1e6 * t, 1e3 * (o[:, 1:] - f[:, 1:]).T, color=SKY, lw=0.4)
    ax[1].set(xlabel="Total dye / µM", ylabel="10³ × residual", title="Observed − calculated")
    ax[2].semilogx(1e6 * t, sp[:, 1] / t, color=C[0], label="D")
    ax[2].semilogx(1e6 * t, 2 * sp[:, 3] / t, color=C[1], label="D₂ (as D)")
    ax[2].set(xlabel="Total dye / µM", ylabel="Fraction", title="Species")
    ax[2].legend(fontsize=7)
    return fig


def ph_panels(tag, waves, species, factor=1e3):
    h, d = sheet(tag, "Experimental_vs_Calc")
    k = h.index("pH")
    col = lambda w, what: d[:, h.index(f"{w} nm {what}")]
    every = np.column_stack([d[:, i] - d[:, i + 1] for i, c in enumerate(h) if c.endswith(" observed")])
    _h, s = sheet(tag, "Species_vs_pH")
    return panels(tag, d[:, k], "pH", ("Absorbance", "10³ × residual"), np.column_stack([col(w, "observed") for w in waves]), np.column_stack([col(w, "calculated") for w in waves]),
                  [f"{w} nm" for w in waves], {lab: s[:, j + 1] for j, lab in enumerate(species)}, sx=s[:, 0], sxlabel="pH", factor=factor, many=every)


@figure
def p_t07():
    return ph_panels("T07", (330, 400), ["A⁻", "HA"])


@figure
def p_t08():
    return ph_panels("T08", (290, 340, 400), ["L²⁻", "HL⁻", "H₂L"])


@figure
def p_t09():
    h, d = sheet("T09", "Experimental_vs_Calc")
    _h, s = sheet("T09", "Species_vs_Volume")
    return panels("T09", d[:, 0], "Volume added / mL", ("pH", "residual / pH"), d[:, [1]], d[:, [2]], ["pH"], {"Ge(OH)₃O⁻": s[:, 2], "Ge(OH)₄": s[:, 3]}, sx=s[:, 0], sxlabel="Volume added / mL")


@figure
def p_t10():
    return kin_panels("T10", "Time / days", ("% applied", "residual / %"), [0], ["parent"], ["A", "B (silent)"])


@figure
def p_t11():
    return kin_panels("T11", "Time / s", ("Absorbance", "residual"), [0, 2, 4], ["320 nm", "400 nm", "480 nm"], ["A", "B", "C"])


@figure
def p_t12():
    return kin_panels("T12b", "Time / min", ("mM", "residual / mM"), [0, 1], ["anhydride", "acid"], ["An", "Ac", "I (silent)"])


@figure
def p_t13():
    return kin_panels("T13", "Time / days", ("% applied", "residual / %"), [0, 1], ["P", "M"], ["P", "M", "S (silent)"])


@figure
def dilution_ph():
    """T22 fitted without and with the volumes."""
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.65), width_ratios=(1, 1, 1))
    for i, (tag, c, lab) in enumerate((("T22u", RED, "volumes not declared"), ("T22", BLUE, "volumes declared"))):
        h, d = sheet(tag, "Experimental_vs_Calc")
        ph, o, f = d[:, h.index("pH")], d[:, h.index("390 nm observed")], d[:, h.index("390 nm calculated")]
        if not i:
            ax[0].plot(ph, o, "o", ms=3.6, mfc="white", mec=INK)
        ax[0].plot(ph, f, color=c, label=lab)
        ax[1].plot(ph, 1e3 * (o - f), "o-", ms=3, lw=0.8, color=c)
    v = pd.read_csv(DATA / "T22_pka_dilution.csv")
    ax[2].plot(v.pH, 200 / (2 + v.volume_mL), "o-", ms=3, color=INK)
    ax[0].set(xlabel="pH", ylabel="Absorbance at 390 nm", title="Data and fits")
    ax[1].set(xlabel="pH", ylabel="10³ × residual", title="Observed − calculated")
    ax[2].set(xlabel="pH", ylabel="Total / µM", title="Real concentration", ylim=(60, 104))
    ax[1].axhline(0, color=GREY, lw=0.8)
    ax[0].set_ylim(-0.03, 0.9)
    ax[0].legend(fontsize=7, loc="upper left")
    return fig


# ------------------------------------------------------------------ constants, tests and worked examples
@figure
def constants_map():
    """What each setting of Model settings refines, with the numbers of T04 and T17."""
    fig, ax = blank(7.4, 3.3, (0, 14.8), (0, 6.6))
    box(ax, 1.5, 5.3, 1.7, 0.8, "H", fc="#f5f6f7", ec=GREY)
    box(ax, 7.2, 5.3, 1.7, 0.8, "HG", fc="#e3f1ea", ec=GREEN)
    box(ax, 13.1, 5.3, 1.7, 0.8, "HG₂", fc="#fdeee0", ec=RED)
    arrow(ax, (2.5, 5.45), (6.2, 5.45), "+ G     K₁ : log K₁ = 2.516", BLUE, dy=0.32)
    arrow(ax, (8.2, 5.45), (12.1, 5.45), "+ G     K₂ : log K₂ = 2.025", BLUE, dy=0.32)
    arrow(ax, (1.8, 4.8), (7.1, 4.8), "", RED, rad=0.1)
    arrow(ax, (1.3, 4.8), (13.0, 4.8), "", RED, rad=0.2)
    ax.text(4.6, 4.72, "β₁₁ : 2.516", color=RED, fontsize=8, ha="center")
    ax.text(9.9, 3.1, "+ 2 G     β₁₂ = K₁K₂ : 4.541", color=RED, fontsize=8, ha="center")
    rows = (("Free", "refines log β₁₁ and log β₁₂", "K1 = 2.516     K2 = 4.541", RED), ("Step by step", "refines log K₁ and log K₂", "K1 = 2.516     K2 = 2.025", BLUE), ("Non-cooperative", "refines log K₁; K₂ = K₁/4 is imposed", "K1 = 2.474     (K2 = 1.872)", PURPLE))
    for i, (a, b, c, col) in enumerate(rows):
        y = 2.45 - 0.85 * i
        ax.text(0.7, y, a, fontsize=9, weight="bold", color=col, va="center")
        ax.text(4.0, y, b, fontsize=8.5, va="center")
        ax.text(10.0, y, c, fontsize=8.5, va="center", family="monospace")
        ax.plot([0.6, 14.4], [y + 0.42] * 2, color="#d5dade", lw=0.8)
    return fig


@figure
def null_ratio():
    d = sol("null_f")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    e = np.linspace(0, 80, 161)
    for a, k, t in zip(ax, ("independent", "correlated"), ("Independent noise", "Noise correlated along the titration")):
        a.bar(e[:-1], np.array(d[k]["hist"]) / d["simulations"], width=0.5, align="edge", color=SKY)
        a.axvline(d["theory 99"], color=INK, ls="--", lw=1)
        a.axvline(d["F observed"], color=RED, lw=1.5)
        a.annotate("tables, 1 %", (d["theory 99"], 0.16), xytext=(8, 0), textcoords="offset points", fontsize=7.5)
        a.annotate("tutorials 3–4:\n68", (d["F observed"], 0.16), xytext=(-6, 0), textcoords="offset points", fontsize=7.5, ha="right", color=RED)
        a.set(xlabel="F, when only HG exists", title=t, xlim=(0, 74))
    ax[0].set_ylabel("Fraction of the simulations")
    return fig


@figure
def profiles_t04():
    d = sol("profile")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for a, k, lab, est, se in ((ax[0], "b12", "log β₁₂", 4.5411, 0.1302), (ax[1], "K2", "log K₂", 2.0248, 0.0943)):
        a.plot(d[k]["x"], 1e5 * np.array(d[k]["rss"]), color=BLUE)
        a.axhline(1e5 * d["limit"], color=GREY, lw=0.9, ls="--")
        lo, hi = d[k]["interval"]
        a.plot([lo, hi], [1e5 * d["limit"]] * 2, "|", color=BLUE, ms=12, mew=2)
        a.errorbar(est, 8.6, xerr=2.0484 * se, fmt="s", ms=4, color=RED, capsize=4)
        a.text(est, 8.0, "estimate ± t·SE", ha="center", fontsize=7.5, color=RED)
        a.text(lo, 1e5 * d["limit"] + 0.25, f"{lo:.2f}", fontsize=7.5, color=BLUE, ha="left")
        a.text(hi, 1e5 * d["limit"] + 0.25, f"{hi:.2f}", fontsize=7.5, color=BLUE, ha="right")
        a.set(xlabel=lab, ylim=(7.6, 16))
    ax[0].set_ylabel("10⁵ × RSS / ppm²")
    return fig


@figure
def efa_rank():
    d = sol("efa")
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7))
    for t, c, m in (("T01", BLUE, "o"), ("T02", RED, "s")):
        ax[0].semilogy(range(1, 9), d[t]["singular values"], m + "-", color=c, ms=4, lw=0.9, label={"T01": "tutorial 1 (real)", "T02": "tutorial 2 (simulated)"}[t])
    ax[0].axvspan(0.5, 3.5, color="#eef3f8")
    ax[0].set(xlabel="Number", ylabel="Singular value", title="Three above the noise")
    ax[0].legend(fontsize=6.8)
    keys = ["1", "2", "3", "4", "off"]
    for j, (lab, true) in enumerate((("log β₁₁", 4.8), ("log β₁₂", 8.6))):
        for i, k in enumerate(keys):
            se = d["T02"][k]["SE"][j]
            ax[1].errorbar(i + 0.12 * j, d["T02"][k]["logK"][j] - true, yerr=None if se is None else 1.96 * se, fmt="os"[j], ms=4, color=C[j], capsize=3, lw=1,
                           mfc="white" if se is None else C[j], label=lab if k == "off" else None)
    ax[1].axhline(0, color=GREY, lw=0.8)
    ax[1].text(0.5, 0.052, "no SE", ha="center", fontsize=7.5, color=GREY)
    ax[1].set(xticks=range(5), xticklabels=keys, xlabel="Singular values kept", ylabel="Fitted − true", title="Constants, ±1.96 SE")
    ax[1].legend(fontsize=7)
    ax[2].semilogy(range(5), [d["T02"][k]["RMS"] for k in keys], "o-", color=BLUE, ms=5, lw=0.9, label="experimental")
    ax[2].semilogy(range(4), [d["T02"][k]["RMS of the reconstruction"] for k in keys[:4]], "s--", color=ORANGE, ms=4, lw=0.9, label="reconstructed")
    ax[2].axhline(8e-4, color=RED, lw=1.1, ls=":", label="noise put into the data")
    ax[2].set(xticks=range(5), xticklabels=keys, xlabel="Singular values kept", ylabel="RMS", title="RMS against each matrix", ylim=(6e-5, 4))
    ax[2].legend(fontsize=6.8, loc="upper right")
    return fig


@figure
def efa_precision():
    """1000 simulated titrations (efa_validation.py): the constants, their spread and the coverage."""
    d = json.loads((RES / "efa_validation.json").read_text())["1:2"]
    keys = ["3", "4", "off"]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.8))
    e = np.array(d["examples"])
    ax[0].plot([4.794, 4.806], [4.794, 4.806], color=GREY, lw=0.8)
    ax[0].plot(e[:, 0], e[:, 1], "o", ms=2.6, color=BLUE, alpha=0.6)
    ax[0].set(xlabel="log β₁₁, EFA off", ylabel="log β₁₁, 3 values kept", title="Same constants", xlim=(4.794, 4.806), ylim=(4.794, 4.806))
    ax[0].set_xticks([4.795, 4.8, 4.805])
    ax[0].set_yticks([4.795, 4.8, 4.805])
    x = np.arange(3)
    ax[1].bar(x - 0.27, [1e3 * d[k]["SD of the constants"][0] for k in keys], 0.25, color=GREY, label="real spread (SD)")
    ax[1].bar(x, [1e3 * d[k]["mean SE"][0] for k in keys], 0.25, color=BLUE, label="SE, experimental")
    ax[1].bar(x + 0.27, [1e3 * d[k]["mean SE from the reconstruction"][0] for k in keys], 0.25, color=ORANGE, label="SE, reconstructed")
    ax[1].set(xticks=x, xticklabels=keys, xlabel="Singular values kept", ylabel="10³ × log units", title="Same spread", ylim=(0, 3.3))
    ax[1].legend(fontsize=6.8, loc="upper left")
    ax[2].bar(x - 0.15, [100 * d[k]["coverage"][0] for k in keys], 0.28, color=BLUE)
    ax[2].bar(x + 0.15, [100 * d[k]["coverage from the reconstruction"][0] for k in keys], 0.28, color=ORANGE)
    ax[2].axhline(95, color=RED, lw=1.1, ls=":")
    ax[2].set(xticks=x, xticklabels=keys, xlabel="Singular values kept", ylabel="Coverage / %", title="Intervals of 95 %", ylim=(0, 105))
    return fig


@figure
def noncoop_minima():
    """RMS of the Non-cooperative model of T03 along its only constant (plain NumPy)."""
    c, D = cd("T03_nmr_musketeer_H1.xlsx")
    d = D[["NH", "ArH 1", "ArH 2"]].to_numpy(float)

    def rms(a):
        S = speciate(c, [[1, 0], [0, 1], [1, 1], [1, 2]], [0, 0, a, 2 * a - np.log10(4)])
        x = S[:, [0, 2, 3]] / c[:, :1]
        return float(np.sqrt(np.mean([lin(x, d[:, j])[1] ** 2 for j in range(3)])))

    x = np.linspace(2.2, 3.3, 181)
    y = np.array([rms(a) for a in x])
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ax.plot(x, 1e3 * y, color=BLUE)
    for tag, color, word in (("T17n", GREEN, "start 2.5"), ("T17m", RED, "start 3.0")):
        a = res(tag)[0]
        ax.plot(a, 1e3 * rms(a), "o", color=color, ms=7, mec="white", label=f"{word}")
    ax.set(xlabel="log K₁", ylabel="10³ × RMS / ppm", title="One constant, two minima", ylim=(0, 10))
    ax.legend(fontsize=8)
    return fig


@figure
def hand_fits():
    d = sol("hand")
    q = d["equilibrium"]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7))
    G = np.array([0.0, 1, 2, 4, 8])
    y = np.array([7.00, 7.39, 7.58, 7.77, 7.87])
    g = np.linspace(0, 8, 100)
    for r, c in zip(q["rows"], (ORANGE, BLUE, RED)):
        k = 10 ** (r["logK"] - 3)
        b = 1 + g + 1 / k
        ax[0].plot(g, r["d0"] + r["slope"] * (b - np.sqrt(b * b - 4 * g)) / 2, color=c, label=f"log K = {r['logK']}")
        ax[1].plot(r["logK"], 1e3 * r["RSS"], "o", color=c)
    ax[0].plot(G, y, "ko", ms=4)
    ax[0].set(xlabel="G total / mM", ylabel="δ / ppm", title="Three trial constants")
    ax[0].legend(fontsize=7)
    l = np.linspace(2.75, 3.25, 80)
    ax[1].plot(l, 1e3 * (q["RSS"] + q["curvature"] / 2 * (l - q["logK"]) ** 2), color=INK, lw=1)
    ax[1].axvline(q["logK"], color=GREY, ls="--", lw=0.9)
    ax[1].text(q["logK"] + 0.01, 4, f"{q['logK']:.3f}", fontsize=8)
    ax[1].set(xlabel="log K", ylabel="10³ × RSS / ppm²", title="Parabola through them")
    t, z, s = np.array([0.0, 1, 2, 4, 6]), np.array([1.00, 0.62, 0.36, 0.14, 0.04]), d["kinetics"]
    u = np.linspace(0, 6.3, 100)
    ax[2].plot(t, z, "ko", ms=4)
    ax[2].plot(u, s["a"] * np.exp(-s["k"] * u), color=BLUE, label=f"least squares: {s['k']:.3f}")
    ax[2].plot(u, s["log line"][1] * np.exp(-s["log line"][0] * u), color=ORANGE, ls="--", label=f"line of ln y: {s['log line'][0]:.3f}")
    ax[2].set(xlabel="Time / min", ylabel="y", title="First order, k / min⁻¹")
    ax[2].legend(fontsize=7)
    return fig


def draw(name):
    try:
        f = FIG[name]()
    except Exception as exc:
        raise RuntimeError(f"{name}: {exc!r}") from exc
    f.savefig(OUT / f"{name}.svg", metadata={"Date": None})
    if (M / "_build").exists():
        f.savefig(M / "_build" / f"{name}.png", dpi=110)
    spanish(f, name)
    plt.close(f)
    return name


def spanish(f, name):
    """The same figure with the words of figures_es.json, for the Spanish edition."""
    from matplotlib.text import Text

    words = json.loads((Path(__file__).parent / "figures_es.json").read_text(encoding="utf-8"))

    def tr(s):
        if "(as " in s:
            return s.replace("(as ", "(como ")
        if not re.search(r"[A-Za-z]{3,}", re.sub(r"\$[^$]*\$", "", s)):
            return s
        if s.startswith("coverage "):
            return s.replace("coverage", "cobertura")
        if s in words.values():      # a tick label, already done above
            return s
        if s not in words:
            raise SystemExit(f"{name}: figures_es.json has no Spanish for {s!r}")
        return words[s]

    for ax in f.axes:
        for axis in (ax.xaxis, ax.yaxis):
            at = axis.get_majorticklocs()
            labels = axis.get_major_formatter().format_ticks(at)
            if any(re.search(r"[A-Za-z]{2,}", x) and "$" not in x for x in labels):
                axis.set_ticks(at, labels=[tr(x) for x in labels])
    for t in f.findobj(Text):
        t.set_text(tr(t.get_text()))
    (OUT / "es").mkdir(exist_ok=True)
    f.savefig(OUT / "es" / f"{name}.svg", metadata={"Date": None})
    if (M / "_build").exists():
        f.savefig(M / "_build" / f"es-{name}.png", dpi=80)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        print(*pool.map(draw, sys.argv[1:] or FIG))
