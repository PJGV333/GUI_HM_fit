"""Static figures for the scientific consolidation (Phase 9).

Reads the analysis tables (<out>/tables/*.json, written by
validation.consolidation_analysis) and the raw C15 profiles, and writes PNG
figures.  Nothing is recomputed: the figures plot the stored results.

    python -m validation.consolidation_figures <consolidation out dir> --dest <figures dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # validated categorical slots 1-4, fixed order
NOISE_COLOR = {"low": SERIES[0], "moderate": SERIES[1]}
SEQ = "Blues"
CHI2_95 = 3.841458820694124

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def _load(p):
    return json.loads(Path(p).read_text())


def fig_c15_profiles(raw, dest):
    rows = [json.loads(line) for line in Path(raw).read_text().splitlines() if line.strip()]
    names = ["log β1", "log β2", "log β3"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for i, ax in enumerate(axes):
        for r in rows:
            p = r["profiles"][i]
            g, d = np.asarray(p["grid"], float), np.asarray(p["dchi2"], float)
            ok = np.isfinite(d)
            ax.plot(g[ok] - r["theta_true"][i], d[ok], color=NOISE_COLOR[r["task"]["noise"]], lw=0.6, alpha=0.35)
        ax.axhline(CHI2_95, color=INK, lw=1, ls="--")
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlabel(f"{names[i]} − true value")
        ax.set_ylim(0, 12)
    axes[0].set_ylabel("Δχ² (profile)")
    axes[0].text(0.02, CHI2_95 + 0.3, "χ²₁ 95 %", transform=axes[0].get_yaxis_transform(), color=INK, fontsize=8)
    for nz, c in NOISE_COLOR.items():
        axes[-1].plot([], [], color=c, lw=1.5, label=f"{nz} noise (n = {sum(r['task']['noise'] == nz for r in rows)})")
    axes[-1].legend(loc="upper right")
    fig.suptitle("C15 original design: profile likelihoods, one line per data set; a profile that stays "
                 "below the dashed line is open", fontsize=9, color=INK)
    fig.savefig(dest / "c15_profiles.png")
    plt.close(fig)


def fig_c15_design(table, dest):
    cells = _load(table)["cells"]
    spacings = sorted({c["spacing"] for c in cells})
    noises = [n for n in ("low", "moderate") if any(c["noise"] == n for c in cells)]
    ns = sorted({c["n"] for c in cells})
    eqs = sorted({c["equiv"] for c in cells})
    for metric, label in (("single_recovered", "truth within 3 SE_pred, one start"),
                          ("profiles_closed", "profiles closed on both sides")):
        fig, axes = plt.subplots(len(noises), len(spacings), figsize=(3.9 * len(spacings), 2.8 * len(noises)),
                                 squeeze=False)
        for i, nz in enumerate(noises):
            for j, sp in enumerate(spacings):
                ax = axes[i][j]
                m = np.full((len(ns), len(eqs)), np.nan)
                for c in cells:
                    if c["noise"] == nz and c["spacing"] == sp and c.get(metric) is not None:
                        m[ns.index(c["n"]), eqs.index(c["equiv"])] = c[metric]
                im = ax.imshow(m, cmap=SEQ, vmin=0, vmax=1, origin="lower", aspect="auto")
                for a in range(len(ns)):
                    for b in range(len(eqs)):
                        if np.isfinite(m[a, b]):
                            ax.text(b, a, f"{m[a, b]:.2f}", ha="center", va="center", fontsize=7,
                                    color="white" if m[a, b] > 0.6 else INK)
                ax.set_xticks(range(len(eqs)), [f"{e:g}" for e in eqs])
                ax.set_yticks(range(len(ns)), [str(n) for n in ns])
                ax.grid(False)
                ax.set_title(f"{sp} spacing, {nz} noise", fontsize=8, color=INK)
                if i == len(noises) - 1:
                    ax.set_xlabel("guest equivalents (last point)")
                if j == 0:
                    ax.set_ylabel("titration points")
        fig.colorbar(im, ax=axes, shrink=0.8, label=f"fraction of data sets: {label}")
        fig.suptitle(f"C15 design campaign: {label}", fontsize=9, color=INK)
        fig.savefig(dest / f"c15_design_{metric}.png")
        plt.close(fig)


def fig_c20(table, dest):
    t = _load(table)["noises"]
    noises = list(t)
    methods = list(t[noises[0]]["methods"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.45 * len(methods) + 1.2), sharey=True)
    y = np.arange(len(methods))
    for k, nz in enumerate(noises):
        off = (k - (len(noises) - 1) / 2) * 0.22
        for ax, key, ref in ((axes[0], "se_over_sd", 1.0), (axes[1], "coverage95", 0.95)):
            vals = [t[nz]["methods"][m].get(key) for m in methods]
            for p in range(2):
                xs = [v[p] if v else np.nan for v in vals]
                ax.scatter(xs, y + off + (p - 0.5) * 0.08, s=18, color=NOISE_COLOR.get(nz, SERIES[k]),
                           marker="o" if p == 0 else "s", edgecolor="white", linewidth=0.8,
                           label=f"{nz} noise, θ{p + 1}" if key == "se_over_sd" else None)
            ax.axvline(ref, color=INK, lw=1, ls="--")
    axes[0].set_yticks(y, methods)
    axes[0].invert_yaxis()
    axes[0].set_xscale("log")  # the unfloored IRLS SE diverges in a few data sets (a -> 0)
    axes[0].set_xlabel("mean reported SE / empirical SD (log scale)")
    axes[1].set_xlabel("empirical coverage of the nominal 95 % interval")
    axes[0].legend(loc="lower right", fontsize=7)
    fig.suptitle("C20 heteroscedastic noise: calibration of the reported uncertainty", fontsize=9, color=INK)
    fig.savefig(dest / "c20_uncertainty.png")
    plt.close(fig)


def fig_threshold(table, dest, name):
    t = _load(table)
    block = t.get("amended") or t.get("original")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for k, (variant, v) in enumerate(block["variants"].items()):
        taus = sorted(v["table"], key=float)
        fp = [v["table"][s]["rates"]["pooled"]["fp"] / max(v["table"][s]["rates"]["pooled"]["nc"], 1) for s in taus]
        fn = [v["table"][s]["rates"]["pooled"]["fn"] / max(v["table"][s]["rates"]["pooled"]["cv"], 1) for s in taus]
        x = [float(s) for s in taus]
        axes[0].plot(x, fp, color=SERIES[k], lw=2, marker="o", ms=4, label=variant)
        axes[1].plot(x, fn, color=SERIES[k], lw=2, marker="o", ms=4, label=variant)
    for ax, lab in zip(axes, ("false-positive rate (not converged, passes)", "false-negative rate (converged, fails)")):
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_ylim(bottom=0)
        ax.axvline(1e-3, color=INK, lw=1, ls="--")
        ax.set_xlabel("GN Δχ² tolerance τ")
        ax.set_ylabel(lab)
    axes[0].legend()
    fig.suptitle(f"First-order test calibration ({name}, amended labels); dashed: adopted τ = 1e-3",
                 fontsize=9, color=INK)
    fig.savefig(dest / f"threshold_{name}.png")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="a consolidation output directory (with tables/ and raw/)")
    ap.add_argument("--dest", required=True)
    ap.add_argument("--suffix", default="", help="appended to the figure names (e.g. _independent)")
    a = ap.parse_args(argv)
    out, dest = Path(a.out), Path(a.dest)
    tmp = dest / ("_tmp" + a.suffix)
    tmp.mkdir(parents=True, exist_ok=True)
    tab, raw = out / "tables", out / "raw"
    jobs = [
        (raw / "c15profiles.jsonl", lambda: fig_c15_profiles(raw / "c15profiles.jsonl", tmp)),
        (tab / "c15design.json", lambda: fig_c15_design(tab / "c15design.json", tmp)),
        (tab / "c20.json", lambda: fig_c20(tab / "c20.json", tmp)),
        (tab / "optcal.json", lambda: fig_threshold(tab / "optcal.json", tmp, "calibration")),
        (tab / "optconf.json", lambda: fig_threshold(tab / "optconf.json", tmp, "confirmation")),
    ]
    for need, job in jobs:
        if need.exists():
            job()
    for f in tmp.iterdir():
        f.rename(dest / f"{f.stem}{a.suffix}{f.suffix}")
    tmp.rmdir()
    print("\n".join(sorted(str(p) for p in dest.glob("*.png"))))


if __name__ == "__main__":
    main()
