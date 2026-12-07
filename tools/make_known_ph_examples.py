"""Synthetic pKa data at known pH, with known generating constants (UV-Vis and NMR).

    python tools/make_known_ph_examples.py [out_dir]

* ``uvvis_diprotic_pKa1_4.20_pKa2_8.10.csv`` - absorbance of a diprotic acid H₂L at 26
  wavelengths (250–500 nm) in 21 buffered samples, pH 2.0–11.0; one row per sample, one column
  per wavelength. Gaussian 0.002 AU noise.
* ``nmr_triprotic_pD_pKa1_2.90_pKa2_6.40_pKa3_9.80.xlsx`` - ¹H shifts of a triprotic H₃L at four
  resonances in D₂O (pD 1.5–12.5, 23 samples), the layout of the NMR module: a "Shifts" sheet
  (one column per resonance, ppm) and a "Conditions" sheet (pD and the ligand concentration).
  Gaussian 0.002 ppm noise. The constants are on the pD scale.

The species fractions come from the HM fit core (``distribution_fractions_from_pH``); the noise
uses fixed seeds, so the files are reproducible.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

UV_PKA = [4.20, 8.10]                 # pKa₁ (H₂L ⇌ HL⁻ + H⁺), pKa₂ (HL⁻ ⇌ L²⁻ + H⁺)
NMR_PKA = [2.90, 6.40, 9.80]          # pKa₁, pKa₂, pKa₃ of H₃L (pD scale)


def fractions(pH: np.ndarray, pka_steps: list[float]) -> np.ndarray:
    """Columns in deprotonation order (most protonated first)."""
    from hmfit_core.acid_base import distribution_fractions_from_pH, pka_to_log_beta

    core = list(reversed(pka_steps))                   # the core numbers its pKa from L upward
    f = distribution_fractions_from_pH(np.asarray(pH, float), pka_to_log_beta(core))
    return f[:, ::-1]                                  # core order is L, HL, H₂L...


def uvvis(out: Path) -> Path:
    rng = np.random.default_rng(20261206)
    pH = np.round(np.linspace(2.0, 11.0, 21), 2)
    wl = np.arange(250, 501, 10, dtype=float)

    def band(center, width, height):
        return height * np.exp(-0.5 * ((wl - center) / width) ** 2)

    pure = np.vstack([
        band(285, 22, 0.62) + band(360, 30, 0.08),      # H₂L
        band(318, 26, 0.71) + band(250, 18, 0.20),      # HL⁻
        band(402, 34, 0.84) + band(270, 20, 0.25),      # L²⁻
    ])
    A = fractions(pH, UV_PKA) @ pure + rng.normal(0.0, 0.002, (pH.size, wl.size))
    df = pd.DataFrame(np.round(A, 5), columns=[f"{w:g}" for w in wl])
    df.insert(0, "pH", pH)
    df.insert(0, "Sample", np.arange(1, pH.size + 1))
    path = out / f"uvvis_diprotic_pKa1_{UV_PKA[0]:.2f}_pKa2_{UV_PKA[1]:.2f}.csv"
    df.to_csv(path, index=False)
    return path


def nmr(out: Path) -> Path:
    rng = np.random.default_rng(20261207)
    pD = np.round(np.linspace(1.5, 12.5, 23), 2)
    # limiting shifts (ppm) of H₃L, H₂L⁻, HL²⁻, L³⁻ for each resonance
    limits = {
        "Ha": [4.12, 3.86, 3.80, 3.42],
        "Hb": [3.35, 3.28, 2.96, 2.71],
        "Hc": [7.62, 7.58, 7.21, 7.15],
        "CH3": [1.48, 1.40, 1.37, 1.21],
    }
    F = fractions(pD, NMR_PKA)
    shifts = {k: np.round(F @ np.asarray(v) + rng.normal(0.0, 0.002, pD.size), 4) for k, v in limits.items()}
    path = out / f"nmr_triprotic_pD_pKa1_{NMR_PKA[0]:.2f}_pKa2_{NMR_PKA[1]:.2f}_pKa3_{NMR_PKA[2]:.2f}.xlsx"
    with pd.ExcelWriter(path) as xw:
        pd.DataFrame(shifts).to_excel(xw, sheet_name="Shifts", index=False)
        pd.DataFrame({"pD": pD, "L_total_M": np.full(pD.size, 2.0e-3)}).to_excel(xw, sheet_name="Conditions", index=False)
    return path


def main(argv: list[str]) -> int:
    out = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parents[1] / "examples" / "acid_base"
    out.mkdir(parents=True, exist_ok=True)
    for p in (uvvis(out), nmr(out)):
        print(p)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main(sys.argv))
