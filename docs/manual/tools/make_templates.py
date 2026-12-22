#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Editable templates, one per module: the layout HM Fit reads, with invented round numbers.

    python docs/manual/tools/make_templates.py
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data/templates"
OUT.mkdir(parents=True, exist_ok=True)


def book(name, **sheets):
    with pd.ExcelWriter(OUT / name) as xl:
        for s, df in sheets.items():
            df.to_excel(xl, sheet_name=s, index=False)


H, G = [1e-3] * 6, [0, 2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3]
note = lambda *t: pd.DataFrame({"Read me: this sheet is not used by HM Fit": t})
book("template_spectroscopy.xlsx", Concentrations=pd.DataFrame({"H": H, "G": G}),
     Spectra=pd.DataFrame({"nm": [300, 310, 320, 330], **{f"S{i + 1}": [round(.40 - .03 * i, 3), round(.55 - .02 * i, 3), round(.30 + .03 * i, 3), round(.10 + .05 * i, 3)] for i in range(6)}}),
     Notes=note("Concentrations: totals in mol/L, one row per sample, dilution already included", "Spectra: wavelength in the first column, one column per sample, same order as the rows of Concentrations", "The numbers are invented; replace them"))
book("template_nmr.xlsx", Concentrations=pd.DataFrame({"H": H, "G": G}),
     Shifts=pd.DataFrame({"NH": [8.12, 8.31, 8.47, 8.70, 8.92, 9.05], "ArH": [7.45, 7.42, 7.40, 7.36, 7.33, 7.31]}),
     Notes=note("Concentrations: totals in mol/L, one row per sample", "Shifts: ppm, one row per sample and one column per signal; an empty cell is a missing value", "The numbers are invented; replace them"))
pd.DataFrame({"volume_mL": [0, .5, 1, 1.5, 2, 2.5, 3], "pH": [3.4, 4.2, 4.6, 4.9, 5.3, 7.9, 11.2]}).to_csv(OUT / "template_potentiometry.csv", index=False)
pd.DataFrame({"pH": [3, 4, 5, 6, 7, 8], "400": [.02, .03, .10, .45, .78, .84], "450": [.31, .30, .27, .16, .05, .03]}).to_csv(OUT / "template_ph_spectra.csv", index=False)
pd.DataFrame({"pH": [3, 4, 5, 6, 7, 8], "H2": [8.10, 8.09, 8.03, 7.80, 7.58, 7.55]}).to_csv(OUT / "template_ph_nmr.csv", index=False)
pd.DataFrame({"time_s": [0, 10, 20, 40, 80, 160], "A_mM": [1.0, .82, .67, .45, .20, .04], "B_mM": [0, .18, .33, .55, .80, .96]}).to_csv(OUT / "template_kinetics.csv", index=False)
print(*sorted(p.name for p in OUT.iterdir()))
