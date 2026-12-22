# Origin of the tutorial data

| File | Origin | Licence | Changes |
|---|---|---|---|
| `T01_uvvis_musketeer.xlsx` | Musketeer example, UV-Vis titration (Fig. 1e of the article) | MIT (repository); article CC BY 3.0 | rearranged into sheets C and D |
| `T03_nmr_musketeer_H1.xlsx` | Musketeer example, ¹H NMR (Fig. 3b and 3c) | same | rearranged |
| `T04_nmr_musketeer_P31.xlsx` | Musketeer example, ³¹P NMR (Fig. 4b) | same | rearranged |
| `F01_fluorescence.xlsx` | HGtitrManifree example: meloxicam and albumin, fluorescence | GPL-3.0 | rearranged; signals in the units of the source |
| `T09_germanic_acid.csv` | Potentiometric titration of germanic acid, data set deposited in Zenodo by Biver and co-workers | CC BY 4.0 | one titration, columns renamed |
| `T10_soil_S03.csv` | Degradation of 2,4-D in soil, example data of the R package mkin | GPL | mean of the replicates at each time |
| `T12_anhydride_nmr.csv` | Zenodo 16922296, hydrolysis of an anhydride followed by NMR | CC BY 4.0 | one experiment, columns renamed |
| `T13_focus_D_parent.csv`, `T13_focus_D_m1.csv` | FOCUS kinetics data set D, as printed in the documentation of mkin | GPL | one file per compound; mean of the replicates |
| `T02`, `T05`, `T06`, `T07`, `T11`, `T22_pka_dilution.csv`, `T24_dimer.xlsx` | **simulated** by `tools/make_data.py`, with an independent solver and fixed seeds | GPL-3.0-or-later | — |
| `T08_pka_diprotic.csv` | **simulated**, copy of the file in `examples/acid_base/` | GPL-3.0-or-later | — |

The Musketeer article is Soloviev and Hunter, *Chem. Sci.* 2024, **15**, 15299–15310, doi 10.1039/d4sc03354j.

The files in `templates/` contain invented numbers that only show the layout.

Data from theses and from articles that do not allow redistribution are not included. The manual
mentions them only by reference (tutorial 23).

The files of `results/` are written by HM Fit from the data above. `solutions.json` holds the calculations of the
exercises and of the figures that HM Fit does not draw; `tools/solutions.py` writes it.
