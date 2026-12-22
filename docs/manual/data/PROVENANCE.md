# Origin and licences of the tutorial data

| File | Origin | Licence | Changes |
|---|---|---|---|
| `T01_uvvis_musketeer.xlsx` | Musketeer example, UV-Vis titration (Fig. 1e of the article) | MIT (repository); article CC BY 3.0 | rearranged into sheets C and D |
| `T03_nmr_musketeer_H1.xlsx` | Musketeer example, ¹H NMR (Fig. 3b and 3c) | same | rearranged |
| `T04_nmr_musketeer_P31.xlsx` | Musketeer example, ³¹P NMR (Fig. 4b) | same | rearranged |
| `F01_fluorescence.xlsx` | HGtitrManifree example: meloxicam and albumin, fluorescence | GPL-3.0 | rearranged; signals in the units of the source |
| `T09_germanic_acid.csv` | Potentiometric titration of germanic acid: M. Biver, *Potentiometric data for determination of Ge(IV) complexes with low molecular weight organic O/N-donor ligands*, Zenodo, doi 10.5281/zenodo.8150769 | CC BY 4.0 | one titration, columns renamed |
| `T10_soil_S03.csv` | Degradation of 2,4-D in soil, example data of the R package mkin | GPL | mean of the replicates at each time |
| `T12_anhydride_nmr.csv` | Hydrolysis of an anhydride followed by NMR: R. Baral, J. Gunn, S. Hartley, *Pyridine catalysis of anhydride hydrolysis within carbodiimide-driven reaction networks*, Zenodo 2025, doi 10.5281/zenodo.16922296 | CC BY 4.0 | one experiment, columns renamed |
| `T13_focus_D_parent.csv`, `T13_focus_D_m1.csv` | FOCUS kinetics data set D, as printed in the documentation of mkin | GPL | one file per compound; mean of the replicates |
| `T02`, `T05`, `T06`, `T07`, `T11`, `T22_pka_dilution.csv`, `T24_dimer.xlsx` | **simulated** by `tools/make_data.py`, with an independent solver and fixed seeds | GPL-3.0-or-later | — |
| `T08_pka_diprotic.csv` | **simulated**, copy of the file in `examples/acid_base/` | GPL-3.0-or-later | — |

The Musketeer article is Soloviev and Hunter, *Chem. Sci.* 2024, **15**, 15299–15310, doi 10.1039/d4sc03354j.

The files in `templates/` contain invented numbers that only show the layout.

Data from theses and from articles that do not allow redistribution are not included. The manual
mentions them only by reference (tutorial 23).

The files of `results/` are written by HM Fit from the data above. `solutions.json` holds the calculations of the
exercises and of the figures that HM Fit does not draw; `tools/solutions.py` writes it.

The files named `T…_result.xlsx` contain the data of their tutorial, under the same licence.

## Licences of the third parties

Checked at each source on 22 December 2026.

- **CC BY 4.0**: <https://creativecommons.org/licenses/by/4.0/>. **CC BY 3.0**: <https://creativecommons.org/licenses/by/3.0/>.
- **GPL**: the text is in the file `LICENSE` of HM Fit. HGtitrManifree: <https://github.com/mirzahosseini-arash-semmelweis/HGtitrManifree>. mkin, by Johannes Ranke and contributors: <https://pkgdown.jrwb.de/mkin/>.
- **Musketeer**, <https://github.com/daniilS/Musketeer>, MIT licence:

> MIT License. Copyright (c) 2021 Daniil Soloviev
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
