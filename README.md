# HM Fit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25546676.svg)](https://doi.org/10.5281/zenodo.25546676)

**English** · [Español](README.es.md)

Free desktop software for the global fitting of chemical equilibria and reaction kinetics.

HM Fit compares a chemical model with experimental data and determines its constants: formation constants, p*K*<sub>a</sub> values and rate constants. It has a graphical interface; no programming is needed.

> **Beta version.** The current version is **0.3.0-beta.1**. It is published so that researchers can test it with their own data. Results and files may still change before 0.3.0. The last stable version is [0.2.0](https://github.com/PJGV333/GUI_HM_fit/releases/tag/v0.2.0), whose [errors have known defects](https://github.com/PJGV333/GUI_HM_fit/releases/tag/v0.3.0-beta.1) corrected here.

![HM Fit after the global fit of three proton signals of an NMR titration](docs/images/window.png)

*NMR titration of tutorial 4, with real data. The program warns that the two constants are strongly correlated.*

## Download

| System | File |
|---|---|
| Windows 10 or later, installer | [HMFit-0.3.0-beta.1-windows-x64-setup.exe](https://github.com/PJGV333/GUI_HM_fit/releases/download/v0.3.0-beta.1/HMFit-0.3.0-beta.1-windows-x64-setup.exe) |
| Windows 10 or later, portable | [HMFit-0.3.0-beta.1-windows-x64-portable.exe](https://github.com/PJGV333/GUI_HM_fit/releases/download/v0.3.0-beta.1/HMFit-0.3.0-beta.1-windows-x64-portable.exe) |
| Linux x86_64, AppImage | [HMFit-0.3.0-beta.1-linux-x86_64.AppImage](https://github.com/PJGV333/GUI_HM_fit/releases/download/v0.3.0-beta.1/HMFit-0.3.0-beta.1-linux-x86_64.AppImage) |
| Linux x86_64, Flatpak | [HMFit-0.3.0-beta.1-linux-x86_64.flatpak](https://github.com/PJGV333/GUI_HM_fit/releases/download/v0.3.0-beta.1/HMFit-0.3.0-beta.1-linux-x86_64.flatpak) |

- **Windows:** run the installer, or the portable program without installing. The files are not digitally signed, so Windows may say that the publisher is unknown. Compare their SHA-256 with [SHA256SUMS.txt](https://github.com/PJGV333/GUI_HM_fit/releases/download/v0.3.0-beta.1/SHA256SUMS.txt) before opening them: `Get-FileHash .\<file> -Algorithm SHA256`.
- **AppImage:** `chmod +x HMFit-*.AppImage`, then open it.
- **Flatpak:** `flatpak install --user ./HMFit-0.3.0-beta.1-linux-x86_64.flatpak`.

macOS has not been tested. To run from the source code, see [below](#from-the-source-code).

## Manuals

| | English | Español |
|---|---|---|
| Web | [Read](https://pjgv333.github.io/GUI_HM_fit/0.3.0-beta.1/index.html) | [Leer](https://pjgv333.github.io/GUI_HM_fit/0.3.0-beta.1/es/index.html) |
| PDF | [Download](https://github.com/PJGV333/GUI_HM_fit/releases/download/v0.3.0-beta.1/HMFit_Manual_EN_0.3.0-beta.1.pdf) | [Descargar](https://github.com/PJGV333/GUI_HM_fit/releases/download/v0.3.0-beta.1/HMFit_Manual_ES_0.3.0-beta.1.pdf) |

The illustrated manual covers the chemistry, each module, the numerical methods, statistics, the interpretation of results, and solved exercises. The program includes both editions: *Help → User Manual*, or F1, without a network. All the versions are at [pjgv333.github.io/GUI_HM_fit](https://pjgv333.github.io/GUI_HM_fit/).

**Start here:** the [quick start](https://pjgv333.github.io/GUI_HM_fit/0.3.0-beta.1/quick-start.html) makes a first fit with real data. Then choose among the [24 tutorials](https://pjgv333.github.io/GUI_HM_fit/0.3.0-beta.1/tutorials/index.html); their data are in [HMFit_Tutorials_0.3.0-beta.1.zip](https://github.com/PJGV333/GUI_HM_fit/releases/download/v0.3.0-beta.1/HMFit_Tutorials_0.3.0-beta.1.zip).

## Modules

| Module | Data | Determines |
|---|---|---|
| **Spectroscopy** | UV-Vis, fluorescence or CD titrations, at one or many wavelengths | formation constants and the spectrum of each species |
| **NMR** | chemical shifts in fast exchange | formation constants and limiting shifts |
| **Acid–Base and Potentiometry** | pH or potential against volume; spectra or shifts at known pH | p*K*<sub>a</sub> values, protonation constants, species distribution |
| **Kinetics** | concentrations or signals against time | rate constants of a mechanism made of elementary steps |

| Spectroscopy (simulated data) | Acid–Base (simulated data) |
|---|---|
| ![Fit of the spectra of a titration with two complexes](docs/manual/images/gui/T02_result.png) | ![Fit of the absorbance against pH, with two pKa values](docs/manual/images/gui/T08_result.png) |
| **Potentiometry (real data)** | **Kinetics (real data)** |
| ![Potentiometric titration of germanic acid](docs/manual/images/gui/T09_result.png) | ![Degradation of a compound and formation of its product](docs/manual/images/gui/T13_result.png) |

## What it does

- **Global fitting** of all the wavelengths, signals or runs with the same constants.
- **Models** written as a stoichiometric matrix or as chemical equations: 1:1, 1:2, 2:1, dimers, several complexes, competition between guests, and mechanisms with reversible, parallel and consecutive steps. Species that give no signal can be declared silent.
- **Reproducible reports.** One XLSX workbook keeps the results, the data, the settings and the random seeds. HM Fit opens it again and repeats the calculation, also without the original data file.
- **Diagnostics in words**: convergence, mass balance, identifiability, conditioning, residuals and other minima, each one *Passed*, *Warning*, *Failed* or *Not assessed*.

### Numerical methods

- Linear responses (spectra, limiting shifts) are eliminated by variable projection; the constants are refined by bounded trust-region least squares (TRF) with analytic derivatives where they are implemented. Derivative-free and global optimizers are also available.
- Equilibria are solved by Newton–Raphson, and rate equations by the integrators of SciPy.
- Local refinement, multi-start from several initial values, global search and profile search.

### Uncertainty

- Standard errors and confidence intervals from the covariance matrix, propagated to the derived constants; correlation matrix.
- Bootstrap: linearized, one-step and with a full refit, by titration point or by data element. The program states how many points really support each constant, and warns when the interval is too short.
- When the data do not locate a constant, no error is given, and the reason is stated.

A 95 % interval contains the true value 95 % of the times only if the model and the assumptions about the noise hold. The manual shows [which error to report](https://pjgv333.github.io/GUI_HM_fit/0.3.0-beta.1/10-statistics.html#which-error-should-i-report) and measured cases in which the intervals fail.

## Limitations

- Ideal solutions: the constants are conditional on the medium, temperature and ionic strength of the experiment. No activity coefficients.
- NMR in fast exchange only. In Acid–Base one compound is refined at a time, without metal–ligand complexes at unknown pH. Kinetics follows mass action in closed, mixed systems.
- Errors shared by consecutive samples, or a wrong stock solution, are not seen by any error calculated from one titration. Repeat the experiment.
- HM Fit is research software, not certified software.

The [full list](https://pjgv333.github.io/GUI_HM_fit/0.3.0-beta.1/11-interpretation.html#limitations-of-the-program) is in the manual.

## Report a problem, or help

- **Problems and questions:** [open an issue](https://github.com/PJGV333/GUI_HM_fit/issues/new/choose), in English or Spanish. A results workbook helps most. Issues are public: do not attach private data.
- **Test the beta with your own data**, and tell us where the result differs from the one you trust.
- **Changes to the code or the manual:** see [CONTRIBUTING.md](CONTRIBUTING.md).

## From the source code

Python 3.11 to 3.14:

```bash
git clone https://github.com/PJGV333/GUI_HM_fit.git
cd GUI_HM_fit
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements_qt.txt -c constraints.txt
python -m hmfit_gui_qt
```

`python examples/run_examples.py` makes five short fits and compares them with the known answers.

`hmfit_core` has the calculation, `hmfit/kinetics` the kinetics, `hmfit_gui_qt` the interface and `docs/manual` the sources of both manuals. See [the architecture](docs/ARCHITECTURE.md), [how the packages are made](build_all.md), [the changes](CHANGELOG.md) and [the scientific roadmap](docs/SCIENTIFIC_ROADMAP.md).

## Cite

> P. J. Gomez Vega, J. O. Juárez Sánchez, A. K. Montaño Preciado, F. Medrano Valenzuela, D. O. Corona Martínez, K. Ochoa Lara (2026). *HM Fit — Global Analysis of Chemical Equilibria and Reaction Kinetics* (version 0.3.0-beta.1). Zenodo. https://doi.org/10.5281/zenodo.25546677

For reproducibility, cite the DOI of the version you used. To refer to the project as a whole, use the [all-versions DOI](https://doi.org/10.5281/zenodo.25546676). GitHub's *Cite this repository* provides APA and BibTeX citations from [CITATION.cff](CITATION.cff).

## Authors

Pedro Jancarlo Gomez Vega\*, José Octavio Juárez Sánchez, Alondra Karolina Montaño Preciado, Felipe Medrano Valenzuela, David Octavio Corona Martínez and Karen Ochoa Lara\*

Grupo de Química Supramolecular, Universidad de Sonora. \* Corresponding authors

## License

[GPL-3.0-or-later](LICENSE). The packages contain [components of third parties](THIRD_PARTY_LICENSES.md), and the tutorials contain [data of third parties](docs/manual/data/PROVENANCE.md), each under its own licence.
