# Part I · Introduction and first steps

## What HM Fit is

HM Fit is a desktop program that compares a chemical model with measured data and finds the constants of the model that describe the data best. You state the chemistry: which species exist and how they form. The program solves the equilibria or the rate equations, calculates the signal, and adjusts the constants.

| Module | Data | What it determines |
|---|---|---|
| Spectroscopy | UV-Vis, fluorescence or CD titrations at many wavelengths | formation constants, spectrum of each species |
| NMR | chemical shifts in fast exchange | formation constants, limiting shifts |
| Acid–base · pKa & speciation | potentiometric titrations; spectra or shifts at known pH | pKa values, species distribution |
| Kinetics | any signal against time | rate constants |

It is free software under the GPL-3.0-or-later licence.

## Problems it solves

- The constant of a 1:1 complex, from any of the techniques above.
- Models with several complexes, such as HG and HG₂, or H₂G, or a dimer H₂.
- Competition between two guests for one host.
- One or several pKa values, by potentiometry or from spectra or shifts at measured pH.
- Mechanisms made of elementary steps, with several runs sharing the same constants.
- The question *can these data determine this constant at all?* The program says so when they cannot.

## What it does not do

- It does not choose the model. It can show that a model fails; it cannot prove that a model is true.
- It does not compute activity coefficients. The constants are those of the medium of the experiment.
- It does not treat intermediate exchange in NMR, nor diffusion, nor open systems in kinetics.
- It does not correct a wrong concentration. A wrong stock gives a wrong constant with a good fit.

The full list is in [Limitations](11-interpretation.md#limitations-of-the-program).

## Installation

### Requirements

A 64-bit computer with Windows 10 or later, or a recent Linux desktop, and about 1 GB of free disk space. From source you also need Python 3.11 to 3.14. macOS has not been tested.

### Windows

Two files are offered with each release:

- the **installer** (`.exe`), which adds a Start-menu entry and can be removed from *Installed apps*;
- the **portable** program, one file that runs without installation. It starts more slowly, because it unpacks itself each time.

Windows may warn that the publisher is unknown, because the files are not signed. Compare the SHA-256 of the file with the one published next to it:

```powershell
Get-FileHash .\HMFit-Setup.exe -Algorithm SHA256
```

Use the real name of the file you downloaded.

### Linux

- **AppImage**: make the file executable (`chmod +x HMFit*.AppImage`) and run it.
- **Flatpak**: `flatpak install --user ./HMFit.flatpak`, then start it from the menu.

To compare the SHA-256, put `SHA256SUMS.txt` in the same folder and run `sha256sum -c --ignore-missing SHA256SUMS.txt`.

The Flatpak runs in a sandbox. It can read and write your home folder, because projects find their data files by path, and it uses the network only to ask for a newer version. It cannot run other programs of your computer, so it does not update itself: *Check for updates…* opens the download page. For files outside the home folder, give access to that folder only: `flatpak override --user --filesystem=/path/to/folder org.hmfit.HMFit`.

### From source

```bash
git clone https://github.com/PJGV333/GUI_HM_fit.git
cd GUI_HM_fit
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements_qt.txt -c constraints.txt
python -m hmfit_gui_qt
```

`constraints.txt` pins the versions with which the tests pass. To check the installation run `python examples/run_examples.py`: it makes five short fits and compares them with the true values.

### Working offline

Fitting, opening, saving and this manual need no network. HM Fit makes one kind of connection: it asks the public GitHub page whether a newer version exists. No data and no results are sent.

### This manual on the web

The manual of every published version, from 0.3.0-beta.1 on, is also at <https://pjgv333.github.io/GUI_HM_fit/>, in English and Spanish, with the PDF files. Each version keeps its address. The copy that opens from the *Help* menu is always the one of your version.

### Citing HM Fit

In *Help → Current version*, open *About HM Fit* to check the version you used. Cite the DOI for that version so readers can repeat your analysis. For 0.3.0-beta.1, use <https://doi.org/10.5281/zenodo.25546677>. For the project as a whole, use <https://doi.org/10.5281/zenodo.25546676>. GitHub's *Cite this repository* reads `CITATION.cff` and offers APA and BibTeX formats.

## The window

```{figure} images/gui/ui_empty.png
:name: fig-window
:alt: Main window with five numbered areas

The window with the Spectroscopy tab open. (1) The four modules. (2) *DATA / INPUT*: file, sheets, signals and their treatment. (3) *Model*, *Optimization*, *Plots* and *Errors*. (4) *Process Data*, which runs the fit. (5) *Results*, *Diagnostics* and *Console*.
```

The order of work is the same in the four modules:

1. load the data;
2. state the model;
3. give starting values;
4. *Process Data*;
5. look at the plot, the residuals and *Diagnostics*;
6. save.

A button that is grey says why when the pointer rests on it.

## Your first calculation

Follow the [Quick start](quick-start.md). It uses real data, and the expected result is written there.

## Save, recover, reproduce

| You want to | Use | Result |
|---|---|---|
| keep the result | *Save results* | one `.xlsx` with report, data and settings |
| keep only the settings | *Export Config* (*Save project* in Acid–base) | a `.json` file |
| go back to a calculation | *Import Config* (*Open project* in Acid–base) | the settings, and the stored results if the file is a workbook |
| repeat it | *Process Data* after opening | the same calculation from the same starting values |

Nothing is recalculated when a file is opened. The program shows *Stored results* until you press *Process Data*. [Part XII](12-reports.md) explains the workbook, and [tutorial 16](tutorials/t16.md) repeats a calculation without the original data file.
