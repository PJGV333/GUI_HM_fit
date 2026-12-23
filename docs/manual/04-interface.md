# Part IV · The interface, control by control

This part describes the controls shared by several modules and those of Spectroscopy and NMR. The controls that exist only in Acid–base or Kinetics are at the end. The numbers in the pictures match the numbers in the tables. Names are written as on screen.

## Menus

```{figure} images/gui/ui_help_menu.png
:name: fig-help-menu
:alt: Help menu
:width: 45%

The *Help* menu opens the manual offline. In the original 0.3.0-beta.1 packages shown here, *Current version* is grey. In builds with citation support, select it to see the DOIs.
```

| Entry | What it does |
|---|---|
| View → Theme | *Follow system*, *Light* or *Dark*. Exported plots keep a white background |
| Help → User Manual, Quick Start, Tutorials, Scientific Reference, Troubleshooting | open the page in the default browser |
| Help → User Manual (PDF) | opens the same manual as one file |
| Help → Help on this module (F1) | opens the chapter of the tab on screen |
| Help → Check for updates… | asks the public GitHub page for a newer version. In the Flatpak it opens the download page; the other packages download the file and ask before replacing anything |
| Help → Update channel… | *Stable*: final versions only. *Beta*: test versions too. A test version starts in *Beta*, and is offered the final version when it exists |
| Help → Current version | opens *About HM Fit* with the version and citation links |

## Data: Spectroscopy

```{figure} images/gui/ui_spec_data.png
:name: fig-spec-data
:alt: DATA / INPUT panel of Spectroscopy with ten numbered controls
:width: 62%

*DATA / INPUT* in Spectroscopy.
```

| No. | Control | Default | Use |
|---|---|---|---|
| 1 | Choose File… | — | opens the `.xlsx` with spectra and concentrations |
| 2 | Determine pKa with these data | — | sends the same file to the Acid–base module, for spectra at known pH |
| 3 | Spectra Sheet Name | empty | wavelengths in the first column, one column per sample |
| 4 | Concentration Sheet Name | empty | total concentrations. Tick below, in *Column names*, the columns that are components |
| 5 | Channels | All | *All* uses every wavelength. *Custom* enables the box beside it |
| 6 | Channel list | All | ranges and values, for example `250-400, 485, 510-520`; then *Apply* |
| 7 | EFA | off | replaces the data by its reconstruction with the number of singular values written beside it. Needs 10 channels. It removes noise *and* any small real signal, and it does not make the constants more precise: [Part V](05-spectroscopy.md#efa). Not recommended for constants to be published |
| 8 | Baseline | Off | *Range* subtracts from each spectrum its mean between *Start* and *End* (nm); choose a region where nothing absorbs. *Auto* uses the fraction *q* of wavelengths that change least |
| 9 | Weighting | none | *std* or *max* give more weight to the channels that change more or are larger. *Power* is the exponent, *Normalize* scales the largest weight to 1. They are not estimates of the noise |
| 10 | ε solver | Unconstrained (OLS/WLS) | how the molar responses are found. *Soft penalty* (*mu*), *Soft bound* (*delta_rel*) and *NNLS (hard)* discourage or forbid negative values, and **change the constants**. See [Part V](05-spectroscopy.md#constraints-on-the-responses) |

*alpha_smooth* penalizes the curvature of the resolved spectra. The default is 0: no smoothing.

*When to select wavelengths.* Leave out regions where the detector is saturated (absorbance above 2–3), where the solvent absorbs, or where there is only noise. Do not select the channels that fit best: that hides the failure of a model.

## Data: NMR

```{figure} images/gui/ui_nmr_data.png
:name: fig-nmr-data
:alt: DATA / INPUT panel of NMR
:width: 55%

*DATA / INPUT* in NMR.
```

| No. | Control | Default | Use |
|---|---|---|---|
| 1 | Choose File… | — | opens the `.xlsx` |
| 2 | Concentration Sheet Name | empty | totals in M, one row per sample |
| 3 | Chemical Shift Sheet Name | empty | ppm, one row per sample |
| — | Chemical Shifts (Signals) & Parent Assignment | unassigned | tick a signal and choose the component that carries the nucleus. The fit does not start while a ticked signal has none |
| 4 | Select all, Select none, Assign all to… | — | act on every signal |
| 5 | Weights | Unit | *Unit*: all signals count the same. *Per signal (IRLS)*: each signal is weighted by the inverse of its own residual spread, in at most 5 cycles |

## Model

```{figure} images/gui/ui_model_matrix.png
:name: fig-model-matrix
:alt: Model tab with the stoichiometric matrix
:width: 62%

The *Model* tab with the matrix of HG + HG₂. The row `sp2` is selected: free G does not absorb.
```

| No. | Control | Use |
|---|---|---|
| 1 | Stoichiometric matrix | write the model as numbers |
| 2 | Equation editor | write it as reactions |
| 3 | Number of Components | independent substances. It must equal the number of ticked concentration columns |
| 4 | Number of additional species | complexes only, without the free components |
| 5 | Define Model Dimensions | creates the matrix. The free components are filled in |
| 6 | Expand | opens the matrix in a larger window |
| 7 | the matrix | rows `sp1…` are species, columns `C1…` are components in the order of the concentration columns |

**Silent species.** In Spectroscopy, click a row to mark it as non-absorbent: it takes part in the equilibria but gives no signal. Click again to unmark it. Mark a species only when you know that it does not absorb at the wavelengths used.

```{figure} images/gui/ui_matrix_editor.png
:name: fig-matrix-editor
:alt: Expanded matrix editor
:width: 70%

The expanded matrix editor. *Cancel* leaves the model as it was.
```

### Equation editor

```{figure} images/gui/ui_equation_editor.png
:name: fig-equation-editor
:alt: Expanded equation editor with the example of the syntax
:width: 75%

The equation editor, empty. The grey text is an example of the syntax.
```

One equilibrium per line. After a semicolon you may write the starting value of log β:

```text
H + G <=> HG ; 4.5
H + 2 G <=> HG2 ; logB=8.5
```

HM Fit reads the components from the equations and matches them with the concentration columns. If the names differ, *Component assignment* asks which is which. Check the matrix after writing equations: switch to *Stoichiometric matrix* and read it.

## Optimization

```{figure} images/gui/ui_optimization.png
:name: fig-optimization
:alt: Optimization tab with eight numbered controls
:width: 55%

The *Optimization* tab, with *Advanced options* open.
```

| No. | Control | Default | Allowed values and use |
|---|---|---|---|
| 1 | Model settings | Free | decides **what K1, K2… mean**. *Free*: one log β per complex. *Step by step*: log K of each step. *Non-cooperative*: one constant with statistical factors (two components, 1:N or N:1) |
| 2 | Optimizer | trf | `trf` uses derivatives and suits nearly every case. `powell` and `nelder-mead` use none and are slower. `differential_evolution`, `dual_annealing` and `global_local` search the whole range between the bounds. The others are kept for comparison |
| 3 | Optimization strategy | Local refinement | *Local refinement* starts once, from your values. *Multi-start* starts from several points. *Global search* explores the bounds. *Profile search* scans one free constant. *Auto (Experimental)* chooses. In NMR prefer the box *Multi-start* below |
| 4 | Multi-start | off | several runs from random starts. Write a number of runs (`10`), a range of seeds (`1-10`) or seeds (`3, 7, 11`). The best run is reported and the seeds are stored |
| 5 | Advanced options | closed | shows the next control |
| 6 | Concentration solver | Newton-Raphson | *Levenberg-Marquardt* gives the same concentrations; kept for old projects |
| 7 | Suggest initial values | — | proposes starting constants from the model and the totals. It runs no fit |
| 8 | Parameters (Initial Estimates) | — | see below |

**Parameters table.**

| Column | Meaning |
|---|---|
| Parameter | K1, K2… in the order of the complexes in the matrix. **In *Free*, `K2` is log β, not log K₂** |
| Value | starting value, **log₁₀** |
| Min, Max | {index}`bounds`. The fit never leaves them. Default: −2 and 15 in log₁₀ units, wide enough for most systems |
| Fixed | keeps the value. Use it for a constant known from another experiment. A fixed constant has no error, and the errors of the others do not include its uncertainty |

```{table} The same row in the two tabs, for HG and HG₂ (tutorials 4 and 17)
:name: tab-entry

| *Model settings* | Row in *Optimization* | Scale | Row in *Results* | Value | Equilibrium |
|---|---|---|---|---|---|
| Free | `K1` | log₁₀ β₁₁ | `K1` | 2.516 | H + G ⇌ HG |
| Free | `K2` | log₁₀ β₁₂ | `β12` | 4.541 | H + 2 G ⇌ HG₂ |
| Step by step | `K1` | log₁₀ K₁ | `K1` | 2.516 | H + G ⇌ HG |
| Step by step | `K2` | log₁₀ K₂ | `K2` | 2.025 | HG + G ⇌ HG₂ |
| Non-cooperative | `K1` | log₁₀ K₁ | `K1`; `K2` and `β12` *Derived* | 2.474; 1.872 and 4.346 | H + G ⇌ HG refined; the others with K₂ = K₁/4 |
```

[Part II](02-fundamentals.md#which-constant) explains the three options, and {ref}`tutorial 17 <tutorial-17>` runs them.

*Example.* To check whether HG₂ is needed, fit with and without it and compare the residuals. Do not fix log β₁₂ at an invented value.

*Consequence of narrow bounds.* A constant that ends on a bound is not a result. HM Fit marks it. Widen the bound, or reconsider the model.

## Running

| Button | Effect |
|---|---|
| Process Data | checks the input and runs the fit. The window stays usable |
| Cancel | stops the calculation. The previous results stay |
| Reset Calculation | empties the module: data, model, settings and results |
| Import Config | opens a JSON configuration or a results workbook |
| Export Config | writes the settings to JSON. It stores the path of the data file, not the data |
| Save results | writes the workbook. Active after a successful fit |
| Render graphs (Spectroscopy) | draws again without fitting |

## Plots

```{figure} images/gui/ui_after_fit.png
:name: fig-after-fit
:alt: Window after a fit with seven numbered areas

After a fit. (1, 2) *Prev* and *Next* go through the plots. (3) Zoom, pan, axes and *Save*. (4) Results, diagnostics and console. (5) *Plot* enlarges the plot. (6) *Results* enlarges the results. (7) *Restore layout* returns every panel to its default size.
```

```{figure} images/gui/ui_plots.png
:name: fig-plots
:alt: Plots tab
:width: 58%

The *Plots* tab.
```

| No. | Control | Use |
|---|---|---|
| 1 | Preset | the plot: fitted signals, residuals, species distribution, resolved spectra… |
| 2 | X axis | quantity on the horizontal axis, when the preset allows it |
| 3 | Vary along | for models with three components, which one changes |
| 4 | Title, X and Y axis label | texts of the plot |
| 5 | Trace, New trace name | rename a curve in the legend |
| 6 | Apply, Reset | apply or discard the changes |
| 7 | Export PNG | saves the picture |
| 8 | Export CSV | saves the numbers, for your own plotting program |

These controls change only the drawing, never the result.

## Errors

```{figure} images/gui/ui_errors.png
:name: fig-errors
:alt: Errors tab with the full refit bootstrap selected
:width: 60%

The *Errors* tab with the full bootstrap selected.
```

| No. | Control | Default | Use |
|---|---|---|---|
| 1 | Error method | Analytical covariance | see the table below |
| 2 | B (replicates) | 500, or 200 with full refit | 50 to 5000. Use 1000 or more for a published 95 % interval |
| 3 | Seed | empty | with a number the replicates are repeatable. If empty, HM Fit draws one and stores it |
| 4 | Resample by | Titration point | keeps together the errors of one sample. *Data element* treats every value as independent, which is rarely true for spectra. [How to choose](10-statistics.md#bootstrap-unit) |
| 5 | Refit strategy | Standard (1 start) | *Robust (5 starts)* also looks for other minima. Not available for NMR binding or kinetics |
| 6 | Execution | Auto | number of processes. It does not change the numbers |
| 7 | Compute | — | starts the analysis. It never changes the fitted constants |
| 8 | Export XLSX | — | saves the analysis alone. *Save results* includes it too |

| Method | Refits | When |
|---|---|---|
| Analytical covariance | no | always, first |
| Bootstrap (linearized + wild) | no | errors that grow along the titration; a fast check |
| Bootstrap (one-step LM) | one step each | intermediate |
| Bootstrap (full refit, audit) | complete | final check of an important constant |

*Wild type*, *LM lambda*, *Fail policy* and *Custom refit limits* are for specialists; keep the defaults. *Include 16/84 percentiles* adds the 68 % interval.

## Results

```{figure} images/gui/ui_results.png
:name: fig-results
:alt: Results tab
:width: 85%

The *Results* tab. The labels above the table summarize the outcome, the {index}`stability` and the state of the uncertainty.
```

| No. | Control | Use |
|---|---|---|
| 1 | Results, Diagnostics, Console | the three views |
| 2 | the table | species, parameter, log₁₀ value, its standard error, linear value, relative standard error and status |
| 3 | Copy selected | copies cells with full precision (Ctrl+C) |
| 4 | Copy table | copies everything, ready to paste in a spreadsheet |
| 5 | Decimals | 1 to 10, default 4. Only the display changes |
| 6 | Full report… | the complete text report of the run |
| 7 | Save results… | same as the button on the left |

After opening a workbook, *Use fitted values as initial estimates* also appears. It copies the fitted constants to the starting values. If you want an identical repetition, do not press it.

## Diagnostics

```{figure} images/gui/ui_diagnostics.png
:name: fig-diagnostics
:alt: Diagnostics tab with ten sections
:width: 85%

The *Diagnostics* tab. Each section opens. (1) *Technical details* adds the numbers behind each check. (2) *Expand all*.
```

[Part XI](11-interpretation.md#dictionary-of-diagnostics) explains every entry.

## Console

```{figure} images/gui/ui_console.png
:name: fig-console
:alt: Console tab
:width: 85%

The *Console*: the log of the run. (1) follow the last line, (2) show technical messages, (3) copy, (4) save, (5) clear. Clearing the console does not delete results.
```

*Show timestamps*, *Show progress* and *Show iterations* choose which lines are visible. Warnings and errors are always shown.

## Acid–base controls

```{figure} images/gui/ui_ab_start.png
:name: fig-ab-start
:alt: Start page of the acid-base module

The start page of Acid–base. (1) Titration. (2) Spectra at known pH. (3) Shifts at known pH. (4) Simulation from known pKa. (5) Open a saved project. (6) The classic editor, for several components.
```

Each path shows its stages at the top: click one to go to it.

```{figure} images/gui/ui_ab_known_ph.png
:name: fig-ab-known
:alt: Data page for spectra at known pH
:width: 55%

Data at known pH. (1) Import. (2) Scale: *pH*, *pD* or *pH\**; the values are used as given. (3) What each column holds. (4) *Concentrations…*, for samples of different concentration. (5) Samples; untick *Use* to leave one out.
```

*Signals included in the fit*: *All*, *None*, or *Largest changes*, which keeps the signals that change most with pH.

**Concentrations…** offers four choices: the same in every sample; already corrected in the file; given for each sample; or calculated from the volumes added. The choice matters when a titrant was added: the signals fall by dilution as well as by protonation.

```{figure} images/gui/ui_ab_equilibria.png
:name: fig-ab-eq
:alt: Equilibria page of the acid-base module
:width: 75%

Definition of the acid. (1) *Start from an example*. (2) Symbol of the form without protons. (3) Its charge. (4) Number of protons it can take. (5) Constants; the last column gives the name used by the core.
```

```{figure} images/gui/ui_ab_simulation.png
:name: fig-ab-sim
:alt: Simulation of a species distribution
:width: 75%

Simulation with two known pK<sub>a</sub> values. No data and no fit: the page says so, and gives no error.
```

**Potentiometry, page Conditions.**

| Control | Default | Meaning |
|---|---|---|
| Sample volume V₀ | 20 mL | before any addition |
| Analyte total concentration (M) | 0.001 | in the sample, all its forms |
| Strong acid added to the sample (M) | 0 | for example HCl. Write a negative number for an excess of strong base |
| Titrant; Titrant concentration (M) | strong base; 0.1 | *Strong base* or *Strong acid* |
| Temperature | 25 °C | used for the Nernst slope and stored in the report |
| pKw of the medium | 14.00 | enter the value of your medium |
| Electrode | calibration fixed | for data in mV: E₀ and slope, fixed or fitted with the pKa |

**Results.** Buttons above the plot switch between *Data*, *Spectra*, *Fit*, *Residuals*, *Species vs pH* and *Species vs volume*. *Use fitted pKa as starting values* copies them for a new fit.

```{figure} images/gui/ui_ab_classic.png
:name: fig-ab-classic
:alt: Classic acid-base editor

The classic editor. It accepts several titratable components, some of them with constant pKa. *Acid–base workspace* returns to the guided pages.
```

## Kinetics controls

```{figure} images/gui/ui_kin_main.png
:name: fig-kin-main
:alt: Kinetics tab with a mechanism and data
:width: 60%

Kinetics with one run loaded. (1) *Import data…*. (2) *Signal species…*. (3) *Hypothesis*: several mechanisms on the same data. (4, 5) The mechanism as a table or as text. (6) *Add reaction*. (7) *Constant species*, not integrated. (8) *Validate*: shows the rate laws and equations that will be integrated.
```

```{figure} images/gui/ui_kin_wizard_2.png
:name: fig-kin-wizard
:alt: Second page of the import wizard
:width: 75%

The import wizard, page 2 of 4. The table shows how the file is read; correct *Header row*, *Transpose*, *Time column* or *Delimiter* until it looks right. Empty cells are not accepted: put signals measured at different times in different files.
```

The four pages are *Kind of data*, *File*, *Channels* and *Details* (name, temperature and units).

```{figure} images/gui/ui_kin_signal_species.png
:name: fig-kin-species
:alt: Signal species dialog
:width: 65%

*Signal species…*. Here only A gives signal; B is silent.
```

| Control | Default | Use |
|---|---|---|
| Parameters table | — | *Name, Value, Min, Max, Fixed, Log10, Units*. Values are in linear scale; *Log10* makes the optimizer work with the logarithm |
| Algorithm | Trust-region reflective | the only one offered |
| Responses: NNLS (A >= 0) | off | forbids negative response coefficients |
| Multi-start | off | several starts, as above |
| Initial conc. | 0 | concentration of each species at the first time |
| Fit selected | — | fits only the selected run |
| Inspect residuals | — | residuals of every channel against time |
| Uncertainty analysis… | — | opens the *Errors* tab |
