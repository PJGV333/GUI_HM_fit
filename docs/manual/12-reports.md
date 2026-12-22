# Part XII · Reports and reproducibility

*Save results* writes one Excel workbook. It is a report for people and, at the same time, a project that HM Fit can open. Nothing is calculated during the export: the numbers are those of the run.

## Identifiers

```{figure} images/fig/identifiers.svg
:name: fig-ids
:alt: Relation between components, species and parameters

Identifiers of the model H, G, HG, HG₂.
```

| Identifier | Meaning | Order |
|---|---|---|
| {index}`C1, C2… <C1 (component)>` | components | the concentration columns |
| {index}`Sp1, Sp2… <Sp1 (species)>` | species | the rows of the matrix, free components first |
| {index}`Rxn1, Rxn2… <Rxn1 (reaction)>` | elementary steps (kinetics) | the mechanism; a reversible step gives two |
| K1, K2… | refined constants | the order of the complexes |

**K1 is the constant of Sp3, not of Sp1**, when there are two components. The sheet *Parameters* gives the pairs. Your own names (H, NH, phenol) are kept beside the identifiers. A species that is silent keeps its number.

## The sheets

```{figure} images/gui/xlsx_Summary.png
:name: fig-xlsx-summary
:alt: Summary sheet
:width: 62%

*Summary* of tutorial 4: what was done, warnings, constants, statistics and a linked index of the sheets.
```

```{figure} images/gui/xlsx_Parameters.png
:name: fig-xlsx-parameters
:alt: Parameters sheet

*Parameters*: scale, starting and refined values, errors in both scales, bounds and status. The picture leaves out some columns. An empty error means *not available*, never zero.
```

```{figure} images/gui/xlsx_Statistics.png
:name: fig-xlsx-statistics
:alt: Statistics sheet
:width: 90%

*Statistics*: each number with its unit, weighting and definition.
```

```{figure} images/gui/xlsx_Model.png
:name: fig-xlsx-model
:alt: Model sheet
:width: 70%

*Model*: components, matrix, species, equilibria and signals. A reader can check the chemistry here without the program.
```

```{figure} images/gui/xlsx_Diagnostics.png
:name: fig-xlsx-diagnostics
:alt: Diagnostics sheet
:width: 85%

*Diagnostics*: the same checks as on screen, and below them the technical record.
```

```{table} Sheets of the workbook
:name: tab-sheets

| Sheet | Contents |
|---|---|
| Summary | overview, warnings, main results |
| Parameters | every constant |
| Statistics | RMS, RSS, degrees of freedom…, with unit and definition |
| Model | the chemistry |
| Uncertainty | how the errors were obtained and, if you used the *Errors* tab, its method, unit, intervals and limits |
| Covariance, Correlation | between the refined constants |
| Diagnostics | checks with their state |
| Optimization | settings requested, and what the run did |
| Run_Info | identifier, versions, files and hashes |
| Exp_… | the data used, as read |
| sheets of the module | concentrations, calculated signals, residuals, responses, species against pH… |
| HMFit_Project | everything needed to repeat the calculation. Do not edit it |
```

Useful module sheets are `All_species` (concentrations), `Calculated_Chemical_Shifts` and `Shift_Residuals` in NMR; `Species_vs_pH` in Acid–base. With *EFA*, `Y_experimental` has the spectra without the reconstruction, `Y_observed` the reconstructed ones that were fitted, `Residuals` the calculated minus the experimental values, `Residuals_recon` the calculated minus the reconstructed ones, and `Discarded_EFA` what the reconstruction removed. In Spectroscopy, rebuild the calculated spectra with the sheet of the responses used by the solver (`A_solver`).

Numbers have full precision. Excel shows fewer digits; select the cell to see them all.

## Export modes

If the data file has sheets that the fit does not use, the save dialog offers two types of file:

| Mode | Contains | Use |
|---|---|---|
| Required data only (recommended) | the sheets used | normal; smaller, and nothing private escapes |
| All source worksheets | every sheet, as values | when the file is one complete record |

:::{warning}
Before you share a workbook, look at its `Exp_` sheets and at *Run_Info*. The file name of the source is stored. The folder is not.
:::

## Integrity

*Run_Info* and the project block contain {index}`SHA-256 hashes <hash (SHA-256)>`: numbers that change if one byte changes. They cover the source file, the embedded data, the settings, the model and the results.

- They detect **accidental** changes, such as a cell edited by mistake. HM Fit tells you if an `Exp_` sheet differs from the embedded data, and uses the embedded data.
- They are not a signature. Whoever changes the file on purpose can recalculate them.

```{figure} images/gui/xlsx_Run_Info.png
:name: fig-xlsx-runinfo
:alt: Run_Info sheet
:width: 75%

*Run_Info*: identifier of the run, versions of the software, and hashes.
```

## Seeds

{index}`Seeds <seed>` start the generators of random numbers of *Multi-start* and the bootstrap. The same seed, data, settings and version give the same numbers. If you leave the field empty, HM Fit draws one and stores it, so every result can be repeated.

## Opening a workbook again

1. Open the module and press *Import Config* (*Open project* in Acid–base). Choose the results workbook.
2. Data, model, settings and the *original* starting values come back, with the stored results. The original data file is not needed.
3. *Process Data* repeats the calculation. The new run is marked *Recomputed*.

[Tutorial 16](tutorials/t16.md) shows it. The repeated fit agrees in every digit on the same computer. With another processor or other library versions, differences in the last digits (relative 10⁻⁶ or less) are normal.

| File | Can be opened? |
|---|---|
| workbook with `HMFit_Project` | yes, complete |
| older results workbook without it | read it as tables; HM Fit lists what is missing |
| configuration `.json` | yes; it needs the data file |

A stored fit with *EFA* made before version 0.3.0-beta.1 opens with a warning: its errors were calculated from the reconstructed spectra and are too small. The stored numbers are not touched. Press *Process Data* to obtain the corrected ones.

## Versions

*Run_Info* stores the version of HM Fit, Python, NumPy and SciPy. It also stores the definition used for the errors (`uncertainty_schema`). The installed packages also store the *commit*: the exact state of the source code from which they were built. For an article, quote the version of HM Fit and archive the workbook. If a later version gives another value, compare *Optimization* and *Statistics* of both files before concluding that something is wrong: a different default is the usual cause.
