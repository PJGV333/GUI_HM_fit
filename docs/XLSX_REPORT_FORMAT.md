# XLSX results workbook

*Save results* writes one workbook that is both:
* a readable report;
* a reproducible project (the `HMFit_Project` sheet).

It is written by `hmfit_core/reporting/xlsx_report.py::write_report_workbook`, atomically: a
temporary file is renamed into place, so a failed export never leaves a half-written file.
The source of truth is the structured run record (`RunRecord`) and the snapshot taken when the
run started, never console text, formatted GUI strings or the current GUI state. Nothing is
refitted, no uncertainty analysis is rerun and no plot is regenerated during the export.

## Universal identifiers

`hmfit_core/reporting/identity.py` translates model indices into identifiers when a report is
written. NumPy indexing inside the core is untouched. It is the only identity mechanism; all
four modules use it.

| Identifier | Meaning | Order |
|---|---|---|
| `C1..Cn` | components (independent, mass-balance) | columns of the model = concentration columns of the data |
| `Sp1..Spm` | species of the full model | rows of the model (the core's convention: free components first, then the complexes); kinetics: the species of the mechanism |
| `Rxn1..Rxnr` | elementary reactions (kinetics) | the core's expansion; a reversible reaction gives a forward and a reverse entry |

* **Names:** the user's names (concentration column headers, mechanism species, NMR signals)
  are kept as metadata next to the IDs. No formula, charge or protonation state is invented.
  A complex has no name unless the model gives one, and its *Composition* is written
  formally, e.g. `C1 + C2`.
* **Subsets are never renumbered:** observed or absorbing species keep the IDs of the full
  model (`Sp2, Sp4, Sp5`).
* **Kinetics** has no components unless the model defines them; none are invented.
* **Constants and species:** the equilibrium core assigns its constants to the complexes in
  model order. With *Free* this is β of the species; with *Step by step* it is the stepwise K,
  with log β the cumulative sum; with *Non-cooperative* it is one K1. When the number of
  constants does not match, the association is reported as not stated rather than guessed.
* **Equilibria** are written only when unambiguous:
  * `C1 + C2 ⇌ Sp3` for β;
  * `Sp4 + C2 ⇌ Sp5` for a stepwise K whose composition difference is non-negative;
  * nothing (and a note) otherwise, e.g. for negative coefficients.
* **β is never converted to K.**
* **Acid–base:** the species come from the model structure of the run (component, chemical
  name, charge, number of bound protons), in the engine's order (protonation number 0, 1, …),
  numbered `Sp1..`. The chemical names (`L`, `HL`, `H2L`, `PhOH`…) are kept: the Model sheet
  lists *Species ID | Chemical name | Component | Protonation number | Charge | Associated
  parameters*, and the distribution sheets (`Species_vs_pH`, `Species_vs_Volume`) head each
  species column `Sp2 (HL)`. A pKa is linked to its acid species and keeps its chemical
  equilibrium with the ID form after it, e.g. `H₂L ⇌ HL⁻ + H⁺ [Sp3 ⇌ Sp2 + H⁺]`; a log β
  is linked to the species with that protonation number. Names that occur twice (two
  components) are not linked. Results saved before the species structure was exported list
  the species from the distribution table (exact column names; `pH` and `volume_mL` are the
  only non-species columns) without protonation numbers.
* **Kinetics: elementary-step assumption.** HM Fit's kinetic model has one rate law: every
  step of the mechanism is treated as an elementary reaction under the law of mass action,
  r = k · Π [reactant]^ν, with ν the reactant's stoichiometric coefficient in that step (fixed
  species included). The orders written in the Model sheet are this modelling assumption, not
  an experimental demonstration that the steps are elementary; a global stoichiometry does
  not determine a rate law. A reversible step is two entries, forward and reverse, each with
  its own constant; a constant shared by several steps lists all its reactions.

## Sheet order

| # | Sheet | Contents |
|---|---|---|
| 1 | **Summary** | HM Fit version, run ID, date, technique, source file, calculation, model (counts and convention), points, valid observations, refined parameters, optimizer, weighting, status, outcome, export mode; warnings; compact parameter table (ID, species/reaction ID, scale, value, SE, relative SE, status, units); main statistics; reproducibility and the worksheets embedded; hyperlinked index of every sheet. Merged cells only for prose. |
| 2 | **Parameters** | Parameter ID, Species ID, Reaction ID, equilibrium/reaction, name, parameter type, *scale of refined value* (log10 β, log10 K, pKa, linear), initial value, refined value, linear value, log10 value, SE (refined scale), SE of the linear value, relative SE of the linear value (%), CI lower/upper/level, units, bounds, status (Free / Fixed / Linked / Derived), bound state (At bound), uncertainty method. A fixed parameter has no SE: the cell is empty, never 0. |
| 3 | **Statistics** | Only the statistics the run computed: statistic, value, unit, weighting (weighted / unweighted), level, definition, core name (the core's own name of the statistic). RMS and s² definitions are stated only when the run's own numbers satisfy them, e.g. RMS = √(RSS/N), s² = RSS/ν. |
| 4 | **Model** | Model information (type, module, technique, counts, convention, units); component definitions (C ID, name); stoichiometric matrix with its orientation (species × components, or reactions × species for kinetics, exact values, negatives and non-integers kept); species definitions (ID, name, composition, role, observed, associated parameter, type, status); kinetics: reactions, rate laws and orders of the run; equilibria and parameters; NMR signals (Signal / Parent component ID / Parent component name / Contributing species (coefficient), the effective stoichiometry map of the run, from its snapshot); model constraints actually used. |
| 5 | **Uncertainty** | Origin, scale and conditions of the SE in Parameters (analytic linearized; conditional on the selected minimum and, with IRLS, on the final weights), then the analysis attached to the run if any (method, replicates requested/accepted/failed, seed, resampling, strategy, results), labelled as a separate analysis. |
| 6 | **Covariance** / **Correlation** | Square matrices labelled by parameter ID, with their origin; the largest \|correlation\|. |
| 7 | **Diagnostics** | Section, check, status (Passed / Warning / Failed / Not assessed / Not applicable, written as text and also filled), details; below, the *Core validation record (technical)*: every field of the core's scientific status and optimization validation (Record \| Field \| Value). Recorded decisions (`docs/SCIENTIFIC_DEVELOPMENT_GUIDE.md`) are Diagnostics rows, not a separate sheet: *Multi-start seeds* (runs, seeds used, explicit/generated, strategy, selection rule; NMR and Spectroscopy), *Observed species* (kinetics: observed and silent species; also the column *Observed (signal)* of the species table), *Sample concentrations* (acid–base at known pH: how the totals of each sample were obtained), *NMR integral species* (kinetics: species of each integral with Sp ids, mode, ratios, observation model) and *Known-pH components* (acid–base: fitted and held components with C ids, signal components or absorbing species, design rank). |
| 8 | **Optimization** | `Requested` settings of the configuration and what the run reported (`As run`: optimizer, weights, IRLS cycles, message, iterations, success...). |
| 9 | **Run_Info** | Run, software (HM Fit version, project schema version, Python, NumPy, SciPy, pandas, openpyxl, matplotlib, platform), export (mode and its scope), input (source file, worksheets in the source / used / embedded / not embedded, source check), hashes (see `docs/PROJECT_REPRODUCIBILITY.md`). No private paths. |
| 10 | **Exp_<sheet>** | The experimental worksheets embedded, as read at run time. |
| 11 | Module sheets | The historical sheets of the module (see below). |
| 12 | **HMFit_Project** | The project block (`docs/PROJECT_REPRODUCIBILITY.md`). |

Style:
* headers bold on a light fill, first row frozen;
* readable widths and wrapped text;
* explicit units;
* full float64 precision in the cells; only the display is rounded: log10 K `0.0000`,
  SE `0.0000`, K `0.00`, relative SE `0.00`, RMS `0.000000`, s² `0.00E+00`. Small nonzero
  values never display as 0;
* no pandas index;
* no merged cells in tables;
* no JSON in the human sheets.

## Export modes

The mode is chosen in the *Save results* dialog, as the file type. The choice is offered only
when the source workbook has worksheets the calculation does not use.

| Mode | Visible `Exp_*` sheets and embedded data |
|---|---|
| **Required data only (recommended)**, the default | Only the worksheets the calculation reads, e.g. `C_RG`, `D_RG` (2 of 13). |
| **All source worksheets** | Every worksheet of the source workbook, as cell values. Formats, formulas, charts and other objects are not copied: this is not an exact copy of the original file, whose SHA-256 identifies it. |

The dialog shows, for example:

    Excel, required data only (recommended): 2 of 13 source worksheets - C_RG, D_RG (*.xlsx)
    Excel, all source worksheets: 13 of 13 (*.xlsx)

Dependencies are resolved from the effective configuration, never from sheet names
(`project.required_sheets`). Every dict that names an input file (`file_path`, `source_path`...)
contributes the sheet keys next to it (`*_sheet`, `sheet_name`, `*_sheets`):
* several files and several dicts per file are combined;
* CSV/TXT inputs are always embedded whole;
* inline data (acid–base workspace, kinetics) have no source worksheets, so both modes give the
  same workbook.

The resolution is conservative. Every worksheet is kept, and the reason is written in Run_Info,
when:
* a file is used without a sheet key;
* a named sheet is not in the file.

## Historical sheets

| Historical sheet | Now |
|---|---|
| `Model` (spectroscopy, NMR: numeric components × species matrix with headers 0/1/2) | Removed: its content is the stoichiometric matrix of the new **Model** sheet. The old sheet used to *block* the common Model generator. |
| `Model` (kinetics: species, reactions, method, bounds...) | Kept as `Legacy_Model` (settings not elsewhere). |
| `Summary`, `Parameters`, `Statistics`, `Diagnostics` | Renamed `Legacy_*` when the module writes them. |
| `Covariance`, `Correlation` written by a module when the common one is also written | Renamed `Legacy_*`. |
| `K_calculated`, `Init_guess_K` | Columns `Parameter ID`, `Refined value (log10 β)` (or `log10 K`, `log10 K1`, the scale of the run's model), `Relative SE of linear constant (%)`; `Initial value (log10 …)`. The old headers `Constants` and `Error (%)` are gone; a fixed constant has no relative SE. |
| `Selected_species`, `All_species`, `Tot_con_comp`, `Coefficients` | `Point` column from 1 instead of a 0-based pandas index; species columns `Sp*`, component columns `C*`; Coefficients rows are species IDs. |
| `Chemical_Shifts`, `Calculated_Chemical_Shifts` | `Point` column; signal names exactly as in the data; missing observations empty. |

### Consolidated sheets

These historical sheets are no longer written in the report. Each field was compared with the
general sheets; what existed only in the historical sheet was moved first (definition, units,
precision and origin kept):

| Historical sheet | Destination | Fields moved | Final state |
|---|---|---|---|
| `Constants` | Parameters | acid–base: the core numbering of a relabelled pKa (column `Core name`), a fixed medium parameter such as `apparent pKw` (row, status Fixed, with its note) | removed |
| `Report` (text report of the core) | Summary, Parameters, Statistics, Diagnostics, Optimization | spectroscopy: the negative-absorptivity note (Diagnostics, *Negative absorptivities (informative)*), the RMS of the unconstrained analytic projection (Statistics, technical) | removed; the text stays in the Console |
| `Scientific_status` | Diagnostics | every field, as returned by the core, in the section *Core validation record (technical)* (Record \| Field \| Value) | removed |
| `Optimization_validation` | Diagnostics, Optimization | every field, in the same section | removed |
| `Stats` (NMR) | Statistics | the core's names (column `Core name`), objective evaluations, final weight of each signal | removed |

Opening older workbooks is unchanged: these sheets are not read back (results are restored from
`HMFit_Project`), and a workbook without `HMFit_Project` that has `Constants` and `Report` is
still recognised as an older HM Fit report. The core writer used without a run record
(`write_results_xlsx(..., record=None)`, e.g. scripts) still writes them.

Still kept: `Legacy_Statistics` (spectroscopy, acid–base: the core's statistics dictionary),
the kinetics `Legacy_*` sheets, and the module sheets (`K_calculated`, `Fit_summary`, `pKa`,
`log_beta`, …), which carry content in the technique's own layout.

## Technique contents

| Module | Specific contents |
|---|---|
| Spectroscopy | Spectra (raw, corrected, calculated) indexed by wavelength (nm), baseline, weights, molar absorptivities (by species and by group, negatives kept), the ε-solver mode, inner optimality. |
| NMR | Observed and calculated shifts, residual per signal, signal weights with the parent component ID, limiting shifts (Coefficients), estimable limiting-shift count in the residual dof. |
| Acid–base | pKa (pKa₁ = first deprotonation) and log β, with the equilibria as the core defines them; derived constants; pKa convention; species vs pH and vs volume; calibration (E₀, slope) and fitted concentrations when present. pKa and log β are distinct scales. |
| Kinetics | Species Sp, reactions Rxn with their net stoichiometry (products +, reactants −), rate laws and orders of the run (mass action), k with units derived from the rate laws, Arrhenius/Eyring parameters linked to their reaction, every run (name, temperature, channels), C(t), absorptivity and absorbance profiles. |

The example workbooks are kept locally (`~/HMFit_report_examples_v2/`, zipped as
`HMFit_report_examples_v2.zip`), not in the repository:
* `NMR_example.xlsx`, `NMR_example_required_data_only.xlsx` and
  `NMR_example_all_source_worksheets.xlsx`: Roelens 2009 case B, sheets `C_RG`/`D_RG`;
* `Spectroscopy_example.xlsx`;
* `AcidBase_example.xlsx`;
* `Kinetics_example.xlsx`.
