# XLSX results workbook

*Save results* writes one workbook that is both:
* a readable report;
* a reproducible project (the `HMFit_Project` sheet).

It is written by `hmfit_core/reporting/xlsx_report.py::write_report_workbook`, atomically: a
temporary file is renamed into place, so a failed export never leaves a half-written file.

## Sheet order

| Sheet | Contents |
|---|---|
| **Summary** (first) | Title, run information, outcome, warnings, main parameters, main statistics, reproducibility statement, and a hyperlinked index of every sheet. Merged cells are used only for prose. |
| **Parameters** | One row per parameter: Parameter ID, chemical species, reaction, parameter name, units, parameterization, initial value, lower/upper bound, fixed/free, final value, standard error, relative SE (%), linear value (K/β or k) and its SE, confidence interval and level, uncertainty method, parameter status (Free/Fixed/At bound/Derived). |
| **Statistics** | Statistic, value, unit, level (main/secondary/technical), description; also the raw `core:` values. |
| **Diagnostics** | Section, check, status, details (the ten sections of the workspace), with status fills that never stand alone (the status is also written as text). |
| **Uncertainty** | "Not performed" or the attached analysis: method, B, seed, strategy and the parameter rows. Bootstrap tables are added as `Unc_*` sheets. |
| **Covariance** / **Correlation** | Square matrices labelled by parameter name, when available (not merged). |
| **Optimization** | Optimizer, algorithm, strategy, multi-start, tolerances, weights, evaluations, timings. |
| **Model** | Stoichiometric matrix / mechanism / chemistry (when the module has no model sheet of its own). |
| **Run_Info** | Run id, module, technique, outcome, start time, elapsed time, data, results source (computed / stored), reproducibility, input files with their SHA-256 (original bytes and embedded cells), software versions (HM Fit, Python, NumPy, SciPy, pandas, openpyxl, matplotlib) and platform. |
| **Exp_<sheet>** | Visible copies of the experimental input sheets (Spectroscopy and NMR). Informative only: the embedded data in `HMFit_Project` are what is fitted. |
| Module sheets | The historical sheets, unchanged. Where a name is reused, the old sheet is renamed `Legacy_Summary`, `Legacy_Parameters`, `Legacy_Statistics` or `Legacy_Diagnostics`. |
| **HMFit_Project** (last) | The project block, described below. |

How the sheets named in the requirements map to the existing ones:

| Requested | Spectroscopy | NMR | Acid–base | Kinetics |
|---|---|---|---|---|
| Experimental_Data | `Exp_*`, `Y_observed`, `Y_raw` | `Exp_*`, `Chemical_Shifts` | `Experimental_vs_Calc` | `RawData` |
| Processed_Data | `Y_corrected`, `Baseline`, `Weights` | `Signal_Weights` | — | `FitData` |
| Calculated_Data | `Y_calculated` | `Calculated_Chemical_Shifts` | `Experimental_vs_Calc` | `FitData`, `Absorbance_Profiles` |
| Residuals | `Residuals` | `Shift_Residuals` | `Residuals` | `FitData` |
| Species | `All_species`, `Selected_species` | `All_species`, `Selected_species` | `Species_vs_pH`, `Species_vs_Volume` | `Concentrations_Ct` |

Numbers are stored as numbers. Display formats do not round the stored values.

## Technique contents

| Module | Specific contents |
|---|---|
| Spectroscopy | Spectra (raw, corrected, calculated), baseline, weights, molar absorptivities (by species and by group), the ε-solver mode, inner optimality. |
| NMR | Observed / calculated shifts, residual per signal, signal weights, limiting shifts (Coefficients), estimable limiting-shift count in the residual dof. |
| Acid–base | pKa (pKa₁ = first deprotonation) and log β with the core identifiers, the derived constants, the pKa convention, species vs pH and vs volume, the calibration (E₀, slope) and fitted concentrations when present. |
| Kinetics | Every run (name, temperature, channels), k with units and log10 k, Arrhenius parameters when fitted, C(t), absorptivity and absorbance profiles, equivalent solutions and convergence warnings in Diagnostics. |

## HMFit_Project

```
format                           hmfit.project
hmfit_project_schema_version     1
hmfit_version / run_id / module
encoding                         json | zlib+base64 (above ~2 MB)
chunks                           N
payload_sha256                   SHA-256 of the encoded payload
note                             do not edit
chunk  data
1      HMF1:<≤ 30 000 characters>
...
```

* **Chunks and encoding:**
  * Every chunk starts with `HMF1:`, so Excel never reads it as a formula.
  * Chunks stay under the 32 767-character cell limit.
  * JSON floats are written with `repr` and round-trip exactly. NaN and ±inf are tagged.
* **The payload** (`build_payload`) contains:
  * the format, schema version, HM Fit version, run id, module, technique and dates;
  * `config`: the module configuration, with input paths replaced by `hmfit-embedded:<name>`
    tokens;
  * `inputs`: the embedded files and the names of any files that were missing;
  * `stored_results`: the RunRecord;
  * the software versions and the seed mechanism.
* **`integrity`:** SHA-256 of canonical JSON (sorted keys, no whitespace) for the config, the
  model, the inputs and the stored results, plus per-file source and embedded hashes. These
  hashes **detect accidental modification**. They are not a cryptographic proof of
  authenticity (anyone can recompute them).
* **Embedded files:**
  * Workbooks keep the cell values of every sheet.
  * CSV and text files are kept as text; anything else as base64.
* **Never stored:** executable content, pickles, macros, or absolute paths needed to
  reproduce the fit. File names are kept for information.

The four example workbooks were generated from simulated data and from the literature case
B. They are kept with the local review material, not in the repository:
* `example_spectroscopy_simulated.xlsx`
* `example_nmr_literature_caseB.xlsx`
* `example_acid_base_simulated_titration.xlsx`
* `example_kinetics_simulated_two_runs.xlsx`
