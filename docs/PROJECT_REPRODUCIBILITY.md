# Reproducing a calculation from its results workbook

A workbook saved with *Save results* holds everything needed to repeat the calculation:
the input data, the model, the settings with the **original** initial values, and the stored
results. The original data files are not needed.

## Opening

Open a workbook from:
* **Import Config** (Spectroscopy, NMR, classic Acid–base);
* **Import Config / Open configuration** (Kinetics);
* **Open project** (Acid–base workspace).

Each of these accepts JSON and XLSX. The workbook is classified first
(`hmfit_core/reporting/project.py::classify_workbook`):

| Kind | What happens |
|---|---|
| HM Fit project (`HMFit_Project` sheet) | Validated and restored (see below). |
| Older HM Fit results workbook | Refused, with the exact list of what is missing: the original data, the model, the settings and initial values, and a project block. |
| Ordinary data workbook | Not treated as a project. The user is told to choose it as the data file. |
| Unreadable | Refused with the reader's message. |

Validation happens before anything changes. A failed import (altered block, unknown schema
version, missing chunk, decoding error, wrong module) leaves the current work untouched.

On success:
1. The embedded inputs are written to a per-run cache folder, under the application data
   folder in `reproduced_inputs/<run id>`.
2. The module configuration is restored with the original initial values and settings.
3. The stored record is shown with a **Stored results** chip. Full report and Save results
   work on it.

**Nothing is recalculated** until Process Data. A recomputed run is marked **Recomputed** and
names the stored run it came from.

* If the visible `Exp_*` sheets were edited after export, the user is told that they differ
  from the embedded data, and the embedded data are used.
* *Use fitted values as initial estimates* (Spectroscopy, NMR, Kinetics) copies the stored
  fitted values into the initial values. Without it, Process Data repeats the original
  calculation from the original start.

## What is restored, per module

| Module | Restored from |
|---|---|
| Spectroscopy, NMR, classic Acid–base | The module configuration (`file_path` and sheets, model, weights, optimizer, strategy, bounds, fixed mask, initial values). The data workbook is embedded (cell values of every sheet). |
| Acid–base workspace | The project document (`hmfit.acid_base_project`), with the titration or known-pH data inline and paths reduced to file names. |
| Kinetics | The configuration with every **fitted** run's data inline (t, D, x, channel labels, channel selection, concentrations, temperature) and the hypotheses. "Fit selected" stores only the runs that were fitted. |

## Equality of a recomputation

`tests/test_results_workspace.py` saves, deletes the original data, opens the workbook in a
fresh tab and recomputes, for:
* Spectroscopy (a file name with spaces and brackets);
* NMR (case B with an empty shift cell);
* the Acid–base titration;
* Kinetics with two runs.

The fitted values agree to 1e-6 or better (1e-9 for Kinetics), and the standard errors to a
relative 1e-4.

Restored arrays can differ from the originals in memory layout. A well-determined fit absorbs
that. A fit with non-identifiable parameters can amplify differences at the level of
floating-point rounding. In a probe with default starting values, a kinetics fit ended on a
non-identifiable minimum (k₂ ≈ 1.7·10⁴ with SE ≈ 3.5·10⁴), and its recomputation differed at
2.5·10⁻⁴ relative. Such a difference is a property of the problem, not of the stored data:
the inline data are identical to the original.

## Uncertainty analyses and seeds

* An uncertainty analysis is attached to its run by run id. The method, B, seed and options
  are stored, so a seeded bootstrap can be repeated with the same settings.
* The seed mechanism is `numpy.random.default_rng(seed)` for the replicates. It is recorded
  in the payload (`seed_mechanism`).
* Analyses computed for another fit are never attached.

## Limits

* A file that cannot be read at export (moved or deleted between the run and the save) is
  listed in `inputs.missing`. The workbook then says that it is **not reproducible**, and
  Summary and the log say so too.
* The SHA-256 hashes detect accidental modification only. They are not a signature.
* Opening a project from a newer schema version is refused, with the version named.
