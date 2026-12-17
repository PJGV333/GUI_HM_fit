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

## The project block (HMFit_Project)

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
  * Workbooks keep the cell values of the worksheets of the export mode (see
    `docs/XLSX_REPORT_FORMAT.md`, *Export modes*). The original identity is kept:
    file name, `sheet_order` (every worksheet of the source) and `sha256_source`.
  * CSV and text files are kept as text; anything else as base64.
* **Never stored:** executable content, pickles, macros, or absolute paths needed to
  reproduce the fit. File names are kept for information.

## Snapshot, hashes and integrity

* **Snapshot.** The inputs are embedded when the run **starts** (`embed_inputs`). The report
  is built from that snapshot and from the run record. Editing the GUI or the source file
  after the fit changes neither. When the source file has changed on disk since the run,
  Run_Info says so (*Source check: CHANGED on disk since the run*). Nothing is recomputed
  with the modified data.
* **Hashes in Run_Info** (SHA-256):

  | Hash | Of |
  |---|---|
  | original file bytes | `sha256_source`: the identity of the source file, also when only a subset is embedded |
  | embedded data | `sha256_embedded`: the worksheets actually embedded |
  | all worksheets as read at run time | `sha256_embedded_all_sheets`, when a subset was embedded |
  | configuration | `integrity.config` |
  | model | `integrity.model` |
  | embedded inputs (all files) | `integrity.inputs` |
  | stored results | `integrity.stored_results` |
  | project | `payload_sha256` of the `HMFit_Project` block |

* **Visible data check.** On opening, `compare_visible_inputs` compares each `Exp_*` sheet
  with the embedded data.
  * Reported (at most 20 messages): modified cells, changed headers or identifiers, a deleted
    data sheet, data rows or columns added or removed.
  * Ignored: formats, column widths, colours, fonts, trailing empty rows or columns, blank
    text, and number-serialization differences (`1` vs `1.0`).
  * The embedded data are always the ones fitted.

## Compatibility

The schema stays at **1**. The fields added for the export modes are additive and optional.
A reader of schema 1 ignores them, and projects written before them are read unchanged; a
missing `sheet_order` is treated as "the worksheets embedded". The added fields are:
* `export` (mode and per-file policy) in the payload;
* `sheet_order`, `subset` and `sha256_embedded_all_sheets` per file;
* `sha256_embedded_all_sheets` in `integrity.files`.

No migration is needed.

## What is restored, per module

| Module | Restored from |
|---|---|
| Spectroscopy, NMR, classic Acid–base | The module configuration (`file_path` and sheets, model, weights, optimizer, strategy, bounds, fixed mask, initial values). The data workbook is embedded: the worksheets the calculation reads, or every worksheet with *All source worksheets*. |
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

* A file that could not be read when the run started is listed in `inputs.missing`. The
  workbook then says that it is **not reproducible**, and Summary and the log say so too.
* When the worksheets a file needs cannot be determined from the configuration, every
  worksheet is embedded (conservative), and Run_Info gives the reason. A subset is embedded
  only when it is determined.
* The SHA-256 hashes detect accidental modification only. They are not a signature.
* Opening a project from a newer schema version is refused, with the version named.
