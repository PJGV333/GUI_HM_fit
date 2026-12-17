# Results workspace

The area under the main plot of every module (Spectroscopy, NMR, Acid–base workspace and
classic editor, Kinetics) is one shared component,
`hmfit_gui_qt/widgets/results_workspace.py::ResultsWorkspace`, with three tabs:
**Results**, **Diagnostics** and **Console**. The Acid–base workspace adds its own *Signals*
tab between Results and Diagnostics.

Everything shown comes from a **run record** (`hmfit_core/reporting/run_record.py::RunRecord`),
which is built once, when a calculation ends. The record is independent of Qt and of later
edits in the GUI. No table is ever parsed from console text.

## Behaviour

| Moment | What the workspace does |
|---|---|
| Process Data | The Console opens. A snapshot of the configuration and the input files is taken for reproducibility. The previous results are cleared. |
| Success | The Results tab opens with the new record. The Console ends the run with a one-line summary. |
| Failure / cancel | The Results tab says so and gives the error. The previous run's results are not shown as if they were this run's; the last successful run is named, and Full report still opens it. |
| Reset Calculation | The records of the module are forgotten. Layout preferences are kept. |
| Clear (Console) | Clears the console only. Results, diagnostics and the full report stay. |

## Results tab

* **Header** (one elided line): Fit #, technique, data file, observations, points or
  datasets, optimizer, elapsed time, run id.
* **Outcome chip**, with one of these texts:
  * *Optimization converged*
  * *Converged with limitations*
  * *Results available with warnings*
  * *Optimization failed*
  * *Results rejected by the validation checks*
  * *Calculation cancelled*

  A *Stored results* or *Recomputed* chip is added for runs opened from a workbook. The
  stability chip and the uncertainty chip are kept.
* **Parameter table** (QTableView + `ResultTableModel`):

  | Module | Columns |
  |---|---|
  | Spectroscopy / NMR | Species · Parameter · log10 K / log10 β · SE(log10) · K / β · Relative SE (%) · Status |
  | Acid–base | Reaction · Parameter · Value · Standard error · Unit · CI low · CI high · Status |
  | Kinetics | Reaction · Parameter · k · SE(k) · log10(k) · Relative SE (%) · Unit · CI low · CI high · Status |

  * Status is *Free*, *Fixed*, *At bound* or *Derived*.
  * A fixed constant shows **Fixed** in place of a standard error, never 0.
  * A missing error shows **N/A**.
  * Columns without any value (for example CI when no interval was computed) are hidden.
  * The Acid–base workspace keeps its own pKa table, using the approved convention that
    pKa₁ is the first deprotonation. That table also covers values entered without a fit, so
    the common table is hidden there; Copy table still copies the run's parameter rows.
* **Number display:**
  * log values and their errors: 4 decimals (adjustable with *Decimals*);
  * percentages: 2 decimals;
  * scientific notation (`1.3220e6`) for very large or very small values.
  * Tooltips, copies and exports keep full precision (`repr`).
* **Statistics** are shown below the table and kept apart from the parameters:
  * main line: RMS, MAE, RSS, with units;
  * secondary line: reduced variance, observations, points, degrees of freedom, weights.
  * The legacy C-sum indicator (`dif_en_ct`) is no longer in the summary. It remains in
    Diagnostics (technical) and in the workbook, with an explanation.
* **Warnings:** the important ones, with a link to Diagnostics.
* **Actions:**
  * *Copy selected* and Ctrl+C copy tab-separated values (pastes into Excel or LibreOffice).
  * *Copy table* copies the whole table with its header.
  * *Decimals*, *Full report…*, *Save results…*.
  * *Use fitted values as initial estimates* appears for stored results in Spectroscopy, NMR
    and Kinetics. The Acid–base workspace keeps its own *Use fitted pKa as starting values*.
* **Module panel below the table:**
  * Kinetics: run list, equivalent solutions, Inspect residuals, Uncertainty analysis.
  * Acid–base: pKa table and fractions at a chosen pH.
* The page scrolls vertically when the area is short; nothing is drawn over anything else.

## Diagnostics tab

Ten sections, each shown as *Check | Status | Details*:

1. Numerical convergence
2. Chemical and physical feasibility
3. Mass balance
4. Local optimality
5. Parameter identifiability
6. Uncertainty reliability
7. Alternative minima
8. Inner solver
9. Numerical conditioning
10. Computational performance

* **Statuses:** *Passed*, *Warning*, *Failed*, *Not assessed*, *Not applicable*. Each is
  written as a word with a symbol (✔ ⚠ ✖ ○ –), never as a colour alone, and never as "None".
* Sections with a warning or a failure open automatically.
* *Technical details* adds:
  * technical rows, such as the linearized screening SE, the legacy C-sum indicator and the
    condition number of a one-parameter problem (1 by construction);
  * the numbers behind each check.

## Console tab

* Chronological log with these options:
  * Autoscroll and timestamps;
  * Show progress and Show iterations;
  * *Technical details*, off by default. It covers `[DEBUG]`/`[UI]` lines, preflight
    messages, stoichiometry maps and timings.
  * Stability diagnostics in the report.
* Filters only hide entries. The history keeps up to 50 000 entries, and Copy and Save
  always include everything.
* The full scientific report is no longer printed in the console. The run ends with a one-line
  summary of the parameters and a footer: outcome, RMS, elapsed time, run id.

## Full report

*Full report…* opens a non-modal, resizable and maximizable dialog. It is built from the
stored record (`hmfit_core/reporting/full_report.py`) and the fit is **not** repeated.

* It has a section list, search (next/previous), Copy all, and Save as TXT or self-contained
  HTML (no scripts).
* Sections:
  * run information, experimental information, chemical model;
  * initial parameters, final parameters, constraints and bounds, optimization settings;
  * statistical results, uncertainty estimates, covariance and correlation;
  * diagnostics, warnings and notes, computational performance, software and environment;
  * reproducibility, and the original core report verbatim.

## Uncertainty analyses

* Each module's Errors tab now carries the **run id** of the calculation it belongs to.
* An analysis is attached to that run only: method, B, seed, options, parameter rows,
  covariance, correlation and tables. It appears in the full report and the workbook
  (Uncertainty sheet).
* An analysis computed for another fit is never attached to the run on screen.
