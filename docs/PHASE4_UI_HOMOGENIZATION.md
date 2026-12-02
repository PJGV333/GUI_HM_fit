# HM fit — Phase 4.1: functional homogenization of the modules

Branch `feat/phase4-ui`, from checkpoint `f6053ea`. Modules: Spectroscopy, NMR,
Kinetics and Acid-base / Potentiometry. Spectroscopy and NMR are the reference.

This phase changes only organization and behaviour of the interface. The numeric
cores, estimators, tolerances, algorithms, conventions, default weights and
objective functions are untouched. No colours, fonts, icons or visual identity were
changed: the aesthetic refinement waits for the author's review.

## 1. Commits

| Commit | Content |
|---|---|
| `59983cb` | Real-window capture harness (`tools/ui_audit/`) and baseline ("before") captures and snapshot |
| `bfcadbe` | (1/4) Shared `ActionsBar`, `DiagnosticsPanel`, message kinds and fit status; Spectroscopy and NMR use them |
| `e3be010` | (2/4) Kinetics follows the Spectroscopy/NMR organization |
| `36624e1` | (3/4) Potentiometry follows the Spectroscopy/NMR organization |
| (4/4) | One result lifecycle (Import Config clears results) in the four modules |
| (docs) | This document, "after" captures and snapshot |

## 2. Initial differences (before)

| Area | Spectroscopy | NMR | Kinetics | Acid-base / Potentiometry |
|---|---|---|---|---|
| Data group | DATA / INPUT | DATA / INPUT | DATA / INPUT | "Experimental data", with an "Advanced mode OFF / ON" row and "Suggest setup" above it |
| Actions row | Below the sub-tabs | Below the sub-tabs | Inside the sub-tab widget, wired through 6 request signals; "Process" | Below the sub-tabs, with "Render graphs" |
| Process with no data | Enabled (failed with a dialog) | Enabled | Enabled in the snapshot, gated only by `_update_fit_state` | Enabled |
| Reset Calculation | Full reset | Full reset | Cleared results only | Full reset |
| Import Config | Previous plots, Errors context and Save stayed | Same | Same | Same |
| Plot export PNG/CSV | Present | Present | Hidden ("not available yet"), although `PlotController` wired them and the registry had CSV | Absent; "Render graphs" enabled even with no result |
| Plot export after a fit | Disabled until the user navigated (the result arrives before the worker's `finished`) | Same | — | — |
| Errors tab | `ErrorAnalysisWidget` | `ErrorAnalysisWidget` | Own duplicated copy (~400 lines): same controls, plus Bootstrap type, `se` key, own workbook | `ErrorAnalysisWidget` (restricted methods) |
| Diagnostics / Log | Autoscroll, Show stability diagnostics, Clear, stability light | Same | Same plus Fit Summary table | Plain log, no controls, no stability light |
| Fit outcome | Only in the log text | Same | Same | Same, plus a `results_text` box in Optimization |
| Console | `LogConsole.append_text` only | Same | Same | Same |

## 3. Reused and new shared components

All composition: tabs own the components and alias their widgets; no base classes,
no `if technique == ...` branches in shared code.

| Component | File | Role |
|---|---|---|
| `ActionsBar` | `hmfit_gui_qt/widgets/module_panels.py` | Import Config, Export Config ┆ Reset Calculation, Process Data, Cancel, Save results (+ optional extras), one state rule `update_states(running, can_process, process_hint, has_result, result_ok)` |
| `DiagnosticsPanel` | same | "Diagnostics / Log" header, optional technique summary widget (Kinetics Fit Summary), fit status line, stability indicator, Autoscroll / Show stability diagnostics (optional) / Clear log, `LogConsole` |
| `format_stability` | same | One text for the stability indicator |
| `summarize_fit`, `collect_fit_warnings`, `collect_uncertainty_notes` | `hmfit_gui_qt/widgets/fit_status.py` | Fit status from structured fields only; never says "converged"; uncertainty notes kept apart from warnings |
| `LogConsole` + `MessageKind` | `hmfit_gui_qt/widgets/log_console.py` | Kinds info, progress, warning, error, result, diagnostic; `format_message` is the single hook for later restyling; text written unchanged in this phase; no new logging dependency |
| `ErrorAnalysisWidget` | `hmfit_gui_qt/widgets/error_analysis_widget.py` | Now configurable: methods, resampling-unit labels and tooltip, optional Bootstrap type, result headers, log10K label inference, export function. Kinetics uses it |
| `PlotController` | `hmfit_gui_qt/plots/plot_controller.py` | Reused unchanged in its role; now enables plot export once a fit has finished |
| `fit_left_panel_on_first_show` | `hmfit_gui_qt/widgets/layout_utils.py` | Replaces four copies of the same `showEvent` |

## 4. Changes by module

**Spectroscopy, NMR** (reference): shared ActionsBar and DiagnosticsPanel; Process
Data disabled until a data file is chosen (tooltip says why); fit status line; stale
results cleared when a fit starts, fails, and on Import Config; log messages carry a
kind (progress, result, diagnostic, error).

**Kinetics**
- Actions moved out of the sub-tab widget into the shared ActionsBar under the
  sub-tabs; "Process" → "Process Data"; the dataset button is "Import dataset…" so it
  is not confused with "Import Config".
- Process Data gated with a reason: no datasets / mechanism not validated / missing
  y0 or fixed concentrations.
- Errors: the duplicated implementation is replaced by `ErrorAnalysisWidget`
  configured with the same four kinetics methods, the same resampling labels and
  tooltip, Bootstrap type (Wild / Residual), "%err" header, no "log10K" label, and the
  same workbook (Results, Correlation, Meta). The computation
  (`_compute_errors_from_context`) is unchanged.
- Plots: Export PNG / CSV offered (already wired by `PlotController`).
- Fit Summary table kept inside the shared DiagnosticsPanel.
- **Behaviour change:** Reset Calculation now returns the module to its initial state
  (datasets, mechanism, parameters, results), as in the other three modules. Before,
  it cleared results only.

**Acid-base / Potentiometry**
- "Experimental data" → "DATA / INPUT"; "Suggest setup from data" next to the file
  chooser; "Advanced mode" is one labelled checkbox (same function).
- Shared ActionsBar; "Render graphs" moved to the Plots tab as "Apply selection",
  enabled only with a result (it re-filters the plot pages; it never refits).
- Plots: Export PNG (the rendered page) and Export CSV (the table behind
  observed/calculated, residuals, species vs pH, species vs volume).
- Shared DiagnosticsPanel without "Show stability diagnostics" (the acid-base core has
  no such switch; its report always contains them). Stability indicator now shown.
- Fit report written to the log; the duplicate `results_text` box in Optimization was
  removed; the parameter table follows the fit options, as in Spectroscopy/NMR.

## 5. Final comparative matrix (after)

| | Spectroscopy | NMR | Kinetics | Acid-base / Potentiometry |
|---|---|---|---|---|
| Sub-tabs | Model · Optimization · Plots · Errors | same | same | same |
| Data group | DATA / INPUT | DATA / INPUT | DATA / INPUT (datasets) | DATA / INPUT (+ Advanced mode, Suggest setup) |
| Actions (order) | Import Config, Export Config ┆ Reset Calculation, Process Data, Cancel, Save results, Render graphs | same, no Render graphs | same, no Render graphs | same, no Render graphs (Apply selection is in Plots) |
| No data | Process off (reason in tooltip) | same | same (reason: datasets / mechanism / y0) | same |
| Running | Only Cancel on; "Processing..."; status "Fit: running..." | same | same | same |
| Finished | Save on if `success`; status from structured warnings | same | same | same |
| Failed | Result cleared, Errors context cleared, "Fit: failed" | same | same | same |
| Import Config | Previous result cleared | same | same | same |
| Reset Calculation | Initial state | same | same (changed) | same |
| Plot navigation | Prev / Next, registry presets, title/axis/trace editing | same | same | Prev / Next over rendered pages, page selection list |
| Plot export | PNG, CSV | PNG, CSV | PNG, CSV (new) | PNG, CSV where a table exists (new) |
| Errors methods | Analytical; Bootstrap linearized+wild; one-step LM; full refit (audit) | same | Analytical; linearized; one-step LM; full refit (+ Bootstrap type) | Analytical; linearized+wild; one-step LM disabled; full refit (audit) |
| Diagnostics / Log | Status line, stability, Autoscroll, Show stability diagnostics, Clear | same | same + Fit Summary table | same, without Show stability diagnostics |
| Console kinds | info, progress, warning, error, result, diagnostic | same | same | same |

Technique-specific features kept: Spectroscopy channels, EFA, baseline, weighting,
ε solver, Render graphs and render quality; NMR signals and weights modes; Kinetics
mechanism editor, datasets, y0/fixed concentrations, multi-start, NNLS, Fit Summary;
Acid-base data types, advanced model tables, titration setup, pKw, electrode options,
residual weights, point exclusion and pre-fit checks.

## 6. Safeguards preserved

- Errors methods offered in each module are exactly those offered before (checked in
  the snapshots): no unvalidated IRLS full refit, no HC2/HC3, the one-step LM stays
  disabled in acid-base, full refit stays labelled "audit" where it was.
- No warning is suppressed: the status line counts structured warnings and the log
  keeps the full report. `optimizer_success = True` is shown as "finished", never as
  converged; "no warnings from the available checks" states the limit of the checks.
- Uncertainty notes (conditional / not validated) are shown as "uncertainty: see
  notes" with the notes in the tooltip.
- IRLS campaign not resumed; E.4/E.5 not reopened; provenance equivalence not run;
  main and the consolidation branch untouched; no release.

## 7. Validation

- **Numeric identity.** `python -m tools.ui_audit.phase4_capture OUT` drives the real
  main window (offscreen, update check off, temporary QSettings), loads the same inputs
  in each module, clicks Process Data and runs analytic Errors. Core configurations,
  results and Errors outputs are recorded with floats as `float.hex`.
  `python -m tools.ui_audit.compare_snapshots before/snapshot.json after/snapshot.json`
  reports **identical** for all 12 comparisons (4 modules × configs, result, errors),
  after each milestone and at the end.
- **New UI tests.** `tests/test_phase4_ui_common.py` (ActionsBar order and state rule,
  fit status wording, message kinds without text change, DiagnosticsPanel lifecycle);
  `tests/test_phase4_ui_modules.py` (Kinetics: actions, running/finished states, plot
  PNG/CSV export, kinetics Errors methods and workbook, full reset, Import Config
  clears results; Potentiometry: states, Apply selection, PNG/CSV export, Import
  Config clears results, reset; Spectroscopy and NMR: Import Config clears results).
- **Existing tests updated** for renamed or relocated widgets only:
  `test_kinetics_shared_rate_order.py` (`tab.btn_process`),
  `test_phase2_ui_honesty.py` (`errors_panel`), `test_kinetics_gui_reliability.py`
  (plot export now offered).
- Full suite and scientific acceptance: see section 9.

## 8. Captures

`docs/ui/phase4/homogenization/before/` and `.../after/`, 1366×768 and 1920×1080,
states: initial, loaded (Model, Optimization), running, result (Plots), Errors, for
each module; each folder holds the `snapshot.json` used for the comparison.

## 9. Test results

End of the phase, single process, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`,
clean tree at `d93f352`:

- Regression suite (`pytest tests`, default markers): **830 passed**, 3 skipped,
  16 xfailed, 0 failed (5 min 43 s).
- Scientific acceptance (`-m scientific_acceptance`): **3 failed**, the three known
  failures, unchanged:
  `test_spectro_golden_scientific_fit_quality[1-0.0]`, `[2-0.0]`, `[3-0.0015]`.

## 10. Pending limitations

- **Left panel width.** `fit_left_panel_on_first_show` sizes the panel from the
  content's minimum size hint when the tab is first shown, before data are loaded.
  Spectroscopy and NMR content grows after loading, so a horizontal scroll bar remains
  at 1366×768 and at 1920×1080 (pre-existing; the panel is slightly wider than before).
  To be solved together with the layout work of the aesthetic phase.
- Acid-base plots are pre-rendered images: no title/axis editing or trace selection as
  in the registry-based modules. Moving them to the plot registry needs per-plot
  builders and is outside this phase.
- The legacy `append_text` infers the message kind from the text; remaining call sites
  can be moved to the explicit methods gradually.
- `ModelOptPlotsWidget` still contains unused copies of the errors UI methods
  (lines ~453–687); removing them is a clean-up with no behavioural effect, left for a
  separate commit.
- Message texts mix Spanish and English ("Finalizado", "Listo…") as before; the
  language choice belongs to the editorial pass.
