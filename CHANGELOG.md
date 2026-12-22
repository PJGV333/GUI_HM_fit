# Changelog

All notable user-visible changes. Versions follow the GitHub releases
(`v0.1.0-beta.1`, `v0.1.0-beta.2`, `v0.2.0`, `v0.3.0-beta.1`). Details, evidence and test references:
`docs/STABILITY_PHASE1_REPORT.md`, `docs/STABILITY_PHASE2_REPORT.md`.

## [Unreleased]

## [0.3.0-beta.1] - 2026-12-22

### Added
- **The bootstrap says how far it can be trusted.** The *Errors* tab, *Diagnostics*, the full report, the workbook
  and the reopened project give the resampling unit, the number of units and of *effective* units, the valid
  replicates and the limitations. A bootstrap by titration point in which very few samples decide the constant is
  marked: in simulations its 95 % intervals covered 60 to 85 %. The values of the bootstrap do not change.
- *Diagnostics* of Spectroscopy and NMR check the correlation of the residuals along the titration and between
  neighbouring wavelengths, as Acid–base and Kinetics already did along their series.
- The intervals and errors of each constant in an uncertainty analysis are kept with the run in every module (only
  Acid–base did); before, the workbook and the project of the others kept only the settings.
- `docs/SCIENTIFIC_ROADMAP.md`: known limits of the uncertainties and candidates for later versions.
- **Manual** in `docs/manual/`, in English and Spanish, as web pages and PDF: theory of equilibria
  and kinetics, numerical methods and statistics with examples worked by hand, 24 tutorials with
  their data, solutions of the exercises, and 50 verified references. Five examples with known
  answers in `examples/run_examples.py`.
- The manual is a permanent part of the repository: `CONTRIBUTING.md`, `AGENTS.md`, a pull request template,
  a matrix of functions, chapters, tutorials and tests, and a workflow that checks both editions, repeats the
  tutorials and asks for the manual when a documented function changes.
- The packages include `LICENSE`, `THIRD_PARTY_LICENSES.md` and the full licence text of each component.
- The manuals of every version on the web, <https://pjgv333.github.io/GUI_HM_fit/>, and `CITATION.cff`.
- **Acid–base at known pH: concentrations that change along the samples.** The totals of each
  sample can be declared constant, already corrected in the file, given per sample, or computed
  from the volumes added (dilution and titrant that carries a component), with an optional path
  length, in both acid–base interfaces and in the configuration (`sample_concentrations`).
  UV-Vis uses them in the model (Beer–Lambert) and never modifies the measured signal; for NMR
  shifts they cancel and are only recorded. Declaring corrected signals and totals together is
  an error, so a dilution is not corrected twice. Before, an undeclared dilution 1 → 0.7 biased
  the pKa by about −0.06 with no warning.
- **Kinetics: observed and silent species.** Each run states which species its signals see:
  every species (the full-spectrum model, still the default for spectra), the same observed
  species for all channels, or a choice per channel. A species that is not observed is silent:
  its contribution is exactly zero, it is not estimated and it does not count in the degrees of
  freedom. New data type for scalar signals (concentration, % remaining, instrument reading),
  which has no default: the observed species must be chosen. A signal may also have known
  coefficients (e.g. 1 when it is the concentration itself), which are not refined. No
  intercept is ever added. The choice is saved in projects, configurations and workbooks
  (Model and Diagnostics sheets). Before, a parent-only decay (S03 of the validation bank)
  could only be fitted with the product also responding: k = 0.4568 instead of 0.4159 1/d.
- The input/settings divider can be dragged vertically in NMR, Spectroscopy,
  classic Acid–Base and Kinetics. *Restore layout* returns it to automatic sizing.
  Short lists fit their contents and long lists scroll. Parameter tables reserve
  space for up to six rows and have a resizable editor with OK/Cancel.
- **Model tab working area** (NMR, Spectroscopy): the stoichiometric matrix always shows
  whole rows (all of a small matrix, at least six of a larger one, up to ten when there is
  room); its columns share the panel width and scroll horizontally beyond six components.
  On short screens the input column scrolls instead of shrinking the matrix. *Expand* opens
  the matrix (coefficients and species selection) or the equations in a larger, resizable
  editor with OK/Cancel; nothing else changes and no fit is run. The equation editor shows
  at least six lines. The input/settings divider has a visible grip and remembers a manual
  share per settings tab (Model, Optimization, ...).
- **Results workspace** under the plot of every module: *Results* (outcome, parameter table
  with Fixed / N/A instead of zero or missing errors, separated statistics, copy as
  tab-separated full-precision values, adjustable decimals, Full report, Save results),
  *Diagnostics* (ten sections, Passed / Warning / Failed / Not assessed / Not applicable in
  words) and *Console* (technical and iteration lines filtered, never deleted). A failed run
  never shows the previous results as its own. See `docs/RESULTS_WORKSPACE.md`.
- **Full report** on demand, built from the stored run (no refit), with search, copy and
  TXT / self-contained HTML export.
- **Reproducible results workbook**: *Save results* adds Summary (first), Parameters,
  Statistics, Diagnostics, Uncertainty, Covariance/Correlation, Optimization, Model, Run_Info
  and the `HMFit_Project` block (schema 1, embedded inputs, SHA-256 integrity, no absolute
  paths, no executable content); historical sheets are kept. Import Config / Open project
  accepts these workbooks: validated before anything changes, original settings restored,
  stored results shown until Process Data recomputes them. See `docs/XLSX_REPORT_FORMAT.md`
  and `docs/PROJECT_REPRODUCIBILITY.md`.
- **XLSX reports**:
  * **Identifiers:** universal IDs C1.. (components), Sp1.. (species of the full model,
    never renumbered in subsets) and Rxn1.. (kinetic reactions), one mechanism for all
    modules (`hmfit_core/reporting/identity.py`). The user's names are kept as metadata and
    nothing is invented.
  * **Model sheet:** a new sheet in every module with model information, components,
    stoichiometric matrix with its orientation, species, equilibria/reactions and
    parameters, NMR signal parents, and the constraints used.
  * **Sheet order:** Summary, Parameters, Statistics, Model, Uncertainty,
    Covariance/Correlation, Diagnostics, Optimization, Run_Info, `Exp_*`, then the module
    sheets.
  * **Parameters:** scale stated (log10 β / log10 K / pKa / linear) and Species/Reaction
    IDs; a fixed parameter has no SE.
  * **Statistics:** definitions verified against the run's numbers.
  * **Run_Info:** export mode and the original-file, embedded-data, configuration, results
    and project hashes.
  * **Export modes:** two modes, chosen in *Save results* as the file type: *Required data
    only (recommended)* embeds and shows only the worksheets the calculation reads (resolved
    from the configuration); *All source worksheets* embeds every worksheet as cell values.
  * **Integrity check:** `compare_visible_inputs` also detects deleted sheets and
    added/removed rows and columns, and ignores cosmetic changes.
  * **Source check:** the report says when the source file changed after the run.
  * **Compatibility:** schema 1 with additive fields only; older projects are still read.
  See `docs/XLSX_REPORT_FORMAT.md` and `docs/PROJECT_REPRODUCIBILITY.md`.
- Maximize plot / Maximize results / Restore layout; splitter proportions remembered per
  module (QSettings), kept by Reset Calculation. See `docs/RESPONSIVE_GUI.md`.
- Uncertainty analyses are attached to the run they were computed for (run id).
- Spectroscopy and NMR: optimizer `trf` (SciPy bounded trust-region-reflective least
  squares) with the analytic variable-projection Jacobian of HM Fit's residual (default
  for new Spectroscopy projects, see *Changed*); existing projects are unchanged. Evidence:
  `docs/ANALYTICAL_VARPRO_OPTIMIZATION.md`, `docs/TRF_CONFIRMATORY_VALIDATION.md`.
- Spectroscopy: *Optimization strategy* (Local refinement — default —, Multi-start, Global
  search, Profile search for one free constant, Auto (Experimental)). Strategies never change
  the model, fixed constants, bounds or estimator; every decision is logged and exported.
- Spectroscopy: **Suggest initial values** button (Optimization tab). It computes the
  concentration-guided starting point in a worker thread. It respects fixed constants,
  bounds, Free / Step by step / Non-cooperative and reaction transforms, and shows the
  values for review before they replace the table. It never starts a fit and logs the
  procedure; it is deterministic, with no seed.
- Full-refit bootstrap accounting in the error report, the result and the errors XLSX
  (`Meta` rows and a `Replicates` sheet):
  * requested / executed / converged / valid / discarded replicates;
  * discard reasons and failure fraction;
  * optimizers requested and used, seed, refit strategy;
  * valid replicates whose optimizer did not report convergence;
  * a sign test warning when failed replicates sit on one side of the distribution.
- *Optimization validation* block in the report, the result, `export_data` and the XLSX sheet
  `Optimization_validation`: optimizer success, speciation/balances, objective improved,
  returned start, bounds, first-order local check, alternative minima, strategy, actual
  optimizer, Jacobian source, fallback, identifiability, uncertainty status.

- Full-refit bootstrap **strategies**:
  * *Standard* (default): one refit from the fitted constants;
  * *Robust*: 5 starts per replicate — fitted constants, guided start when available,
    perturbations within the bounds. The best converged refit is kept, and other minima are
    reported with an identifiability warning.

  Robust is available for Spectroscopy and acid-base, is never selected automatically, and
  costs about 5–8× Standard. Details: `docs/BOOTSTRAP_STRATEGIES.md`.
- **Adaptive execution** of full-refit bootstraps:
  * *Execution*: Auto (default) / Sequential / Manual workers.
  * Auto times the first replicates and uses worker processes (physical cores − 1) only when
    they finish sooner. Results do not depend on the number of workers.
  * Compact progress: completed/total, workers, elapsed, remaining, failed.
  * Runs estimated above 10 min ask: Continue / Reduce replicates / Change strategy / Cancel.
  * Spectroscopy and acid-base bootstraps can use worker processes; NMR and Kinetics run
    sequentially.

  Details: `docs/ADAPTIVE_PARALLELISM.md`.
- Spectroscopy: a **negative-absorptivity diagnostic** in the report and export. For each
  species it gives the most negative value, where it occurs, the count and the wavelength
  ranges, with a note.
- Bootstrap: a note when percentile intervals rest on fewer than 1000 valid replicates.
- **NMR**: the optimization strategies (Local, Multi-start with 5 guided starts, Global,
  Profile, Auto (Experimental)) and **Suggest initial values**, as in Spectroscopy.
  * With IRLS weights the strategy runs in the first weight cycle, so all candidates are
    compared with the same weights.
  * Robust full-refit bootstrap for unit-weight NMR fits.
  * IRLS errors stay unavailable, with their explanation.

  Details: `docs/NMR_OPTIMIZATION_STRATEGIES.md`.
- Full-refit bootstraps record, per replicate:
  * the refit limits used: validated defaults, or the new *Custom refit limits* option;
  * independent acceptance checks: optimizer, finiteness, speciation, mass balance,
    concentrations, inner VarPro solver.

  Details: `docs/BOOTSTRAP_STRATEGIES.md` §6.

### Changed
- **Flatpak: fewer permissions.** It can no longer run programs of the computer outside its sandbox. For this reason
  it does not install its own updates: *Check for updates…* opens the download page.
- XLSX reports: the historical sheets `Constants`, `Report`, `Scientific_status`,
  `Optimization_validation` and `Stats` are consolidated into Parameters, Statistics,
  Diagnostics and Optimization after a field-by-field audit (see
  docs/XLSX_REPORT_FORMAT.md, *Consolidated sheets*). Statistics gains a `Core name`
  column; Diagnostics a technical core validation record. Acid–base species carry Sp IDs
  with their chemical names (`Sp2 (HL)`) and protonation numbers. The kinetics Model sheet
  states the elementary-step (mass-action) assumption.
- The window no longer grows wider than the screen after a fit, and a divider moved by the
  user is no longer pushed back; the left panel can be narrowed (status chips, Errors grid,
  pre-processing rows and action buttons wrap). The plot is laid out once a resize ends.
- The console no longer repeats the full report; a run ends with a one-line summary.
  Technical lines ([DEBUG], preflight, stoichiometry maps, timings) are hidden by default.
- NMR log: unit-weight fits are labelled "Optimization (unit weights)" instead of
  "IRLS Cycle 1/5"; the Nelder–Mead polish is labelled as a local optimality check.
- The legacy "Diferencia en C total" (`dif_en_ct`) is no longer shown as a summary statistic:
  it compares concentration sums with the largest first-component total and is not a mass
  balance; it remains as a technical indicator with an explanation.
- **New NMR projects use TRF** with local refinement. Saved NMR projects keep their
  optimizer; Powell is used when the project does not name one.
- Bootstrap refits no longer inherit hidden iteration caps from the dialog:
  * without *Custom refit limits*, every refit uses the main fit's validated defaults;
  * Kinetics uses `max_nfev = 300`, as in the main fit.
- **New Spectroscopy projects estimate absorptivities by unconstrained OLS/WLS**
  ("Unconstrained (OLS/WLS)", a plain linear least-squares step). Previously the default was a
  soft non-negativity penalty.
  * Saved projects keep their mode; a configuration without the key still means soft penalty.
  * Unknown mode names are rejected instead of silently replaced. `ols`, `wls` and `nnls` are
    accepted aliases.
  * The golden acceptance test of the advanced configuration uses α_smooth = 0. Excessive
    smoothing (0.02) is kept as a regression test with unchanged references.
- Bootstrap defaults: linearized 1000, one-step 500, full refit 200 replicates.
  * Changing the method no longer overwrites a value the user typed.
  * Analytical covariance stays the default method.
- Full-refit bootstrap random numbers: every replicate has its own `SeedSequence` stream
  (data and Robust starts).
  * Results for a given seed differ from earlier versions: same distribution, different draws.
  * They are now independent of the execution mode, and the first *n* replicates of a run
    equal an *n*-replicate run.
- NMR full-refit bootstrap discards replicates whose optimizer did not converge, as
  Spectroscopy and acid-base do. They are recorded, never replaced.
- **New Spectroscopy projects use the TRF optimizer** (analytic Jacobian). Powell stays
  available, and NMR keeps Powell. Saved projects keep their explicit optimizer; a saved
  configuration without one still means Powell. Local refinement stays the default
  strategy, and Auto stays experimental.
- **Multi-start defaults to the validated configuration:** the user's start, the guided
  start and four perturbations of ±1 log unit (5 starts). Sobol starts over the bounds are
  an explicit choice. A saved multi-start without a start kind keeps its previous meaning
  (Sobol, 2p + 2).
- The concentration solver (Newton–Raphson by default) moved to *Advanced options*. It
  opens by itself for a project that selected Levenberg–Marquardt.
- Optimization validation **schema v2** (`optimization_validation_v2`). Six separate
  assessments:
  * numerical convergence;
  * physical/chemical feasibility;
  * local first-order optimality;
  * identifiability;
  * uncertainty reliability;
  * alternative minima.

  Four headlines: LOCALLY VERIFIED, LOCALLY VERIFIED WITH LIMITATIONS, NOT VERIFIED,
  FAILED. A non-identifiable result is never "verified", and a check that was not made is
  `not_assessed`. v1 fields are kept and v1 dictionaries are upgraded. The exact-fit
  (round-off) threshold of the first-order test is now 10⁹ ε relative to the data norm,
  calibrated in `docs/LOCAL_OPTIMALITY_CALIBRATION.md`; noise-free fits were previously
  rejected.
- `cg`, `bfgs`, `slsqp` and `basinhopping` left the ordinary optimizer menu; a project that
  uses one keeps it, shown as a legacy item.
- Full-refit bootstrap (spectroscopy, NMR): a replicate the requested optimizer cannot refit is
  counted as failed instead of being refitted with Nelder–Mead.

### Validation
- Scientific consolidation before merge (`docs/SCIENTIFIC_VALIDATION_CONSOLIDATION.md`):
  * local-optimality tolerance calibrated on separate calibration and confirmation sets;
  * C15 traced to practical identifiability of its design, with a design that fixes it;
  * C20 uncertainties shown to be calibrated;
  * bootstrap failures and conditional-vs-full-search bias measured;
  * the 3 golden acceptance failures bisected to two earlier correctness fixes.
- Definitive validation from a clean worktree of the validated SHA `4d1e726`, with an
  independent confirmation on new seeds. Results, manifest, environment and a 16-sheet
  workbook are in `validation/results/scientific_consolidation/`; the protocol is in
  `docs/REPRODUCIBILITY_PROTOCOL.md`. No production formula changed as a result; the only
  numerical change is the calibrated exact-fit threshold listed under *Changed*.

### Fixed
- **Kinetics, *Errors* tab:** the bootstrap of type *Residual* draws single values, but the summary named the
  spectrum as the unit; and the linearized bootstrap ignored the type while the control suggested otherwise. The unit
  is now the real one and the controls that do not apply are disabled. The numbers do not change.
- **EFA (Spectroscopy): the standard errors were too small.** The option replaces the spectra by their
  reconstruction with a few singular values before the fit. The noise was estimated from what was left,
  with the degrees of freedom of the whole matrix. In 1000 simulated titrations (tutorial 20, 3 values) the
  intervals of 95 % contained the true constant 38 % of the times; now 94 %, as without EFA. RMS,
  MAE, LOF, s² and SE refer to the experimental spectra, and the residuals of the reconstruction and the
  part discarded are listed apart. The constants do not change. With fewer singular values than
  independently absorbing species no SE is given, with the reason. The bootstraps simulate experimental spectra and
  repeat the reconstruction. **Stored results** with EFA open unchanged, marked as made with the
  earlier method: repeat the fit.
- **Non-cooperative:** K1 was listed twice (refined and derived) and shown beside HG₂. Now K1 belongs to
  the first complex, and K2… and the cumulative β are derived rows with their exact errors, in any order of
  species and components.
- **One free constant:** the objective is scanned between the bounds, and a result that is not the
  lowest minimum says so and gives the other value. The result of *Local refinement* is not changed.
- **One component** (dimerization, isomerization): the program added a fictitious guest with its species. The
  constant was right, but the validation of the fit failed without reason and the degrees of freedom were wrong.
- Kinetics: the import assistant no longer offers *EFA*, which the kinetic fit never applied.
- Bounds given as `{"min", "max"}` directly to the spectroscopy core were ignored (the interface was not affected).
- Reports and console: Spanish texts, and the repeated word "(Singular) (singular)".
- **Kinetics recognizes days** (`d`, `day`, `days`): the constants are labelled d⁻¹ (M⁻¹·d⁻¹ for second
  order) in place of *time unit unspecified*, the Eyring law uses 86 400 s, and a global fit of runs in days
  and in another unit is refused, as for the other units. No value is converted.
- The sheet *Statistics* of Spectroscopy described LOF as 100·RSS/Σy². The value always was
  100·RSS/Σ(y−ȳ)², and now the description says so.
- The tooltip of the disabled option *EFA* was in Spanish.
- **Acid–base at known pH, classic page: a column used for concentrations is not fitted as a
  signal.** Filling the volumes or totals from a file column copied the values but forgot the
  column, and UV-Vis fitted it as one more absorbance channel. The column is now saved with the
  declaration (`source_columns`).
- **Titration test with a different σ per channel.** Channels with proportional σ were compared
  with the σ of the first one, so a clear titration could be reported as not located.
- **Potentiometry with several components fitted the first one** whatever `component_name` said:
  the pKa shown as those of the chosen analyte belonged to another component. The named component
  is fitted now, and an unknown name is an error. One-component titrations are not affected.
- **Potentiometry with refined conditions** (analyte or titrant concentration, volume offset):
  the exported curve, residuals and speciation used the values entered, not the refined ones. The
  constants and their uncertainties were right.
- **Uncertainties that mislead are no longer shown as ordinary ones.** A log10 constant whose
  linearized 95 % interval exceeds ±3 decades is reported as *not located*, without SE and with
  the reason (it used to show, e.g., SE(log K) = 651 as valid). Acid–base at known pH applies the
  practical criteria of several components to one component too, tells structural
  non-identifiability from insufficient evidence, and calls the scan conditional when the other
  pKa are held. Fitted values do not change.
- **Spectroscopy, configuration API:** a configuration without `eps_solver_mode` used the soft
  penalty silently. It is now unconstrained least squares, as documented, with a notice. Projects
  saved without the key still open in the interface with the soft penalty they were fitted with.
- **Acid–base at known pH, several components: bootstrap** refitted the replicates with the
  single-component model. It now uses the model of the fit.
- **Multi-start selection** is one rule in NMR, Spectroscopy, Kinetics and the search
  strategies: the minimum over all valid runs, then the lowest run index among those equivalent
  to it. Runs with the same objective and different parameters are reported as such.
- **Kinetics multi-start:** seeds not typed by the user are generated, recorded and reused on
  replay (they were lost), and a stored list of seeds is restored as it was. Text that is not a
  run count or seeds is an error instead of 10 runs.
- **Explicit scientific decisions** (`docs/SCIENTIFIC_DEVELOPMENT_GUIDE.md`):
  - Acid–base model integers (stoichiometric coefficients, h_count, charges) are read exactly:
    fractions, NaN, inf, text and blank matrix cells are errors located by species, component
    and value (the cell is highlighted and Process Data does not start); they were truncated
    or read as 0. Matrix columns now follow the species when these are sorted; a charge of 0
    is no longer turned into -1.
  - Multi-start (NMR, Spectroscopy): explicit seeds are used exactly or rejected (they were
    silently dropped when invalid or mismatched); generated seeds are recorded and reused on
    replay; the result no longer depends on the number of workers or completion order. The
    field accepts `10`, `1-10`, `3, 7, 11` and `seed 7`.
  - Kinetics, NMR integrals: each integral follows only the species assigned to it (one
    species, several with independent coefficients, or a known ratio with one scale factor);
    unassigned integrals block the fit. Previously every species contributed to every integral.
  - Acid–base at known pH with several components: NMR signals have an explicit parent
    component and UV-Vis is Beer–Lambert over the absorbing species of every component; the
    fitted component is the analyte, never component 0 by default.
  - Acid–base at known pH with several components, identifiability: a structurally rank
    deficient design is replaced by a basis of the same column space (same fit, analytic
    Jacobian); responses that are not identifiable on their own are NaN; a pKa that the data
    do not locate (flat, no significant titration, open likelihood-ratio interval, interval
    wider than the pH range) has no reported uncertainty. Synthetic study in the scientific
    development guide.
  - Acid–base model: custom species names are kept by normalisation and export/import;
    h_count is explicit, read from the proton row of the matrix, or not applicable, and an
    unknown h_count is an error (the free custom matrix sent 0 for every species).
  - Kinetics: a failure to count the linear coefficients leaves dof and uncertainties
    undefined (it returned 0); full NMR spectra no longer ask for a parent per ppm point,
    which the full-spectrum model never used; negative response factors of NMR integrals
    are reported.
  - Multi-start: only valid runs (finite objective and parameters) are selected; round-off
    ties go to the lowest run index; Spectroscopy with no valid run is an error instead of
    continuing from the starting values.
- **NMR: explicit parent component of every signal** (scientific correction). The retired
  *Auto (1:1)* option (and *Mezcla*) gave each signal a stoichiometry column of ones, so
  species without the observed nucleus contributed a limiting shift: extra linear
  parameters, lower residuals and biased constants (Soloviev & Hunter 2024, Fig. 3b/3c:
  K1 = 327.04 instead of 293.10; K1 = 292.28, β12 = 6113 instead of 328.37, 34763.57).
  Each selector now starts at *Select component…*, lists only the real component names
  and never picks one; *Assign all to…* assigns every checked signal at once. *Process
  Data* is refused, naming the checked signals without a parent and highlighting their
  selectors (unchecked signals are ignored). The signal is calculated as
  δ_s = Σ ν_ij c_i δ_is / Σ ν_ij c_i with ν_ij the coefficient of its parent j. The core
  (`run_nmr_fit`, `process_nmr_data`), bootstrap refits, the Errors tab and the export no
  longer guess a parent from the signal name or fall back to a column of ones: a missing,
  unknown or retired assignment, or a map of the wrong shape, is an explicit error.
  Saved configurations keep valid explicit parents; *Auto (1:1)*, *Mezcla* and missing
  parents are left at *Select component…* with a message (no conversion, the stored map is
  not reused); stored results open unchanged. The *Model* sheet lists, per signal, the
  parent C ID and name and the contributing species (Sp IDs) from the run's own snapshot.
- Model tab nearly unusable on short or high-DPI screens: the matrix showed a fraction of
  one row and the *Number of Components* / *additional species* boxes were clipped. The
  settings tabs received only their minimum height while the data section took its
  natural height, and wrapped labels and wrapping rows took their extra lines from the
  controls below them. Same cause fixed in Optimization, Kinetics *Parameters* and the
  *Errors* tab of every module. *Model definition* options are aligned (one row, or one per
  line in a narrow panel).
- Model definition (NMR, Spectroscopy): *Stoichiometric matrix* and *Equation editor* could both
  stay checked. The responsive layout had moved the first button into a wrapper widget, so
  Qt's automatic exclusivity (per parent) no longer covered the pair. Each pair is now an
  explicit exclusive button group with one source of truth for the mode. The mode on screen
  is the mode computed, saved in the configuration and restored. In equation mode, Process
  Data refuses equations that are empty, not parsed or no longer the ones applied to the
  matrix, instead of silently using a hidden matrix. A hidden editor no longer rewrites the
  matrix.
- Acid–base: the page shown and the model processed now read the same mode. In equation
  mode, empty equations, or equations edited after *Apply equations*, are refused instead of
  silently using the hidden tables.
- XLSX reports, acid–base: species no longer lost when their name begins with "ph" or
  "volume" (PhOH, PhO⁻, PhNH₂); the species come from the model structure.
- XLSX reports:
  * The historical numeric `Model` sheet (spectroscopy, NMR) no longer prevents the common
    Model sheet from being written; kinetics keeps its model sheet as `Legacy_Model`.
  * `K_calculated` / `Init_guess_K` now state their log10 scale; `Constants` → `Refined value
    (log10 β)` and `Error (%)` → `Relative SE of linear constant (%)`.
  * Species, component and point columns use Sp/C IDs and a `Point` column from 1 instead of
    0-based pandas indices.
- NMR optimization validation: the residual degrees of freedom count only the estimable
  limiting shifts (structurally absent signal/species pairs are no longer subtracted); the
  linearized screening SE of case B is now 0.1117 (dof 51) instead of 0.1151 (dof 48). The
  reported standard errors were already correct.
- NMR and UV-Vis analytic standard errors with `Step by step` or `Non-cooperative`
  model settings were computed for the cumulative log β and shown under the stepwise
  or non-cooperative labels (1:2 NMR example: SE(log K2) 0.224 reported instead of
  0.036). The covariance now follows the solver's transformation. Fitted constants and
  `Free` results are unchanged. Evidence: `tests/test_model_settings_uncertainty.py`.

### Performance
- **Batched Newton–Raphson speciation** for 20 or more titration points: 2.5–9.6× faster
  speciation and 1.3–5.8× faster fits, species agreement ≤ 2e-10. Points with zero totals,
  or that do not converge, fall back to the per-point solver
  (`docs/BATCHED_NEWTON_RAPHSON.md`).
- **Figures drawn when first shown**: fit workers no longer render PNG copies that the GUI
  discarded. Time to results: Spectroscopy 0.29 → 0.04 s, NMR 0.25 → 0.08 s,
  acid–base 0.17 → 0.01 s. Exported figures are unchanged (`docs/LAZY_PLOTTING.md`).
- **Potentiometry**: analytic implicit pH sensitivities in the fit and the bootstrap refit;
  fits are 1.7–2.8× faster (`docs/POTENTIOMETRY_SENSITIVITIES.md`).
- **Kinetics**: forward sensitivities with the exact VarPro Jacobian for two or more rate
  constants: 1.0–2.1× faster global fits, |Δk|/SE ≤ 1e-6 (`docs/KINETIC_SENSITIVITIES.md`).
  Single-constant fits keep finite differences, which are faster there.
- NMR full-refit bootstraps can use worker processes (picklable `NMRRefit`).
- Acid-base UV-Vis/NMR with imposed pH:
  * channels sharing a design are solved in one least-squares call;
  * analytic protonation Jacobian, with finite-difference fallback for rank-deficient designs;
  * exact QR row reduction of the projected residual.

  On 41 pH × 301 λ with 6 pKa the fit runs 43× faster and the bootstrap 52× faster per
  replicate, with pKa and SE equal within 6 × 10⁻¹¹. Potentiometry is unchanged.
  `docs/ACID_BASE_ANALYTICAL_JACOBIAN.md`, `docs/EXACT_QR_REDUCTION.md`.
- Spectroscopy TRF with unconstrained absorptivities uses the exact QR row reduction (same
  iterates; 8428 → 784 residual rows on a 28 × 301 example).
- `run_acid_base` result serialization is 6× faster (identical output). Measurements and
  bottlenecks: `docs/NUMERICAL_PERFORMANCE.md`; native code assessed and not adopted:
  `docs/NATIVE_ACCELERATION_ASSESSMENT.md`.
- Equilibrium solver (Newton–Raphson) runs about 2–2.6× faster through a reduced-overhead
  path that performs the same floating-point operations; cases it does not handle use the
  original code unchanged. NMR fits and IRLS refits are about 2.1–2.4× faster and full-refit
  bootstraps reuse exactly identical equilibrium solutions (2.3–2.9× per realization in
  pilots). Results were bitwise identical (binary representation) in every tested case. The fast
  path checks NumPy's private linear-algebra interfaces at import and otherwise uses the original
  solver; the cache is active only in the thread running the bootstrap. Evidence:
  `docs/NR_PERFORMANCE.md`.

### Added
- NMR fits run a diagnostic Nelder–Mead polish from the reported solution, with the
  weights actually used. If it finds a lower objective at a different point, the report,
  notes and XLSX warn that Powell stopped before a local minimum. Constants and standard
  errors are never changed by this check, and no improvement is not a proof of
  optimality. Evidence: `tests/test_nmr_local_optimality.py`.

### Changed
- Spectroscopy now reports a separate first-order optimality and feasibility
  diagnostic for the final absorptivity solve, including a warning when it is
  not converged or cannot be verified. The report and XLSX distinguish this
  from outer-optimizer success and from the unvalidated uncertainty of the
  constrained or regularized estimator. The fitted values and inner solver are
  unchanged; verification is not an identifiability or coverage guarantee.
- Coverage validation permits new NMR campaigns only with explicit unit weights,
  recording the cell and methods per replicate; historical IRLS or ambiguous rows
  remain blocked. The smoke run is a plumbing check, not coverage calibration.
- NMR literature regression baselines now record analytic standard errors conditional on
  the signal weights actually used in the final IRLS fit, rather than the proposed next
  weights. Fitted constants and published references are unchanged. These conditional
  errors do not describe uncertainty of the complete IRLS procedure; see
  `docs/STABILITY_CONSOLIDATION_REPORT.md` and `tests/test_consolidation_nmr_covariance.py`.
- Potentiometry: pH titrations use a safeguarded vectorized Newton/bisection solver;
  unsupported or unbracketed cases fall back to the previous scalar implementation.
  Differences are numerical only within the tested tolerances. Evidence:
  `tests/test_phase33_potentiometry_vectorized.py` and the phase 3 report.
- Spectroscopy and NMR: the experimental external optimizer `explicit_lm` has been
  retired from selectors, processing and full-refit. Saved selections are rejected
  with an explicit alternative; they are never silently replaced. Historical LM
  experiments remain in Git, while its utility and profile derivative are isolated in
  `validation/`. Internal equilibrium solvers named Levenberg–Marquardt are unaffected.
- NMR: new projects use unit weights; older configurations without `weights_mode` retain
  historical per-signal IRLS. Changing weights can change estimates and standard errors.
  Weights actually used and cycle counts are reported; see the consolidation report.
- Kinetics: automatic initial rate estimates now use the experiment duration and reactant
  concentrations in the data's units; rate constants and Arrhenius A use Log10 by default.
  Existing user entries and saved settings are retained. Initial guesses can change fitted
  results when the previous start reached another minimum. The parameter table and fit report
  display the dataset units.
- Kinetics: a mechanism sharing a rate constant across reactions of different orders is
  rejected during validation because its units are inconsistent. Saved configurations still
  open and display the validation error; such fits can no longer run.
- **Acid-base: default initial pKa guesses are now a descending ladder** (diprotic 7, 5;
  triprotic 9, 7, 5; previously 5, 7, 9). In HM Fit's convention pKa1 = log β1 is the most
  basic site, so a non-cooperative ligand has pKa1 > pKa2 > …; the old ascending defaults
  started fits in the inverted (cooperative) ordering. Approved by the author (Phase 2).
- Acid-base: every pKa label names its equilibrium, e.g. `pKa1 (HL ⇌ L + H⁺)` (pKa table,
  fit report, error table). The equation-editor examples now use pKa1 > pKa2.
- Potentiometry reports and the new XLSX `Fit_summary` sheet show pKa equilibria and analytic
  standard errors (or `fixed`), signal-unit RMS, point count, degrees of freedom and residual
  autocorrelation before additional statistics. With σ = 1, chi-square is the SSE. The first
  zero titrant volume is now described as normal; fitted numbers are unchanged.
- Acid-base exports: `Equilibrium` column in the `pKa` sheet and a `pKa_convention` sheet.
- Kinetics: the "Algorithm" combo offers only the method that actually runs
  ("Trust-region reflective (bounded)"); saved configurations with "multistart" keep their
  10 starts.
- Error tables: headers name the real parameter (pKa, log β or log10K); undefined values are
  shown as "—" with the reason in the tooltip; exports keep NaN plus a `Note` column.

### Fixed
<!-- The following explicit-LM notes describe historical experiments; the external
optimizer is now retired from production, as stated above. -->
- Spectroscopy: calculated spectra, residuals, unweighted RMS/MAE/SSE and
  exported absorptivities now describe the fitted inner solution, rather than
  mixing it with a separate unconstrained analytic projection. The latter's
  weighted RMS remains separately identified; covariance and fitted constants
  are unchanged. XLSX now includes unweighted residuals. Historical RMS and
  exported spectra can therefore differ; see `docs/STABILITY_E5_SPECTROSCOPY.md`.
- Spectroscopy: residuals now use the already-computed final fit, and the
  interactive absorptivity plot uses the solver coefficients. Historical `A`
  and `A_species` retain their unconstrained analytic meaning and are also
  exposed under explicit analytic names. Weighted fit residuals and metrics
  are reported separately from the unweighted results and objective.
- NMR: report free parameters near finite bounds and suppress their symmetric
  analytic SE instead of returning an all-false bound mask. This conservative
  proximity warning is not a KKT test and does not change the fit; see
  `docs/NMR_IRLS_FULL_REFIT.md`.
- NMR: retain optimizer success for every IRLS cycle so a successful final
  cycle does not hide an earlier failed cycle; experimental full refits reject
  such replicas. The estimator itself is unchanged.
- Explicit LM recognizes residuals at the rounding level relative to the weighted
  data norm, and reports repeated rejected steps at maximum damping as
  `no_progress` rather than a successful `xtol` stop. Existing golden
  soft-bound cases reproduce the latter condition; see `tests/test_explicit_lm.py`
  and phase 3.6 diagnostics. The absorptivity solver is unchanged.
- NMR Errors tab and full-refit bootstrap now retain observed points with zero
  guessed parent concentration when the stoichiometric denominator `C @ S_j`
  is valid. Previously those points were discarded, altering degrees of freedom
  and uncertainties in the literature bank. Existing regression
  `test_errors_tab_uses_every_observed_value` now passes without xfail; the
  author approved this numerical change in phase 3.6.
- Equilibrium and uncertainty solvers now use NumPy regardless of whether JAX is
  installed; formerly JAX availability silently changed arrays to immutable JAX
  arrays, breaking five regression tests. Kinetics selects JAX explicitly and enables
  float64 there. Evidence: `tests/test_phase36_backend_isolation.py`, the five
  existing regression tests, and the separate full-suite JAX CI job.
- LM full-refit uncertainty dispatch now uses the selected optimizer instead of silently
  falling back to Nelder–Mead; parameters at an active bound also have undefined SE
  in the Errors tab and export. Existing Powell/default error methods are unchanged.
  Evidence: `tests/test_phase31_refit_lm.py`.
- Explicit LM utility: a parameter whose lower and upper bounds coincide is excluded
  from the projected scaled gradient. Previously it could report a misleadingly
  large final gradient even after optimizing all free parameters. The utility is
  not yet connected to the spectroscopy or NMR fit paths; default fits are unchanged.
- Acid-base: a warning is shown (values are never reordered) when entered or fitted pKa are in
  inverted order.
- Spectroscopy/NMR: a non-numeric initial value or bound (e.g. `3,5` with a decimal comma) is
  rejected with a readable message; it used to become 1.0 (value) or "no limit" (bound) silently.
- Potentiometry: fixing a pKa no longer breaks the error analysis; the fixed pKa is reported as
  fixed (SE 0).
- Uncertainty conventions in all error engines: SE = 0 only for fixed parameters; NaN for
  non-identifiable parameters, ν ≤ 0 or failures; correlations involving fixed or
  non-identifiable parameters are NaN (were 0 or 1). NMR error analysis no longer fails with a
  shape mismatch when a constant is not identifiable.
- Kinetics graph API: `KineticGraph.add_kinetic_reaction` failed on Python < 3.14.

### Fixed (Phase 3, Eyring units)
- Eyring rates now account for recognized time and concentration units, including the 1 M
  standard state. Previously, ΔS‡ was shifted by +R·ln 60 ≈ 34 J·mol⁻¹·K⁻¹ for
  times in minutes and −R·ln 1000 ≈ −57 J·mol⁻¹·K⁻¹ for bimolecular reactions with
  concentrations in mM; ΔH‡ does not change from these unit factors. Empty units retain
  the previous s/M assumption with a warning; unrecognized units are rejected.

### Fixed (Phase 3, kinetics dataset units)
- Global kinetics fits reject incompatible recognized time or concentration units; no numerical
  conversion is performed. Unknown or empty units generate a warning. Older projects still open.
  Dataset metadata now has an optional concentration unit; previously it was not recorded.
  Previously accepted mixed-unit fits may no longer run.

### Fixed (Phase 3, kinetics JAX)
- The experimental JAX integrator returned only the initial and final concentrations instead
  of one row per sample; it now returns the complete RK4 trajectory. JAX fits that previously
  failed on ordinary grids can now run, and their results change.
- JAX linear projection now uses the same rank cutoff as SciPy; fitted constants and errors
  may change for rank-deficient concentration matrices.
- JAX is labeled experimental, with a warning that it uses one RK4 step per sampling interval
  without error control; SciPy remains the reference and default.

### Fixed (kinetics and acid-base review, November 2026 — details in `docs/REVIEW_KINETICS_POTENTIOMETRY.md`)
- **Kinetics: mechanisms with conservation laws no longer return the initial guess as a fit.**
  With more dynamic species than independent reactions + 1 (e.g. `A + B -> C -> D` at unequal
  concentrations) the projection kept or dropped a round-off direction erratically; the
  optimiser stopped at the starting values ("Fit complete", k1 = 20.000 for a true 30). The
  projection and the count of linear parameters now use a rank cutoff of 1e-10.
  **Fitted constants and standard errors of such mechanisms change.**
- **Kinetics: the result no longer depends on the units of the signal.** With small signals
  (concentrations in M, weak absorbances) the fit could stop early or at the initial values.
- Kinetics: a fit that did not converge or did not move from the initial values is reported as
  not reliable instead of "Fit complete".
- **Kinetics (GUI): a global fit keeps the concentrations of each dataset.** Pressing Process
  copied the concentrations of the displayed dataset to all datasets.
- **Kinetics (GUI): initial and fixed concentrations are no longer rounded to 6 decimals**
  (2.5e-7 M became 0); scientific notation is accepted.
- Kinetics: Multi-start with the default bounds (min 0, no max) aborted with "Initial value
  outside its bounds"; random starts are now drawn in decades around the initial value, or
  log-uniformly between wide positive bounds, and a failed random start is discarded and
  counted. Seeds therefore give different starting points than before.
- Acid-base (GUI): the Data type selector is visible again and is guessed from the column names;
  spectroscopy-vs-pH and NMR-vs-pH analyses could not be selected in the interface.

### Added
- Kinetics: warning when exchanging two rate constants gives the same fit (slow-fast ambiguity
  of consecutive steps).
- Kinetics and acid-base: lag-1 autocorrelation of the residuals in the report, with a warning
  when it shows unexplained structure (all uncertainty estimates are too small in that case).
- Kinetics (GUI): mechanism examples, concentrations used per dataset in the report, left panel
  sized to its content (also in Acid-base), readable fit-summary table.

### Infrastructure
- CI (`tests` workflow) on Linux (GUI offscreen) and Windows (non-GUI), Python 3.11 and 3.14;
  release builds require the test job; exact tested versions in `constraints.txt`; minimum
  Python 3.11.
