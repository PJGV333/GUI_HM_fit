# Scientific validation and numerical consolidation (pre-merge)

Branch `feat/analytical-varpro-optimization`. This document is the entry point of
the pre-merge consolidation; each phase has its own detailed document:

| phase | document |
|---|---|
| 0 baseline and provenance | this document, §0 |
| 1 separated diagnostics | this document, §1 |
| 2 local-optimality tolerance | `LOCAL_OPTIMALITY_CALIBRATION.md` |
| 3 C15 identifiability | `PRACTICAL_IDENTIFIABILITY_C15.md` |
| 4 C20 heteroscedasticity | `HETEROSCEDASTICITY_C20.md` |
| 5 production configuration and GUI | this document, §5 |
| 6 bootstrap failures | this document, §6 |
| 7 golden acceptance | `GOLDEN_ACCEPTANCE_AUDIT.md` |
| 8 definitive validation | `REPRODUCIBILITY_PROTOCOL.md`, §8 here |

Results: `validation/results/scientific_consolidation/`.

## 0. Baseline and provenance of the previous results

### 0.1 Repository state at the start

* Branch `feat/analytical-varpro-optimization`, HEAD
  `2a5a84b985f8f9d7ba86bf234e4980aa5756dc12`, working tree clean, no untracked
  files. Three pre-existing stashes belong to other branches
  (`HMfit_experimental`, `chore/cleanup-pyside-only`) and were left untouched.
* `origin/main` = `5077e2e` is an ancestor of the branch.
* Environment: Python 3.14.10, NumPy 2.4.2, SciPy 1.17.1 (`.venv`), Linux,
  32 logical CPUs, `OPENBLAS_NUM_THREADS=1` for campaigns.
* Test baseline (same code as HEAD; the last commit only edits CHANGELOG):
  1090 passed, 3 skipped, 9 deselected, 21 xfailed locally (Qt offscreen) and in
  CI run 49657003296 (linux py3.11 / py3.14, windows py3.11 / py3.14, JAX
  isolated suite); scientific acceptance: the 3 known
  `test_spectro_golden_scientific_fit_quality` failures (§7).

### 0.2 Which code produced the previous results

The raw campaign rows (`validation/results/analytical_varpro/raw/*.jsonl.gz`)
**carry no per-row provenance**; only the aggregate JSON files do. The commit
and file times give the following reconstruction:

| artefact | finished | recorded provenance | code it ran on |
|---|---|---|---|
| `m7a_diagnosis.json` | 14:12 | `3bd80f9` + 5 dirty | pre-commit working tree of `6d3a3e8`/`3beef52` |
| `raw/refmodel` | 14:10 | none | idem |
| `raw/hparams` | 14:14 | none | idem |
| `raw/production` | 14:16 | none | idem |
| `jacobian_validation.json` | 14:19 | `27563e7` + 5 dirty | idem |
| commits `6d3a3e8`…`326336e` | 14:25 | | |
| `raw/strategies` | 14:28 | none | ≈ `326336e` |
| `raw/confirm` | 14:46 | none | `326336e` core; processors committed during the run (not used by the harness) |
| `raw/perf` | 14:47 | none | `326336e` + perf phase (committed unchanged in `d43ac9d`) |
| `summary.json` | 14:48 | `aa1ba62` + **10 dirty** | aggregation only |

**`git_dirty_files = 10` in `summary.json`.** At 14:48 the uncommitted paths
were exactly: `validation/analytical_varpro.py` (perf phase),
`validation/analytical_varpro_report.py`, `validation/lm_lab.py` (docstring),
`.gitignore`, `docs/SOLVER_OPTIMIZER_COMPARATIVE_AUDIT.md` (64→32 note), four
new documents and the untracked results directory. They were committed
unchanged in `d43ac9d`, `0e32899`, `d0877cf`. Only the report module computes
numbers; regenerating every section of `summary.json` at HEAD from the stored
raw rows gives **identical** JSON for all eight sections (refmodel, production,
hparams, strategies, confirm, perf, jacobian, m7a).

### 0.3 Empirical reproduction at HEAD

A stratified random sample of stored tasks was recomputed at HEAD
(`baseline/repro_sample.py`, `baseline/repro_diff.py`; random seed 20261215):

| phase | sample | bitwise identical (timings excluded) |
|---|---|---|
| refmodel | 24 | 24 |
| strategies | 24 | 24 |
| confirm | 60 | **60** |
| hparams | 16 (+40) | 0 |
| production | 24 (+40) | 0 |

In `hparams` and `production` the data sets, starts and reference fits are
identical; the optimizer trajectories are not. The core changed between those
runs and its first commit (the kink finite-difference fallback with μ = 0 and
the Kaufman `form` argument were fixed after the runs). Magnitude, 40 tasks
per phase:

* TRF (analytic, Kaufman), guided or random start: max |Δθ| ≤ 5 × 10⁻⁷,
  relative ΔF ≤ 1.2 × 10⁻¹⁰, no classification change;
* TRF hyper-parameter grid, random start: 2–3 of 40 classification changes per
  configuration (Δχ² = 1 boundary crossings of a chaotic random-start path);
* historical and improved LM: trajectories diverge (up to 13 log units) from
  the same start: the LM path amplifies last-digit differences (one
  classification change in 40 for LM-hist guided, none for LMi).

Consequences:

1. The **confirmatory results, the strategies phase and the reference model
   are reproducible** bit for bit from committed code.
2. The development tables of `production` and `hparams` (e.g. "LM-hist random
   412", "tight selected 150/160") were produced by a pre-commit state that can
   no longer be reconstructed exactly. Their counts may change by a few units.
   Phase 8 reruns them from a clean SHA; the historical files are kept as they
   were.
3. The harness must record provenance in every row and refuse to mix rows of
   different code/configuration (implemented for Phase 8).

Evidence: `validation/results/scientific_consolidation/baseline/`.

## 1. Separated scientific diagnostics (schema v2)

**Defect reproduced.** With a Jacobian containing a zero column and a residual
orthogonal to the other columns, schema v1 returned
`validation_status = verified` together with
`identifiability_status = not_identifiable` and
`scaled_jacobian_condition = inf`: the overall status ignored identifiability.
Two further defects were found in the same path:

* when the estimator had no residual degrees of freedom the processors passed
  `dof=None` and `assess_point` replaced it by `len(r) − n_free`, which ignores
  the linear parameters (absorptivities, shifts) and invents degrees of freedom;
* `uncertainty_status` was only the technique's passthrough label (for OLS
  spectroscopy, `not_assessed`); nothing assessed whether the reported standard
  errors could be used.

**New structure** (`hmfit_core/optimization/validation.py`,
`optimization_validation_v2`). Six assessments, each with its own status and
reasons; a check that was not made is `not_assessed` and never counts as
favourable:

| assessment | statuses | inputs |
|---|---|---|
| numerical convergence | passed, passed_with_warnings, failed, not_assessed | optimizer flag, inner solver, objective improved, finite objective |
| physical/chemical feasibility | passed, failed, not_assessed | speciation, mass balances, non-negative concentrations, user bounds |
| local first-order optimality | first_order_satisfied, first_order_not_satisfied, not_assessed | Gauss–Newton Δχ² ≤ tol on free constants not held by a KKT-consistent active bound; not assessed when dof ≤ 0; round-off-level residuals (noise-free data) recognised |
| parameter identifiability | identifiable, weakly_identified, poorly_conditioned, not_identifiable, no_free_parameters, not_assessed | structural (rank of the column-scaled Jacobian, undetermined constants named from the null space), conditioning (cond > 10⁸), practical (linearized SE > 1 log unit) |
| uncertainty reliability | linearized, not_validated, unreliable, not_available, not_assessed | dof, identifiability, constants at active bounds, alternative minima, technique status |
| alternative minima | found, none_found, not_assessed | candidates within Δχ² < 1 among those the strategy explored |

`overall_status` (also written to `validation_status`):

* `failed`: numerical failure or infeasible result;
* `not_verified`: feasible, but the first-order test failed or could not be made,
  or feasibility was not assessed;
* `locally_verified_with_limitations`: the *fit* is converged to a local
  stationary point but a constant is not determined, the uncertainty cannot be
  used or an equally good minimum exists (limitations listed);
* `locally_verified`: every assessed property is favourable. The word
  *locally* is deliberate: a first-order test never certifies a global minimum.

Compatibility: the schema-v1 flat fields keep their names and meaning;
`upgrade_validation` converts a v1 dictionary (a v1 `verified` with a
non-identifiable or unassessed constant becomes
`locally_verified_with_limitations`). GUI and console show `validation_text`,
the XLSX sheet `Optimization_validation` uses `validation_rows`, and the JSON
result is the dictionary itself; all three are built from the same object
(tested). The processors now pass the estimator's dof unchanged and the
constant names.

End-to-end: the golden data set fitted with TRF and no regularization is
`locally_verified`, with a linearized SE(log K1) = 0.0157 equal to the
production SE (0.015698); with the golden smoothing configuration it is
`locally_verified_with_limitations (uncertainty: not_validated)`. The NMR
example is `locally_verified`; linearized SE within 6 % of the production SE
(the production NMR SE uses a different dof convention).

Tests: `tests/test_optimization_validation_schema.py` (17 cases: full rank,
null column, linear dependence, weak identifiability, poor conditioning, fixed
constants, active bounds, dof = 0, unknown dof, uncertainty not validated,
invalid balances, speciation failure, unassessed feasibility, numerical failure
vs limitation, alternative minima, stationary point with an undetermined
combination, round-off residual, v1 upgrade).

The practical threshold `WEAK_SE_LOG10 = 1` and the condition threshold are
reporting thresholds; §3 (`PRACTICAL_IDENTIFIABILITY_C15.md`) tests whether the
linearized SE is adequate for them.

## 2. Local-optimality tolerance (summary of `LOCAL_OPTIMALITY_CALIBRATION.md`)

**Protocol and campaign.**

* The protocol was registered (ab6a501) before any data were generated.
* Two amendments were registered before the data they affect were analysed:
  * §1.6, from the pilot;
  * §1.7, from the calibration set, before the confirmation set.
* 12 regimes × 60 data sets for each of the calibration and confirmation sets, about
  20 650 labelled points per set.
* Every point carries an independent reference: step-selected 5-point finite
  differences, multi-round refinement, a second-order check, and (amendment 2) a local
  ball reference.

**Decision (§2.3 of that document).**

* `GN_DCHI2_TOL` stays **10⁻³**: the registered rule selects no other value.
  * FP: 0.08 % on the calibration set, 0 % on the confirmation set.
  * FN: 1.0 % and 1.25 %.
* The heuristic active-bound treatment stays. The bounded Gauss–Newton variant has
  3× fewer FNs but one more FP, so it does not meet the registered replacement rule; it is
  recommended to the owner.
* The exact-fit threshold changes from 10³ ε to **10⁹ ε**, selected on both sets. Before
  the change, 85 % of converged noise-free fits failed the test.

**Limitation.** In weakly identifiable problems, the linear GN prediction can flag a
genuine minimum as not stationary: 38 % of the R04 minima fail. The identifiability
assessment flags these results anyway.

## 3. C15 identifiability (summary of `PRACTICAL_IDENTIFIABILITY_C15.md`)

**C15 is a practical-identifiability problem rooted in the design.** The original design
has 0.6 guest equivalents and 9 points.

* HG₂ and H₂G are nearly collinear: correlation 0.995–0.998.
* The profiles are open, flat or multimodal.
* 50–91 % of the data sets have several minima inside the 95 % region.

Multi-start removes the optimizer's share: the best minimum is reached in 86–100 % of the
data sets. It cannot remove the statistical part.

**Design fix:** at least 2 guest equivalents. This gives a condition number of 7–14,
closed profiles and 98–100 % recovery with a single start. The number of points matters
little, as about 1/√n.

The "60–79 for every method" statement is corrected: recovery is 9–94 of 200 depending on
the method.

## 4. C20 heteroscedasticity (summary of `HETEROSCEDASTICITY_C20.md`)

**Production's homoscedastic OLS SE is calibrated for C20.** SE/SD is 0.95–1.00 and
95 % coverage is 0.93–0.95. The 52/200 came from the old criterion, whose SE_pred used
only the noise floor and was 24× too small. With the correct SE_pred, 498–500 of 500 are
recovered.

* WLS with known variances is 1.4–3.3× more precise.
* The wild bootstrap reproduces the linearized SE at about 100× the cost.
* An unfloored IRLS variance model diverges in 4 % of low-noise sets; production's NMR
  IRLS has a floor.

No production formula was changed.

## 5. Production configuration and GUI (approved decisions; e1d2bbe)

| decision | implementation |
|---|---|
| TRF default for new Spectroscopy projects | `SpectroscopyTab._apply_new_project_defaults` (construction and *Reset*); NMR unchanged (Powell) |
| saved projects keep explicit settings | `load_config` applies the saved optimizer; a missing key still means Powell (`ModelOptPlotsState` default); a saved multi-start without `start_kind` keeps its Sobol 2p + 2 meaning (`_legacy_strategy_options`) |
| Local default, Auto experimental | unchanged |
| Multi-start: 5 starts | `start_kind="guided"` (default): user start + guided + 4 perturbations of ±1 log unit, the validated configuration; `start_kind="sobol"` explicit; unknown kinds are an error |
| CG/BFGS/SLSQP/basinhopping hidden for new projects, kept for old ones | unchanged (legacy items appear only when a project uses them) |
| NR default; solver selector in advanced options | *Advanced options* group (collapsed), opened automatically for a Levenberg–Marquardt project |
| own LM only in `validation/` | unchanged (`explicit_lm` rejected by the processors) |
| **Suggest initial values** | `hmfit_core.optimization.search.suggest_initial_values` and `hmfit_core.api.suggest_spectroscopy_initial_values` (reads the totals as the fit does, dummy guest, parameterization, reaction transform, fixed values, bounds); runs in a `FitWorker` thread; dialog with old → new values and the procedure; *Apply* writes the table; never starts a fit or touches results; logged, deterministic (no seed) |

Tests: `tests/test_suggest_initial_values.py`, which checks:

* the suggestion equals the fit's guided start;
* fixed constants and bounds are respected;
* Step by step, Non-cooperative and transforms are respected;
* it runs off the main thread, and a declined suggestion leaves the table unchanged;
* no fit is started;
* the legacy multi-start meaning is kept;
* *Reset* restores TRF.

`tests/test_analytical_varpro_optimization.py` was updated for the advanced-options group
and `start_kind`.

## 6. Full-refit bootstrap: failures, exclusion bias, conditional vs full search

### 6.1 Code audit (9683b54)

* The sequential and parallel paths call the same refit functions
  (`SpectroscopyTab._refit_from_data`, `NMRTab._refit_from_data`). Replicates run in the
  `bootstrap_full_refit` loop. The process pools of both processors serve only the legacy
  multi-start (`multi_start_parallel`) of the main fit.
* **The silent Nelder–Mead substitution is removed** (approved): a replicate the
  requested optimizer cannot refit is discarded and counted.
* Each run now records, in the report, the result (`bootstrap_accounting`) and the XLSX:
  * requested / executed / converged / valid / discarded replicates, with reasons and a
    finer `failure_detail`;
  * the failure fraction;
  * the optimizers requested and used;
  * the seed and its policy;
  * the refit strategy;
  * one record per replicate;
  * a two-sided sign test of whether the failed replicates' last iterates sit on one
    side of the valid median.
* **Finding: NMR accepts a finite refit whose optimizer reported no convergence;
  spectroscopy discards it.** This historical rule is kept, but the count
  (`n_valid_unconverged`) and a warning are now reported. Harmonizing the two is a
  decision for the owner.

### 6.2 Campaign

* `boot`: 3 scenarios × 2 noise levels × 40 data sets × 200 wild-bootstrap replicates
  (Rademacher, per titration point, HC1-rescaled residuals).
* The production refits are emulated: Powell with `maxiter` = 30 and `tol` = 10⁻⁸ (the
  GUI defaults), and TRF. Both start from θ̂, so the bootstrap is *conditional on the
  selected minimum*.
* They are compared with a *full-search* refit: θ̂ plus the guided start and 4
  perturbations, keeping the best. Development run:

| scenario/noise | refit | discarded % | sets with discards | failures on one side | 95 % percentile coverage | replicates in a worse minimum than full search | s / data set |
|---|---|---|---|---|---|---|---|
| C02, C04 (both noises) | Powell / TRF / full | 0 | 0/40 | – | 0.83–0.93 (n = 40) | 0 | Powell 256–361, TRF 5–6, full 49–58 |
| C15 low | Powell conditional | 0.05 | 1/40 | 0/0 | **0.48**/1/1 | **7671/8000** | 93 |
| C15 low | TRF conditional | 0.06 | 4/40 | 0/0 | 0.88/0.85/0.85 | 775/8000 | 15 |
| C15 low | TRF full search | 0.03 | 1/40 | – | 0.90/0.90/0.85 | – | 102 |
| C15 moderate | Powell conditional | 0.24 | 10/40 | 1/1 | 1/0.93/1 | 6992/8000 | 120 |
| C15 moderate | TRF conditional | 1.55 | 15/40 | **3/4** | 0.90/0.90/0.78 | 2136/8000 | 31 |
| C15 moderate | TRF full search | 0 | 0/40 | – | 1/1/1 | – | 207 |

Discard reasons: Powell's `maxiter` and TRF's function-evaluation limit.

### 6.3 Conclusions

* **Discarded replicates are not a material source of bias.**
  * Well-identified problems have none.
  * In C15 they are 0.03–1.6 %. In TRF at moderate noise they concentrate on one side
    (sign test, 3 of the 4 sets with enough failures), but discarding them changes the
    SD by less than 1 % (median SD valid / SD all = 1.00).
  * The new accounting and the sign-test warning make any larger case visible.
* **The bias that matters comes from the conditional design in weakly identifiable
  problems.**
  * With Powell (`maxiter` 30), the refit from θ̂ ends in a worse minimum than the full
    search in 87–96 % of the replicates, and the 95 % percentile interval of log β₁
    covers the truth in 48 % of the data sets at low noise.
  * TRF conditional refits are better: 10–27 % worse minima, coverage 0.78–0.90.
  * The full search covers 0.85–1.0, at 3–7× the cost of TRF conditional.
* **Which bootstrap HM Fit uses, and why.**
  * HM Fit keeps the *conditional* bootstrap: it refits every replicate from the
    selected minimum.
  * It answers "how variable is this minimum?". For identifiable problems it is
    identical to the full search (C02, C04: same replicates, 0 worse minima) and 10×
    cheaper.
  * It is not a statement about other minima; the alternative-minima assessment covers
    that.
  * For weakly identifiable fits (identifiability `weakly_identified` /
    `poorly_conditioned`, or alternative minima found), the conditional bootstrap
    under-covers. There, the full-search bootstrap or the profile likelihood of §3 is
    the appropriate tool.
* **Recommended (owner's decision):**
  * refit bootstrap replicates with TRF, now the default optimizer, instead of Powell
    with `maxiter` 30;
  * offer a full-search refit option when identifiability is weak.

  Neither is implemented in production in this phase.

## 7. Golden acceptance (summary of `GOLDEN_ACCEPTANCE_AUDIT.md`)

The 3 `scientific_acceptance` failures are identical on 2a5a84b and on the consolidated
branch, and pass on `main`. Bisection found two earlier corrections that expose them:

* **7124267:** an exact inner soft-penalty solve replaced a non-converged one. The basic
  fit's k went from 3.048 to 3.234, and the new value was checked independently.
* **79974cc:** the RMS now reported is that of the fitted model, no longer of an
  unconstrained projection that ignored the smoothing.

They are true negatives: α_smooth = 0.02 is about 2.5×10⁴ times the curvature of the data
at molar concentrations. References and tests are unchanged. A re-specification of the
advanced test configuration is proposed for approval; with α = 0 all three cases pass.

## 8. Definitive validation

**Validated SHA: `4d1e726d3b44295e698276b7c3b956c26a537509`.**

* **How it ran.** From a clean worktree, with the results outside the tree.
  * Steps: 2026-12-16 02:59–07:03 UTC, plus reruns of the driver-affected steps.
  * At the end the tree is byte-identical to the commit: 1206 tracked files, SHA-256
    checked.
  * Protocol, incidents and their handling: `REPRODUCIBILITY_PROTOCOL.md` §5.
* **Deliverables.** In `validation/results/scientific_consolidation/`:
  * `summary.json`, `execution_manifest.json`, `tracked_sha256.json`, `environment.txt`;
  * `scientific_consolidation.xlsx` (16 sheets);
  * `raw/` (gzip JSONL with manifests), `tables/`, `golden/`, `figures/`, `logs/`.

### 8.1 What the definitive run establishes

| phase | reproduction (original seeds) | independent confirmation (new seeds) |
|---|---|---|
| tests | default 1117 passed / 3 skipped / 21 xfailed / 0 failed; GUI offscreen 481 passed; acceptance: only the 3 documented golden cases; slow: §8.3 | – |
| Jacobian validation | identical | – |
| TRF and analytic Jacobian (confirmatory 4000 + 80) | identical | every method within its Wilson interval; e.g. TRF 5 guided 99.78 % → 99.58 %, TRF guided 98.22 % → 98.00 %, Powell guided 95.55 % → 95.60 %, Powell manual 71.8 % → 72.0 % |
| performance | ratios within 3 % (analytic Jacobian 3–47× faster than finite differences; Powell/TRF time 4–73×) | – |
| local-optimality tolerance | identical tables; τ = 10⁻³, heuristic, c = 10⁹ | FP 0/7566, FN 1.27 %; bounded FP 2, FN 0.25 %; same decisions |
| C15 | identical tables | the confirmatory and bootstrap campaigns again isolate C15 as the only weakly identified case |
| C20 | identical (≤ 10⁻¹⁵); floored IRLS added: 0 divergences | OLS SE/SD 0.96–1.00, cov 95 0.93–0.95; unfloored IRLS diverges in 13/500 |
| bootstrap | identical tables | C15 moderate, TRF conditional: 2.90 % discards (1.55 % before), side-concentrated in 6/8 testable sets; worse minima than the full search 13–28 % (TRF), 85–96 % (Powell); full search 0 discards |
| golden | identical in all three trees | – |

### 8.2 Differences found

1. **Analytical VarPro `production` and `hparams`.**
   * The definitive rows differ from the committed ones in M7a only.
   * The committed rows came from a pre-commit working tree (§0.3) and cannot be
     reproduced from any commit; the definitive rows are deterministic.
   * The counts change by 2–12 of 160–480; no conclusion changes.
2. **Independent bootstrap.** TRF-conditional discards in C15 at moderate noise rise from
   1.55 % to 2.90 %.
   * The effect on the spread stays negligible: SD(valid)/SD(all) = 1.00.
   * The sign test flags one-sided failures in 6 of the 8 sets with enough failures. This
     strengthens the §6 recommendation: TRF refits with a larger evaluation budget, or the
     full-search option for weakly identified fits.

### 8.3 Slow tests

See `REPRODUCIBILITY_PROTOCOL.md` §5.4–§5.5. Tiers 1 and 2 of the coverage campaign fail on
a pre-existing harness inconsistency (NMR cells without explicit unit weights; identical at
2a5a84b, absent on `main`). The run was stopped after 7 h at the owner's request: tier 3
had completed 54 of 130 cells (21 600 fits, all converged), and tiers 4 and 9 were not run.
The slow tier campaigns are therefore not part of this validation; they need their own
budgeted runs.
