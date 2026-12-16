# Reproducibility protocol

How the results of the scientific consolidation are produced and how to reproduce them.

## 1. Principles

* **Validated code is committed first.**
  * The definitive campaign runs on one commit, the *validated SHA*, recorded in full in
    `validation/results/scientific_consolidation/execution_manifest.json`.
  * It runs from a clean `git worktree` of that commit.
* **Results never live in the executed tree.**
  * Every harness writes to a directory given by an environment variable:
    `HMFIT_ANALYTICAL_OUT` and `HMFIT_CONSOLIDATION_OUT`.
  * At the end, the tree is checked byte-identical to the commit: `git status` is empty and
    the SHA-256 of every tracked file matches.
  * The results are committed afterwards, in a separate commit.
* **No cached results.**
  * Each campaign directory starts empty.
  * A checkpoint is bound by a manifest to the commit, its tracked changes, the phase, its
    configuration and the seed base.
  * Resuming with any of these changed is refused, and every row carries the run id.
* **Seeds are words of a `numpy.random.SeedSequence`**: `[seed base, phase, set, scenario,
  data set, ...]`, built from integers only (no Python `hash`). The seed bases:

  | base | used by |
  |---|---|
  | 7 212 614 | solver/optimizer audit (development data) |
  | 7 222 615 | analytical VarPro / TRF campaign (confirmatory data) |
  | 7 232 616 | scientific consolidation (calibration and confirmation sets, C15, C20, bootstrap) |
  | **7 242 617** | **independent confirmation** of the analytical VarPro / TRF campaign (new data) |
  | **7 252 618** | **independent confirmation** of the consolidation decisions (new data) |

  A base is never reused for another purpose.
* **Calibration and confirmation are separate.**
  * The tolerance of the local-optimality test was chosen on the calibration set and
    confirmed on a separate set.
  * The criteria were registered before the data existed: `LOCAL_OPTIMALITY_CALIBRATION.md`
    §1, amendments §1.6 and §1.7 with their timing.
* **Reproduction is distinguished from confirmation.**
  * *Reproduction* reruns the same seeds and must give the same conclusions; bitwise
    identity where the computation is deterministic.
  * *Independent confirmation* uses the new seed bases and must give the same decisions
    within statistical error.
* **Controlled parallelism.**
  * One BLAS/OpenMP thread per process (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`,
    `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` = 1).
  * `spawn` process pools with 30 workers on the 32-CPU machine.
  * The performance phase runs alone, with 8 workers.

## 2. Running the definitive campaign

```bash
git worktree add --detach /path/to/clean_tree <validated SHA>
OUT=/path/outside/the/tree
python validation/definitive_campaign.py --tree /path/to/clean_tree --out "$OUT" --workers 30
```

The driver refuses a dirty tree and an output directory inside it. It writes the following
to `$OUT`:

* `state.json`, the execution manifest, containing:
  * the SHA and branch;
  * `git status` at start and end;
  * the SHA-256 of every tracked file;
  * the SHA-256 of the input data under `tests/data`;
  * thread settings, workers and seed bases;
  * for each step: the exact command, environment overrides, start time, duration and
    return code;
  * the final tree check.
* `environment.txt`: OS, kernel, CPU (`lscpu`), memory, Python, NumPy/SciPy and their
  BLAS/LAPACK configuration, `threadpoolctl` information, `pip freeze`, thread
  environment, and the processes running at the start.
* `logs/<step>.log` and `tests/*.xml` (JUnit).
* The campaign directories:
  * `analytical_varpro/` (original seeds);
  * `analytical_varpro_independent/`;
  * `scientific_consolidation/` and `scientific_consolidation_independent/`;
  * `golden/`.

  Each has `raw/<phase>.jsonl` with `raw/<phase>.manifest.json`, plus `tables/`.

Steps, in order. The campaign is resumable: completed steps are skipped.

1. Tests, each with its own `--basetemp` outside the tree and no pytest cache:
   * the default selection;
   * the GUI tests offscreen (`-m gui`);
   * the slow tests (`-m slow`);
   * the scientific-acceptance tests (`-m scientific_acceptance`). Their 3 known failures
     are expected; see `GOLDEN_ACCEPTANCE_AUDIT.md`.

   Since 1535e23 a test step passes only if its JUnit file shows 0 errors and no failure
   outside the 3 documented golden cases; the return code alone is not enough.
2. Analytical VarPro / TRF campaign, original seeds:
   * Jacobian validation;
   * reference model;
   * M7a LM diagnosis (it reads the starts written by the reference model);
   * TRF hyperparameters;
   * production engine: TRF vs Powell, analytic vs finite-difference Jacobian;
   * Local / Multi-start / Auto strategies;
   * the confirmatory campaign: 4000 data sets plus 80 deterministic starts.
3. Consolidation campaigns:
   * local-optimality calibration and confirmation sets, with the local (ball) reference of
     amendment 2;
   * C20 heteroscedasticity;
   * bootstrap refits;
   * C15 profiles and design.
4. Independent confirmation, new seed bases:
   * the 4000 + 80 confirmatory campaign;
   * the local-optimality confirmation set and its ball reference;
   * C20;
   * bootstrap.
5. Performance, alone on the machine.
6. Golden acceptance audit on `origin/main`, on `2a5a84b` (the branch before the
   consolidation fixes) and on the validated tree.
7. Reports: `summary.json` of each campaign and the tables of
   `validation/consolidation_analysis.py`.

## 3. Assembling the deliverables

`validation/results/scientific_consolidation/` holds:

* `summary.json` and `execution_manifest.json` (a copy of `state.json` without the
  per-file hashes, which are kept in `tracked_sha256.json`);
* `environment.txt`;
* `scientific_consolidation.xlsx` (16 sheets);
* the compressed raw rows (`raw/*.jsonl.gz`);
* figures, tables and the scripts that produced them.

`validation/consolidation_report.py` assembles them from `$OUT`.

## 4. Known limits of reproducibility

* **Bitwise identity holds for deterministic computations on the same machine and
  library build.** Phase 0 re-ran a sample of the previous campaign at a later commit:
  * confirmatory, strategies and reference-model rows were identical;
  * the TRF hyperparameter and production rows differed by ≤ 5×10⁻⁷ in θ, from changes
    in the code between the two commits.

  SciPy's TRF and the LM paths amplify last-bit differences in the start or Jacobian on
  flat valleys. Conclusions are therefore stated as rates with Wilson intervals, not as
  bitwise equalities.
* **Timings depend on the machine and its load.** The performance phase runs alone and
  is reported as medians with the environment.

## 5. Execution record of the definitive campaign

**Validated SHA:** `4d1e726d3b44295e698276b7c3b956c26a537509`.

* **Worktree:** `git worktree add --detach /mnt/HDD_4TB/hmfit_validated_4d1e726 4d1e726`.
* **Output:** `/mnt/HDD_4TB/hmfit_definitive_4d1e726`, outside the tree.
* **Run:** 2026-12-16 02:59 → 07:03 UTC (4.1 h of steps), 30 workers, Python 3.14.10,
  NumPy 2.4.2, SciPy 1.17.1 (scipy-openblas), AMD Ryzen 9 7950X (32 logical CPUs).
* **Tree check at the end:** `git status` empty; SHA-256 of all 1206 tracked files identical
  to the start (`tree_unchanged` in `execution_manifest.json`).

### 5.1 Incidents and how they were handled

The first pass exposed three defects in the **driver** (`validation/definitive_campaign.py`).
None is in the code under test.

| # | defect | effect in the first pass | handling |
|---|---|---|---|
| 1 | `--basetemp=<out>/pytest_tmp/<x>`: pytest creates the base temp but not its parent | every test using `tmp_path` errored: 325 in the default selection, 220 GUI, 5 slow, 3 acceptance | the parent directory was created and the four test steps were rerun with the same commands on the same worktree |
| 2 | `av_m7a` was ordered before `av_refmodel`, whose starts it reads | `KeyError`, step failed; `av_report` failed as a consequence | rerun after `av_refmodel` |
| 3 | test steps were judged by return code only; acceptance accepts rc 1 | the acceptance step was marked *done* although its 3 golden tests had **errored** (not run) | entry moved to `superseded_steps` in `state.json` with the reason; step rerun |

All the other steps were unaffected: the campaigns do not use `tmp_path`.

* **Driver fix.** 1535e23, committed after the validated SHA: create the parent, order
  `m7a` after `refmodel`, judge test steps by JUnit. The reruns used the driver of the
  validated SHA itself, so no code other than the validated commit was executed.
* **Interventions.** The manual interventions (directory creation, the reset of the
  acceptance entry, the reordering of the slow tests to the end) are recorded under
  `manual_interventions` in `state.json`.
* **Logs.** The logs of the first pass are kept: `driver.log`, and `driver_rerun*.log` for
  the reruns.

### 5.2 Reproduction against the development results

| campaign | comparison | result |
|---|---|---|
| local-optimality calibration and confirmation (labels, both variants, all τ, c) | table entries | **identical** (2489/2489 each) |
| C15 profiles; C15 design | table entries | **identical** (117/117; 1362/1362) |
| bootstrap (240 data sets × 3 refits) | table entries | **identical** (389/389) |
| C20 | table entries | identical up to summation order (≤ 10⁻¹⁵ relative); the floored IRLS variant is new |
| analytical VarPro: Jacobian validation, reference model, strategies, confirmatory 4000 + 80, M7a diagnosis | summary sections | **identical** |
| analytical VarPro: production engine and TRF hyperparameters | summary sections | **differ, only in M7a**: e.g. TRF-analytic random 455 → 458 of 480; LM-hist random 411 → 419 |
| performance | medians | ratios within 3 % (one cell 15 %) |
| golden audit (main, 2a5a84b, validated) | k, RMS, ratio | **identical** |
| test suites | counts | default 1117 passed, 3 skipped, 21 xfailed; GUI offscreen 481 passed; acceptance: exactly the 3 documented failures |

**Why production and hparams differ.** §0.3 of `SCIENTIFIC_VALIDATION_CONSOLIDATION.md`
predicted it: the committed rows were produced by a pre-commit working tree. The definitive
values are deterministic, and the cause was checked:

* one M7a task was recomputed twice on clean aa1ba62 and twice on 4d1e726, and all four
  agree bit for bit with the definitive row;
* the committed row is not reproducible from any commit.

On M7a, a protonation model with a constant driven to its bound, the historical LM path
amplifies last-digit differences (traces agree to 10⁻¹⁴ up to iteration 7, then separate).
The definitive rows replace the committed ones as the reference; the conclusions do not
change.

### 5.3 Privacy of the committed environment

`environment.txt` in the results directory is a redacted copy
(`consolidation_report.redact_environment`): the host name and the names of the other
processes running at start are removed, and their CPU and memory shares are kept. The
unredacted file remains in the campaign directory.

### 5.4 Pre-existing defect found by the slow tests

`tests/test_coverage_campaign_smoke.py::test_full_campaign_tier[1]` and `[2]` fail in
seconds with `ValueError: NMR coverage is unavailable for nmr-11-8-iid1-rec: explicit unit
weights required`.

* Same failure at 2a5a84b. Neither file changed since then.
* Absent on `main`, where the test does not exist.
* The coverage campaign (an earlier stabilization phase, commit 23633ff) made NMR coverage
  require explicit unit weights, but the tier 1–2 grid cells were never given them.

This is a defect of the validation harness of that campaign, not of HM Fit. It is reported
for the owner; the test is not changed here. Tiers 3, 4 and 9 run for hours; their result
is in §5.5.

### 5.5 Slow tests: stopped, partial result

The third rerun of `pytest_slow` (`logs/driver_rerun3.log`) started at 2026-12-16 06:20 UTC
and was stopped at 13:24 UTC, at the owner's request, because its remaining runtime was
open-ended (more than a day).

| tier | result |
|---|---|
| 1, 2 | failed: the pre-existing defect of §5.4 |
| 3 (130 cells) | interrupted: 54 cells complete (36 × 500 and 18 × 200 replicates, 21 600 fits, all `fit_ok`); one cell partial (`uvvis-12zero-15-iid-rec~fr`, 136/500); 75 not started |
| 4 (96 cells), 9 (5 cells) | not run |

* Tier 3 slowed from about 12 cells per hour to about 2 per hour as it reached the heavier
  cells.
* No JUnit file was written, so the step has no verdict; `state.json` records it as
  `interrupted`, with the stop in `manual_interventions`.
* The validated tree was still clean at the stop (HEAD 4d1e726, empty `git status`).
* The partial cell files are not committed: they are coverage estimates of an incomplete
  tier and stay in the campaign directory.

**Rule for later campaigns.** `pytest -m slow` is not part of the definitive validation
gate. Each coverage tier is a separate campaign with its own budget, run on purpose with
`pytest -m slow -k "tier and N"` and a time limit. The gate is the default suite, the GUI
suite and the acceptance suite (§2).
