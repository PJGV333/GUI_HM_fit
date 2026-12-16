# Reproducibility protocol

How the results of the scientific consolidation are produced and how to reproduce them.

## 1. Principles

* **Validated code is committed first.**
  * The definitive campaign runs on one commit, the *validated SHA*, recorded in full in
    `validation/results/scientific_consolidation/definitive/execution_manifest.json`.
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
2. Analytical VarPro / TRF campaign, original seeds:
   * Jacobian validation;
   * M7a LM diagnosis;
   * reference model;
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
