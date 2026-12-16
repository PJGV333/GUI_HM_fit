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
