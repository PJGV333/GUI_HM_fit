# Newton–Raphson: overhead-reduced path and exact solution cache

**Branch:** `perf/nr-fast-path`, derived from `fix/stability-consolidation-phase1-3`. Not merged. The IRLS confirmatory campaign stays suspended at `d43fc7b` and has **not** been run with this code. Mixing its rows with rows from this implementation requires an equivalence and provenance strategy approved by the author (proposal in §6).

## 1. Motivation

Profiling of the campaign (one realization each of p11-hetero and p12-hetero, `cProfile`):
- the equilibrium solver `NewtonRaphson._solve_single_nr` takes ~92–93 % of the time;
- shift projection takes ~4 %;
- Powell's own bookkeeping ~1 %; replica SE ~1 %; provenance checks < 0.1 %.

The solver's cost is NumPy dispatch overhead on 2×2–3×3 systems (`norm`, `all(isfinite)`, `clip`, `linalg.solve` wrappers and `errstate`), not arithmetic.

## 2. Change 1 — fast path (`hmfit_core/solvers/nr_conc.py`)

`_solve_single_nr` dispatches to `_solve_single_nr_fast`. The original body is kept, unchanged, as `_solve_single_nr_reference`; it only gains an optional diagnostics log, which is off by default.

**The fast path reproduces the reference along the damped-Newton steps accepted by backtracking.** It performs the same floating-point operations in the same order:
- the same equations, initial point, tolerance, step limit and backtracking;
- the same LAPACK kernel (`_umath_linalg.solve1`, which `numpy.linalg.solve` itself calls, under the same `errstate`);
- `sqrt(x·x)` in place of `numpy.linalg.norm(x, 2)`, which is how NumPy computes that norm for real 1-D arrays;
- `clip(c, 1e-300, ∞)` is omitted because it is the identity: concentrations are kept ≥ 1e-14.

**Every other situation returns `None`, and the reference re-solves that point from the start, so its behaviour is preserved exactly.** These situations are:
- a singular Jacobian;
- the Gauss–Newton fallback;
- non-finite constants or values;
- non-convergence;
- any exception.

The path can be turned off with `NewtonRaphson.fast_path = False`. If NumPy's private entry points do not exist, it is off automatically.

**What it does not change:** balance equations, formulation, tolerances, initial conditions, line search, convergence criteria, fallbacks and outer objectives. No new dependencies (no JAX, Numba or C++).

## 3. Equivalence (`validation/stage_nr_fast_equivalence.py` → `validation/results/nr_fast/equivalence.json`)

Reference and fast path are compared on the same inputs. Required bitwise identity:
- absorbing-species and all-species concentration matrices;
- final balance-residual norm and iteration count per point;
- exception type and message;
- whether the point needed the fallback.

Coverage:

| Dimension | Values covered |
|---|---|
| Stoichiometries | 1:1, 1:2, 2:1, 1:3 and 2:2 family; three reagents with five complexes (literature-type model) |
| Concentration scales | 1 M, 1 mM and 1 µM |
| Zero totals | Rows with zero guest, zero host, and all-zero rows |
| Constants | Weak to strong (±2.5 log around a reference value), extremes ±8 log, 14 and −6 |
| Model settings | Free, Step by step and Non-cooperative |
| Conditioning | Very strong binding at the equivalence point |
| Non-finite constants | inf, NaN, and 10^400 |

**Result: 43 case groups, 5199 constant vectors, 53 826 points.**
- 52 856 points went through the fast path and 970 through the reference fallback (mostly Gauss–Newton in 1:3 and 2:2).
- 888 exceptions, all identical.
- **0 mismatches.**

The maximum relative balance residual is about 1e-4 at the µM scale. This is the known effect of the solver's absolute tolerance 1e-10 (see `DERIVATIVES_DESIGN.md`) and is identical in both paths.

**Singular Jacobian:** it is not reachable from valid models, because each component's free species contributes 1 to the diagonal. The `LinAlgError` route is therefore tested by fault injection (`tests/test_nr_fast_path.py`): it gives the same result as the reference.

**Identity on these inputs is evidence, not a universal proof.**

## 4. Change 2 — exact-key solution cache, limited to full-refit bootstraps

The equilibrium solution depends only on the problem and the constants, not on the shifts, weights or replica. `bootstrap_full_refit` now runs its loop (unchanged) inside `equilibrium_solution_cache()`.

**Key — no rounding:**
- dtype, shape and bytes of the numeric constants after the model-settings transform;
- the totals, model matrix and non-absorbing indices;
- `tol`, `max_iter`, `max_step` and `max_backtrack`.

The problem part of the key is stored once per problem.

**Behaviour:**
- Hits return copies and update `graph.set_last_solution` with the same aliasing as a real solve.
- Exceptions are not cached.
- LRU bounded at 64 MB (≈ 2.2 KB per entry for 12 points and 4 species); thread-safe lock.
- Inactive outside the context.

Tests in `tests/test_nr_solution_cache.py`:
- identity, including new instances;
- mutating the returned arrays does not affect the cache;
- one ulp in the totals, a different tolerance, step or backtracking limit, a different model setting, or in-place changes to `ctot` all miss;
- exceptions are not stored;
- the byte bound evicts entries;
- the graph side effect;
- the campaign's full bootstrap is identical with and without the cache.

**Evaluation** (`validation/stage_nr_cache_eval.py` → `cache_eval.json`, on top of the fast path, pilot seeds):

| Workload | Hits (process-wide) | Extra speedup | Peak memory |
|---|---:|---:|---:|
| 1:1 IRLS fit | 43 % | 1.54× | 0.4 MB |
| 1:1 bootstrap pilot (B=10) | 67 % | 2.36× | 3.1 MB |
| 1:2 IRLS fit | 2 % | none (0.99×) | 1.1 MB |
| 1:2 bootstrap pilot (B=4) | 25 % | 1.26× | 7.7 MB |

Hits come mostly from Powell's bounded line search, whose golden-section points do not depend on the data, repeated across IRLS cycles and replicas. For a single 1:2 fit there is no advantage, so the cache is not enabled for normal fits.

## 5. Before/after (`validation/stage_nr_fast_benchmark.py` → `benchmark.json`; `combined_bootstrap_pilot.txt`)

Setup:
- one process, `nice 10`, single-thread BLAS;
- median of 3–5 runs, alternating reference and fast in the same process;
- whole-operation wall time, with the machine free of the campaign.

**Every workload compares the complete outputs bitwise, all keys except timing fields:**
- constants, predictions, SE and covariance, IRLS weights and cycles;
- stop reason and optimizer success.

**There were no differences in any workload.** Constants, predictions, SE and convergence states are therefore the same before and after.

| Workload | Before | After | Speedup |
|---|---:|---:|---:|
| Solver, 300 calls, 1:1 / 1:2 | 0.645 / 0.857 s | 0.250 / 0.344 s | 2.58× / 2.50× |
| NMR fit p11-hetero, unit / IRLS | 0.185 / 0.668 s | 0.088 / 0.298 s | 2.10× / 2.24× |
| NMR fit p12-hetero, unit / IRLS | 0.816 / 12.13 s | 0.364 / 5.30 s | 2.24× / 2.29× |
| NMR fit c12-weak, unit / IRLS | 0.446 / 1.924 s | 0.205 / 0.825 s | 2.18× / 2.33× |
| NMR literature r09a-r1-5sp (5 constants, IRLS) | 18.54 s | 7.97 s | 2.32× |
| IRLS replicas p11-hetero (10) / p12-hetero (4) | 2.46 / 5.33 s | 1.14 / 2.37 s | 2.15× / 2.25× |
| UV-Vis golden 1:1, seeds 1 and 3 | 0.45 / 0.37 s | 0.41 / 0.42 s | 1.11× / 0.88× (noise: the solver is not the bottleneck) |
| UV-Vis 1:2 step by step | 1.72 s | 1.05 s | 1.63× |
| **Bootstrap realization, fast path + cache:** p11-hetero B=10 / p12-hetero B=4 | 6.86 / 14.68 s | 2.35 / 6.42 s | **2.91× / 2.29×** |
| Per replica, p11 (element / row) | 0.265 / 0.298 s | 0.087 / 0.094 s | ≈3.1× |
| Per replica, p12 (row) | 1.227 s | 0.523 s | 2.35× |

**Regressions:**
- Full suite (`OPENBLAS/OMP_NUM_THREADS=1`): **827 passed, 0 failed, 3 skipped, 8 deselected, 16 xfail** (the same 16, no unexpected passes). 5 min 55 s, against 16–22 min earlier on a loaded machine.
- Scientific acceptance run separately: the **3 known failures** remain, threshold unchanged.

## 6. Decision and proposals for the author

- **Proposed for integration** into the consolidation branch: fast path on by default, plus the cache limited to `bootstrap_full_refit`. Both are bitwise identical on everything tested and keep the estimator.
- **IRLS campaign:** at about 2.3–3× per realization, the remaining work (≈ 155 CPU-h counted by `seconds`) would fall to an estimated ~55–65 CPU-h. Continuing with this code needs the author's authorization and one of these:
  1. **Equivalence before mixing:** re-run with the new code, in a new directory and from a frozen worktree of the new commit, a pre-fixed sample of already completed realizations (e.g. reps 0–4 of each cell, 30 realizations). Require byte-for-byte identity of the `methods` records (excluding `seconds`), then document an amendment that admits both provenances. If any record differs, do not mix.
  2. **Restart:** run the whole campaign with the new code in a new directory, keeping the existing 250 realizations as a non-confirmatory record.
- **Not proposed now:** vectorizing points or warm-starting (they change rounding, so they are not bitwise identical), Numba/JAX/C++, or more workers on this machine.
