# Newton–Raphson: overhead-reduced path and exact solution cache

**Status:** integrated into `fix/stability-consolidation-phase1-3` from `perf/nr-fast-path` with the author's approval, after the safety review of §7. Not merged into main. The IRLS confirmatory campaign stays suspended at `d43fc7b` and has **not** been run with this code. Mixing its rows with rows from this implementation requires an equivalence and provenance strategy approved by the author (proposal in §6).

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
- the same LAPACK kernel (`_umath_linalg.solve1`, which `numpy.linalg.solve` itself calls, under the same `errstate`). These are private NumPy interfaces, so they are checked at import (§7.1);
- `sqrt(x·x)` in place of `numpy.linalg.norm(x, 2)`, which is how NumPy computes that norm for real 1-D arrays;
- `clip(c, 1e-300, ∞)` is omitted because it is the identity: concentrations are kept ≥ 1e-14.

**Every other situation returns `None`, and the reference re-solves that point from the start, so its behaviour is preserved exactly.** These situations are:
- a singular Jacobian;
- the Gauss–Newton fallback;
- non-finite constants or values;
- non-convergence;
- any exception.

The path can be turned off with `NewtonRaphson.fast_path = False`. If NumPy's private entry points are missing or behave differently, it is off automatically (§7.1).

**What it does not change:** balance equations, formulation, tolerances, initial conditions, line search, convergence criteria, fallbacks and outer objectives. No new dependencies (no JAX, Numba or C++).

## 3. Equivalence (`validation/stage_nr_fast_equivalence.py` → `validation/results/nr_fast/equivalence.json`)

Reference and fast path are compared on the same inputs.

**Two kinds of equivalence are distinguished in this document:**
- **Binary identity:** same dtype, shape and bytes of arrays, and the same IEEE-754 bit pattern of scalars, so −0.0 ≠ 0.0.
- **Numerical equality:** equal values, e.g. `numpy.array_equal`.

Everything claimed "bitwise" here is binary identity. The first version of the harnesses (results of §§3 and 5) compared numerical equality. In these outputs that coincides with binary identity, because concentrations are positive or +0.0 from underflow, never −0.0, and NaN only occurs in exceptions. Even so, the comparison was redone in binary (§7.3).

Required binary identity:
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

**Behaviour** (after the review of §7.2):
- Hits return copies and update `graph.set_last_solution` with the same aliasing as a real solve. With no non-absorbing species, the absorbing matrix *is* the full matrix, as in a solve.
- Exceptions are not cached.
- The cache is active only in the thread that opened the context.
- It is bypassed when per-solve diagnostics are on.
- The key includes the numerical path (fast or reference).
- LRU limited by an **estimate** of the cache's own data: entries, problem keys and a fixed per-entry overhead; 64 MB by default, ≈ 2.2 KB per entry for 12 points and 4 species. It is not a strict limit on the memory of the process.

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

## 6. Decision

- **Integrated** into the consolidation branch, with the author's approval and after the review of §7:
  - fast path on by default;
  - cache limited to `bootstrap_full_refit`, without widening its scope.
- **IRLS campaign:** stays suspended. With this code the remaining work (≈ 155 CPU-h counted by `seconds`) would fall to about 55–65 CPU-h.
- **Cross-provenance equivalence procedure:** prepared and fixed, not run: `IRLS_PROVENANCE_EQUIVALENCE.md`.
- **Not proposed:** vectorizing points or warm-starting (they change rounding), Numba, JAX or C++, or more workers on this machine.

## 7. Safety review before integration (author's conditions)

### 7.1 NumPy compatibility

`_probe_fast_linalg` runs at import. It only enables the fast path if all of the following hold:
- `_umath_linalg.solve1` and `_raise_linalgerror_singular` exist;
- `solve1` accepts `signature='dd->d'`;
- it returns the same bytes as `numpy.linalg.solve` on 2×2 and 3×3 systems;
- it raises `LinAlgError` for a singular matrix under the same `errstate`.

Otherwise `_FAST_SOLVE1 = None` and every solve uses the reference implementation. No new dependencies.

Tests (`tests/test_nr_fast_path.py`):
- missing module, missing function, missing handler, no `signature` keyword, wrong values, and no error on singular systems: all rejected;
- the real interfaces are accepted;
- with the interfaces unavailable, solves go through the reference and are identical in binary.

### 7.2 Cache scope and safety

The original design had a process-wide active cache: a bootstrap in one thread would have activated it for another thread's solves. Results would still have been identical, but the scope was not limited.

It is now thread-local (`threading.local`):
- each context is visible only in the thread that opens it;
- a nested context in the same thread reuses the outer cache;
- state is restored on exit, also after an exception.

HM fit runs each bootstrap's replicas in the thread that calls `bootstrap_full_refit`. That holds in the GUI and the campaign (one process per worker), so the scope covers exactly the bootstrap.

Memory accounting now includes the per-problem keys and a fixed overhead per entry, and drops a problem when its last entry is evicted.

New tests (`tests/test_nr_solution_cache.py`, 14 tests):
- concurrent contexts in two threads, opened at the same time, isolated;
- nested contexts, and restoration after an exception (also nested);
- an ordinary fit in another thread is unaffected;
- invalidation for one ulp in the totals, tolerance, iterations, step, backtracking, non-absorbing species, model setting, in-place change of `ctot`, and the numerical path;
- diagnostics kept (the cache is bypassed);
- aliasing without non-absorbing species;
- accounting consistency and eviction of problems;
- the campaign's whole bootstrap identical in binary with and without the cache.

### 7.3 Final equivalence and benchmark

**Estimator unchanged.** Neither the fast path nor the cache touches:
- the estimator, tolerances, initial conditions, stop states or objective functions;
- the original solver (`_solve_single_nr_reference`).

**Binary equivalence:** the fast path's operations did not change in this review; only the interface lookup and the comparison did. So the 53 826-point run was not repeated. A reduced run with binary comparison was done instead (`equivalence_binary_n40.json`):
- 43 groups, 1839 vectors and 18 999 points;
- 325 points through the reference fallback and 315 exceptions;
- **0 differences**.

**Benchmark after the corrections** (`benchmark_quick_after_safety.json`, `combined_bootstrap_pilot_after_safety.txt`; binary comparison of every output except timing fields, **no differences**):

| Workload | Speedup |
|---|---:|
| Solver | 2.57× / 2.52× |
| NMR IRLS fits | 2.29× / 2.38× |
| IRLS replicas | 2.21× / 2.36× |
| Bootstrap realization with cache, p11 / p12 | 2.76× / 2.34× |

The advantages are preserved.
