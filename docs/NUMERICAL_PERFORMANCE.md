# Numerical performance, adaptive computing and bootstrap

Branch `feat/analytical-varpro-optimization`.
* Reference state: fd874b7 (`validation/results/numerical_performance/baseline_fd874b7.json`).
* Final measurements: `final_37d7d13.json`.
* Summary: `summary.json` and `summary.csv`.
* Test-time ledger: `test_time_ledger.csv`.

All timings were taken on one machine, with single-thread BLAS
(`OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1`):
* Ryzen 9 7950X, 16 cores / 32 threads, Linux 7.3;
* Python 3.14.10, NumPy 2.4.2, SciPy 1.17.1, scipy-openblas 0.3.31.dev.

They are single small benchmarks, not statistical distributions of timings. Differences below
about 10% are within run-to-run noise.

## 1. What changed, by phase

| Phase | Change | Document | Commit |
|---|---|---|---|
| 0 | Baseline benchmark of the reference state, in a separate worktree | this file §2 | (results only) |
| 1 | New Spectroscopy projects use **unconstrained OLS/WLS absorptivities**. Adds a negative-absorptivity diagnostic. Golden acceptance uses α_smooth = 0, and a regression test keeps α = 0.02 | `docs/GOLDEN_ACCEPTANCE_AUDIT.md`, CHANGELOG | 3de05da |
| 2 | Acid-base: one least-squares solve with many right-hand sides per group of channels; extended to NMR | `docs/ACID_BASE_ANALYTICAL_JACOBIAN.md` §2 | dcbd902 |
| 3 | Acid-base UV-Vis/NMR (imposed pH): analytic protonation Jacobian with a one-entry speciation cache, through SciPy TRF | `docs/ACID_BASE_ANALYTICAL_JACOBIAN.md` §3 | 0bf6fd1 |
| 4 | Exact QR row reduction of the projected residual (acid-base, unconstrained Spectroscopy) | `docs/EXACT_QR_REDUCTION.md` | 6e7aa7d |
| 6 | Resource detection, worker policy, replicate runner | `docs/ADAPTIVE_PARALLELISM.md` | 8be670d |
| 5 (+6) | Standard / Robust full-refit bootstrap, unified acceptance, per-replicate seeds, picklable refits, GUI controls, long-run dialog | `docs/BOOTSTRAP_STRATEGIES.md` | 8c98e8f |
| 7 | Per-module profiling; acid-base serialization fast path | §3 | 37d7d13 |
| 8 | Native-code assessment: no profitable candidate yet | `docs/NATIVE_ACCELERATION_ASSESSMENT.md` | (docs) |

Phases 5 and 6 were committed in two parts: the infrastructure first, then the bootstrap
integration that uses it.

## 2. Before / after (measured)

| Quantity | Before (fd874b7) | After | Ratio |
|---|---|---|---|
| Acid-base residual (41 pH × 301 λ, 6 pKa) | 6.89 ms | 0.26 ms | 27× |
| Acid-base Jacobian | 48.9 ms (forward differences) | 1.60 ms (analytic) | 31× |
| Acid-base fit, TRF | 0.271 s | 0.0063 s (analytic + QR) | 43× |
| Acid-base full-refit bootstrap, per replicate | 155 ms | 3.0 ms | 52× |
| `run_acid_base` including figures | 0.76 s | 0.43 s | 1.8× |
| Spectroscopy fit, same estimator (soft penalty μ = 0 → unconstrained + QR), 28 × 301, 3 constants | 0.0425 s | 0.0169 s | 2.5× |
| Spectroscopy fit, previous default (soft penalty μ = 10^−2, finite differences) → new default (unconstrained + QR) | 0.284 s | 0.0169 s | 17× (different estimator, see §4) |
| Spectroscopy fit, soft penalty μ = 10^−2 (path unchanged) | 0.284 s | 0.288 s | 1.0× (noise) |

### Bootstrap execution at the final commit (measured)

Spectroscopy full refit, 21 × 151, 2 constants, B = 200.

| Configuration | Wall time |
|---|---|
| Powell, 1 process | 78.2 s |
| Powell, 2 workers | 41.3 s (1.89×) |
| Powell, 4 workers | 23.7 s (3.30×) |
| Powell, Auto (15 workers) | 11.4 s (6.84×) |
| TRF Standard, 1 process / Auto (stays sequential) | 1.16 s / 1.15 s |
| TRF Robust, 1 process | 9.5 s (8.2 × Standard) |
| TRF Robust, Auto (15 workers) | 3.4 s |

The samples were identical in every configuration of the same strategy.

### Estimated, not measured

* Speed-up with 2 or 4 workers on 2- or 4-core university PCs. Expect roughly the 2- and 4-worker
  rows above, minus SMT and frequency effects. Auto chooses 1 worker on 2 cores and 3 on 4 cores.
* The cost of Robust with Powell: about 5–8× Standard, from the TRF ratio and Powell's
  per-start cost.

## 3. Bottlenecks after the changes (Phase 7)

Source: `validation/profile_modules.py`, `profile_modules.json`. Ranked by the share of a
typical small run.

1. **Figure rendering (matplotlib).** 55–60% of a Spectroscopy TRF, acid-base or potentiometry
   run (0.15–0.37 s). It is not numerical.
2. **Per-point Newton–Raphson speciation** in Powell fits:
   * 84% of an NMR binding fit (3.0 s; 24 510 point solves of about 99 µs);
   * 42% of a Spectroscopy Powell fit.

   The cost is mostly Python overhead around small linear systems.
3. **Kinetics ODE integration** (SciPy BDF): about 90% of a kinetics fit. Each finite-difference
   Jacobian needs p + 1 integrations.
4. **Acid-base result serialization.** 25% of `run_acid_base` before this phase. Fixed: a list
   of plain scalars is copied in one step, with identical output. 0.667 → 0.504 s.
5. **Linear algebra in acid-base and Spectroscopy TRF.** Below 10% after Phases 2–4.

## 4. Physicochemical results

* **Acid-base.** Fitted pKa and SE are equal to the reference within 6 × 10^−11 with the
  finite-difference, analytic and analytic + QR paths. The fit uses the same nfev (5).
* **Spectroscopy, unchanged estimators.** Soft penalty and soft bound give bitwise the same θ as
  the reference.
* **Spectroscopy, new default (unconstrained OLS/WLS) for new projects.** This is a different
  estimator from the previous soft-penalty default; it is approved and documented in the
  CHANGELOG and in `docs/GOLDEN_ACCEPTANCE_AUDIT.md`.
  * It equals soft penalty with μ = 0 within 2 × 10^−11.
  * Saved projects keep their estimator.
  * Negative absorptivities are now reported, not prevented.
* **Golden cases.** Advanced configuration at α_smooth = 0, same data, seeds, bounds and
  criterion. Excessive smoothing (α = 0.02) is detected by a dedicated regression test, and
  the references are unchanged.
* **Bootstrap.**
  * Per-replicate seeds change the draws for a given seed but not the distribution.
  * NMR now discards unconverged replicates, as Spectroscopy and acid-base already did.
  * On the benchmark, Robust and Standard standard errors agree to 5 digits.

## 5. Routes that cannot use the QR reduction or the analytic acid-base Jacobian

* **QR reduction is not used** with:
  * soft penalty, soft bound or NNLS absorptivities;
  * smoothing;
  * per-point weights;
  * NaN masks, or channels with different valid rows;
  * known pure signals (acid-base);
  * n_w ≤ m;
  * Powell and other non-TRF optimizers (no residual vector);
  * NMR binding (per-signal designs);
  * kinetics and potentiometry.

  See `docs/EXACT_QR_REDUCTION.md` §2.
* **Analytic acid-base Jacobian is not used** for:
  * potentiometry (implicit pH);
  * mixed pKa / log β naming;
  * rank-deficient designs (finite-difference fallback).

## 6. Further optimizations (proposals, not implemented)

> **Update (pre-merge phase).** Implemented since:
> * NR batching: `docs/BATCHED_NEWTON_RAPHSON.md`;
> * potentiometry implicit sensitivities: `docs/POTENTIOMETRY_SENSITIVITIES.md`;
> * kinetics forward sensitivities: `docs/KINETIC_SENSITIVITIES.md`;
> * figures on demand: `docs/LAZY_PLOTTING.md`;
> * NMR TRF for new projects: `docs/NMR_OPTIMIZATION_STRATEGIES.md`;
> * picklable NMR refit: `hmfit_core/processors/nmr_refit.py`.
>
> Still open: chemical-graph precomputation, a picklable Kinetics refit, and an NMR-specific
> batching threshold.
>
> The re-profile and the native-code decision (closed, no Rust) are in
> `docs/NATIVE_ACCELERATION_ASSESSMENT.md` §5; the overall review is in
> `docs/PRE_MERGE_REVIEW.md`. The table below is kept as written at the time.

| Proposal | Expected effect | Risk |
|---|---|---|
| **NR batching**: one Newton iteration for all titration points at once (stacked small Jacobians, batched `solve`); per-point solver kept as reference | removes most of the per-point Python overhead in bottleneck 2; prerequisite for any native-code decision | medium: convergence safeguards must be reproduced per point; needs an equivalence test |
| **Potentiometry implicit sensitivities**: ∂h/∂θ from the balance equations (implicit function theorem) → analytic Jacobian | removes p extra speciation sweeps per Jacobian | low–medium |
| **Kinetics forward sensitivities**: integrate dC/dk with the ODE | one augmented integration instead of p + 1 per Jacobian | medium: stiff systems, tolerance control |
| **Chemical graph precomputation**: species/component index maps, stoichiometric products and log-β offsets built once per model rather than per call | small constant per call; helps NR batching | low |
| **Figures on demand**: render report PNGs only when needed | 0.15–0.37 s per fit | GUI behaviour: the author's decision |
| **NMR binding TRF by default** | NMR Powell → TRF as in Spectroscopy | scientific default: the author's decision (`docs/ANALYTICAL_VARPRO_OPTIMIZATION.md`) |
| **Picklable NMR and Kinetics refits** | lets their bootstraps use worker processes | low; same pattern as `SpectroscopyRefit` |

## 7. Test and benchmark time

The budget was 45 min cumulative for all phases. It was measured with a monotonic clock through
a wrapper that appends every run to `test_time_ledger.csv`.

| Phase | Seconds |
|---|---|
| 0 | 5 |
| 1 | 108 |
| 2 | 29 |
| 3 | 43 |
| 4 | 4 |
| 5 | 179 |
| 6 | 176 |
| 7 | 19 |
| 8 and final checks | see the ledger |

* Total at the end of Phase 8: 9.5 min; 9.7 min including the final verification run (169 passed, 2 xfailed).
* A few short ad-hoc checks ran outside the wrapper and are not in the ledger. These were
  hardware-detection probes under CPU affinity and an equivalence check of the serialization
  fast path, each well under 10 s.
* Not run: `pytest -m slow`, coverage or Monte Carlo campaigns, the 4000 confirmatory sets,
  hyper-parameter sweeps, and more than 200 bootstrap replicates.
