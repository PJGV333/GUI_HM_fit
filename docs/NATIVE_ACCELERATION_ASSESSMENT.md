# Native-code acceleration: assessment (Phase 8)

**Decision:**
* No native (Rust/PyO3, C, Cython or Numba) prototype was built.
* No production dependency was added.
* `validation/native_lab/` was not created.

The reasons follow from the profiles and from the order of priorities in the brief:
formulation → redundancy → vectorization → factorization reuse → parallelism → compiled code.

## 1. Profiles

Source: `validation/profile_modules.py`, single-thread BLAS, results in
`validation/results/numerical_performance/profile_modules.json`. Each figure is one small fit per
module, after warm-up.

| Case | Wall time | Largest block (own time) | Fraction |
|---|---|---|---|
| Spectroscopy, TRF (15 × 201, 2 constants), incl. figures | 0.33 s | matplotlib figure rendering | 57% |
| Spectroscopy, Powell (same data) | 0.56 s | speciation: Newton–Raphson per point (`concentraciones`, cumulative) | 42% of the run (96% of the optimizer) |
| NMR binding, Powell (15 points, 2 constants) | 3.04 s | speciation: 24 510 per-point NR solves (cumulative) | 84% |
| Acid-base UV-Vis 41 × 301 (`run_acid_base`, after Phase 7) | 0.50 s | matplotlib | ≈ 60% |
| Potentiometry (60 points) | 0.43 s | matplotlib | 56% |
| Kinetics (40 times, 50 λ) | 0.19 s | SciPy BDF integration (`solve_ivp`) | ≈ 90% cumulative |

Bootstrap replicates after Phases 3–4 cost:
* 3 ms for acid-base;
* 6 ms for Spectroscopy TRF.

Their throughput is already limited by process scheduling and the pilot, not by arithmetic
(`docs/ADAPTIVE_PARALLELISM.md`).

## 2. Amdahl

With a fraction *p* of the time accelerated *s*-fold, the overall speed-up is
1 / ((1 − p) + p/s).

| Candidate | p | s = 5 | s = 20 | Comment |
|---|---|---|---|---|
| Figure rendering | 0.55–0.60 | — | — | matplotlib: not a native-code target. It can be deferred or done lazily in the GUI instead (§4) |
| NR speciation in NMR Powell fits | 0.84 | 3.0× | 5.0× | meets the ≥ 20–25% threshold |
| NR speciation in Spectroscopy Powell fits | 0.42 | 1.5× | 1.7× | meets the threshold; the TRF default makes far fewer speciation calls |
| Kinetics ODE integration | ≈ 0.9 | — | — | inside SciPy's BDF (Python-level stepping). A native ODE solver would replace SciPy's integrator, which is a scientific change, not an optimization. Forward sensitivities (§4) reduce the number of integrations instead |
| Acid-base / Spectroscopy TRF linear algebra | < 0.1 after Phases 2–4 | < 1.1× | < 1.1× | already BLAS/LAPACK |

## 3. Why the NR candidate gets no prototype now

The NR speciation is the only candidate above the threshold. Its time is not arithmetic:

* The NMR fit made 24 510 per-point solves at about 99 µs each. The Newton loop's own time is 38% of
  the run; the rest is Python call overhead (`solve_point`, `_solve_point`, merit, initial
  guesses), with small 2–4 × 2–4 linear systems per point.
* The same work can be batched across titration points in NumPy: one Newton iteration for all
  points at once, with batched `solve` on stacked small Jacobians. This is the "NR batching"
  proposal in `docs/NUMERICAL_PERFORMANCE.md` §6. It is priority 3 (vectorization) in the
  brief and has not been done yet.

A native prototype measured now would be compared with an un-vectorized baseline, and would
overstate the gain that compiled code adds over vectorized NumPy. The speciation solver is also
scientifically sensitive:
* its convergence safeguards, initial guesses and failure reporting are validated
  (`docs/SPECIATION_NUMERICAL_METHODS.md`, `docs/NR_PERFORMANCE.md`);
* a second implementation would need its own equivalence campaign.

The brief's condition is: candidate ≥ 20–25% of the run **and** cheaper means exhausted. The
first part holds; the second does not.

**Recommendation.**
1. Implement NR batching across points, keeping the per-point solver as the reference path and
   proving bitwise or tolerance equivalence.
2. Re-profile NMR and Spectroscopy Powell.
3. Only if the batched NR still takes more than 25% of a typical fit, prototype it in
   `validation/native_lab/` with Rust/PyO3.

For that prototype, cargo and rustc are present on the development machine; maturin is not.

## 4. Lower-risk alternatives (documented, not implemented)

* **Figures.** Every fit renders 2–4 PNG figures (0.15–0.37 s) even when the GUI will draw its own.
  Rendering them only when requested is a GUI-behaviour change and needs the author's decision.
* **Kinetics.** Forward sensitivities would replace finite-difference Jacobians, which need p+1
  integrations per Jacobian, by one augmented integration (`docs/NUMERICAL_PERFORMANCE.md` §6).

## 5. Re-assessment after batching, lazy plotting and analytic sensitivities (pre-merge, final)

Re-profile: `validation/profile_modules.py`, output
`validation/results/pre_merge/profile_modules_after.json`, single-thread BLAS. The baseline is
`validation/results/numerical_performance/profile_modules.json`.

All three recommendations of §3–§4 were implemented:
* batched NR: `docs/BATCHED_NEWTON_RAPHSON.md`;
* figures drawn only when shown: `docs/LAZY_PLOTTING.md`;
* forward sensitivities for kinetics: `docs/KINETIC_SENSITIVITIES.md`.

| Case (profiled run) | Speciation share | Linear algebra | Plotting* | ODE |
|---|---|---|---|---|
| Spectroscopy TRF (0.34 s) | 0.3% | 0.5% | 57% | — |
| NMR 1:2, 15 points (3.05 s) | ≈ 43% (`_newton_loop` 38% + `solve_point` 5%) | 2.5% | 6% | — |
| Acid–base (0.51 s) | — | 0.7% | 59% | — |
| Potentiometry (0.42 s) | — | 0.1% | 59% | — |
| Kinetics (0.18 s) | — | 3.6% | — | 32% |

\* The profile script calls the core with figure rendering on, as old projects and scripts do.
The GUI no longer pays this cost (lazy plotting).

**Amdahl.**
* The only case where a candidate block still exceeds 25% is NMR with fewer than 20 points.
  It stays on the per-point solver because it is below the batching threshold, which Phase 2
  validated (`MIN_BATCH_POINTS = 20`; at 10 points with large constants batching was 0.7×).
* Forcing batching on that 15-point case measured 2.17 s → 1.28 s (1.7×). The ceiling for a
  native port of the per-point loop is 1/(1 − 0.43) ≈ 1.75×.
* A Rust/PyO3 kernel would therefore gain at most what vectorized NumPy already gives. It would
  also add a second speciation implementation that needs its own equivalence campaign, and a
  build dependency for Windows/Linux wheels.
* Elsewhere, speciation and linear algebra are below 5%. Kinetics spends 32% in SciPy's own
  BDF integrator, which a native port of HM Fit code would not touch.

**Decision: the native-acceleration investigation is closed.**
* No `validation/native_lab/` prototype was built, because the brief's condition (candidate ≥ 25%
  after cheaper means are exhausted) is not met.
* Rust is not a dependency, optional or mandatory.
* Lowering the batching threshold for NMR (or making it depend on the number of constants) is
  the cheaper follow-up. It is not done here, because it needs its own small equivalence check
  at 10–20 points with large constants.
