# Golden scientific-acceptance audit

Phase 7 of the scientific consolidation (`docs/SCIENTIFIC_VALIDATION_CONSOLIDATION.md`).
The three failing cases are
`tests/test_spectro_golden_regression.py::test_spectro_golden_scientific_fit_quality[1-0.0]`,
`[2-0.0]` and `[3-0.0015]` (marker `scientific_acceptance`, excluded from the default
pytest run and run as a separate CI job). No tolerance, reference or test was changed.

Script: `validation/golden_audit.py <tree> <out.json>`. It runs the test's two fits with
the data builder and base configuration of the tree under test. On `main` the same assertion
lives inside `test_spectro_golden_regression_soft_bound`, and the script reproduces it step
by step. The results are stored in `validation/results/scientific_consolidation/golden/`.

## 1. Inputs and criterion (identical in all trees)

* **Data.**
  * 1:1 host–guest model, log K = 3.0, 10 points.
  * H_tot = 1 mM; G_tot from 0 to 2 mM.
  * 31 channels from 240 to 600 nm, Gaussian bands.
  * A linear **baseline drift** of +0.020 → −0.010 along the titration.
  * Noise σ = 2×10⁻⁴. Case 3 adds σ = 1.5×10⁻³ on channels ≥ 450 nm.
  * Seeds 1, 2, 3.
* **Basic fit.** Powell, Newton–Raphson, start log K = 3, box [0, 6]. Default
  `soft_penalty` absorptivities with μ = 10⁻² and no smoothing.
* **Advanced fit.** The basic configuration plus:
  * baseline correction on the 450–600 nm range;
  * `std` channel weights;
  * `soft_bound` absorptivities with μ = 10⁻² and δ = 0.5 % relative;
  * **α_smooth = 0.02**, legacy (absolute) convention.
* **Criterion.** RMS(advanced) ≤ 1.5 · RMS(basic).

## 2. Results in the three trees

| case | tree | k basic | RMS basic | k advanced | RMS advanced | limit 1.5·RMS basic | ratio | abs. excess | rel. excess | result |
|---|---|---|---|---|---|---|---|---|---|---|
| seed 1 | main 5077e2e | 3.0480 | 1.549e-4 | 2.6887 | 1.385e-4 | 2.323e-4 | 0.895 | −9.4e-5 | −0.40 | pass |
| seed 1 | 2a5a84b | 3.2338 | 4.918e-3 | 2.6887 | 0.1523 | 7.377e-3 | 30.96 | +0.1449 | +19.6 | **fail** |
| seed 1 | 8d7edcd | 3.2338 | 4.918e-3 | 2.6887 | 0.1523 | 7.377e-3 | 30.96 | +0.1449 | +19.6 | **fail** |
| seed 2 | main | 3.0455 | 1.668e-4 | 2.6717 | 1.468e-4 | 2.502e-4 | 0.880 | −1.0e-4 | −0.41 | pass |
| seed 2 | 2a5a84b / 8d7edcd | 3.2319 | 4.926e-3 | 2.6717 | 0.1561 | 7.390e-3 | 31.68 | +0.1487 | +20.1 | **fail** |
| seed 3 | main | 3.0527 | 8.611e-4 | 2.6897 | 2.692e-4 | 1.292e-3 | 0.313 | −1.0e-3 | −0.79 | pass |
| seed 3 | 2a5a84b / 8d7edcd | 3.2311 | 4.901e-3 | 2.6897 | 0.1521 | 7.351e-3 | 31.04 | +0.1448 | +19.7 | **fail** |

**Definitive campaign.** The audit was rerun from three fresh worktrees (`golden/main.json`,
`golden/pre_fixes.json`, `golden/validated.json` in
`validation/results/scientific_consolidation/`):

* `origin/main` 5077e2e;
* 2a5a84b;
* the validated SHA 4d1e726.

Every k, RMS and ratio in the table is reproduced to the printed digits, and none of the
trees has tracked changes. CI run 49706137882 (4d1e726) fails the `scientific acceptance`
job on exactly these three cases, with the same ratios (0.1523 vs 1.5 × 0.004918, and so
on); every other job passes.

How the trees compare:

* The branch before the consolidation fixes (2a5a84b) and the consolidated branch give
  bit-identical numbers.
* **The advanced fit is the same in every tree:** its k agrees to 10⁻⁸. Only the reported
  statistic changed.
* **Constraints:**
  * every A ≥ its lower bound in all trees (`A_min` = the bound, −12.4);
  * speciation converged and the mass balance is valid.
* **Convergence (consolidated branch, validation schema v2):**
  * basic fit: `locally_verified_with_limitations` (uncertainty `not_validated`);
  * advanced fit: **`failed`**. The inner solve of the absorptivities (legacy projected
    gradient with smoothing) does not converge, even though the outer first-order test
    passes (Δχ²_GN = 4.6×10⁻¹⁰) and K is identifiable.

## 3. Root cause (bisected)

Two changes between `main` and the branch, each located with `git bisect`
(`validation/golden_audit.py` probe, seed 1). Neither is a defect of the current branch.

1. **7124267 "Fix uncertainty reliability across modules"** changes the basic fit:
   * k moves from 3.0480 to 3.2338;
   * RMS(basic) under the then-current definition moves from 1.55e-4 to 2.39e-4.

   The default `soft_penalty` solve of the absorptivities used to be a fixed-iteration
   projected gradient that did not converge when μ dominated CᵀC (concentrations of
   about 10⁻³ M), and the commit replaces it with the exact semismooth-Newton solution.
   **Independent check of the new value (seed 1):** the stated objective is
   ½‖Ca − y‖² + ½ μ‖min(a, 0)‖² per channel. Solving it with SciPy L-BFGS-B and profiling
   log K gives **log K = 3.2338** and RMS 4.918e-3, identical to production.

   The penalty is active: A_min = −0.004. Unconstrained VarPro OLS gives log K = 3.02
   (seeds 1–3: 3.022, 3.034, 3.006), but only by absorbing the unmodelled baseline drift
   into strongly negative absorptivities (A_min ≈ −17). The old non-converged inner
   solver gave 3.048, close to the unconstrained value, because it did not enforce the
   penalty. The basic model does not include the baseline drift in the data, so its
   estimate depends on how negative absorptivities are treated. This is
   **misspecification, not an engine error**. Correcting the baseline brings k back to
   3.025–3.038.

   Cause type: correction of a demonstrable implementation error (inner solver), already
   in the branch history. Impact: the basic fit's RMS now honestly includes the
   unmodelled drift.
2. **79974cc "Report fitted spectral residuals and expose golden failures"** changes the
   statistic.
   * Before this commit, `statistics.RMS` was the RMS of the **unconstrained analytic
     projection** (weighted) computed by the uncertainty routine. That projection ignores
     the regularization, so the effect of α_smooth was invisible.
   * Since this commit, it is the RMS of the **fitted spectral model**:
     * basic fit: 4.92e-3, the unmodelled drift;
     * advanced fit: 0.152, about 750× the noise.

   Cause type: correction of a demonstrable reporting error. The commit's own message
   says it exposes the failures.

**The failures are true negatives.** In the advanced configuration
α_smooth = 0.02 acts on concentrations in mol L⁻¹. The diagnostic `regularization_scale`
gives ρ_α ≈ 2.5×10⁴: the smoothing term is about 25 000× the curvature of the data term.
The result is that the fitted spectra are flattened, the residual is 0.15 absorbance units
and log K is biased to 2.69.

The same fits with other settings:

| configuration (all three seeds) | k | RMS | ratio to basic | ρ_α |
|---|---|---|---|---|
| advanced, α = 0.02 (test, legacy) | 2.67–2.69 | 0.152–0.156 | 31.0–31.7 | 2.4–2.5×10⁴ |
| advanced, α = 0.02 (`dimensionless_v1`) | 4.28 | 0.744 | 151 | 1.2×10⁵ |
| advanced, α = 0 | 3.00–3.05 | 4.1e-4–1.8e-3 | 0.08–0.36 | 0 |
| basic + baseline correction only | 3.02–3.04 | 1.8e-4–9.7e-4 | 0.04–0.20 | 0 |

The criterion RMS(advanced) ≤ 1.5·RMS(basic) is therefore checking something real:
"the advanced processing must not fit the data worse". With the reporting fixed, this
configuration fails it by a factor of 20. Converging the inner solver does not help
(previous audit, `docs/PRE_THERMODYNAMICS_AUDIT.md`): the converged smoothed estimator
fits worse still.

## 4. What was not done, and the proposal for approval

* No reference, tolerance or test was changed, and the 3 failures remain expected in the
  `scientific_acceptance` job.
* **Proposal (needs the owner's approval, as a separate commit with its own evidence):**
  re-specify the test's advanced configuration with a smoothing strength that is small
  relative to the data, for example ρ_α ≤ 1. The simplest is α_smooth = 0, which passes
  in all three cases (ratio 0.08–0.36) and recovers log K = 3.00–3.05. Alternatively,
  define α in a scale-free convention calibrated to the data before it is used in an
  acceptance test.

  Changing the test's configuration is a change of the reference scenario, not of a
  tolerance. It needs the author's decision: it removes the evidence that the legacy α
  convention is dangerous at molar concentrations. A separate guard test could keep that
  evidence, for example a warning when ρ_α > 1, which already exists in
  `regularization_scale`.

## Resolution (approved by the author; commit 3de05da)

* **Advanced configuration.** The golden acceptance test now uses α_smooth = 0
  (`ACCEPTANCE_ADVANCED_ALPHA` in `tests/test_spectro_golden_regression.py`).
* **Unchanged.** Data, seeds, bounds, soft bound, baseline correction, weighting, the criterion
  RMS(advanced) ≤ 1.5 · RMS(basic) and the tolerances.
* **Basic configuration.** It keeps its historical estimator explicitly: soft penalty, μ = 10⁻².
* **Evidence about α = 0.02 is kept.**
  * `test_spectro_golden_excessive_smoothing_is_detected` (seeds 1 and 3) checks that, at
    α = 0.02:
    * the reported RMS is the RMS of the residuals and exceeds 1.5 × basic;
    * `smoothing_dominates` is flagged and its warning is shown;
    * the status is not "locally verified" when inner optimality is not verified.
  * The reference regression test still runs at α = 0.02, with unchanged references.
* **New test.** `test_spectro_golden_unconstrained_ols_mode` covers the new unconstrained
  (OLS) default.
