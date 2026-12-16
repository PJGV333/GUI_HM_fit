# Scientific acceptance — spectroscopy (P1.4)

Branch `fix/final-scientific-consolidation`. This document has two parts:

* **Part A — pre-registered protocol.** Committed *before* the calibration and
  confirmatory phases were run. Part A is not changed after that commit; any
  later deviation is recorded in Part C with its reason.
* **Part B — results.** Added after each phase, with the commit that produced it.

---

## Part A — Pre-registered protocol

### A.1 The historical criterion (kept, unchanged)

`tests/test_spectro_golden_regression.py::test_spectro_golden_scientific_fit_quality`
(marker `scientific_acceptance`): `RMS_enhanced <= 1.5 * RMS_default` on golden
seeds 1, 2, 3 with the historical enhanced configuration (`alpha_smooth = 0.02`,
absolute numbers, concentrations in M). It fails on all three seeds, at a207cb9
and on this branch. It is not modified, not marked xfail and its references are
not regenerated: it fails because the configuration over-regularizes, not
because the engine is wrong (see A.2).

### A.2 Over-regularization detection (explicit negative test)

`tests/test_spectro_regularization_scale.py::test_golden_absolute_alpha_is_detected_as_over_regularization`
runs the same historical configuration on seeds 1–3 and requires that the
diagnostic fires (`smoothing_dominates`). It also requires that penalties and
bounds change the fitted spectra by more than 10 % of the data norm, that more
than 30 % of the estimated spectral structure is attenuated, and that the
constant is biased, |log β − 3| > 0.25. It documents the case permanently
instead of hiding it.

### A.3 Positive acceptance of `dimensionless_v1`

Script: `validation/dimensionless_acceptance.py`. Generator: the golden design
(`validation/pre_thermo_spectro_ablation.generate`). The design is a 1:1
host–guest system with log β = 3, 10 points and 31 channels (240–600 nm),
noise σ = 2e-4, a linear drift, and three Gaussian bands. Data sets with odd
seeds add tail noise of 1.5e-3 on λ ≥ 450 nm. The concentration unit cycles
over M, mM and µM (seed mod 3).

Estimator, fixed in advance:
* the enhanced preprocessing: range baseline 450–600 nm, `std` weighting,
  `soft_bound` with relative delta 0.005;
* `weight_regularization_mode = "dimensionless_v1"` with μ̃ = 1e-2;
* α̃ chosen by the calibration rule below.

**Data split (disjoint seeds):**

| set | seeds | use |
|---|---|---|
| development | 1, 2, 3 | the golden seeds, looked at during development (results in `validation/results/dimensionless_acceptance_development.json`) |
| calibration | 101–140 | chooses α̃ only |
| confirmatory | 1001–1060 | evaluated once, with the chosen α̃; never used to choose anything |

**Calibration rule.**
* Grid: α̃ ∈ {0, 1e-16, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-8}.
* For each α̃, take the paired shift d = log β(α̃) − log β(0) on the same data set.
* α̃ is admissible when no fit fails, |mean d| ≤ 0.005 and the 95th percentile of |d| ≤ 0.01. The regularization must not move the constant by more than a small fraction of its standard error (≈ 0.014–0.03 on development data).
* Among the admissible values, take the minimum median relative spectral error. Values within 1 % of that minimum count as ties, and ties go to the smaller α̃.
* α̃ = 0 is always admissible. If it is chosen, the finding is that smoothing brings no measurable benefit for this design.

**Confirmatory criteria (all must hold).** Set definitions: "low noise" means
the data sets without tail noise. The noise RMS is the known RMS of each data
set, √(σ² + f_tail·σ_tail²). The paired quantities compare against α̃ = 0 on the
same data.

| # | metric | criterion |
|---|---|---|
| 1 | recovery of the true constant, low noise | ≥ 95 % of fits with \|log β − 3\| ≤ 0.05 |
| 2a | bias, low noise | \|mean(log β − 3)\| ≤ 0.02 |
| 2b | bias caused by the regularization, all sets | \|mean d\| ≤ 0.005 |
| 2c | spread of that shift | P95 \|d\| ≤ 0.01 |
| 3 | RMS against the raw data / noise RMS | median ≤ 1.5 |
| 4 | RMS against the noise-free signal / noise RMS | median ≤ 1.0 |
| 5 | reported RMS / noise RMS | median ≤ 1.5 |
| 6a | recovery of the spectra, low noise | median relative spectral error ≤ 0.02 |
| 6b | the regularization does not degrade the spectra | median paired ratio ≤ 1.05 |
| 7 | residual structure | median \|lag-1 autocorrelation\| ≤ 0.4 (null: ±0.06 for the mean of 10 spectra) |
| 8 | conservation of matter | independent balance check valid in 100 % |
| 9 | solutions at bounds | 0 % of constants at a bound |
| 10 | inner solver | inner optimality verified in 100 % |
| 11 | identifiability | full effective rank and finite SE in 100 % |
| 12 | uncertainty claims | 100 % of fits report the SE as not validated for the constrained estimator (soft_bound); none presents them as valid |
| — | unit invariance | the same data in M, mM and µM give log β within 1e-6 (seeds 1001–1004) |

**Not imposed.** The 0.05 target is not imposed on the tail-noise sets. The
baseline estimated from noisy tail channels limits their accuracy
independently of the regularization; development seed 3 has an error of 0.075
at α̃ = 0. Their errors are reported. The paired criteria 2b, 2c and 6b apply
to them.

**Uncertainty coverage** (the fraction of |error| ≤ 2 SE) is reported for
information only. The analytic SE is not derived for the constrained,
regularized estimator, so it is not a criterion.

**Justification of the limits.**
* 0.05 is the brief's initial target and about 3 SE on the development fits.
* 0.005 and 0.01 for the paired shift are a third or less of one SE.
* The RMS limits compare against the known noise level: a correct model fits
  to the noise, while a fit 50 % above the noise indicates misfit. A fit closer
  to the noise-free signal than the noise itself means the estimator does not
  chase the noise.
* 0.02 spectral error is 5× the development value at α̃ = 0 (0.003–0.004).
* Lag-1 of 0.4 is about 7 null standard deviations.

---

## Part B — Results

### B.1 Calibration (seeds 101–140; code 120753f, clean worktree)

| α̃ | mean shift | P95 abs shift | median spectral error | paired spectral ratio | inner verified | admissible |
|---|---|---|---|---|---|---|
| 0 | +0.00e+00 | 0.00e+00 | 0.0140 | 1.000 | 40/40 | yes |
| 1e-16 | +1.82e-06 | 2.65e-06 | 0.0141 | 1.000 | 40/40 | yes |
| 1e-15 | +6.60e-06 | 2.38e-05 | 0.0141 | 1.000 | 40/40 | yes |
| 1e-14 | +7.13e-05 | 2.35e-04 | 0.0143 | 1.001 | 40/40 | yes |
| 1e-13 | +7.12e-04 | 2.35e-03 | 0.0167 | 1.013 | 40/40 | yes |
| 1e-12 | +9.88e-03 | 2.01e-02 | 0.0355 | 1.651 | 40/40 | no |
| 1e-11 | +5.14e-02 | 7.02e-02 | 0.0751 | 5.034 | 40/40 | no |
| 1e-10 | +1.19e-01 | 1.43e-01 | 0.1332 | 9.595 | 40/40 | no |
| 1e-08 | +4.25e-01 | 4.52e-01 | 0.2856 | 20.382 | 40/40 | no |

**Chosen α̃ = 0.** Small α̃ (≤ 1e-13) are admissible but give no spectral
benefit: their median spectral error is equal or larger, so the tie rule picks
α̃ = 0. From α̃ = 1e-12 on, the smoothing moves log β by about one SE and makes
the spectra worse. The paired ratio is the median over data sets of the
spectral error relative to α̃ = 0 on the same data, so it is not the ratio of
the column medians. Finding: **for this design (31 channels, low noise, bands
of 22–30 nm) no smoothing strength both preserves the constant and improves
the spectra.** The smoothing acts on the weak, nearly collinear data
directions that identify K long before it removes noise from the bands. For
α̃ = 1e-10 the attenuation of the estimated spectra is ~2e-5, but log β moves
by 0.12 (`docs/DIMENSIONLESS_REGULARIZATION.md`). This is a property of the
penalized estimator, not of the convention: the absolute convention behaves
the same way.

### B.2 Confirmatory (seeds 1001–1060; code 739bf35, clean worktree; α̃ = 0, μ̃ = 1e-2)

All 60 fits succeeded. **Result: ACCEPTED**, every pre-registered criterion holds.

| # | criterion | value | limit |
|---|---|---|---|
| 1 | low noise, fraction with \|err\| ≤ 0.05 | 1.00 | ≥ 0.95 |
| 2a | low noise, \|mean err\| | 0.011 | ≤ 0.02 |
| 2b / 2c | paired shift from the regularization | 0 / 0 | ≤ 0.005 / 0.01 |
| 3 | median RMS vs raw data / noise RMS | 0.98 | ≤ 1.5 |
| 4 | median RMS vs noise-free signal / noise RMS | 0.58 | ≤ 1.0 |
| 5 | median reported RMS / noise RMS | 0.98 | ≤ 1.5 |
| 6a | low noise, median relative spectral error | 0.0049 | ≤ 0.02 |
| 6b | median paired spectral ratio | 1.00 | ≤ 1.05 |
| 7 | median \|lag-1\| of residuals | 0.053 | ≤ 0.4 |
| 8 | balance check valid | 100 % | 100 % |
| 9 | constants at a bound | 0 % | 0 % |
| 10 | inner optimality verified | 100 % | 100 % |
| 11 | identifiable (full rank, finite SE) | 100 % | 100 % |
| 12 | no SE presented as validated | 100 % | 100 % |
| — | unit invariance (M / mM / µM) | 1.3e-10 | ≤ 1e-6 |

**For information** (not criteria):
* Mean error over all 60 fits: +0.015 (sd 0.027); max \|err\| 0.095.
* Tail-noise sets: mean error +0.020; 77 % within 0.05.
* Fraction with \|err\| ≤ 2 SE: **0.73**, against ~0.95 nominal. The analytic SE
  underestimates the error of this constrained estimator with a range baseline.
  That is consistent with its status `not_validated_for_constrained_smoothed_estimator`,
  which every fit reports. The SE must not be used as a confidence statement
  for this configuration.

**What this accepts, and what it does not.**
* It accepts the `dimensionless_v1` estimator with the enhanced preprocessing
  and μ̃ = 1e-2, **without smoothing** (the calibrated α̃ is 0).
* Because α̃ = 0, the paired criteria 2b, 2c and 6b pass trivially. They would
  bind for any α̃ > 0.
* The acceptance therefore does **not** show that smoothing helps. The
  calibration shows that, for this design, it does not.
* The pytest version is
  `tests/test_dimensionless_acceptance.py::test_dimensionless_v1_confirmatory_acceptance`
  (marker `scientific_acceptance`). It re-runs this protocol.
* The historical criterion is still failing, as documented in A.1.

## Part C — Deviations from the protocol

1. **Calibration was run three times; only the third is used.** The grid, the
   rule and the seeds were unchanged, and the confirmatory data had not been
   generated. The first two runs (code 330ec08 and dca7cfd) used an inner
   absorptivity solver that left 32 and then 26 of the 360 fits unverified by
   the inner-optimality check, at small and at large α̃ respectively. Two
   solver defects were found and fixed in separate commits: the Armijo test
   did not allow for the rounding error of the objective, and full Newton
   steps were counted towards the fallback exit. The chosen α̃ was 0 in all
   three runs.
