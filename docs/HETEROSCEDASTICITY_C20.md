# C20: heteroscedastic noise and the reliability of HM Fit's uncertainties

Phase 4 of the scientific consolidation (`SCIENTIFIC_VALIDATION_CONSOLIDATION.md`).

The original results are kept unchanged in `validation/results/analytical_varpro/` (C20:
52/200 "truth recovered" for every method).

* **Campaign:** `validation/scientific_consolidation.py c20`.
* **Tables:** `validation/consolidation_analysis.py c20`.
* **Numbers below:** development run (code 0bae946), confirmed by the definitive campaign
  (`SCIENTIFIC_VALIDATION_CONSOLIDATION.md` §8).

## 1. Scenario and question

* **Model.** C20 is the 1:2 model (log β = 4.3, 7.3) with noise
  σ_ij = s + 0.01·|signal_ij|. The constant floor s is 2×10⁻⁴ for "low" and 2×10⁻³ for
  "moderate". The noise is heteroscedastic and grows with the absorbance.
* **Campaign.** 500 new data sets per noise level, each with 200 wild-bootstrap replicates.
* **Question.** Is the C20 failure in the confirmatory campaign due to HM Fit's
  uncertainty estimator, or to the criterion used to judge it?

The original criterion was "truth recovered if max|θ̂ − θ| / SE_pred ≤ 3". SE_pred is the
linearized SE at the truth computed with the *nominal floor σ = s only*. It ignores the
0.01·|signal| term.

## 2. Methods compared

1. **OLS, homoscedastic SE.** This is production: `compute_errors_spectro_varpro`,
   s² = RSS/dof. In every data set the harness's covariance and production's SE agree to
   1.000 (median ratio).
2. **OLS with sandwich SEs:** HC1 (r²·n/dof) and HC3 (r²/(1 − h)², with h the full-model
   leverage = linear-part hat + nonlinear-part hat), computed on the VarPro Jacobian.
3. **WLS with the true variances** (weights 1/σ_ij):
   * with s² estimated (production's weighted SE);
   * with the scale known.
4. **WLS/IRLS with estimated variances:**
   * σ̂ = a + b|ŷ| fitted to |r| (5 cycles);
   * the same model with σ̂ floored at 10 % of its median. The floored variant was added
     after the development run (§4).
5. **Wild bootstrap** (Rademacher, one multiplier per titration point, residuals rescaled
   by the HC1 factor, 200 OLS refits). This is heteroscedasticity-compatible because each
   point keeps its own residual magnitude. Reported as SE (SD of the replicates),
   percentile intervals and basic intervals.

Metrics per parameter:

* bias, RMSE, SD of θ̂ across data sets, mean SE, SE/SD;
* marginal coverage of θ̂ ± z·SE at 68/95/99 %;
* simultaneous coverage of the χ²₂ ellipse;
* truth recovery under three definitions of SE_pred;
* failures and cost.

## 3. Results (development run, 500 data sets per noise level)

Coverage is given for log β₁/log β₂; the nominal values are 0.68/0.95/0.99.

**Low noise (s = 2×10⁻⁴):**

| method | bias | RMSE | SD | mean SE | SE/SD | cov 68 | cov 95 | cov 99 | simult. 95 | s |
|---|---|---|---|---|---|---|---|---|---|---|
| OLS, production SE | 0.0005/0.0016 | 0.020/0.022 | 0.021/0.022 | 0.019/0.022 | 0.95/1.00 | 0.66/0.67 | 0.93/0.95 | 0.99/0.99 | 0.97 | 0.06 |
| OLS HC1 | same | same | same | 0.021/0.024 | 1.03/1.08 | 0.70/0.72 | 0.95/0.96 | 0.99/1.00 | 0.97 | 0.06 |
| OLS HC3 | same | same | same | 0.023/0.027 | 1.15/1.21 | 0.75/0.78 | 0.97/0.98 | 1.00/1.00 | 0.99 | 0.06 |
| WLS true variances | 0.0003/0.0004 | **0.0061/0.0072** | 0.0061/0.0072 | 0.0067/0.0074 | 1.09/1.03 | 0.73/0.67 | 0.96/0.96 | 1.00/0.99 | 0.96 | 0.25 |
| IRLS a + b\|ŷ\| (unfloored) | −0.06/0.07 | 0.78/1.2 | 0.78/1.2 | (diverged) | — | 0.73/0.70 | 0.97/0.95 | 0.99/0.99 | 0.94 | 0.57 |
| wild bootstrap | as OLS | as OLS | as OLS | 0.019/0.022 | 0.94/0.99 | 0.65/0.67 | 0.93/0.94 | 0.98/0.99 | 0.94 | 7.3 |
| — percentile intervals | | | | | | 0.66/0.67 | 0.93/0.93 | 0.97/0.98 | | |

**Moderate noise (s = 2×10⁻³):**

| method | RMSE | SE/SD | cov 95 | simult. 95 |
|---|---|---|---|---|
| OLS, production SE | 0.026/0.029 | 0.96/0.97 | 0.94/0.94 | 0.97 |
| OLS HC1 | same | 1.05/1.06 | 0.96/0.97 | 0.97 |
| OLS HC3 | same | 1.15/1.17 | 0.98/0.98 | 0.98 |
| WLS true variances | 0.018/0.021 | 0.96/0.93 | 0.94/0.94 | 0.93 |
| IRLS a + b\|ŷ\| | 0.018/0.020 | 0.96/0.94 | 0.94/0.94 | 0.94 |
| wild bootstrap | as OLS | 0.96/0.97 | 0.93/0.94 (percentile 0.94/0.94) | 0.95 |

**Truth recovery** (max |z| ≤ 3, n = 500), by the SE_pred used in the criterion:

| SE_pred used by the criterion | OLS (production), low | OLS, moderate | WLS known, low | WLS known, moderate |
|---|---|---|---|---|
| nominal σ = s (original criterion) | **8** | 270 | 72 | 389 |
| true Ω, OLS sandwich at the truth | **498** | 498 | 500 | 500 |
| WLS with known variances at the truth | 281 | 463 | 498 | 497 |

The nominal SE_pred (0.00085/0.00097) is **24× smaller** than the true sampling SD of the
OLS estimator (0.021/0.022). The true-Ω sandwich at the truth, 0.0205/0.0217, matches that
SD.

## 4. Findings

1. **Production's uncertainty estimator is not at fault in C20.**
   * The homoscedastic linearized SE of the OLS fit has SE/SD 0.95–1.00 and marginal
     coverage 0.93–0.95 at the 95 % level, at both noise levels.
   * Heteroscedasticity of this form (σ ∝ signal plus a floor) leaves the averaged s²
     close to what the OLS estimator needs, because the leverage is not concentrated
     where the variance is largest.
   * The sandwiches confirm it: HC1 is 3–8 % wider (better calibrated at 68 %, slightly
     conservative at 99 %) and HC3 is 15–20 % wider (conservative).
2. **The C20 "failure" belongs to the old criterion.** Its SE_pred used only the constant
   floor of the noise. With the correct SE_pred, 498–500 of 500 are recovered, for OLS
   and WLS alike.
3. **Efficiency.** WLS with correct variances is 3.3× more precise than OLS at low noise
   (RMSE 0.006 against 0.020) and 1.4× more precise at moderate noise. It is correctly
   calibrated in both cases. When the noise is known or can be modelled, weighting is
   worth it; the gain is in precision, not in the honesty of the SE.
4. **IRLS with an estimated variance model needs a floor.**
   * The model σ̂ = a + b|ŷ| collapsed to a = 0 in 21 of 500 low-noise data sets.
     σ̂ → 0 where ŷ ≈ 0, the weights diverge, and the fit runs to the edge of the box
     (θ up to 9, SE up to 10⁵).
   * With σ̂ floored at 10 % of its median, those sets recover the truth (checked on the
     three worst; the floored variant runs in the definitive campaign).
   * Production's IRLS (NMR) estimates one variance per signal with a floor of 10⁻⁴ and
     is not exposed to this mechanism. A spectroscopy IRLS, if ever added, must floor its
     variances.
5. **The wild bootstrap reproduces the linearized result at about 100× the cost.**
   SE/SD is 0.94–0.99, the percentile 95 % coverage is 0.93–0.94, and no refit failed
   (0 of 200 000). The basic (reflected) interval under-covers slightly (0.91–0.94). For
   this well-identified 2-constant model, the bootstrap adds no information over the
   linearized SE.

## 5. Decision

* **No production formula is changed.** The evidence shows the estimator is calibrated.
  A change would also need regression tests that the evidence does not motivate.
* **Recommended for the documentation:** when the noise grows with the signal, report the
  HC1 sandwich as a check, and prefer WLS when the variances are known or estimable. The
  sandwich is not exposed in the GUI; adding it is a feature for the owner's decision.
* The original C20 result (52/200) stays in the historical record with the explanation
  above. `TRF_CONFIRMATORY_VALIDATION.md` already attributed it to the criterion; this
  campaign measures it.

## 6. Definitive campaign and independent confirmation

Run from a clean worktree of the validated SHA `4d1e726d3b44295e698276b7c3b956c26a537509`
(`REPRODUCIBILITY_PROTOCOL.md`).

**Reproduction (seed base 7 232 616).** Every number of §3 is reproduced to the last
binary digit, apart from summation order: relative differences ≤ 10⁻¹⁵. The definitive run
adds the floored IRLS variant announced in §4.4.

| noise | floored IRLS (σ̂ ≥ 0.1 median) | SE/SD | cov 95 | RMSE |
|---|---|---|---|---|
| low | 0 failures, 0 divergences | 1.09/1.07 | 0.97/0.97 | 0.0065/0.0075 |
| moderate | identical to unfloored IRLS (the floor never binds) | 0.96/0.94 | 0.94/0.94 | 0.018/0.020 |

The unfloored model diverges in 21 of 500 low-noise data sets (SE > 10 × the OLS SE). The
floor removes every divergence and keeps the WLS precision.

**Independent confirmation (new seed base 7 252 618, 2 × 500 new data sets).**

| method | low: SE/SD | low: cov 95 | moderate: SE/SD | moderate: cov 95 |
|---|---|---|---|---|
| OLS, production SE | 0.97/1.00 | 0.93/0.95 | 0.97/0.96 | 0.94/0.94 |
| OLS HC1 | 1.03/1.07 | 0.96/0.96 | 1.06/1.04 | 0.96/0.96 |
| OLS HC3 | 1.15/1.20 | 0.98/0.98 | 1.16/1.15 | 0.98/0.97 |
| WLS true variances (production s²) | 0.97/0.96 | 0.94/0.95 | 0.99/0.98 | 0.96/0.94 |
| IRLS unfloored | diverged in 13/500 | 0.94/0.93 | 1.00/0.98 | 0.95/0.95 |
| IRLS floored | 0.98/0.99 | 0.95/0.94 | 1.00/0.98 | 0.95/0.95 |
| wild bootstrap (0 failed refits) | 0.95/0.99 | 0.94/0.94 | 0.97/0.96 | 0.94/0.94 |

* **Truth recovery** with the nominal SE_pred: 7/500 (low) and 265/500 (moderate).
* With the true-Ω SE_pred: 499/500 at both noise levels.
* The WLS precision gain is again 2.9× (low) and 1.5× (moderate).

Every finding of §4 is confirmed on new data, and the decision of §5 stands.
