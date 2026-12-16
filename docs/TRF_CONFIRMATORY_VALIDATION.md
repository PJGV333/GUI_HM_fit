# TRF confirmatory validation

Branch `feat/analytical-varpro-optimization`. Harness: `validation/analytical_varpro.py`
(phase `confirm`); summaries: `validation/analytical_varpro_report.py`; results:
`validation/results/analytical_varpro/`.

## 1. Protocol (registered before the campaign ran)

This section was committed before `python -m validation.analytical_varpro confirm`
was executed. Nothing in it was changed after seeing confirmatory results; later
sections report the results against it.

### 1.1 Data roles

| Role | Data | Used for |
|---|---|---|
| Development | the 480 multidimensional data sets of the previous audit (8 scenarios × {low, moderate} × 30 reps; seeds of `validation/solver_optimizer_audit.py`) and its 616 one-constant 1:1 cases | reproduction of the LM/TRF review, M7a diagnosis, LM ablations, strategy comparisons |
| Selection | "tune" split: same 8 scenarios, new noise seeds (word 10 of `SEED_BASE` 7 222 615), 10 reps × 2 noise levels = 160 data sets | TRF `x_scale` / tolerance selection only |
| Confirmatory | 20 new scenarios C01–C20 (new designs, constants, spectra), new seeds (words 40–45) | this document |
| Regression | golden / literature / acceptance cases of the test suite | unchanged references; the three known fit-quality failures stay separate |

No hyperparameter was selected with confirmatory data. TRF defaults were fixed on
the selection split (`x_scale = 1`, `ftol = xtol = 1e-12`, `gtol = 1e-10`, SciPy's
default `max_nfev`) by the pre-declared rule "most acceptable fits over random and
guided starts, ties broken by fewer evaluations".

### 1.2 Scenarios

`CONFIRM_SCENARIOS` in the harness (model, true overall log β, design, spectra,
parameterization, bounds, fixed parameters):

| | Scenario | Model | log β (overall) | Design | Notes |
|---|---|---|---|---|---|
| C01 | 1:1 | H+G⇌HG | 5.0 | 14 points, H 2e-4 M | one free constant |
| C02 | 1:2 | HG, HG2 | 4.3, 7.3 | forward + reverse titration | |
| C03 | 2:1 | HG, H2G | 4.8, 8.5 | idem | |
| C04 | HG+HG2+H2G | M4 | 4.0, 7.2, 7.0 | idem | |
| C05 | self-association | HG, H2 | 3.5, 2.5 | dilution + titration | |
| C06 | competition | H, G1, G2 | 6.0, 4.0 | displacement | non-absorbing guests |
| C07 | M7a | HG, HG2, H2G, H2G2 | 5.0, 9.0, 8.5, 13.0 | idem | |
| C08 | M7b | RP, RP2, RG, RGP | 5.5, 9.5, 5.0, 10.0 | acid series at 3 guest levels | protonation, zero totals, non-absorbing G, P |
| C09 | five constants | M7a + HG3 | 4.5, 8.0, 7.5, 12.0, 10.5 | idem | |
| C10 | 1:2 overlapped spectra | M2 | 4.5, 8.4 | idem | HG/HG2 bands 18 nm apart |
| C11 | 1:2 correlated spectra | M2 | 4.5, 8.4 | idem | HG2 ≈ 1.8 HG + small band |
| C12 | M4, H2G fixed | M4 | 4.0, 7.2, 7.0 | idem | H2G fixed by the researcher |
| C13 | 1:2 Step by step | M2 | K: 4.3, 3.0 | idem | stepwise parameters |
| C14 | 1:2 Non-cooperative | M2 | K1 4.6 | idem | one parameter |
| C15 | weakly identifiable M4 | M4 | 4.0, 7.2, 7.0 | 9 points to 0.6 eq | |
| C16 | dilute scale | M2 | 5.6, 9.9 | H 2e-5 M | |
| C17 | strong binding | M2 | 7.0, 11.0 | idem | |
| C18 | weak binding, concentrated | M2 | 2.5, 4.0 | H 8e-3 M | |
| C19 | M4, physical bounds | M4 | 4.0, 7.2, 7.0 | idem | box [0, 7·bonds] instead of [−1, 9·bonds] |
| C20 | 1:2 heteroscedastic | M2 | 4.3, 7.3 | idem | σ_ij = 2e-4 + 0.01·|signal_ij| |

Bounds (`wide`): [−1, 9·bonds] in overall log β; [−1, 9] per stepwise log K or log K1.
The bounds never depend on the true constants. Noise: low σ = 2e-4, moderate
σ = 2e-3 (C20: the heteroscedastic law above with that floor). 100 realizations
per scenario and noise level (4 000 data sets). Noise-free deterministic check:
C04, C07, C08, C09 with 20 scrambled-Sobol starts each, single-start success of
TRF, improved LM, historical LM and Powell.

### 1.3 Starts

* manual start: uniform in the box (an uninformed user guess, seed word 41);
* guided start: `hmfit_core.optimization.search.guided_parameters(M, totals, …)`;
  the function receives the stoichiometry, the totals and the parameterization,
  never the true constants. When the guided start falls within 0.05 log units of
  the truth on every free parameter the row is flagged
  (`guided_coincides_with_truth`) and an additional TRF fit from an independent
  perturbation (±0.5) is recorded as a control; the main result is not modified.

### 1.4 Finalists

`TRF-analytic|guided`, `TRF-analytic|manual`, `TRF-analytic|5 guided`,
`Auto(TRF)`, `TRF-2point|guided`, `LMi-analytic|guided` (improved LM),
`Powell|guided`, `Powell|manual` (production Powell, `_run_spectro_single_start`).
All use the production speciation, objective, bounds and fixed parameters.

### 1.5 Criteria

* Reference per data set: independent RefModel TRF from 32 scrambled Sobol starts
  (word 43), plus the best fit of any method on that data set (`F_best`).
* `acceptable_objective`: Δχ² = (F − F_best)/s² < 1 with s² = F_best/dof.
* `strict_parameter_agreement`: Δχ² < 0.01 **and** max|θ − θ_best| ≤ 0.01.
* truth recovery (reported separately, never used to rank optimizers):
  max|θ − θ_true|/SE_pred(θ_true) ≤ 3, SE_pred from the independent Jacobian at
  the truth and the nominal σ.
* convergence: the optimizer's own success flag; a *false success* is a run that
  reports success without an acceptable objective.
* Δχ² < 1 alone is never read as "the same constants" (strict agreement and
  identifiability are reported next to it).

### 1.6 Decision rules (declared in advance)

1. TRF with the analytic Jacobian may replace Powell as the recommended local
   optimizer if, pooled over C01–C20, its acceptable rate from the guided start is
   not lower than Powell's from the guided start, no scenario is more than 5
   percentage points below Powell, and its median evaluation count is lower.
2. Auto may be offered (experimental) if its pooled acceptable rate is ≥ 98 % on
   the scenarios whose reference is identifiable (cond(J_truth) < 1e8) and its
   median cost is ≤ 4× the single guided TRF fit.
3. The improved LM is kept in production only if it beats TRF on recovery or cost
   in a way TRF cannot match; otherwise it stays in `validation/`.
4. Finite-difference TRF is kept as the fallback for regimes without a verified
   analytic Jacobian if its guided acceptable rate is within 2 points of the
   analytic one.

## 2. Results

Run: `OPENBLAS_NUM_THREADS=1 python -m validation.analytical_varpro confirm --workers 30`
after the protocol commit (`326336e`); 4 000 noisy data sets and 80 noise-free
starts, **0 task errors**. Raw rows: `raw/confirm.jsonl.gz`; tables:
`summary.json` (`confirm`) and `analytical_varpro_summary.xlsx`. One analysis
fix was made after the run and before the tables were read: in the
truth-recovery count a fixed constant (C12) has no predicted SE and was wrongly
counted as a failure; it is now excluded from the comparison (the criterion
itself is unchanged).

### 2.1 Pooled over C01–C20 (4 000 data sets per finalist)

| finalist | acceptable (Δχ² < 1) | 95 % CI | strict | false success | median evaluations (p95) | median s |
|---|---|---|---|---|---|---|
| TRF-analytic, guided | 3 929 (98.2 %) | 97.8–98.6 | 3 872 | 70 | 15 (36) | 0.056 |
| TRF-analytic, user start | 3 662 (91.6 %) | 90.6–92.4 | 3 631 | 332 | 19 (48) | 0.074 |
| TRF-analytic, 5 guided starts | 3 991 (99.8 %) | 99.6–99.9 | 3 923 | 9 | 80 (181) | 0.286 |
| Auto (TRF) | 3 970 (99.3 %) | 98.9–99.5 | 3 902 | 30 | 38 (210) | 0.141 |
| TRF-2point, guided | 3 918 (98.0 %) | 97.5–98.4 | 3 856 | 78 | 28 (76) | 0.160 |
| improved LM, guided | 3 931 (98.3 %) | 97.8–98.7 | 3 899 | 25 | 13 (64) | 0.047 |
| Powell, guided | 3 822 (95.6 %) | 94.9–96.2 | 3 586 | 178 | 153 (738) | 0.870 |
| Powell, user start | 2 872 (71.8 %) | 70.4–73.2 | 2 691 | 1 108 | 169 (735) | 0.903 |

*False success* = the optimizer reported success without an acceptable objective.

### 2.2 By scenario (acceptable of 200; low + moderate noise)

| scenario | TRF g | Powell g | Auto | LMi g | TRF-2pt g | TRF 5g | TRF user | Powell user |
|---|---|---|---|---|---|---|---|---|
| C01–C06, C10–C14, C16–C20 | 200 each | 200 each | 200 each | 200 each | 200 each | 200 each | 150–200 | 104–200 |
| C07 M7a | 200 | 200 | 200 | 200 | 196 | 200 | 189 | 98 |
| C08 M7b (protonation, zero totals) | 200 | **157** | 200 | 200 | 200 | 200 | 200 | 99 |
| C09 five constants | 200 | 200 | 200 | 200 | 200 | 200 | 187 | 36 |
| C15 weakly identifiable M4 | **129** | **65** | **170** | 131 | 122 | **191** | 48 | 40 |

Every failure of TRF from the guided start is in C15, a deliberately poor
design (9 points to 0.6 equivalents) in which **all 200 data sets have more
than one reference minimum** (cond(J_truth) ≈ 90, predicted SE up to 0.57 log
units). There the failures are distinct local minima (median Δχ² 5.0, max 34.5
for TRF; 4.3 / 32.6 for Powell), i.e. a search problem rather than a local-
optimizer problem; five guided starts recover 191/200 and Auto 170/200.

### 2.3 Truth recovery (max |θ − θ_true| / SE_pred ≤ 3), reported separately

| finalist | all 4 000 | without C20 (3 800) |
|---|---|---|
| TRF-analytic, guided | 3 694 | 3 642 |
| TRF-analytic, 5 guided | 3 726 | 3 674 |
| Auto (TRF) | 3 711 | 3 659 |
| TRF-2point, guided | 3 708 | 3 656 |
| improved LM, guided | 3 696 | 3 644 |
| Powell, guided | 3 686 | 3 634 |
| TRF-analytic, user start | 3 464 | 3 412 |
| Powell, user start | 2 719 | 2 677 |

Outside C15 and C20 every guided finalist recovers 195–200 of 200 per
scenario. C20 (52/200 for every method alike) is a limitation of the
registered criterion, not of the optimizers: SE_pred uses the nominal floor
σ = 2 × 10⁻⁴, whereas C20's noise is σ_ij = 2 × 10⁻⁴ + 0.01|signal_ij|, so its
SE is underestimated. C15 (weak identifiability) depends on the method:

| C15, truth recovered of 200 | n |
|---|---|
| TRF, 5 guided starts (multi-start) | 94 |
| TRF-2-point, guided | 80 |
| Auto | 79 |
| LMi, guided | 64 |
| TRF-analytic, guided | 62 |
| Powell, guided | 60 |
| manual (uniform) starts | 9–13 |

*Correction (scientific consolidation, 2026-12):* an earlier version of this paragraph
said "60–79 of 200 for every method". `summary.json` shows 94 for the multi-start with
five guided starts and 9–13 from manual starts. The causes are analysed in
`PRACTICAL_IDENTIFIABILITY_C15.md`. The guided start never fell within 0.05 of the truth
(`guided_coincides_with_truth` = 0 in all 4 000 data sets), so no control fit
was needed.

### 2.4 Noise-free deterministic starts (20 scrambled-Sobol starts each)

For noise-free data the minimum is ≈ 0 and Δχ² is not meaningful; the
registered criterion is |θ − θ_true| ≤ 10⁻³ from a single start:

| scenario | TRF-analytic | improved LM | historical LM | Powell |
|---|---|---|---|---|
| C04 HG+HG2+H2G | 18 | 19 | 19 | 11 |
| C07 M7a | 18 | 12 | 8 | 7 |
| C08 M7b | 20 | 18 | 20 | 10 |
| C09 five constants | 19 | 13 | 9 | 3 |
| **total (of 80)** | **75** | 62 | 56 | 31 |

### 2.5 Decision rules (§1.6)

1. **Met.** TRF (analytic, guided) 98.2 % ≥ Powell (guided) 95.6 % pooled; no
   scenario below Powell (worst difference 0.0 points; +21.5 in C08, +32.0 in
   C15); median evaluations 15 < 153. TRF may replace Powell as the
   *recommended* local optimizer. (Changing the *default* is left to the author.)
2. **Met.** Every scenario has cond(J_truth) < 10⁸; Auto 99.3 % ≥ 98 %; median
   cost 38 evaluations = 2.5× the single guided TRF fit (per-data-set ratio
   median 2.3, p95 10.4) ≤ 4×. Auto may be offered as experimental. Paths:
   local 3 269, profile 400 (C01, C14), local+Sobol 293, local+Sobol+global 38.
3. **Not met → the improved LM stays in `validation/`.** It equals TRF from
   the guided start (3 931 vs 3 929; truth 3 696 vs 3 694) with ~2 fewer
   evaluations (13 vs 15), but it is worse from poor starts (dev random 420 vs
   455) and in the noise-free single-start check (62 vs 75 of 80). Two
   evaluations do not justify a second production optimizer.
4. **Met.** TRF-2point 98.0 % vs TRF-analytic 98.2 % (0.3 points < 2): FD TRF
   is kept for the regimes without an analytic Jacobian (smoothing, relative
   lower bound), where the residual model already falls back to it.
