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
