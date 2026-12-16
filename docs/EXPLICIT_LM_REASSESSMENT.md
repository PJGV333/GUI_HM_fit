# Reassessment of HM Fit's explicit Levenberg–Marquardt optimizer

Branch `feat/analytical-varpro-optimization`. Raw data:
`validation/results/analytical_varpro/raw/{refmodel,production}.jsonl.gz`,
`validation/results/analytical_varpro/m7a_diagnosis.json`; summaries in
`summary.json` and `analytical_varpro_summary.xlsx` (sheets *Historical LM* and
*Improved LM*). Reproduce with `python -m validation.analytical_varpro refmodel|m7a|production`
(`OPENBLAS_NUM_THREADS=1`).

## 1. What the historical optimizer was

`validation/explicit_lm.py` (moved out of `hmfit_core/utils` in `a7947b4`,
introduced in `60c6119`, integrated in `e79343b`/`613fa18`, rejected at the
APIs in `3a8a57e` and retired from the processors in `a7947b4`). It is a
bounded Marquardt iteration on the outer equilibrium constants:

* step from the augmented system `[J; sqrt(lambda) D] delta = [-r; 0]`, solved by
  SVD least squares, with `D = diag(||J_j||)` recomputed from **the current
  Jacobian** at every iteration;
* damping update ÷3 on acceptance, ×10 on rejection;
* bounds handled by **clipping the trial point**;
* stopping on relative step < xtol, relative actual decrease < ftol or scaled
  gradient < gtol;
* in production the Jacobian of the spectroscopy objective came from
  `profile_jacobian` (analytic projection with a *central finite-difference*
  dC/dθ) or from finite differences of the residual.

It was retired because, on the phase-3 comparisons, it reached a worse SSQ than
Powell on some data sets or exhausted its iterations, and Powell stayed the
default (CHANGELOG, `docs/STABILITY_CONSOLIDATION_REPORT.md`). No root cause was
recorded at the time. This document provides it.

`validation/lm_lab.py::historical_lm_traced` is a statement-for-statement copy
that also records every iteration; on all 120 M7a runs and in
`tests/test_analytical_varpro_optimization.py` it returns exactly the same
point as `explicit_lm` (bitwise).

## 2. Reproduction of the earlier figures

Same 480 development data sets as the previous audit (8 scenarios × 2 noise
levels × 30 replicates; seed base 7 212 614), same random and guided starts,
same independent engine (`RefModel`, independent speciation and SVD
Golub–Pereyra Jacobian). Acceptable = Δχ² < 1 against the best known
minimum (s² = F_best/dof).

| method (RefModel engine) | random start | guided start |
|---|---|---|
| historical LM | **412/480** | **420/480** |
| SciPy TRF (`x_scale='jac'`) | **453/480** | **480/480** |

These are exactly the figures of the previous audit (412/453/420/480). All 60
guided failures of the LM are in scenario M7a (H, G, HG, HG2, H2G, H2G2;
true log β = 4.5, 8.0, 7.5, 12.0).

On the production engine (HM Fit's residual, analytic VarPro Jacobian of
`hmfit_core/optimization`) the result is the same: historical LM 411 (random)
and 420 (guided, again all M7a); the LM converges in fewer residual evaluations
(median 8 guided, 24 random) than TRF (15, 20) when it does converge.

## 3. Why it fails on M7a (iteration-level diagnosis)

`m7a_diagnosis.json` traces the 120 M7a runs (60 guided, 60 random).

| | guided (60) | random (60) |
|---|---|---|
| LM-hist fails (Δχ² ≥ 1) | 60 | 47 |
| … stopped with log β(H2G2) = −1 (lower bound) | 60 | 19 |
| stop reason | ftol 60 | ftol 55, other 5 |
| condition number of J at the stop (median) | 1.6 × 10¹³ | 1.7 × 10¹⁰ |
| scaled gradient at the stop (median) | 0.32 | 0.28 |
| clipped steps (median) | 13 | 36.5 |
| same LM with running-max column scaling fails | **0** | 24 |
| TRF fails | 0 | 6 |

Trajectory (guided start x0 = [3.08, 6.16, 6.16, 9.24]): after about five
iterations the H2G2 column of J shrinks (the species is still minor). Because
the damping matrix uses the **current** column norms, that direction is
effectively undamped; the raw step in log β(H2G2) is −16.9, it is clipped to the
lower bound −1, H2G2 disappears (maximum fraction 2.4 × 10⁻¹⁵, column norm
4 × 10⁻¹⁴) and the objective becomes flat in that coordinate. The iteration
then converges (ftol) on the three-species sub-model, F ≈ 9.4 × 10⁻³ against
2.4 × 10⁻⁵ at the true minimum, with a large scaled gradient. TRF, whose
scaling is the running maximum of the column norms (MINPACK), keeps the step in
H2G2 bounded (θ₄ ≈ 7.4 mid-run) and reaches 12.0.

The failure is therefore **Marquardt scaling by the current column norms,
combined with bound clipping, entering a degenerate region of the model** — not
an error in the gradient, the Jacobian, its precision or the speciation.

## 4. Improved LM and ablation

`improved_lm` (same augmented SVD step) with five independent switches:
Nielsen gain-ratio damping, running-max scaling, projected bounds (active set),
projected-gradient stopping on the undamped step, and lazy Jacobians. Each
variant is “all improvements minus one” (`LMi-all-X`) or “historical plus one”
(`LMi-none+X`). RefModel engine, 480 data sets:

| variant | guided | random | random failures (Δχ² ≥ 1) by scenario |
|---|---|---|---|
| historical | 420 | 412 | M7a 47, M2-stat-corr 11, M4 10 |
| LMi-none + running-max scaling | **480** | 421 | M7a 24, M2-stat-corr 18, M4 10, M7b 6 |
| LMi-none + gain update | 420 | 412 | |
| LMi-none + projected bounds | 420 | 405 | |
| LMi-none + projected stop | 420 | 424 | |
| LMi-all (all five) | 480 | 428 | M7a 24, M2-stat-corr 10, M4 10 |
| LMi-all − running-max scaling | 420 | 421 | |
| LMi-all − projected bounds (clip) | 480 | **436** | M7a 19, M2-stat-corr 10, M4 10 |
| TRF | 480 | **453** | M4 10, M7a 6, M2-stat-corr 5, M3 4 |

Running-max scaling alone removes every guided failure; no other single change
does. The best LM variant (436/480 from random starts) remains below TRF
(453/480). On the production engine the improved LM (`LMI_BEST`: gain update,
running-max scaling, clipping, projected stop, lazy Jacobian) gives 480/480
guided (median 13 evaluations against 15 for TRF, 0.043 s against 0.055 s) and
420/480 from random starts against 455/480 for TRF.

Confirmatory data (new seeds, 20 scenarios): see
`docs/TRF_CONFIRMATORY_VALIDATION.md` (finalist *LMi-analytic|guided*).

## 5. Decision (option C)

* The **analytic sensitivities, the VarPro Jacobian, the diagnostics and the
  search strategies** developed here are kept in `hmfit_core/optimization`.
* The **outer optimizer is SciPy's TRF**; an HM Fit LM is not reinstated in
  production: its only advantage is ~2 fewer evaluations from good starts,
  it is less robust from poor starts, and it would be one more optimizer to
  maintain. The historical and improved LM stay in `validation/` for
  reference and regression.
* Nothing in this decision favours an algorithm because it was written in HM Fit:
  the HM Fit components kept are those that were measured to be correct
  (Jacobian) or necessary (search); the optimizer is the external one that was
  measured to be more robust.
