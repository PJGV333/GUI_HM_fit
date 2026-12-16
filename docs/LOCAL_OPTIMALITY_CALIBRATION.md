# Calibration of the local first-order optimality criterion

`hmfit_core/optimization/validation.py` declares a returned point first-order
stationary when

    Δχ²_GN = dof · ‖P_J r‖² / ‖r‖²  ≤ τ          (τ = GN_DCHI2_TOL, currently 10⁻³)

where `r` is the production residual (weights and penalty rows included), `J`
its Jacobian restricted to the free constants not held by a KKT-consistent
active bound (columns scaled to unit norm), `P_J` the orthogonal projector on
range(J) and `dof` the estimator's residual degrees of freedom. τ = 10⁻³ was
chosen without a calibration campaign. This document registers the campaign
(§1, committed before it ran), then reports it (§2 onwards).

## 0. Mathematical review

* **Meaning.** For the linearized model r(θ + δ) ≈ r + Jδ, the Gauss–Newton
  step δ = −J⁺r lowers RSS by exactly ‖P_J r‖². Dividing by s² = RSS/dof
  expresses the promised decrease in units of the statistical resolution: in
  one dimension Δχ² = (Δθ/SE)², so Δχ²_GN ≤ τ means that the remaining step is
  at most √τ standard errors (τ = 10⁻³ → 0.03 SE). The criterion is invariant to
  the scale of the data, of the residual and of each parameter.
* **Fixed constants** have no column. **Active bounds**: a constant at a bound
  whose gradient points outward is removed (KKT-consistent); one whose gradient
  points inward stays and fails the test if the decrease is real.
* **Rank-deficient / ill-conditioned J**: P_J is computed from the SVD of the
  column-scaled J with a rank tolerance, so a null direction neither helps nor
  harms; an ill-conditioned direction is kept (its GN step can be large while
  promising a small decrease; the criterion measures the decrease, not the
  step).
* **Weighted, heteroscedastic, IRLS**: r is the weighted residual of the
  estimator; with IRLS the weights of the final subproblem are held fixed, as in
  the optimizer. With OLS on heteroscedastic data s² is a pooled scale; the
  criterion stays scale-free.
* **Soft regularization, NNLS**: penalty rows enter r and J (the production
  objective); dof counts data only. NNLS has kinks where the active set
  changes; J is the one-sided derivative of the current active set.
* **Noise-free data**: at the exact solution r is round-off and P_J r/‖r‖ is a
  random projection, so Δχ²_GN ≈ p: the ratio test cannot pass. A round-off
  floor (‖r‖ ≤ c·ε·‖data‖, c = 10³) declares such points stationary; its
  factor is calibrated as well.
* **dof ≤ 0**: s² is undefined; the test is `not_assessed`.
* **Large-residual (curved) problems**: the GN model ignores Σ rᵢ∇²rᵢ; the
  campaign measures how far the true decrease departs from the GN prediction.

## 1. Registered protocol (committed before the campaign)

### 1.1 Data and regimes

New seed base `7_232_616` (never used before), word 1 = calibration set,
word 2 = confirmation set; the two sets share no data set. Regimes (production
residual models; spectroscopy unless stated):

| id | regime | construction |
|---|---|---|
| R01 | OLS, identifiable | confirmatory scenarios C01–C11, C13, C14, C16–C18 (rotating), low/moderate noise |
| R02 | fixed constant | C12 (H2G fixed) |
| R03 | active bounds | C19 (physical bounds) and a box whose upper bound is 0.5 below one true constant |
| R04 | weakly identifiable / ill-conditioned | C15 |
| R05 | wavelength weights | C02 with random weights in [0.5, 2] |
| R06 | heteroscedastic, OLS | C20 |
| R07 | heteroscedastic, WLS 1/σ² | C20 with per-observation weights 1/σ_ij |
| R08 | soft penalty (absolute, μ = 10⁻²) | C02 with a negative-absorptivity component |
| R09 | NNLS (hard) | idem |
| R10 | noise-free | C02, C04, C07, C09 without noise |
| R11 | low dof (1–4) | C02 model, 4–5 channels, n_abs + 1 points |
| R12 | NMR, IRLS weights fixed | 1:2 host signals, unequal per-signal weights (as a final IRLS cycle) |

60 data sets per regime and set.

### 1.2 Points

For each data set: a reference search (TRF analytic from the guided start, the
user-like uniform start and 8 scrambled Sobol starts; distinct minima within
0.01 in θ merged). Points to classify:

1. **optimizer outputs**: TRF truncated at max_nfev ∈ {2, 3, 5, 8, 13, 21} and
   untruncated (production options), from the guided and the uniform start;
   Powell and Nelder–Mead (production options) from the guided start;
2. **controlled perturbations** of the best minimum θ*: θ* + δ·SE·u for
   δ ∈ {10⁻³, 10⁻², 3×10⁻², 0.1, 0.3, 1}, two random unit directions u in
   SE-scaled coordinates (SE from the linearized covariance at θ*), clipped to
   the box;
3. **genuine suboptimal minima**: every other distinct minimum of the
   reference search.

### 1.3 Independent reference label

For each point x: refine with bounded TRF from x with the analytic Jacobian
(ftol = xtol = gtol = 10⁻¹⁵, max_nfev = 2000), then again from that result with
a 3-point finite-difference Jacobian; x_loc is the better of the two. x_loc is
accepted as a reference local minimum only if (a) the first-order test with the
**finite-difference** Jacobian gives Δχ²_GN ≤ 10⁻⁶ (or round-off), and (b)
controlled perturbations x_loc ± h·v_k along the principal directions of the
scaled J (h giving a predicted Δχ² = 0.01) never lower RSS by more than 10⁻⁴ s²
(second-order check). Otherwise the point is `reference_unresolved` (counted,
excluded).

Label (noisy regimes), with Δχ²_loc = (RSS(x) − RSS(x_loc)) / (RSS(x_loc)/dof):

* **converged**: Δχ²_loc ≤ 10⁻³ (remaining error ≤ 0.03 SE);
* **grey zone**: 10⁻³ < Δχ²_loc ≤ 10⁻² (not counted as an error either way);
* **not converged**: Δχ²_loc > 10⁻² (> 0.1 SE).

A genuine minimum that is not the best minimum is **converged** for this
criterion (its suboptimality is the alternative-minima assessment's business).
Noise-free regime (R10): converged if max|θ − θ_loc| ≤ 10⁻⁶, not converged if
> 10⁻⁴, grey in between.

### 1.4 Quantities

For τ ∈ {10⁻¹, 10⁻², 10⁻³, 10⁻⁴, 10⁻⁵, 10⁻⁶} and the round-off factor
c ∈ {10³, 10⁶, 10⁹}:

* **false positive** (FP): test passes, label not converged; rate over
  not-converged points;
* **false negative** (FN): test fails, label converged; rate over converged
  points; reported separately for genuine suboptimal minima;
* the pass rate of production fits (untruncated TRF, Powell, Nelder–Mead);
* the ratio Δχ²_loc / Δχ²_GN (accuracy of the GN prediction);

all per regime and pooled, with Wilson 95 % intervals.

### 1.5 Decision rule

On the **calibration** set choose the largest τ such that

1. FP rate ≤ 1 % pooled and ≤ 2 % in every regime with ≥ 50 not-converged
   points;
2. genuine suboptimal minima pass at ≥ 99 %.

The round-off factor: the smallest c with noise-free FN ≤ 5 % and FP ≤ 1 %.
On the **confirmation** set the chosen (τ, c) must satisfy the same rules; if
not, the next smaller τ that satisfies them on both sets is taken. The current
τ = 10⁻³ is kept unless the rule selects another value.

### 1.6 Amendment before the campaign ran (pilot findings, 2 × 12 data sets, not used in the analysis)

The pilot exposed three defects of the *reference* (not of the production
criterion); they were fixed before any calibration or confirmation data were
generated:

1. **Finite-difference reference.** At points where a species nearly vanishes
   (log β at the lower bound) the production residual is not smooth at the
   10⁻³–10⁻² scale (the VarPro least-squares solve changes rank through `rcond`).
   The default central-difference step then gives a wrong Jacobian (gradient
   of the wrong sign; Δχ²_GN 0.107 where the analytic and a 5-point h = 10⁻⁵
   estimate give 3 × 10⁻¹⁰). The reference Jacobian is now a 5-point central
   difference with the step chosen per column (7 steps from 10⁻³ to 10⁻⁶,
   relative; the step whose estimate agrees best with the next smaller one).
   It remains independent of the analytic code.
2. **Reference refinement.** Flat, curved valleys (C15) and minima on the box
   edge need more than two TRF runs: the reference now alternates analytic TRF,
   TRF with `x_scale='jac'` and 3-point TRF, follows any descent direction the
   second-order check finds, and polishes with Powell (≤ 6 rounds).
3. **Reference acceptance.** The reference first-order threshold is 10⁻⁴
   (instead of 10⁻⁶): the finite-difference Jacobian itself carries errors of
   order 10⁻⁴ in ill-conditioned problems, and a residual Δχ² of 10⁻⁴ at the
   reference point bounds the label error at a tenth of the "converged"
   boundary. Exact fits (‖r‖ ≤ 10⁻⁹ ‖data‖, the speciation solver's precision)
   are accepted as such; a noise-free minimum's residual is the solver's
   precision (≈ 10⁻¹¹ relative), not round-off.

**Candidate variant of the criterion.** The pilot also showed that the
production test's treatment of active bounds (dropping columns whose gradient
points outward) is a heuristic. The exact first-order quantity is the decrease
of the bounded Gauss–Newton subproblem
min ‖r + Jδ‖ subject to lo ≤ θ + δ ≤ hi (`gauss_newton_dchi2_bounded`). Both
variants are recorded for every point. Decision: the τ rule of §1.5 is applied
to each variant; the bounded variant replaces the current one only if, at its
selected τ, it has a lower pooled FN rate and an FP rate not higher (both sets).

**Production inner-solver limitation found by the pilot** (reported, not part
of the calibration): with the absolute soft penalty and a negative true
spectrum, the weighted Newton inner solve does not converge at 3 of 4 uniform
starts in the wide box (`WeightedLinearSolveError`); those starts are recorded
as errors.

### 1.7 Amendment 2 — after the calibration set, before the confirmation set was analysed

Registered after analysing the calibration set (`optcal`) and **before any
analysis of the confirmation set** (`optconf`, whose rows were being generated
by the same unchanged code; nothing in this amendment changes how points are
generated, only how they are labelled).

**What the calibration set showed.** Under the registered rule (§1.5) no τ
satisfies the criteria for either variant (tables in §2). The persistent false
positives — points that pass even at τ = 10⁻⁶ — are not failures of the test:
76 of 76 were inspected. 71 are points with two constants on the lower bound
of the box (the species vanish, θ = [−1, −1, 8.47] or [0, 0, 8.47] in the M4
models), with outward gradients for the held constants and a stationary free
constant. These are genuine **constrained local minima**; the reference search
itself had returned them as "suboptimal minimum 1". The reference labelled
them "not converged" because its second-order check steps a predicted
Δχ² = 0.01 along each principal direction, which along a direction of almost
zero sensitivity is a step of several log units: the reference left the
neighbourhood and descended into another minimum 5 log units away. That is a
defect of the reference (a non-local move), the same class as the
"genuine suboptimal minimum" the protocol already excludes from the failures.

**Amended label.** For every point whose first reference x_loc lies farther
than r = 0.1 (log10 units, a factor 1.26 in K) from the point in the max norm,
the reference is recomputed with the same procedure restricted to the box
∩ {|θ − x|∞ ≤ r} (`t_optball`, phases `optcalball` and `optconfball`). The
point's label is then taken from this local reference x_b:

* x_b not on the ball boundary (inside the original box): label from
  Δχ²_b = (RSS(x) − RSS(x_b)) / (RSS(x_b)/dof) with the §1.3 thresholds
  (noise-free: max|θ − θ_b|, §1.3 thresholds);
* x_b on the ball boundary (descent continues beyond r): **not converged** if
  Δχ²_b > 10⁻² (noise-free: |θ − θ_b| > 10⁻⁴), **grey** otherwise;
* the ball reference not accepted (first/second order): unresolved.

Points whose first reference ends within r keep their §1.3 label. The decision
rules of §1.5 and §1.6 are unchanged and are applied to the amended labels of
both sets; because the amendment was designed on the calibration set, the
**confirmation set is the deciding evidence** and the calibration-set results
under the amended labels are reported as exploratory. The results under the
original labels are reported as well.

## 2. Results and decision

Development run:

* points generated at 97cd1c7;
* ball reference of amendment 2 at 0bae946;
* 12 regimes × 60 data sets per set;
* about 20 650 points per set.

The definitive campaign (§3) reproduces these numbers from the validated SHA and adds an
independent confirmation set with a new seed base. Tables:
`validation/consolidation_analysis.py optcal|optconf`.

### 2.1 Original labels (§1.3)

No τ satisfies the rule for either variant.

* **False positives.** The pooled FP rate never goes below 0.5 % (heuristic) or 0.7 %
  (bounded). R03 (active bounds) exceeds 2 % at every τ.
* **Suboptimal minima** pass at 62 % (heuristic) and 94 % (bounded) at τ = 10⁻³.

Inspection (§1.7) showed that the persistent false positives were genuine constrained
minima that the reference had left through a non-local move.

### 2.2 Amended labels (§1.7): pooled rates, round-off factor c = 10⁹

| set | variant | τ | FP / not converged | FN / converged | suboptimal minima passing |
|---|---|---|---|---|---|
| calibration | heuristic (production) | 10⁻² | 143/7646 = 1.87 % | 0.88 % | 161/228 |
| calibration | heuristic | **10⁻³** | **6/7646 = 0.08 %** [0.04, 0.17] | **1.02 %** | 153/228 = 67 % |
| calibration | heuristic | 10⁻⁴ | 0/7646 | 19.7 % | 150/228 |
| calibration | bounded | 10⁻³ | 7/7646 = 0.09 % | 0.30 % | 191/228 = 84 % |
| confirmation | heuristic | 10⁻² | 133/7559 = 1.76 % | 1.06 % | 152/238 |
| confirmation | heuristic | **10⁻³** | **0/7559 = 0.00 %** [0.00, 0.05] | **1.25 %** | 147/238 = 62 % |
| confirmation | heuristic | 10⁻⁴ | 0/7559 | 19.7 % | 145/238 |
| confirmation | bounded | 10⁻³ | 1/7559 = 0.01 % | 0.41 % | 198/238 = 83 % |

* Every regime has FP ≤ 2 % at τ ≤ 10⁻³ in both sets.
* The rule fails only on criterion 2, suboptimal minima passing ≥ 99 %, at every τ that
  satisfies criterion 1.

**Where the failing genuine minima are.**

* Almost all are in R04, the weakly identifiable C15 model: 84 of 91 failures (heuristic,
  confirmation set).
* They are true minima: median Δχ²_loc is 3×10⁻⁵.
* The Gauss–Newton prediction there is 0.4 (median). In a flat, curved valley the GN step
  is several log units long, and over that distance the linear model is not valid, so the
  decrease it predicts does not exist.
* Bounding the GN step by the box (bounded variant) halves these failures, but does not
  remove them.

The test can therefore report "not satisfied" at a genuine minimum of a weakly identified
problem. Such points are flagged by the identifiability assessment as well, so the overall
status is not favourable either way, but the local-optimality reason is then a false alarm.
This is recorded as a limitation.

### 2.3 Decision (registered rule, §1.5–§1.7)

* **τ.** The rule selects no τ, because criterion 2 fails at every τ. By §1.5 "the current
  τ = 10⁻³ is kept unless the rule selects another value": **`GN_DCHI2_TOL` stays 10⁻³**.

  It is also the value at which criterion 1 holds with the lowest FN:
  * FP: 0.08 % on the calibration set, 0 % on the confirmation set;
  * FN: 1.0 % and 1.25 % (outside R04: 0.5 %).

  τ = 10⁻² doubles the FPs (1.8 %, over the limit) and τ = 10⁻⁴ multiplies the FNs by 20.
* **Variant.** The bounded variant has a lower FN at τ = 10⁻³ on both sets, and its FP is
  not lower:
  * calibration: 0.09 % against 0.08 %;
  * confirmation: 1 point against 0.

  The rule of §1.6 requires a selected τ and an FP not higher on both sets, so **the
  heuristic variant stays in production**.

  The bounded variant is recommended for the owner's decision. It cuts FNs by a factor of
  3 and failures at genuine minima by 2, at the cost of 1 FP in 7559. A step-length-limited
  (trust-region) GN prediction would address the R04 false alarms; it is not implemented.
* **Round-off factor.** The smallest c with noise-free FN ≤ 5 % and FP ≤ 1 % is **c = 10⁹**
  on both sets (FN 0 %, FP 0 %). The previous c = 10³ rejected 85 % of the converged
  noise-free fits.

  **`ROUNDOFF_RMS` = 10⁹ ε ≈ 2.2×10⁻⁷ relative to the data norm.** Changed in
  `hmfit_core/optimization/validation.py`, with a regression test. Measured data never
  approach an exact fit this closely; the change affects only synthetic noise-free data.
* **Production fits.** The test passes on the confirmation set at τ = 10⁻³ for:
  * 91.6 % of untruncated TRF fits (1273/1390);
  * 76.6 % of Powell fits (547/714);
  * 81.3 % of Nelder–Mead fits (566/696).

  These are the original-label pass counts. The failures are mostly genuinely
  unconverged derivative-free fits and R04 minima.

## 3. Definitive campaign and independent confirmation

Definitive run from a clean worktree of the validated SHA
`4d1e726d3b44295e698276b7c3b956c26a537509`. The protocol is in
`REPRODUCIBILITY_PROTOCOL.md`; the results are in
`validation/results/scientific_consolidation/`.

### 3.1 Reproduction (seed base 7 232 616)

The calibration and confirmation sets were regenerated, and their ball references
recomputed, from the validated code. The analysis tables (`tables/reproduction_optcal.json`,
`tables/reproduction_optconf.json`) are **identical value for value** to the development
tables of §2: 2489 of 2489 entries each, timings excluded. The decision rule therefore
gives the same decision: τ = 10⁻³, heuristic variant, c = 10⁹.

### 3.2 Independent confirmation (new seed base 7 252 618)

A third set, never seen before: 12 regimes × 60 data sets, 20 669 points, with the
labels and ball references computed exactly as for the confirmation set.

| set | variant | τ | FP / not converged | FN / converged | suboptimal minima passing |
|---|---|---|---|---|---|
| independent, original labels | heuristic | 10⁻³ | 50/7972 = 0.63 % [0.48, 0.83] | 0.99 % | 113/180 |
| independent, amended labels | heuristic (production) | 10⁻² | 140/7566 = 1.85 % | 1.15 % | 150/238 |
| independent, amended labels | heuristic | **10⁻³** | **0/7566 = 0.00 %** [0.00, 0.05] | **1.27 %** | 147/238 = 62 % |
| independent, amended labels | heuristic | 10⁻⁴ | 0/7566 | 20.0 % | 144/238 |
| independent, amended labels | bounded | 10⁻³ | 2/7566 = 0.03 % [0.01, 0.10] | 0.25 % | 201/238 = 84 % |

* **Round-off factor.**
  * c = 10⁹: noise-free FN 0 % and FP 0 % (1087 converged, 455 not converged).
  * c = 10³ would reject 87 % of the converged noise-free fits.
* **Where the failures sit (heuristic, τ = 10⁻³).**
  * R04: FN 63/368;
  * R03: 42/885;
  * R11: 24/936;
  * every other regime ≤ 5.
* **Production pass rates (original labels).**
  * TRF: 1267/1382 = 91.7 %;
  * Powell: 555/712 = 77.9 %;
  * Nelder–Mead: 575/696 = 82.6 %.

**Conclusion.** The new data reproduce every decision. τ = 10⁻³ meets criterion 1 with
FP 0 %, criterion 2 still fails at every τ, and c = 10⁹ is again the smallest admissible
round-off factor. The bounded variant again has fewer FNs (0.25 % against 1.27 %) and
slightly more FPs (2 against 0), which confirms the recommendation in §2.3 without
changing the production rule.
