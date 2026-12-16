# C15: practical identifiability

Phase 3 of the scientific consolidation (`SCIENTIFIC_VALIDATION_CONSOLIDATION.md`). The
C15 model and constants are unchanged throughout:

* **Model M4:** H, G, HG, HG₂, H₂G, with log β = 4.0, 7.2, 7.0 and distinct spectra.
* **Original design** ("HG-poor"): 9 points, H = 1 mM, G from 0 to 0.6 equivalents,
  linear spacing.

**Campaigns:**

* `c15profiles`: profile likelihoods on the original 200 confirmatory data sets, 100 per
  noise level;
* `c15design`: 4 × 5 × 2 × 2 designs × 50 data sets = 4000 fits, with profiles on 8 data
  sets per design.

Tables: `validation/consolidation_analysis.py c15profiles|c15design`. The profile
likelihoods live in `validation/` only; they are not a GUI feature. Numbers below are from
the development run (0bae946). The definitive campaign at the validated SHA reproduces
them exactly (§6).

## 1. Correction of the earlier summary

`TRF_CONFIRMATORY_VALIDATION.md` said "C15: 60–79 of 200 for every method". `summary.json`
says otherwise. Truth recovered of 200 by method:

| method | recovered |
|---|---|
| TRF with 5 guided starts | 94 |
| TRF-2-point | 80 |
| Auto | 79 |
| LMi | 64 |
| TRF-analytic, guided | 62 |
| Powell, guided | 60 |
| manual starts | 9–13 |

The paragraph is corrected (0876068).

## 2. Analyses on the original 200 data sets (`c15profiles`)

Per data set:

* a search for minima: guided start, 16 Sobol starts and the confirmatory fits;
* the linearized analysis at the truth and at the best minimum: singular values of the
  unscaled and column-scaled J, correlation, column sensitivities, the weakest direction;
* a profile likelihood for each constant: adaptive grid, each point re-optimized from the
  nearest of the known minima, Δχ² = dof·(RSS_prof − RSS_min)/RSS_min, and the 95 % level
  χ²₁ = 3.84.

Results by noise level (low n = 100, moderate n = 100; values are for log β₁ / β₂ / β₃):

| quantity | low | moderate |
|---|---|---|
| scaled condition number at the truth | 27.6 | 181 |
| scaled condition number at the best minimum | 26.7 | 2.2×10⁴ |
| correlation at the truth β₁–β₂ / β₁–β₃ / β₂–β₃ | 0.962 / 0.946 / **0.995** | 0.906 / 0.878 / **0.998** |
| weakest direction \|v\| (β₁, β₂, β₃) | 0.22 / 0.75 / 0.62 | 0.09 / 0.75 / 0.66 |
| linearized SE at the truth (nominal σ) | 0.087 / 0.18 / 0.11 | 0.43 / 1.05 / 0.67 |
| linearized SE at the best minimum | 0.13 / 0.26 / 0.15 | 7×10³ / 500 / 174 |
| data sets with another minimum at Δχ² < 1 | 32 % | 74 % |
| data sets with another minimum at Δχ² < 3.84 | 50 % | 91 % (median 5.5 minima) |
| profile 95 % interval open below | 15 / 43 / 12 % | 84 / 46 / 61 % |
| profile 95 % interval open above | 45 / 0 / 0 % | 90 / 79 / 6 % |
| profile flat (open on both sides) | 9 / 0 / 0 % | 74 / 43 / 2 % |
| profile multimodal | 5 / 9 / 6 % | 13 / 33 / 25 % |
| profile asymmetric (ratio > 2) | 11 / 18 / 43 % | 0 / 14 / 31 % |
| profile 95 % interval closed on both sides | 49 / 57 / 88 % | 0 / 18 / 35 % |
| truth inside the profile 95 % interval | 92 / 92 / 96 % | 96 / 96 / 91 % |
| truth inside the linearized 95 % interval (at the best minimum) | 98 / 96 / 98 % | 100 / 100 / 98 % |
| closed profile width / linearized width (median) | 1.32 / 1.36 / 1.46 | — (linearized SE meaningless) |
| best minimum within 3 SE_pred(truth) of the truth | 65 % | 25 % |

**Linearized against profile intervals.**

* At low noise, the closed profile intervals are 30–50 % wider than the linearized ones
  and often asymmetric. The linear approximation is optimistic.
* At moderate noise, the linearized SE at the best minimum is huge, because the minimum
  lies in a flat region. Its intervals cover the truth trivially and carry no
  information. The profiles show what is actually happening: open or flat directions,
  with several minima inside the 95 % region.

## 3. Design campaign (`c15design`)

Factors:

* **points:** 9 / 15 / 25 / 40;
* **guest:** 0.6 / 1 / 1.5 / 2 / 3 equivalents;
* **spacing:** linear, or geometric (zero, then log-spaced from 2 % of the maximum);
* **noise:** low / moderate.

Each cell has 50 data sets. Per data set:

* one guided TRF fit, and TRF with 5 guided starts;
* "recovered": max |θ − θ_true| / SE_pred(truth) ≤ 3;
* "acceptable": within Δχ² < 1 of the best minimum found;
* profiles on 8 data sets per cell.

Selected cells (linear spacing); the original design is the first row:

| points | equivalents | noise | scaled cond | SE_pred (log β₁/β₂/β₃) | max \|corr\| | recovered single / 5 starts | acceptable single / 5 starts | another minimum Δχ² < 3.84 | profiles closed |
|---|---|---|---|---|---|---|---|---|---|
| **9** | **0.6** | low | 28 | 0.087/0.18/0.11 | 0.995 | 0.54 / 0.70 | 0.68 / 1.00 | 0.48 | 0.71 |
| 9 | 0.6 | moderate | 175 | 0.43/1.0/0.66 | 0.998 | 0.30 / 0.38 | 0.60 / 0.92 | 0.84 | 0.04 |
| 40 | 0.6 | moderate | 112 | 0.33/0.71/0.44 | 0.998 | 0.42 / 0.42 | 0.76 / 0.94 | 0.84 | 0.12 |
| 9 | 1 | moderate | 17 | 0.67/1.4/0.65 | 0.989 | 0.80 / 0.92 | 0.70 / 0.96 | 0.48 | 0.67 |
| 9 | 1.5 | moderate | 37 | 0.94/2.3/0.66 | 0.997 | 0.90 / 0.82 | 0.72 / 0.86 | 0.80 | 0.67 |
| 9 | **2** | moderate | 11 | 0.23/0.51/0.25 | 0.967 | 1.00 / 1.00 | 0.90 / 0.96 | 0.32 | 1.00 |
| 9 | **3** | moderate | 9 | 0.083/0.19/0.17 | 0.962 | 1.00 / 1.00 | 0.98 / 0.98 | 0.06 | 1.00 |
| 15 | 3 | moderate | 7 | 0.053/0.12/0.093 | 0.945 | 0.98 / 0.98 | 1.00 / 1.00 | 0.00 | 1.00 |
| 25 | 3 | moderate | 7 | 0.043/0.094/0.074 | 0.948 | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 | 1.00 |
| 25 | 2 | low | 11 | 0.015/0.033/0.015 | 0.971 | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 | 1.00 |

What the full table (80 cells) shows:

* **Guest range dominates.**
  * With ≤ 1 equivalent, the HG₂ and H₂G directions are almost collinear (β₂–β₃
    correlation 0.99–0.998). Several minima fall inside the 95 % region, the profiles
    are open, and recovery is 18–90 % whatever the number of points.
  * From **2 equivalents**, the condition number drops to 7–14 and SE_pred shrinks
    2–30× (more at low noise and with more points). The exception is geometric spacing
    with 9 points at 2 equivalents, where the condition number is 71–82. Alternative minima become rare (0–32 % at moderate noise, 0 % at low noise),
    all profiles close, and a *single* guided TRF fit recovers the truth in 98–100 % of
    the data sets.
  * 1.5 equivalents is enough at low noise, but not at moderate noise.
* **Number of points matters little.** SE scales roughly as 1/√n: from 9 to 40 points
  the SE shrinks about 2× at 2–3 equivalents. At 0.6 equivalents, 40 points do not
  rescue the design (recovery 0.42).
* **Spacing matters little.**
  * At ≥ 2 equivalents, geometric and linear spacing give similar results; linear is
    slightly better at 2 equivalents.
  * At 0.6 equivalents, geometric spacing with 9 points makes SE_pred enormous (2–23).
    Its "100 % recovered" is a symptom of that SE, not success.
* **The optimizer's share.** With one start, 30–50 % of the poor designs end outside
  Δχ² < 1 of the best minimum; 5 guided starts bring this to 86–100 % acceptable. Once
  the design is adequate (≥ 2 equivalents), one start suffices.

## 4. Cause of C15

| candidate cause | verdict |
|---|---|
| optimizer | **contributes, and is solved by multi-start.** A single local fit stops at a non-best minimum in up to 40 % of the poor-design data sets; 5 guided starts reach the best minimum in 86–100 %. This is why multi-start raised recovery from 62 to 94/200. |
| structural non-identifiability | **no.** The Jacobian at the truth has full rank (scaled condition 28 at low noise), and with a richer design the same model and constants are perfectly identifiable. |
| practical non-identifiability | **yes, the main cause.** Open, flat and multimodal profiles; several minima inside the 95 % region in 50–91 % of the data sets; the best minimum is far from the truth (> 3 SE_pred) in 35–75 % of the data sets. |
| design coverage | **yes, the root.** 0.6 guest equivalents barely populate HG₂, so HG₂ and H₂G cannot be told apart. |
| correlation | **yes, the mechanism.** β₂–β₃ correlation 0.995–0.998; the weakest direction is β₂ − β₃ (\|v\| ≈ 0.75/0.65). |
| uncertainty model | **the linearized SE is not adequate here.** At low noise it is 30–50 % too narrow and symmetric where the profile is asymmetric. At moderate noise it is huge and uninformative at the best minimum, and far too small at the truth: the "SE_pred" of the recovery criterion is a local approximation that does not describe a likelihood with several basins. The profile intervals cover the truth at 91–96 %. |

**Conclusion.** C15 is a practical-identifiability problem caused by the experimental
design (insufficient guest range), not an engine defect. HM Fit's part is:

* to find the best minimum, which multi-start does;
* to say that the result is not well determined, which the schema-v2 identifiability
  and alternative-minima assessments do: `locally_verified_with_limitations` or
  `not_verified`, never a clean "verified".

## 5. Design that improves C15

* **At least 2 guest equivalents (3 preferred)**, with 9–25 points and linear spacing.
  At moderate noise, 2 equivalents with 9 points gives:
  * condition number 11, against 175 for the original design;
  * SE 2–2.6× smaller than SE_pred of the original design;
  * profiles closed in all data sets;
  * 100 % recovery with a single start.
* With 3 equivalents and 15 points, the SE is 7–8× smaller than in the original design.
* Adding points without extending the guest range does not help.

## 6. Definitive campaign

The definitive campaign ran both C15 campaigns, `c15profiles` (200 data sets) and
`c15design` (4000 fits), from a clean worktree of the validated SHA
`4d1e726d3b44295e698276b7c3b956c26a537509`. Their tables are **identical value for value**
to the development tables:

* `c15profiles`: 117 of 117 entries;
* `c15design`: 1362 of 1362 entries.

The computation is deterministic: integer seed words, one BLAS thread. So the numbers above
are the definitive ones.

These campaigns had no independent confirmation with a new seed base. C15's diagnosis
rests on a deterministic property of the design (condition number, correlation) and on
rates measured over 200 and 4000 fits; the independent confirmatory campaign and the
independent bootstrap (`SCIENTIFIC_VALIDATION_CONSOLIDATION.md` §8) include C15 on new
data and show the same weak identifiability:

* TRF with 5 guided starts again has most of its failures in C15 (17 of 17);
* the conditional bootstrap ends in worse minima in C15 only.

Figures: `validation/results/scientific_consolidation/figures/c15_profiles.png`,
`c15_design_single_recovered.png`, `c15_design_profiles_closed.png`.
