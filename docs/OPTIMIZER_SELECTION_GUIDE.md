# Optimizer and strategy selection guide (spectroscopy and NMR)

Evidence: `docs/TRF_CONFIRMATORY_VALIDATION.md` (20 scenarios, 4 000 data
sets), `docs/ANALYTICAL_VARPRO_OPTIMIZATION.md`, sheet *Performance* of
`validation/results/analytical_varpro/analytical_varpro_summary.xlsx`. The
earlier `docs/SOLVER_OPTIMIZER_SELECTION_GUIDE.md` remains the reference for the
concentration solvers.

## 1. Recommendation

| situation | optimizer | strategy |
|---|---|---|
| any fit with 2–5 free constants | **trf** | Local refinement from a reasonable start (use *Suggest initial values* for one), or **Multi-start** (default: user + guided + 4 perturbed starts) when the start is uncertain |
| exactly one free constant with finite bounds | any | **Profile search** (h = 0.5) |
| poorly designed or weakly identifiable experiment | trf | Multi-start; read *alternative solution found* and *identifiability* in the report |
| finite bounds, many distinct minima suspected | trf | Global search (differential evolution, then local) |
| want the program to choose the exploration | trf | Auto (Experimental) |
| reproduce an existing project | the project's optimizer | Local refinement (nothing changes) |

**Defaults.** The author approved these defaults (scientific consolidation, 2026-12):

* New Spectroscopy projects use **trf**. Saved projects keep their explicit optimizer,
  and a configuration without one still means Powell.
* NMR keeps Powell until NMR strategies are validated.
* The default Multi-start is the validated **guided** configuration: the user's start,
  the guided start and 4 perturbations of ±1 log unit. In C15 it recovered the truth in
  94 of 200 data sets, against 60–80 for a single guided start.
* Sobol starts over the bounds (2p + 2 by default) are an explicit choice under
  *Strategy settings*.

**Suggest initial values** (Spectroscopy, Optimization tab):

* computes the same concentration-guided start that the strategies use;
* respects fixed constants, bounds, the parameterization and reaction transforms;
* shows the values for review and replaces the table only after *Apply*;
* never starts a fit.

## 2. Why (confirmatory data, pooled over 20 scenarios)

| from the guided start | acceptable | strict | median evaluations | median time |
|---|---|---|---|---|
| trf (analytic Jacobian) | 98.2 % | 96.8 % | 15 | 0.056 s |
| powell | 95.6 % | 89.7 % | 153 | 0.87 s |

| from an uninformed user start | acceptable | false success |
|---|---|---|
| trf | 91.6 % | 332 / 4 000 |
| powell | 71.8 % | 1 108 / 4 000 |

Single fits, guided start, low noise (median seconds; `OPENBLAS_NUM_THREADS=1`):

| free constants × channels | trf | trf (2-point FD) | powell |
|---|---|---|---|
| 1 × 31 | 0.013 | 0.018 | 0.065 |
| 2 × 481 | 0.061 | 0.102 | 0.77 |
| 3 × 1001 | 0.113 | 0.222 | 2.82 |
| 4 × 1001 | 0.316 | 0.700 | 8.46 |
| 5 × 1001 | 0.158 | 0.443 | 7.66 (0/5 within Δχ² < 0.01 of the best) |

The analytic Jacobian costs about one residual evaluation (projection dominates
at many channels; the sensitivities are 0.1–0.16 ms); a central-FD Jacobian
costs 2p evaluations.

## 3. Reading the result

The report's *Optimization validation* block (also the XLSX sheet
*Optimization_validation* and `optimization_validation` in the JSON result)
answers six separate questions:

| question | where |
|---|---|
| Did the optimization finish properly? | Numerical convergence |
| Is the speciation valid (balances, no negative concentrations, inside the bounds)? | Physical/chemical feasibility |
| Is the returned point a local stationary point? | Local first-order optimality: a Gauss–Newton step would lower χ² by at most 10⁻³ s² (active bounds excluded). Local only: it never proves a global minimum |
| Do the data determine every free constant? | Parameter identifiability: structural (a constant or a combination without effect), conditioning, and practical (linearized SE above 1 log unit) |
| Can the standard errors be used? | Uncertainty reliability: `linearized` (usable as linearized SE), `not_validated` (constrained/smoothed estimators), `unreliable` (weak constants, active bounds, alternative minima), `not_available` |
| Is there an equally good alternative solution? | Alternative minima: only assessed when several starts were explored |

The headline is one of:

* **LOCALLY VERIFIED**: everything assessed is favourable;
* **LOCALLY VERIFIED WITH LIMITATIONS**: the fit converged, but the listed
  limitations apply (e.g. a constant is not identifiable): do not report those
  constants or their errors as determined;
* **NOT VERIFIED**: the point did not pass, or could not be given, the
  first-order test;
* **FAILED**: numerical failure or an infeasible speciation.

`not_assessed` always means the check was not made, never that it passed.
**fallback used** is always false: no optimizer replaces the one requested,
neither in the fit nor in the full-refit bootstrap.

## 4. Legacy and discouraged optimizers

* `cg`, `bfgs`, `slsqp`, `basinhopping` are no longer in the ordinary menu
  (defects documented in `docs/SOLVER_OPTIMIZER_COMPARATIVE_AUDIT.md`); a
  project that uses one keeps it and it is shown as a legacy item.
* `nelder-mead` stays available; on the development data it reached an
  acceptable objective in 417/480 (guided) and 293/480 (random) fits.
* `explicit_lm` (HM Fit's own LM) remains retired; see
  `docs/EXPLICIT_LM_REASSESSMENT.md`.

## 5. What no optimizer fixes

A start in the wrong basin, a weakly identifiable design (C15: two or more
minima in every data set) and correlated spectra are properties of the data;
use multi-start or profile search, compare the alternatives the report lists,
and improve the design when they persist.
