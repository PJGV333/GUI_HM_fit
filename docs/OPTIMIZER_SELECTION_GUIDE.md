# Optimizer and strategy selection guide (spectroscopy and NMR)

Evidence: `docs/TRF_CONFIRMATORY_VALIDATION.md` (20 scenarios, 4 000 data
sets), `docs/ANALYTICAL_VARPRO_OPTIMIZATION.md`, sheet *Performance* of
`validation/results/analytical_varpro/analytical_varpro_summary.xlsx`. The
earlier `docs/SOLVER_OPTIMIZER_SELECTION_GUIDE.md` remains the reference for the
concentration solvers.

## 1. Recommendation

| situation | optimizer | strategy |
|---|---|---|
| any fit with 2–5 free constants | **trf** | Local refinement from a reasonable start, or **Multi-start** (user + guided + 2p + 2 starts) when the start is uncertain |
| exactly one free constant with finite bounds | any | **Profile search** (h = 0.5) |
| poorly designed or weakly identifiable experiment | trf | Multi-start; read *alternative solution found* and *identifiability* in the report |
| finite bounds, many distinct minima suspected | trf | Global search (differential evolution, then local) |
| want the program to choose the exploration | trf | Auto (Experimental) |
| reproduce an existing project | the project's optimizer | Local refinement (nothing changes) |

Powell remains the default optimizer of new projects until the author
decides otherwise (decision rule 1 of the confirmatory protocol is met: TRF may
replace it as the recommended optimizer).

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

The report's *Optimization validation* block (also in the XLSX sheet
*Optimization_validation*):

* **validation status** — `verified` only if speciation and balances are valid,
  the inner solution converged, the returned point passes the first-order test
  and no equally good alternative minimum was found; `failed` if the optimizer,
  the speciation or the balances failed or a constant left the bounds;
  `not_verified` otherwise.
* **local optimality verified** — a Gauss–Newton step from the returned point
  would lower χ² by at most 10⁻³ s² (active bounds excluded). A first-order
  test; not a proof of global optimality.
* **alternative solution found** — only assessed when several starts were
  explored; another distinct minimum within Δχ² < 1 means the data do not
  decide between them.
* **identifiability status** — condition number of the column-scaled Jacobian
  (`poorly_identified` above 10⁸, `not_identifiable` if rank deficient).
* **jacobian source** — `analytic`, `finite-difference`, `mixed` or `none`
  (derivative-free optimizer).
* **fallback used** — always false: no optimizer replaces the one requested,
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
