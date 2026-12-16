# Optimization strategies and the experimental *Auto* strategy

Code: `hmfit_core/optimization/search.py` (strategies, independent of the
optimizer), `hmfit_core/processors/spectroscopy_processor.py::_run_spectro_strategy`
(production wiring), GUI *Model → Optimization → Optimization strategy*.

## 1. Principles

* A strategy decides **where local refinements start**; the local optimizer is
  the one the user selected (Powell, TRF, …). Every local run is one call of the
  production single-start routine with the user's estimator.
* No strategy changes the model, the fixed constants, the bounds, the baseline,
  EFA, the weighting, the absorptivity constraints or the regularization.
* The user's start is always refined; other starts are additional. The best
  feasible point by the production objective is returned, distinct minima
  (max |Δθ| > 0.05) are reported with their Δχ² (s² from the best fit).
* Every decision is logged in the console, the report text, `export_data` and
  the XLSX sheet *Optimization_validation* (`search_log`, seed, guided start,
  number of local runs and evaluations, Auto path and reasons).
* Seeds are explicit (GUI *Seed*, default 0, or the first multi-start seed) and
  recorded; results are reproducible.
* *Auto* is labelled **Experimental** and is never the default; the default is
  *Local refinement* (the historical behaviour, including the historical random
  multi-start option).

## 2. Strategies

| strategy | what it does | requires |
|---|---|---|
| Local refinement | one local run from the user's start (plus the historical random multi-start if enabled) | — |
| Multi-start | user start + guided start + n additional starts (default 2p + 2; scrambled Sobol in the box, random around the start when a bound is infinite) | — |
| Global search | differential evolution on the free constants (maxiter 200, popsize 10, tol 0.05, polish off, seeded), then one local refinement from its best point | finite bounds on every free constant |
| Profile search | exactly one free constant: the whole interval is scanned with step h (default 0.5 log units; grid offset drawn from the seed so it never aligns with a simulated truth), every sampled local minimum (bounds included) is refined by bounded Brent on its own bracket, the user's start is also refined | one free constant, finite bounds |
| Auto (Experimental) | see §3 | — |

### Guided start

`guided_parameters(M, totals, model_settings, transform)` returns, for every
complex, `log β_ref = −(Σν − 1) log10 C_ref` with `C_ref` the geometric mean of
the positive totals of its components (converted to the parameterization:
stepwise differences, Non-cooperative least squares on the orders, reaction
transform by least squares). It is a **scale heuristic**, not a thermodynamic
prediction; it receives the stoichiometry and the totals only, never constants,
and it is identical to the start used by the previous audit (tested). It is
only ever an additional start.

### Profile step

On the 616 one-constant development cases (1:1, boxes [−1, 9] and [0, 6], with a
known false minimum near log K ≈ 2.1 in the wide box) every step recovered the
global minimum in all cases; the evaluations grow as the step shrinks
(median 64 / 82 / 140 / 239 evaluations for h = 0.5 / 0.25 / 0.1 / 0.05 in the
wide noisy box), so h = 0.5 is the default. A finite scan is evidence, not a
proof of global optimality; the profile itself is returned for inspection.

## 3. Auto (Experimental)

```
0 free constants          -> direct evaluation
1 free constant, finite   -> profile search (h = 0.5)
otherwise                 -> local refinement from the guided and the user's starts;
   further exploration if  * they reach different minima (|Δθ| > 0.05 and Δχ² > 1),
                           * the optimizer reports failure,
                           * the start is returned unchanged,
                           * a constant ends on a bound,
                           * the Jacobian condition number exceeds 1e8;
   exploration             = 2p + 2 scrambled-Sobol starts (finite bounds only),
                             then a global search if two distinct minima remain
                             within Δχ² < 1.
```

The path taken (`local`, `local+sobol`, `local+sobol+global`, `profile`) and the
reasons are recorded. On the 480 development data sets Auto reached an
acceptable objective in 480/480 (median 36 evaluations against 15 for a single
guided TRF fit). On the 4 000 confirmatory data sets: 3 970 acceptable (99.3 %;
all 30 failures in the weakly identifiable C15), median 38 evaluations (2.3× the
single guided fit per data set, p95 10.4×); paths local 3 269, profile 400,
local+Sobol 293, local+Sobol+global 38. Decision rule 2 of the registered
protocol is met, so Auto is offered as *experimental*
(`docs/TRF_CONFIRMATORY_VALIDATION.md` §2.5). Five guided TRF starts were
better still on C15 (191 vs 170 of 200) at about twice the cost.

## 4. What Auto does not do

* It does not choose the optimizer, the model or the estimator.
* It does not certify global optimality: it reports distinct minima found,
  a first-order local check (Gauss–Newton Δχ² ≤ 10⁻³ at the returned point)
  and the identifiability of the scaled Jacobian.
* It is not available for NMR yet (the NMR processor runs local refinement
  inside its IRLS cycles; the GUI hides the selector for NMR).
