# NMR: TRF default, optimization strategies, Suggest, Standard/Robust bootstrap

Code: `hmfit_core/processors/nmr_processor.py` (`_run_nmr_strategy`), `hmfit_core/run_nmr.py`,
`hmfit_gui_qt/tabs/nmr_tab.py`, `hmfit_gui_qt/tabs/suggest_mixin.py` (shared with Spectroscopy),
`hmfit_core/processors/nmr_refit.py`. Tests: `tests/test_nmr_strategies.py`.

## New projects

| Setting | New NMR project | Saved project without the key |
|---|---|---|
| Optimizer | TRF (analytic VarPro Jacobian) | its saved optimizer; Powell when absent (unchanged) |
| Strategy | Local refinement | Local refinement |
| Multi-start starts | 5 (user start + guided start + 4 perturbations of ±1 log unit) | — |

Reset restores the new-project defaults. Saved projects store `optimization_strategy` and
`strategy_options`.

## Strategies

The same layer as Spectroscopy (`hmfit_core/optimization/search.py`, reused unchanged): Local,
Multi-start (guided or Sobol starts), Global (differential evolution over finite bounds, then a
local refinement), Profile (one free constant), Auto (experimental). Every local run is the
optimizer the user chose; global and profile scans evaluate the same weighted objective. The
user's start is always run; fixed constants and bounds are never changed. Alternative minima,
the number of local runs and evaluations, the seed and the profile are reported in
`optimization_validation`; its `search_strategy` names the strategy.

**Suggest initial values**: the Spectroscopy guided start, now shared through
`SuggestInitialValuesMixin` (same review-and-apply dialog; no fit is run).

## IRLS

IRLS alternates a fit with fixed weights and a weight update. Candidates of a strategy are only
comparable under the same weights, so **the strategy runs in the first weight cycle** (weights of
that cycle held fixed, unit weights at the start); the later cycles refine locally from the
previous cycle's constants, exactly as before. The search therefore chooses the basin; IRLS then
adjusts the weights within it. The objective values compared inside the search are all
weighted with the same weights.

**IRLS uncertainty and bootstrap stay disabled**, with the existing explanation in the panel
("IRLS or unknown-weight NMR Errors are unavailable: this calculation does not reproduce the
fitted weighting procedure"): a full refit that kept the final weights fixed would ignore the
variability of the weight estimation, and one that repeated IRLS per replicate has not been
validated. Unit weights are never substituted silently.

## Bootstrap (unit weights)

Standard and Robust full refit are available for NMR, with the same machinery as Spectroscopy:
the refit is the picklable `NMRRefit` (moved unchanged from the tab), so replicates can run in
worker processes; Robust uses the fit's bounds, fixed constants and the guided start
(`_spectro_robust_options`, the same keys exist in the NMR context) and selects only valid
starts. Every replicate records its refit settings and its acceptance checks (optimizer,
finiteness, speciation, independent mass balance, concentrations).

## Verified

All five strategies with unit and IRLS weights on the minimal NMR workbook (constant recovered
to 1e-3), unknown strategy rejected, new-project and Reset defaults (TRF, Local), Robust
bootstrap (4/4 valid replicates, mass balance passed). NMR, Suggest, GUI and bootstrap suites:
239 passed, 1 skipped.
