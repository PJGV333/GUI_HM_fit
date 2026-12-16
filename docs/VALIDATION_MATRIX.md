# Validation matrix — final scientific consolidation

Kinds of evidence:
* **A** — automated test, run locally and in CI;
* **S** — validation script whose result is committed under `validation/results/`;
* **V** — visual inspection of an offscreen render, by the agent; no interactive session;
* **M** — manual check pending, not executed.

| item | what is shown | kind | evidence | result |
|---|---|---|---|---|
| P0.1 per-component convergence | A–D in M/mM/µM, NR and LM, ≤ 1e-8 relative per balance and species | A, S | `tests/test_speciation_p0.py`; `validation/p0_speciation_cases.py` → `p0_speciation_cases_{before,after}.json` | before: up to 100 % error; after: ≤ 1.5e-10 |
| P0.1 step scaling separate from convergence | the trust radius only globalizes; the relative test decides | A | `test_speciation_p0.py` (coordinate sweeps only, poor warm start, initial guess tested) | pass |
| P0.2 exact zeros | only zero totals on non-negative rows are reduced; signed rows kept; infeasible negative rejected; tiny positive kept | A | `test_speciation_p0.py` | pass |
| P0.2 derivatives at zeros | reduced system; exact zero derivatives; unproven zeros rejected | A | `test_speciation_p0.py`, `test_generic_equilibrium_sensitivity.py`, `test_derivative_audit.py` | pass |
| P0.3 no false success | status fields in text, JSON, XLSX and GUI chip; no SE when invalid | A | `tests/test_scientific_status.py` | pass |
| P1.1 dimensionless_v1 invariances | units M/mM/µM, global weight scale | A, S | `test_dimensionless_regularization.py`; `dimensionless_regularization.json` (C) | spread ≤ 5e-11 (absolute: 0.08) |
| P1.1 user and effective values recorded; bootstrap uses the effective estimator | `export_data["regularization"]`; GUI refit | A | `test_full_refit_bootstrap_uses_the_effective_estimator` | pass |
| P1.2 continuous operator | exact for quadratics, irregular meshes, any order, invalid channels rejected, convergence 31–481 | A | `test_dimensionless_regularization.py` | pass |
| P1.2 discretization vs information | noise-free bias independent of n; noisy spread falls with n | S | `dimensionless_regularization.json` (A, B) | dimensionless: bias constant to 1e-3; absolute: 3.52 → 3.004 |
| P1.3 diagnostic | curvatures, rank, weak-direction ratio, active and inactive penalties, realized change, attenuation | A | `test_spectro_regularization_scale.py` | pass |
| P1.4 historical criterion | RMS_enh ≤ 1.5 RMS_default, unchanged | A (acceptance job) | `test_spectro_golden_scientific_fit_quality` | **fails 3/3** (true negative, kept) |
| P1.4 over-regularization detection | α = 0.02 absolute is detected and biased | A | `test_golden_absolute_alpha_is_detected_as_over_regularization` | pass 3/3 |
| P1.4 positive acceptance | pre-registered 12 metrics + unit invariance on 60 confirmatory sets | A (acceptance job), S | `test_dimensionless_acceptance.py`; `dimensionless_acceptance_{development,calibration,confirmatory}.json`; `docs/SCIENTIFIC_ACCEPTANCE.md` | **accepted** with α̃ = 0 |
| P1.5 speciation campaign | 1200 systems against a 50-digit reference, failures classified | S | `validation/speciation_campaign.py` → `speciation_campaign.json`, `…_control_a207cb9.json` | branch 0 wrong / 0 raised of 7676; a207cb9 thousands |
| P1.6 derivatives | dC/dlogK and VarPro J (spectro, NMR) against adaptive Richardson FD | A, S | `test_derivative_audit.py`; `derivative_audit.json` | 78/78 within 1e-6 (max 1.4e-8) |
| P1.6 inner optimality | componentwise check; solver converges on near-singular and irregular cases | A | `test_spectral_inner_optimality.py`, `test_dimensionless_regularization.py` | pass |
| P1.6 bootstrap, MC, bounds, fixed parameters, rank, identifiability | existing coverage, re-run on this branch | A | `test_phase2_*`, `test_nmr_fixed_params.py`, `test_model_settings_uncertainty.py`, `test_consolidation_nmr_covariance.py`, … | pass (full suite) |
| P1.7 campaign smoke provenance | worker thread defaults only in spawned workers | A | `test_coverage_campaign_smoke.py` | pass |
| P2.1 acid–base GUI, all four journeys | start page, import, assignment, fit, views, export, save/reopen, handover from Spectroscopy and NMR, pairing | A | `test_acid_base_known_ph.py`, `test_acid_base_workspace.py`, other GUI tests (355 passed, 2 skipped, 2 xfailed) | pass |
| P2.1 rendering | UV-Vis journey after a fit: start, data, fit and species views | V | offscreen renders inspected (fit through the data, crossings at the fitted pKa, deprotonation labels) | consistent |
| P2.1 real interaction | mouse, file dialogs, DPI and theme on Windows and macOS, keyboard navigation | **M** | `docs/MANUAL_VALIDATION_PROTOCOL.md` | **pending** |
| P2.2 performance | suite and benchmark replay against a207cb9 | S | `docs/FINAL_SCIENTIFIC_CONSOLIDATION.md` §10 | see report |
