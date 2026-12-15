# Analytic VarPro Jacobian, LM reassessment and TRF in HM Fit

Branch `feat/analytical-varpro-optimization` (from `3bd80f9`). Not merged, not
released. This is the entry point; the details are in

* `docs/ANALYTICAL_JACOBIAN_VALIDATION.md` — derivation and validation of the Jacobian;
* `docs/EXPLICIT_LM_REASSESSMENT.md` — the historical LM, its M7a failure, ablations;
* `docs/TRF_CONFIRMATORY_VALIDATION.md` — registered protocol and confirmatory results;
* `docs/OPTIMIZER_SELECTION_GUIDE.md` — what to use, when;
* `docs/AUTO_OPTIMIZATION_DESIGN.md` — strategies and the experimental Auto.

## 1. Architecture

```
hmfit_core/optimization/
  sensitivities.py   implicit equilibrium sensitivities dC/dθ (reuses the converged speciation)
  varpro.py          Golub–Pereyra / Kaufman projection Jacobians (column-equilibrated)
  spectroscopy.py    SpectroscopyResidualModel: r with ||r|| = production objective, J by regime
  nmr.py             NMRResidualModel: idem for the NMR shift estimator (fixed IRLS weights)
  local.py           trf_fit / trf_local: bounded SciPy TRF on the residual model
  search.py          strategies: local, multistart, global, profile, auto (optimizer-independent)
  validation.py      result-validation fields of a returned point
```

Layers are separate: the concentration solver (Newton–Raphson; the solver
choice is hidden in the ordinary UI and kept for historical projects), the
residual model (estimator and derivatives), the local optimizer (TRF or any
historical SciPy optimizer), the search strategy, and the result validation.
The processors call these layers; the GUI only selects them.

Production entry points:

* `process_spectroscopy_data(..., optimizer="trf" | "powell" | …,
  optimization_strategy="local" | "multistart" | "global" | "profile" | "auto",
  strategy_options={...})` — `optimizer="powell"` and `"local"` remain the
  defaults;
* `process_nmr_data(..., optimizer="trf")` (local refinement inside the IRLS
  cycles);
* `result["optimization_validation"]` (also in `export_data`, the report text
  and the XLSX sheet *Optimization_validation*).

## 2. Data roles and reproducibility

| role | data |
|---|---|
| development | 480 multi-constant + 616 one-constant data sets of the previous audit |
| hyperparameter selection | 160 new data sets (same scenarios, new seeds) |
| confirmatory | 20 new scenarios × 2 noise levels × 100 realizations + 4 × 20 noise-free starts |
| regression | golden, literature and unit fixtures (unchanged) |

Seeds: `np.random.SeedSequence` from a fixed base and integer words; the key of a
task is mapped to a seed word with SHA-256 (`stable_key_id`), so seeds do not
depend on `PYTHONHASHSEED`, on the process or on the worker count (tested in
`tests/test_campaign_seed_reproducibility.py`; three stored strategy tasks
re-run in one process reproduce the 30-worker results bitwise). The previous
audit derived its strategy seeds from Python's salted `hash()` in spawned
workers; those historical S1–S5/AUTO starts cannot be regenerated, so its raw
results are kept as they are and the comparisons here are re-run with the new
policy. The previous audit text says 64 reference Sobol starts; the code used 32
(16 in the performance and surface phases); the reference here records
`ref_n_sobol = 32` explicitly.

Campaigns are resumable (`validation/results/analytical_varpro/raw/<phase>.jsonl`,
keyed rows; versioned as `.jsonl.gz`), run with `OPENBLAS_NUM_THREADS=1` and
one task per worker.

## 3. Results in one table

(Acceptable = Δχ² < 1 against the best known minimum of each data set.)

| question | evidence | result |
|---|---|---|
| Is the analytic Jacobian correct? | 130 points, independent implementation, 50-digit reference, 20 regimes | median 1.2 × 10⁻¹⁰ vs independent; exact to the speciation tolerance; FD only for smoothing and the relative lower bound |
| Why did the historical LM fail? | M7a traces | current-column-norm damping + bound clipping drive log β(H2G2) to its lower bound (60/60 guided) |
| Does an improved LM beat TRF? | 13 ablations, 480 data sets | no: best LM 436/480 vs TRF 453/480 from random starts; equal (480) from guided starts |
| TRF vs Powell (production engine, dev) | 480 data sets | guided: 480 vs 480 (strict 480 vs 444), median 15 vs 164 evaluations; random: 455 vs 295 |
| One free constant | 616 cases | profile search 616/616; Powell (manual or guided) ≤ 1/308 in the wide box |
| Confirmatory (4 000 new data sets, 20 scenarios) | §2 of `TRF_CONFIRMATORY_VALIDATION.md` | guided: TRF 98.2 % vs Powell 95.6 % (15 vs 153 evaluations); user start: 91.6 % vs 71.8 %; 5 guided TRF 99.8 %; Auto 99.3 %; all four pre-declared decision rules evaluated (TRF recommended, Auto experimental, LM stays in validation/, FD TRF kept) |
| Noise-free single starts (80) | idem §2.4 | truth within 10⁻³: TRF 75, improved LM 62, historical LM 56, Powell 31 |
| Cost | `Performance` sheet | TRF 0.013–0.32 s per fit (1–5 constants, 31–1001 channels) vs Powell 0.07–8.5 s |

## 4. What changed for the user

* Optimizer menu: `trf` added (Powell stays the default); `cg`, `bfgs`,
  `slsqp`, `basinhopping` leave the ordinary menu (shown, marked legacy, for a
  project that uses them).
* *Optimization strategy* selector with settings shown only when applicable.
* *Optimization validation* block in the report and the XLSX export.
* Full-refit bootstrap: no Nelder–Mead substitute when the requested optimizer
  fails; `trf` refits use the main fit's residual model.
* Nothing changes for existing projects unless the user selects `trf` or a
  strategy (the report gains the validation block).
