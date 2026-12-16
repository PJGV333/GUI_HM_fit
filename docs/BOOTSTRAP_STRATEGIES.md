# Full-refit bootstrap: Standard and Robust strategies

Code: `hmfit_core/utils/errors.py` (`bootstrap_full_refit`, `_ReplicateTask`,
`_aggregate_full_refit`, `bootstrap_accounting`), `hmfit_core/compute/replicates.py`
(execution), `hmfit_core/processors/spectroscopy_refit.py` (Spectroscopy refit),
`hmfit_core/acid_base_errors.py` (`_AcidBaseRefit`, `_AcidBaseDataStar`).
Tests: `tests/test_bootstrap_strategies.py`, `tests/test_bootstrap_accounting.py`.
Execution (workers, time estimate, cancel): `docs/ADAPTIVE_PARALLELISM.md`.

## 1. What each strategy estimates

A full-refit bootstrap regenerates the data B times (wild residual bootstrap, one
multiplier per titration point by default) and refits the constants to every data set.

| Strategy | Starts per replicate | What the spread measures |
|---|---|---|
| **Standard** (default) | 1: the fitted constants θ̂ | Sampling variability of the minimum that was selected. The bootstrap is *conditional on that minimum*: a replicate that would prefer another basin is not looked for. |
| **Robust** | 5: θ̂, the guided start (when the technique has one), and deterministic perturbations of θ̂ | The same, plus a check that every replicate's refit is the best among several basins. The best *converged, valid* refit is kept; the other converged minima are recorded. |

Neither strategy guarantees the global minimum. Robust is a sensitivity check, not a
proof. It is never switched on automatically.

### Robust starts

* **θ̂.** The selected minimum is always start 1.
* **Guided start.**
  * Spectroscopy uses the concentration-guided start (`hmfit_core.optimization.search.guided_parameters`).
    It is mapped to the fit's parameterization: Free, Step by step, Non-cooperative or reaction transform.
  * Fixed constants are reset to θ̂ and the start is clipped to the bounds.
  * Acid-base has no guided start, so its 5 starts are θ̂ and 4 perturbations.
* **Perturbations.**
  * θ̂ + U(−1, +1) on every free constant, in log units (log K, log β or pKa).
  * They are drawn from the replicate's own random stream (§3), so they are deterministic for a given seed.
  * They are clipped to the bounds; fixed constants are never moved.
* **Selection.** The lowest objective reported by the refit wins:
  * Spectroscopy: `final_rms`;
  * acid-base: the sum of squared residuals.

  Only starts whose optimizer converged and whose result is finite take part.
* **Alternative minima.** A converged start that differs from the selected one by more than
  0.01 in any constant counts as an alternative minimum.
* **Reported counts.**
  * `n_replicates_with_alternative_minima`;
  * `n_conditional_start_worse`: replicates where the refit from θ̂ converged to a worse
    minimum than the best start, i.e. where a Standard bootstrap would have kept a
    different value.

  When either count is non-zero, the report adds:
  > Parameter identifiability or competing solutions may affect uncertainty estimates.
  > Consider Robust Bootstrap or profile likelihood analysis.

### Where Robust is available

| Technique | Refit | Robust |
|---|---|---|
| Spectroscopy | `SpectroscopyRefit`: the fit's optimizer (TRF by default for new projects; an explicitly configured optimizer is kept, e.g. Powell) | yes |
| Acid-base: UV-Vis, NMR and potentiometry | bounded TRF (`least_squares`); analytic Jacobian for imposed pH | yes |
| NMR binding | unit weights; IRLS fits have no full refit | no: Standard only; a Robust request is refused with a message |
| Kinetics | its own refit | no (not offered) |

The panel offers Robust only when the errors context sets `robust_bootstrap: True`;
otherwise the item is disabled and the selection falls back to Standard.

## 2. Replicate acceptance (unified)

A replicate is **valid** only if its refit:
* returns finite constants of the right size;
* reports a converged optimizer;
* for Robust, does so for the selected start.

Every other replicate is **recorded and discarded**, with its reason (`optimization_failed`,
`nonfinite_result`, `chemical_solver_failed`, …). It is never replaced: no other
optimizer and no extra replicate is used.

**Change:** NMR used to keep a finite refit whose optimizer reported no convergence (historical
rule, `docs/SCIENTIFIC_VALIDATION_CONSOLIDATION.md` §P6). It now follows the same rule as
Spectroscopy and acid-base. The previously reported `n_valid_unconverged` count stays, for
refit functions supplied by callers that still mark such replicates valid.

### Accounting

The result, the summary text and `bootstrap_accounting` record:

* **Strategy and seeds:** `strategy`, `n_starts`, `seed`, `seed_entropy`, `seed_policy`, `wild`, `refit_strategy`.
* **Counts:**
  * `n_requested`, plus `n_requested_initially` when the user reduced the run;
  * `n_executed`, `n_converged`, `n_valid`, `n_discarded`;
  * `discard_reasons`, `failure_fraction`, `n_valid_unconverged`.
* **Optimizers:** `optimizers_requested`, `optimizers_used`.
* **Timing:** `seconds_total`, `seconds_per_replicate`.
* **Execution:** workers, reason for the worker count, block size, pilot replicates, time estimates, the user's decision, pool start-up time.
* **Per-replicate records** (`replicates`): status, reason, convergence, optimizers, θ, selected start and seconds. For Robust they also hold every start with its objective, the number of alternative minima and the `conditional_start_worse` flag.
* **Failure-side test:** `failure_side_test`, unchanged.

## 3. Random numbers (changed)

Replicate *b* draws its data from `SeedSequence(seed, spawn_key=(b, 0))` and its Robust
perturbations from `SeedSequence(seed, spawn_key=(b, 1))`. As a result:

* the same seed gives the same replicates whatever the execution: sequential or 1–N
  workers, any block size, any completion order (tested: identical samples with 1, 2, 4 and
  15 workers);
* the first *n* replicates of a B-replicate run are exactly an *n*-replicate run. This is
  what makes "Reduce replicates" safe;
* Standard and Robust runs with the same seed see the same data sets (a paired comparison).

Previously one generator was shared sequentially by all replicates. Results for a given seed
therefore differ from versions before this change: same distribution, different draws. With no
seed, fresh OS entropy is used and recorded as `seed_entropy`.

## 4. Defaults (approved)

| Method | Default replicates |
|---|---|
| Analytical covariance | — (default method) |
| Bootstrap (linearized + wild) | 1000 |
| Bootstrap (one-step LM) | 500 |
| Bootstrap (full refit), Standard | 200 |
| Bootstrap (full refit), Robust | 200 |

* When the method changes, the proposed B changes only if the current value is still the
  previous method's default. A value the user typed is kept.
* Error-analysis settings are not stored in project files, so old projects are not affected.
* Analytical covariance remains the method selected after a fit.
* Percentile intervals: below 30 valid replicates the existing warning applies. Between 30
  and 999 valid replicates a note says the 2.5/97.5 percentiles carry Monte Carlo
  uncertainty and that 1000 or more replicates are recommended. The note is informative and
  is never imposed.

## 5. Measured cost (this machine, single-thread BLAS)

Benchmark: `validation/bootstrap_benchmark.py`, a Spectroscopy titration with 2 constants,
21 spectra × 151 wavelengths and an unconstrained (OLS) absorptivity solver, seed 7.
Results are in `validation/results/numerical_performance/bootstrap_*.json`.

| Optimizer | B | Standard, 1 process | Robust, 1 process | Robust / Standard |
|---|---|---|---|---|
| TRF (analytic Jacobian) | 200 | 1.16 s (5.8 ms/replicate) | 9.5 s (47 ms/replicate) | 8.2× |
| Powell | 10 (pilot) | 3.4 s (0.34 s/replicate) | not run (estimated ≈ 5–8× Standard) | — |

* Robust costs more than 5× because the perturbed starts are further from the minimum and
  need more iterations than the start at θ̂.
* On this well-identified problem Robust found no alternative minima in 200 replicates. Its
  standard errors equal Standard's to 5 digits (0.01201, 0.04533).
* With Auto execution, Robust TRF with B = 200 took 3.4 s on 15 workers.

## 6. Refit limits and acceptance checks (pre-merge consolidation)

**Refit limits.** The panel's *Max iter* / *Tol* are used only when **Custom refit limits** is
checked; otherwise every refit keeps the settings validated for its optimizer:

| Refit | Default (no custom limits) | Custom: Max iter | Custom: Tol |
|---|---|---|---|
| Spectroscopy / NMR, TRF | `TRF_DEFAULTS` (ftol = xtol = 1e-12, gtol = 1e-10, no evaluation cap) | `max_nfev` (residual evaluations) | ftol = xtol = gtol |
| Acid-base (all kinds, TRF) | main fit: xtol = ftol = gtol = 1e-10, SciPy's evaluation cap | `max_nfev` | xtol = ftol = gtol |
| Spectroscopy / NMR, Powell and other minimizers | historical bootstrap limits: maxiter 30, tol 1e-8 | `maxiter` (iterations) | xtol = ftol (and gtol/xatol/fatol where the method uses them) |
| Kinetics (least squares) | main fit: max_nfev = 300, SciPy's tolerances | `max_nfev` | ftol = xtol = gtol |

Before this change the TRF refits of Spectroscopy and NMR ignored both controls; the acid-base
refit used the panel's Powell-era defaults (tol 1e-8, `max_nfev = max(50, 10·p·max_iter)`)
instead of its main fit's 1e-10; Kinetics used `max_nfev = max(100, 2(p+1)·max_iter)` instead of
300. The effective settings are recorded per replicate (`refit_settings`) and in the summary.

**Acceptance checks.** A Spectroscopy replicate is valid only if, at its final constants:
the optimizer converged; the speciation succeeds; the independent mass-balance recomputation is
within the main fit's tolerance (`BALANCE_RTOL` = 1e-8) with finite, non-negative
concentrations; the objective is finite; and the inner absorptivity solution passes the same
first-order/feasibility test as the main fit (`spectral_inner_optimality`). An inner solution
that *fails* that test discards the replicate (`inner_solver_not_converged`); a design where the
test cannot be made (rank deficient, ill conditioned, unsupported combination) is recorded as
`not_assessed` and does not discard it — identifiability is not a numerical failure. NMR applies
the optimizer, speciation and mass-balance checks (its shifts are an exact projection:
`inner_solver: not_applicable`); acid-base applies optimizer and finiteness (closed-form or
root-bracketed speciation). Every check is recorded per replicate (`acceptance_checks`) as
`passed`, `failed`, `not_assessed` or `not_applicable`. Robust selects only among valid starts.
The objective used for acceptance and Robust ranking (`final_rms`) is the norm of the residual
the TRF refit minimized (tested for unconstrained and absolute-mode penalized estimators).
