# Batched Newton–Raphson speciation

`hmfit_core/solvers/batched_newton.py`, used by `NewtonRaphson.concentraciones`
(`hmfit_core/solvers/nr_conc.py`). Benchmark: `validation/batched_nr_benchmark.py`, results in
`validation/results/pre_merge/batched_nr_benchmark.json`.

## What it does

The per-point reference solver (`speciation_core.newton_log`, docs/SPECIATION_NUMERICAL_METHODS.md)
solves r(u) = T − M exp(log K + Mᵀu) = 0 in u = ln(free concentrations), one titration point
at a time. The batched path applies **the same algorithm to every point at once**:

| Element | Reference | Batched |
|---|---|---|
| Start | `_initial_log_free` (ln T + balancing passes), or a warm start from the previous point | the same default start, vectorized; **no warm starts** (a point's result does not depend on the other points) |
| Newton matrix | H = M diag(c) Mᵀ, diagonally scaled | the same, (m, n, n); one batched `numpy.linalg.solve` (no inverses) |
| Right-hand side | log-form rows −g ln(g/T), r on signed rows | the same |
| Trust region | (Hs + μI) dv = g, μ ×4 until ‖du‖∞ ≤ radius; adaptive radius | the same, per point (μ and radius per point) |
| Line search | Armijo on the merit vector, 8 halvings | the same, per point |
| Convergence | max relative balance error ≤ tol (1e-10), then species polishing | the same test and polishing |
| Converged points | — | leave the active set (masks) |

Points the batch does not finish go to the reference solver, from its own start, with the reason
counted in `solver.batch_stats["reference_reasons"]`:

* `non-positive total` (component reduction, zero totals, signed balances such as H⁺ with OH⁻
  totals ≤ 0): never batched — the reference reduction/rejection logic applies unchanged;
* `trust region not reached` (60 μ increases), `line search not accepted` (the reference then uses
  its potential line search and coordinate sweeps), `non-finite or degenerate state`,
  `iteration limit reached`; a singular system is isolated per point and handed back.

No concentration is floored, clipped or approximated; a point the reference cannot solve raises
`SpeciationError` exactly as before.

## Selection

Automatic, no user setting. `NewtonRaphson.batched = "auto"` (class default) uses the batch when a
call has at least `MIN_BATCH_POINTS = 20` points, no per-solve log is requested and no LM damping is
active. `"off"` restores the per-point path; `"on"` forces the batch (tests). The equilibrium
solution cache key includes the mode.

## Accuracy

Both paths meet the same relative balance tolerance (1e-10), so they agree to that tolerance, not
bitwise: max relative species difference 1.7e-11 … 1.8e-10 over all cases; the independent
`balance_report` is ≤ 1e-10 for both; exact zeros coincide. Fitted log K: |Δ| ≤ 1e-9 for TRF and
for Powell except two Powell 2:1 rows (4e-8, 2e-8), which are within Powell's own stopping
tolerance (1e-8: a different evaluation sequence stops at a different point of the same flat valley).

Tests: `tests/test_batched_newton.py` — 1:1, 1:2, 2:1, self-association, competition, large
constants (log β 11/20), tiny concentrations (1e-9 M), Step by step, Non-cooperative, zero totals
(rows of zeros, zero host, zero guest), protonation with a signed balance; fallback of points the
batch gives up on; failure still raises. Golden, speciation and cache suites pass unchanged.

## Measured gain (Ryzen 9 7950X, 1 BLAS thread, 20 repetitions)

Speciation, per call (`concentraciones`, ms), per-point → batched:

| Model | 10 | 30 | 100 | 300 points |
|---|---|---|---|---|
| 1:1 | 0.86 → 0.70 (1.2×) | 2.01 → 0.79 (2.5×) | 5.97 → 1.09 (5.5×) | 15.8 → 1.65 (9.6×) |
| 1:2 | 0.75 → 0.58 (1.3×) | 1.82 → 0.69 (2.6×) | 5.38 → 0.99 (5.4×) | 15.4 → 1.73 (8.9×) |
| 2:1 | 0.84 → 0.65 (1.3×) | 1.96 → 0.75 (2.6×) | 5.53 → 1.05 (5.3×) | 15.1 → 1.84 (8.2×) |
| dimer + competition | 0.77 → 0.58 (1.3×) | 1.90 → 0.67 (2.8×) | 5.37 → 0.96 (5.6×) | 15.5 → 1.64 (9.4×) |
| 1:2, log β 11/20 | 1.43 → 2.09 (**0.7×**) | 2.48 → 2.26 (1.1×) | 6.08 → 3.74 (1.6×) | 16.3 → 5.58 (2.9×) |

The 10-point large-constant row is why the automatic threshold is 20 points: there the per-point
warm starts beat a cold batched start.

Full fit (`run_spectroscopy`, 151 channels, unconstrained absorptivities, no plots), seconds,
per-point → auto:

| Model | Points | TRF | Powell |
|---|---|---|---|
| 1:2 | 30 | 0.060 → 0.046 (1.3×) | 0.307 → 0.157 (2.0×) |
| 1:2 | 100 | 0.162 → 0.115 (1.4×) | 0.874 → 0.265 (3.3×) |
| 1:2 | 300 | 0.518 → 0.316 (1.6×) | 2.52 → 0.56 (4.5×) |
| 2:1 | 30 | 0.060 → 0.047 (1.3×) | 0.364 → 0.189 (1.9×) |
| 2:1 | 100 | 0.205 → 0.112 (1.8×) | 2.73 → 0.70 (3.9×) |
| 2:1 | 300 | 0.449 → 0.317 (1.4×) | 7.44 → 1.29 (5.8×) |

At 10 points the fit is unchanged (per-point path; the 10-point rows of the JSON were measured
before the threshold was raised and include one import warm-up in the first TRF row). Powell gains
more than TRF because Powell's cost is almost all speciation, while TRF's analytic Jacobian and
VarPro algebra are untouched. Bootstrap refits gain in proportion.
