# Potentiometry: implicit pH sensitivities

`hmfit_core/potentiometry_sensitivities.py`; used by `fit_potentiometry` and by the acid-base
bootstrap refit (`acid_base_errors._refit_from_context`). Tests:
`tests/test_potentiometry_sensitivities.py`. Benchmark:
`validation/potentiometry_sensitivity_benchmark.py` →
`validation/results/pre_merge/potentiometry_sensitivity_benchmark.json`.

## Method

The computed pH of each point is the root of the charge balance
F(pH; θ) = [H⁺] − K_w/[H⁺] + q_strong + Σ_c T_c (z₀,c + n̄_c(pH; log β_c)) = 0. By the implicit
function theorem dpH/dθ = −(∂F/∂θ)/(∂F/∂pH) (one scalar root per point, so no linear system is
needed; the balance does not couple points).

| Quantity | Derivative |
|---|---|
| ∂F/∂pH | −ln10([H⁺] + [OH⁻]) − ln10 Σ_c T_c Var_c(n) — analytic |
| log β_n of the fitted component | ln10 T a_n (n − n̄) — analytic |
| pKa_j (log β_n = pKa₁ + … + pKa_n) | Σ_{n ≥ j} ∂F/∂log β_n — analytic |
| K_w / pK_w | −1/[H⁺] / ln10 K_w/[H⁺] — analytic |
| analyte and titrant concentration, initial volume, blank volume (dilution) | central difference of F at fixed pH (no root solved again), through the same totals and strong-ion code as the fit |
| E₀, slope | no effect on pH; analytic in the residual: E = E₀ + s·pH, or pH_obs = (E − E₀)/s when pH is computed from EMF |
| weights | residuals divided by σ_pH or σ_E, as in the residual |

The roots are still found by the bracketed Newton/Brent solver (Brent reference kept). Unknown
parameter names have no effect on the model, hence a zero column, as in the residual.

**Fallback** (SciPy's 2-point differences, the previous default; the reason is counted in
`result.optimizer_stats["jacobian"]["reasons"]` and `result.jacobian_source` becomes
`finite-difference` or `mixed`): non-unit charge steps or negative totals (the vectorized solver's
own reference condition), K_w not positive, pKa and log β mixed in one parameter vector, a computed
pH at the search bound, a point that is not a root (|F| > 1e-8 × balance scale), or
`fit_options["analytic_jacobian"] = False`.

## Integration

* Fit: `least_squares(..., jac=...)`; `result.jacobian` is now the implicit Jacobian at the
  solution, so the analytic uncertainty, identifiability and stability diagnostics, which read
  the errors context `jacobian`, use it with no further change.
* Bootstrap (Standard/Robust TRF refit): the same Jacobian with the replicate's data.
* Fixed parameters: columns are removed by the existing fixed-parameter wrapper.

## Verification

Against central differences of the full residual (roots solved again), with a step study
(1e-4 … 1e-7 relative) to separate truncation from rounding: agreement to 1e-8 … 1e-7 of the
column scale for pKa, log β, pK_w, K_w, analyte and titrant concentrations, initial and blank
volume, E₀ and slope (both EMF-residual and pH-from-EMF modes). Fit results agree with the 2-point
fit within 1e-3 SE (test) — measured |Δθ| ≤ 3e-7.

## Measured (40 points, median of 5)

| Case | 2-point FD | Implicit | Gain |
|---|---|---|---|
| 2 pKa | 0.0387 s | 0.0225 s | 1.7× |
| 2 pKa + pK_w + C₀ | 0.0610 s | 0.0232 s | 2.6× |
| 2 pKa + E₀ + slope (EMF residual) | 0.0461 s | 0.0163 s | 2.8× |

The gain grows with the number of parameters (FD costs one root solve of all points per
parameter; the implicit Jacobian costs one balance evaluation, two per condition parameter).
