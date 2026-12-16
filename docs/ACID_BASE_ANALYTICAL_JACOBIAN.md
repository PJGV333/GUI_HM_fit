# Acid-base: grouped linear solve and analytic protonation Jacobian

Code: `hmfit_core/acid_base.py`:
* `linear_column_groups`, `_linear_observable_prediction`, `AcidBaseLinearModel`, `_fit_imposed_ph`;
* `hmfit_core/acid_base_errors.py::_imposed_ph_model` (bootstrap refits).

Tests: `tests/test_acid_base_matrix_solve.py`, `tests/test_acid_base_analytical_jacobian.py`.
Scope: acid-base UV-Vis and NMR fits with imposed (measured) pH. Potentiometry is not
covered: its pH is computed from mass and charge balances, so it keeps finite differences
(see §5).

## 1. Model

For points *k* (pH_k, h_k = 10^−pH_k) and species *i* = 0…n (H_iL):

α_ik = β_i h_k^i / Σ_l β_l h_k^l, with β_0 = 1.

The observable is Y ≈ X E:
* X = α, plus baseline columns when enabled;
* E holds the pure-species signals, estimated by weighted least squares per channel, or
  given (known pure signals).

The residual is r = vec_finite[(Y − X E)/σ] and the fit minimises ||r||². These are the
residuals of `spectroscopy_acid_base_residuals` and `nmr_acid_base_residuals`, unchanged.

## 2. Phase 2: multiple right-hand sides

Earlier, every channel had its own `lstsq` call (301 calls for 301 wavelengths).
`linear_column_groups` now groups the channels that share:
* the set of finite rows (NaN pattern);
* proportional weights.

One `lstsq` with many right-hand sides then solves each group. Columns that use different
row masks or weight profiles get their own groups, so the estimator does not change:
* per-channel σ;
* NaN in single channels;
* per-point weights.

The rank used for the linear-parameter count is cached per mask.

* Equality with the per-channel loop: tested on 10 cases, covering NaN patterns, σ
  variants, baseline, known pure signals and NMR.
* Measured at the residual level (41 pH × 301 λ, 6 pKa): 6.89 ms → 0.27 ms (25×).

## 3. Phase 3: analytic Jacobian

### Fractions

∂α_ik / ∂log β_j = ln 10 · α_ik (δ_ij − α_jk).

The chain rule maps this onto the fit parameters, log β = T θ:
* pKa parameters: log β_n = pKa_1 + … + pKa_n, so T is lower-triangular ones (HM Fit's
  convention, `docs/ACID_BASE_POTENTIOMETRY.md`);
* log β parameters: T holds identity columns.

Fixed parameters are removed by the caller (`_least_squares_with_fixed`).

### Projected residual

The projected residual r = (I − P_X) y is differentiated with the full Golub–Pereyra formula
(`hmfit_core/optimization/varpro.py::ols_varpro_jacobian`, the same routine as Spectroscopy,
`docs/ANALYTICAL_VARPRO_OPTIMIZATION.md`). This is done per column group, with each
channel's σ applied as a column scale.

With known pure signals there is no projection, and ∂r/∂θ = −σ^−1 (∂X/∂θ) E.

### Fallback to central finite differences

Central finite differences are used, and the source is reported in `jacobian_source`, when:
* the design is rank deficient (s_min ≤ 10^−12 s_max), where the projector is not differentiable;
* the parameter names mix pKa and log β.

### Cache

`least_squares` calls `fun(θ)` and then `jac(θ)` at the same point. The model keeps the last
speciation and residual (one entry, local to the model; no global state). In the benchmark
fit, 5 speciations were computed and 14 reused.

### Validation

| Check | Result |
|---|---|
| Analytic vs central differences: 6 UV-Vis cases (with and without baseline, NaN, σ per channel, fixed pKa, log β naming) and NMR (with and without known shifts) | asserted ≤ 2 × 10^−6 of max\|J\| (the differences' own error); benchmark: 1.8 × 10^−9 against a 3-point reference |
| Fit with analytic vs finite-difference Jacobian | same pKa within 5.5 × 10^−11, same SE within 2.2 × 10^−11, same nfev (5) |
| Rank-deficient design | finite-difference fallback, reported |

### Integration

* `_fit_imposed_ph` passes `jac=` to SciPy `least_squares`, keeping TRF and the existing
  bounds and tolerances.
* The returned `opt.fun` and `opt.jac` are always evaluated on the full data, with fixed
  columns zeroed. Covariance and diagnostics therefore do not depend on the reduction in
  `docs/EXACT_QR_REDUCTION.md`.
* Options:
  * `fit_options["analytic_jacobian"]`, default True; False restores finite differences;
  * `fit_options["row_reduction"]`, default `"auto"`.
* The full-refit bootstrap uses the same model (`_imposed_ph_model`).
* No JAX, no new optimizer, no new dependency.

## 4. Measured effect

41 pH × 301 λ, 6 pKa, σ = 10^−3, single-thread BLAS. Source:
`validation/results/numerical_performance/{baseline_fd874b7,final_*}.json`.

| Quantity | Before (fd874b7) | After |
|---|---|---|
| Residual evaluation | 6.89 ms | 0.26 ms |
| Jacobian | 48.9 ms (forward differences) | 1.60 ms (analytic); 1.98 ms with differences on the new residual |
| Fit (5 evaluations) | 0.271 s | 0.016 s (analytic); 0.0063 s (analytic + QR, §EXACT_QR_REDUCTION) |
| Full-refit bootstrap, per replicate | 155 ms | 3.0 ms |
| `run_acid_base` (with plots) | 0.76 s | 0.43 s |

Fitted pKa and SE agree with the baseline within 6 × 10^−11.

## 5. Not covered

* **Potentiometry.** pH is computed from the mass and charge balances at every titrant
  volume. The Jacobian needs implicit sensitivities (∂h/∂θ from the balance equations), which
  are proposed in `docs/NUMERICAL_PERFORMANCE.md` §6. Finite differences remain.
* **Mixed pKa / log β naming.** Uses finite differences (reported).
