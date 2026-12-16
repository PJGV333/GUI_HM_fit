# Exact QR row reduction of the projected residual

Code:
* `hmfit_core/optimization/spectroscopy.py::SpectroscopyResidualModel` (`row_reduction`, `_setup_row_reduction`, `_reduced_residual`);
* `hmfit_core/acid_base.py::AcidBaseLinearModel._setup_row_reduction`.

Tests: `tests/test_unconstrained_absorptivities.py`, `tests/test_acid_base_analytical_jacobian.py`.

## 1. Identity

Let W Y be the weighted data, with *m* points × *n_w* channels and n_w > m. For the unconstrained
linear step, the objective is the variable-projection residual

f(θ) = ||(I − P_{C(θ)}) W Y||_F², with P the orthogonal projector onto the columns of C(θ) (m × s).

Take a thin QR of (W Y)^T = Q R, where Q is n_w × m with orthonormal columns and R is m × m, and
set B = R^T (m × m). Then W Y = B Q^T, and

(I − P) W Y = ((I − P) B) Q^T  ⇒  ||(I − P) W Y||_F = ||(I − P) B||_F.

Q^T Q = I gives the last step. The same factor appears in the Jacobian:
* J_WY = (I ⊗ Q) J_B, row-wise in channel space;
* so J^T J and J^T r are identical with W Y and with B.

TRF depends on the residual only through ||r||, J^T J and J^T r, and on the scaling through the
column norms of J, which are also invariant. It therefore takes the same steps. B does not
depend on θ: it is computed once per fit or replicate.

## 2. Where it is used

It is used only where the identity holds exactly:

| Condition | Reason |
|---|---|
| Unconstrained (OLS/WLS) absorptivities or pure signals | the linear step is a plain projection |
| One weight profile shared by all channels, or proportional weights (acid-base: per-channel σ as a column factor) | W must act on rows only |
| No smoothing, penalty, soft bound, NNLS, baseline lower bounds | these are not projections, so the identity fails |
| No per-point (matrix) weights | each channel would need its own projector |
| All data finite (no NaN masks), and for acid-base a single column group | a single projector for all channels |
| n_w > m | otherwise nothing is gained |
| Acid-base: estimated (not known) pure signals | with known signals there is no projection |

When a condition fails, the reduction stays off and the reason is recorded, for example
`{"active": false, "reason": "channels with different valid rows or weight profiles"}`.

### Settings

* `row_reduction="auto"` is used for:
  * Spectroscopy TRF fits (`_run_spectro_trf`) and their full-refit bootstrap;
  * acid-base imposed-pH fits (`fit_options["row_reduction"]`) and their bootstrap refits.
* The validation model and the reference path keep `row_reduction="off"`.
* `"off"` is always available as the reference path.

### What still uses the original data

After the fit, residuals, Jacobian, covariance, diagnostics, plots and exports are all evaluated
on the original data: `residual_full` and `jacobian_full`, and `opt.fun` and `opt.jac` replaced
in acid-base. The reduction changes only what the optimizer iterates on.

## 3. Verification

| Check | Result |
|---|---|
| ‖r‖ reduced vs original, several θ | equal to rounding |
| J^T J and J^T r reduced vs original | asserted within relative 10^−9 (J^T J) and 10^−8 / 10^−7 (J^T r) in the tests; observed differences are at rounding level |
| Fit with and without reduction: Spectroscopy (M4, 28 × 301, 3 constants) | same θ within 1 × 10^−14 (benchmark), same nfev (6) |
| Fit with and without reduction: acid-base (41 × 301, 6 pKa) | same pKa within 4 × 10^−15 (benchmark), same nfev (5); same SE in the tests (relative 10^−6 asserted) |
| Disabled cases (smoothing, NNLS, penalty, per-point weights, NaN, known pure signals, n_w ≤ m) | reduction inactive, reason recorded |

## 4. Measured effect (single-thread BLAS)

| Fit | Residual rows | Without | With |
|---|---|---|---|
| Acid-base 41 × 301, 6 pKa (analytic Jacobian) | 12341 → 1681 | 0.0161 s | 0.0063 s (2.5×) |
| Spectroscopy M4 28 × 301, 3 constants (TRF) | 8428 → 784 | 0.0194 s | 0.0169 s (1.15×) |

Spectroscopy gains little because its fit time is dominated by the speciation (Newton–Raphson
on every evaluation). Acid-base speciation is closed-form, so the linear algebra dominates and
the reduction pays off.
