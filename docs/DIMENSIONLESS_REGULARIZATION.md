# Regularization conventions for spectroscopy (P1.1–P1.3)

Code:
* `hmfit_core/utils/regularization.py` (conventions);
* `hmfit_core/processors/spectroscopy_processor.py` (`regularization_scale_report`, `spectral_inner_optimality`);
* `hmfit_core/utils/nnls_utils.py` (inner weighted Newton).

## 1. The inner problem

For fixed constants, the absorptivities A (species × channels) minimize

    ½ ‖m ∘ (C A − Y)‖² + ½ μ ‖min(A, 0)‖² + ½ α tr(A L Aᵀ)    (soft penalty)

with residual multipliers m (weights). Lower bounds apply under soft_bound /
delta, and hard NNLS uses neither penalty. μ and α are absolute numbers:
* rewriting concentrations in a unit 10^p smaller multiplies the data curvature
  λ(Cᵀm²C) by 10^(−2p), so the same α is 10^(2p) times stronger;
* a global weight scale changes it the same way;
* with the index operator D2ᵀD2, the penalty of a fixed spectral shape changes
  with the number of channels as n⁻³.

The historical golden `alpha_smooth = 0.02` (M) is about 2.5·10⁴ times the
largest data curvature (`docs/PRE_THERMODYNAMICS_AUDIT.md`).

## 2. Conventions

| convention | μ used | α used | operator | status |
|---|---|---|---|---|
| `legacy` (default) | μ | α | index D2ᵀD2 | unchanged |
| `absolute` | μ | α | index D2ᵀD2 | unchanged |
| `dimensionless_v1` | μ̃·d_ref | α̃·d_ref·n_λ | L_x, continuous | new, opt-in |

**Reference curvature.** d_ref is the mean over channels j of
λ_max(Tᵀ diag(m_·j²) T), computed from the **component totals** T and the
multipliers. It does not depend on the constants, so it is fixed for a data set
and the objective does not move during the outer search. It is never a weak
curvature, so the brief's "no division by degenerate curvature" holds. It scales
as unit⁻² and as (weight scale)², which cancels the dependence of μ and α. It is
rejected when it is zero or non-finite.

**Continuous operator.** L_x discretizes ∫₀¹ (a″(x))² dx on the normalized
channel coordinate x = (λ − λ_min)/(λ_max − λ_min):
* non-uniform second differences, exact for quadratics;
* quadrature weights ½(h_{k−1} + h_k);
* channels may come in any order;
* repeated or non-finite coordinates, or fewer than 3 channels, are rejected.

The factor n_λ in α_eff balances the data term, which grows with n_λ, against an
n-independent integral. The penalty of a fixed physical spectrum is then
independent of the resolution.

**Reading α̃.** For a mode of wavelength ℓ (as a fraction of the window), the
penalty curvature is α_eff·(2π/ℓ)⁴/n_λ per channel against d_ref. The mode is
shrunk by half when ℓ ≈ 2π·α̃^(1/4). For example, α̃ = 1e-10 corresponds to ℓ ≈ 0.6 %
of the window, and α̃ = 1e-6 to ℓ ≈ 6 %.

**Recorded.** `export_data["regularization"]` records the convention, the
user-entered μ̃ and α̃, the effective μ and α, d_ref, the operator, λ_max(L) and
the channel coordinates. The GUI full-refit bootstrap rebuilds the same
estimator from this block (`regularization.rebuild`), not from the user values.

## 3. Evidence (validation/dimensionless_regularization.py)

Golden 1:1 design without preprocessing, so that only the regularization differs.

**A. Discretization effect, noise-free.** log β with a fixed regularization:

| channels | absolute α = 1e-9 | absolute α = 1e-7 | dimensionless α̃ = 1e-12 | dimensionless α̃ = 1e-10 |
|---|---|---|---|---|
| 31 | 3.252 | 3.522 | 3.0348 | 3.2998 |
| 61 | 3.082 | 3.398 | 3.0357 | 3.3000 |
| 121 | 3.009 | 3.188 | 3.0358 | 3.2998 |
| 241 | 3.001 | 3.045 | 3.0359 | 3.2997 |
| 481 | 3.00005 | 3.004 | 3.0358 | 3.2997 |
| 121 irregular | 3.216 | 2.894 | 3.039 | 3.308 |

**B. Information gain** (noise 2e-4, 20 replicates). With dimensionless_v1 the
mean does not move with the resolution, while the spread falls:
* α̃ = 1e-12: sd 0.018 (31 channels) → 0.0024 (481);
* α̃ = 1e-10: sd 0.0033 → 0.0008.

**C. Invariance** (121 channels, noisy):

| convention | spread over M / mM / µM | spread over weights ×1 / ×25 |
|---|---|---|
| dimensionless_v1 | 1.9e-11 | 4.4e-11 |
| absolute | 0.081 | 0.045 |

**Tests** (`tests/test_dimensionless_regularization.py`):
* the operator is exact for quadratics on irregular meshes and has a linear null space;
* the penalty converges to the integral at 31–481 channels, regular and irregular;
* the channel order does not matter, and invalid channels are rejected;
* legacy and absolute are unchanged;
* d_ref scales with units and weights;
* fits are invariant to units and weights;
* the bootstrap uses the effective estimator;
* the inner solver converges on near-singular and irregular cases.

## 4. What the convention does not do

`dimensionless_v1` makes α̃ mean the same thing in every unit, weighting and
resolution. **It does not make smoothing harmless.** Golden seed 1 (noise 2e-4,
enhanced preprocessing), shift against α̃ = 0:

| α̃ | shift of log β | attenuation of the estimated spectra |
|---|---|---|
| 1e-14 | 0.0002 | 2e-9 |
| 1e-13 | 0.002 | 2e-8 |
| 1e-12 | 0.016 | 2e-7 |
| 1e-11 | 0.048 | 2e-6 |
| 1e-10 | 0.12 | 2e-5 |

The constant moves long before any band is visibly smoothed. The data Hessian
is nearly collinear (λ_min/λ_max ≈ 1e-6). Along the weak direction, which is the
one that identifies K, the penalty dominates the data (`rho_alpha_weak` ≈ 1e6 at
α̃ = 1e-10). The constant then depends on how the penalty resolves that
direction. This is a property of the penalized estimator, not of the convention:
the absolute convention behaves the same way. The pre-registered calibration
(`docs/SCIENTIFIC_ACCEPTANCE.md`) selected **α̃ = 0** for this design.

## 5. The dominance diagnostic (P1.3)

`export_data["regularization_scale"]` reports the following.

| field | meaning |
|---|---|
| `data_curvature_max`, `data_curvature_min`, `effective_rank` | extreme eigenvalues of the inner data Hessians and their rank |
| `rho_alpha` = α λ_max(L)/d_max | highest-frequency mode against the best-determined data direction; `smoothing_dominates` if > 1 (as in 74cc4de) |
| `rho_alpha_weak` = α λ_max(L)/d_min | the same against the weakest direction: a conservative bound; it exceeds 1 well before any bias is visible |
| `rho_mu`, `mu_penalty_active`, `negative_coefficients` | the one-sided penalty acts only on negative coefficients; with none it is inactive and `rho_mu` is not a bias measure; hard NNLS uses neither penalty |
| `penalized_coefficient_change`, `penalized_fit_change` | realized effect of penalties and bounds against the unpenalized weighted least-squares estimate at the same concentrations |
| `spectral_attenuation_best`, `_species` | attenuation of the estimated spectral structure by the smoothing filter (linear trends are never attenuated) |

L is decomposed once and reused. Identical weight columns share one s×s
decomposition.

The warning fires on `smoothing_dominates`. It reports the realized change and
the attenuation, says that these are not a measured bias, and gives the α̃
reading under dimensionless_v1.

The share of the objective taken by a penalty was considered and rejected: with
little noise any penalty dominates the residual term.

## 6. Inner solver and its check

Four changes, each in its own commit:

1. **Stopping test.** The Newton stops on a componentwise relative test,
   |pg_i| ≤ 1e-10·(|H||x| + |b|)_i. It replaces an absolute floor that left
   low-weight channels unconverged.
2. **Armijo test.** It allows for the rounding error of the objective,
   estimated from the magnitudes of its terms. Otherwise, on fine or irregular
   meshes, α A L Aᵀ cancels below its own rounding and no step can be verified.
3. **Fallback exit.** The Newton-decrement fallback counts only damped steps,
   so a full step is always taken.
4. **Inner optimality check.** It uses the componentwise (Oettli–Prager)
   normalization. The signed terms alone cancel and rejected solutions that are
   exact to rounding.

On the legacy enhanced fits the check still reports `not_converged`: that legacy
projected-gradient solver is genuinely not converged (pending decision, see the
pre-thermodynamics audit).
