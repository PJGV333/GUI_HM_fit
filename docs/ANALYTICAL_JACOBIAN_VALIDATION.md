# Validation of the analytic Jacobian (implicit sensitivities + variable projection)

Code: `hmfit_core/optimization/{sensitivities,varpro,spectroscopy,nmr}.py`.
Evidence: `validation/results/analytical_varpro/jacobian_validation.json`
(`python -m validation.analytical_varpro jacobian`), sheet *Jacobian validation*
of `analytical_varpro_summary.xlsx`, and
`tests/test_analytical_varpro_optimization.py`.

## 1. What is differentiated

The production objective of the spectroscopy processor is
`rms = ||r||`, `r = ((C_eff A − Yᵀ) ⊙ W).ravel() / √N` (+ penalty rows of the
soft non-negativity penalty in absolute mode, + smoothing rows), where `A` is the
inner (absorptivity) solution for the given concentrations `C(θ)`.
`SpectroscopyResidualModel.residual` builds `r` with the processor's own
`_solve_spectral_model` and `_spectral_profile_residual`; its norm equals
`_evaluate_spectro_objective` to ≤ 1.6 × 10⁻¹³ relative (zero in most regimes).

### Equilibrium sensitivities

With `ln c = ln10 (log β + Mᵀ log x)` for the free-component concentrations `x`,
the mass balances `M c = T` give, at a converged speciation,

`H du = −ln10 · M diag(c) B`,  `H = M diag(c) Mᵀ`,  `dc = diag(c)(Mᵀ du + ln10 B)`

with `u = ln x` and `B = ∂ log β / ∂θ` (identity for *Free*; the Step-by-step,
Non-cooperative and reaction-transform chains are included, the first `n_comp`
species having log β = 0). `H` is solved per point after diagonal scaling;
a component with zero total is decoupled (its free concentration and every
species containing it are exactly zero, as in the solver). A point whose scaled
`H` has condition > 10¹² raises `SensitivityUnavailable` and the caller falls
back to finite differences, reported per evaluation.

The concentrations of the last residual evaluation are reused (same θ, same
bytes) — never a damped or pre-polish intermediate of the solver.

### Projection

OLS / wavelength weights / groups / non-absorbing species (vectorized
Golub–Pereyra, with column equilibration of C):

`dR = −(I − P) dC E − (C⁺)ᵀ dCᵀ R₀`,  `E = C⁺Y`, `R₀ = (I − P)Y`.

Per-observation weights, the soft non-negativity penalty (legacy and absolute)
and the NNLS free set: wavelength by wavelength with the inner active set held
fixed (QR with column scaling). Kaufman's approximation drops the second term
and is available only as an experiment.

Regimes that keep finite differences (central, step ∛ε·max(|θ|,1)): spectral
smoothing (wavelengths coupled) and the relative lower bound (soft_bound /
delta_mode, whose bound depends on C). The estimator requested by the user is
never changed to obtain an analytic Jacobian.

NMR (`hmfit_core/optimization/nmr.py`): per signal j, `F_j = C/D_j` or
`(C ⊙ s_j)/(C s_j)` (quotient rule for the stoichiometric transform),
`δ_j = lstsq(F_j, Δq_j)`; IRLS weights are held fixed within each outer
subproblem as in production. Objective identical to the processor to
≤ 7 × 10⁻¹⁶ relative; Jacobian against central FD 5 × 10⁻¹⁰ – 3 × 10⁻⁹.

## 2. Evidence at 130 points

Points: initial (guided), intermediate, near optimum, near the lower and upper
bounds, for every development scenario (M1–M7b, positive/negative/poor
designs, noise none/low/moderate). Relative Frobenius errors:

| comparison | median | 95th pct. | max |
|---|---|---|---|
| production analytic J vs independent RefModel J (independent speciation and SVD GP) | 1.2 × 10⁻¹⁰ | 1.0 | 451 |
| same-C algebra (production algebra vs independent algebra on the same C) | 3.5 × 10⁻¹² | 1.0 | 8.9 × 10³ |
| equilibrium sensitivities vs independent | 3.0 × 10⁻¹⁶ | 1.1 × 10⁻¹³ | 2.4 × 10⁻¹¹ |
| historical `profile_jacobian` (FD dC) vs analytic | 6.6 × 10⁻⁹ | 6.1 × 10⁻³ | 2.3 × 10⁶ |
| best directional central FD (h = 10⁻¹ … 10⁻¹⁰) vs analytic | 2.7 × 10⁻⁸ | 1.0 | 983 |
| Kaufman vs full Golub–Pereyra | 0.21 | 0.99 | 1.0 |

The median agreement with the independent implementation is limited by the
production speciation tolerance (rtol 10⁻¹⁰), not by the algebra (3.5 × 10⁻¹²).
The large tail values occur only at degenerate points: near a lower bound where
a species vanishes, or near an upper bound, with cond(C) between 10⁸ and
2.6 × 10¹³; there the derivative itself is ill-determined (see §3) and the
historical FD route is worse (max 2.3 × 10⁶). Kaufman's term is not small away
from the minimum (median 0.21), so the full form is used.

## 3. High-precision reference (50-digit `decimal`)

Eight points recomputed entirely in 50-digit arithmetic (speciation, sensitivities,
projection; no mpmath dependency):

| point | cond(C) | production vs decimal | algebra on float64 C vs decimal | RefModel vs decimal |
|---|---|---|---|---|
| M1 initial | 22 | 1.3 × 10⁻⁹ | 1.8 × 10⁻¹² | 4.6 × 10⁻¹² |
| M1 near optimum | 22 | 1.3 × 10⁻⁹ | 4.7 × 10⁻¹² | 3.5 × 10⁻¹² |
| M2-neg initial | 64 | 6.9 × 10⁻¹¹ | 2.5 × 10⁻¹³ | 2.0 × 10⁻¹³ |
| M2-neg near optimum | 90 | 1.0 × 10⁻¹⁰ | 2.5 × 10⁻¹³ | 1.5 × 10⁻¹³ |
| M6 intermediate | 3.2 | 3.3 × 10⁻¹¹ | 1.8 × 10⁻¹⁴ | 6.7 × 10⁻¹⁵ |
| M1 near lower bound | 3.3 × 10⁸ | 5.4 × 10⁻⁶ | 4.2 × 10⁻⁶ | 1.7 × 10⁻³ |
| M5 near lower bound | 1.9 × 10⁸ | 2.9 × 10⁻⁵ | 1.5 × 10⁻⁷ | 4.4 × 10⁻³ |
| M2-pos-poor near lower bound | 2.6 × 10¹³ | 7.4 | 6.9 | 1.5 × 10⁷ |

At normal points the production Jacobian agrees with the exact one to the
speciation tolerance; at cond(C) ≈ 10⁸ it is still accurate to ~10⁻⁵ (better
than the independent SVD implementation); at cond(C) ≈ 2.6 × 10¹³ no
double-precision method is correct: the Jacobian there is numerically
undetermined. Column equilibration was added after this comparison (modest
improvement at the ill-conditioned points).

## 4. Regimes (matrix against central FD; objective identity)

| regime | Jacobian | ‖J − J_FD‖/‖J_FD‖ | best directional FD |
|---|---|---|---|
| OLS | analytic | 1.6 × 10⁻⁸ | 9.1 × 10⁻⁹ |
| wavelength weights | analytic | 1.7 × 10⁻⁸ | 1.5 × 10⁻⁸ |
| per-observation weights (with zeros) | analytic | 1.6–1.7 × 10⁻⁸ | 8.4 × 10⁻⁹ |
| soft penalty legacy μ = 10⁻² (negatives present) | analytic | 2.9 × 10⁻⁹ | 3.2 × 10⁻⁹ |
| soft penalty absolute μ = 10⁻² (± wavelength weights) | analytic | 1.1–4.4 × 10⁻⁸ | 1.2–3.4 × 10⁻⁸ |
| NNLS hard (legacy / absolute) | analytic | 2.9 × 10⁻⁹ | 2.6–3.2 × 10⁻⁹ |
| grouped absorptivities | analytic | 7.1 × 10⁻⁸ | 1.4 × 10⁻⁹ |
| Step by step | analytic | 3.7 × 10⁻⁷ | 1.1 × 10⁻⁷ |
| Non-cooperative | analytic | 2.4 × 10⁻⁹ | 5.2 × 10⁻⁹ |
| reaction transform | analytic | 2.8 × 10⁻⁹ | 2.4 × 10⁻⁹ |
| non-absorbing species (M6) | analytic | 1.3 × 10⁻⁹ | 2.5 × 10⁻⁹ |
| zero totals + non-absorbing (M7b) | analytic | 1.2 × 10⁻⁹ | 9.6 × 10⁻¹⁰ |
| trace totals (×10⁻⁶) | analytic | 9.2 × 10⁻⁹ | 7.8 × 10⁻⁹ |
| smoothing (absolute, α = 10⁻³) | finite differences | — | 1.4 × 10⁻⁷ |
| soft bound (relative lower bound) | finite differences | — | 1.6 × 10⁻⁹ |
| Kaufman form (OLS) | analytic, approximate | 2.5 × 10⁻² | — |

The residual of every regime equals the production objective
(`objective_identity_rel` ≤ 1.6 × 10⁻¹³). The FD agreement of ~10⁻⁸ is the
accuracy of central differences themselves (directional sweeps reach their
minimum at h ≈ 10⁻⁴–10⁻⁵), not of the analytic Jacobian.

## 5. Corrections made while validating

* A coefficient exactly on the soft-penalty kink was flagged even with μ = 0,
  sending OLS evaluations to FD; the kink test now applies only when μ > 0.
* The historical `spectral_profile_jacobian` raises on rank-deficient active
  systems near a lower bound; the comparison records that error instead of
  aborting the point.

## 6. Limits

* Analytic derivatives assume a converged speciation (balances recomputed in
  the result status) and a locally constant inner active set; at a kink or on a
  change of active set the one-sided derivatives differ and FD is used.
* At cond(C) ≳ 10¹² the Jacobian is undetermined in double precision; the
  optimizer still works with the reported objective, and identifiability is
  reported as poor.
