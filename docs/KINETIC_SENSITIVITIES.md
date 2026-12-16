# Kinetics: forward sensitivities in the global fit

`hmfit/kinetics/fit/sensitivities.py`, used by `fit_global` (and therefore by the kinetics tab and
its bootstrap refits). Tests: `tests/test_kinetic_sensitivities.py`. Benchmark:
`validation/kinetic_sensitivity_benchmark.py` →
`validation/results/pre_merge/kinetic_sensitivity_benchmark.json`.

## Method

Mass action, dc/dt = f(c, k) = N v(c, k). The sensitivities S = dc/dθ satisfy
dS/dt = (∂f/∂c) S + ∂f/∂θ, S(t₀) = dc₀/dθ = 0 (initial concentrations come from the data; they
are not fit parameters in this module).

* ∂f/∂c = N ∂v/∂c, with ∂v/∂c built from left/right products (no division by a zero
  concentration); fixed species enter as constant factors.
* ∂f/∂θ = N (v/k) dk/dθ; dk/dθ = 1 for a linear rate parameter, ln10·k for a log10 parameter; a
  parameter shared by several reactions sums their columns; a reversible reaction is its two
  mass-action terms.
* c and S are integrated together with the production integrator settings (BDF, rtol 1e-8,
  atol 1e-12), with the block-diagonal Newton matrix [∂f/∂c, ∂f/∂c ⊗ I] (simultaneous-corrector
  approximation; error control unchanged). The residual itself is still computed by the
  production `KineticsModel.solve_concentrations`.
* Residual Jacobian through variable projection (exact Golub–Pereyra): r = W(D − CA),
  ∂r/∂θᵢ = −[P⊥ (W ∂C/∂θᵢ) A + (C_w⁺)ᵀ (W ∂C/∂θᵢ)ᵀ r], per weight column (no weights, row weights,
  or element weights), with the same pseudo-inverse truncation as the fit's `lstsq`
  (rcond 1e-10), valid for a locally constant rank (e.g. A + B → C, where [A] − [B] is constant).
* Fixed parameters: their columns are dropped by `fit_global`'s existing free-parameter mapping.

## Automatic selection (no user setting)

`fit_global(..., jacobian="auto")` (default) uses the sensitivities when all of these hold, and
SciPy's 2-point differences — the previous default — otherwise, with the reason in
`result.jacobian_stats["reasons"]` and `result.jacobian_source`:

| Condition | Why |
|---|---|
| at least 2 free parameters | with one, an augmented integration (~2–3 plain ones) costs more than the single extra integration of a 2-point difference (measured 0.64–0.70×) |
| least-squares absorptivities (not NNLS) | the NNLS active set is not differentiated |
| no Arrhenius/Eyring models | not integrated in production (an experimental chain rule exists in `hmfit_core/derivatives/kinetics.py`) |
| no singular value of W·C near the lstsq cutoff | the rank could change between evaluations |
| the augmented integration succeeds, finite result | otherwise that evaluation uses 2-point differences |

`jacobian="finite-difference"` forces the previous behaviour.

## Verification

* Against central differences of the production residual (ODE re-solved) with a step study
  (1e-3 … 1e-5): agreement 7e-8 … 4e-7 of the column scale — the level of the integrator
  tolerance — for A → B, A ⇌ B, A → B → C and A + B → C, linear and log10 parameters, no weights,
  row weights and element weights.
* Against the independent experimental prototype (`experimental_projected_residual_jacobian`,
  per-channel SVD): agreement to 2e-6 of the column scale.
* Fits: same estimates as 2-point differences (|Δk|/SE ≤ 9e-7 in the benchmark; test 1e-3 SE).

## Measured (one dataset, 40 times × 5 channels, start 1.6× from the truth in k, median of 3)

| Mechanism | Free parameters | 2-point FD | Sensitivities | Gain |
|---|---|---|---|---|
| A → B | 1 | 0.101 s (6 nfev) | 0.158 s | 0.64× → FD kept by the automatic rule |
| A + B → C | 1 | 0.167 s | 0.239 s | 0.70× → FD kept |
| A → B → C | 2 | 0.152 s | 0.152 s | 1.00× |
| A ⇌ B | 2 | 0.192 s (13 nfev) | 0.150 s (6 nfev) | 1.28× |
| A → B → C → D | 3 | 0.308 s | 0.231 s | 1.33× |
| A ⇌ B ⇌ C | 4 | 0.416 s (13 nfev) | 0.202 s (6 nfev) | 2.06× |

The gain grows with the number of parameters and where 2-point differences cost iterations
(reversible mechanisms). This revises the earlier "no relevant advantage" conclusion of
docs/DERIVATIVES_DESIGN.md, which measured the prototype (no Newton matrix supplied to BDF,
per-channel loops) under heavy load; the prototype stays as an independent reference.
