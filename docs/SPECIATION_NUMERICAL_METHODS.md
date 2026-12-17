# Speciation — numerical methods (P0.1–P0.3)

Branch `fix/final-scientific-consolidation`.
* Code: `hmfit_core/solvers/speciation_core.py` (algorithm id `log_balance_newton_trust_v1`), used by `NewtonRaphson` (`nr_conc.py`) and `LevenbergMarquardt` (`lm_conc.py`).
* Status block: `hmfit_core/utils/scientific_status.py`.

## 1. Problem

Components i = 1…n with totals T_i ≥ 0 (signed rows such as a proton balance may
be negative), species j with stoichiometry M_ij and formation constants K_j (free
components have K = 1). With u = ln(free concentrations):

    c_j(u) = K_j exp(Σ_i M_ij u_i),   r(u) = T − M c(u),   H(u) = M diag(c) Mᵀ.

The potential F(u) = Σ_j c_j − Tᵀu is strictly convex (H is positive definite when
M has full row rank), and ∇F = −r. The positive solution is therefore unique, and
any descent method on F is globally convergent.

## 2. What was wrong at a207cb9

| case | H_tot, G_tot, log K | a207cb9 NR | a207cb9 LM |
|---|---|---|---|
| A (trace guest beside a major host) | 0.1, 5e-12, 1 | **100 %** balance error in M, mM and µM | 100 % (M), 0.4 % (mM) |
| B (dilute, strong) | 1e-9, 1e-9, 7 | 2 % in M | 2 % in M |
| C (very dilute, very strong) | 1e-10, 1e-10, 9 | 19 % in M | 19 % in M |
| D (host excess, strong) | 1e-3, 1e-9, 9 | raised in M | 0.9 % in M |
| Z (zero guest) | 1e-3, 0, 8 | raised (M, mM); non-zero "zeros" (µM) | non-zero "zeros" in every unit |

(Maximum of the relative balance and species errors, against a 50-digit reference;
`validation/results/p0_speciation_cases_before.json`.)

Causes:
* An absolute tolerance on ‖r‖, made unit-dependent by the `max(1, max T)`
  scaling of e785824: a major component hides the error of a trace one.
* The step limit was used as part of the convergence logic.
* A 1e-14 floor instead of exact zeros.
* LM returned unconverged points without an error.

## 3. Method

**Convergence (P0.1).** Per component, relative to the size of the balance:

    |r_i| ≤ rtol · S_i,   S_i = max(|T_i|, Σ_j |M_ij| c_j).

This is invariant to the concentration unit. A trace component is judged on its
own scale. `rtol` (default 1e-10) is raised to the rounding floor 4(s+1)ε when a
caller asks for less; s is the number of species. Step limits only globalize the
iteration; they never decide convergence. The initial guess is tested like any
iterate.

**Iteration.**
1. Initial guess: u = ln T, then up to 12 Jacobi balancing passes (exact 1-D solves per row).
2. Warm start from the previous titration point, used only if its relative merit is ≤ 0.5 (a poor hint is never preferred).
3. Newton on the log-balance form. For non-negative rows with T > 0 the right-hand side is g·ln(T/g), with g = Mc, which gives full-size steps when a balance is overshot by orders of magnitude. Signed rows use r.
4. The Newton system is Jacobi-scaled. An adaptive trust region solves (H̃ + μI)du = rhs, raising μ by 4× until ‖du‖∞ ≤ radius. The radius starts at `max_step`, doubles after a full step that reached it, halves on backtracking, and is capped at 64.
5. Line search: Armijo on the merit vector, then Armijo on F. As a last resort, exact coordinate sweeps (globally convergent block descent on the convex F).
6. Species polish: at convergence the first-order species error H⁻¹r is checked. One more step is taken if it exceeds 1e-10 and the balances still hold. Balances alone do not bound minor species under strong binding.

LM uses the same core with Marquardt damping (`damping = lam0`). It now raises
with the point index instead of returning unconverged values.

**Exact zeros (P0.2).** A component with T_i = 0 exactly is removed, together
with every species it forms, only when its row is non-negative. The removed
species are rebuilt as exact zeros, and the remaining system is solved.
* Signed rows are never reduced.
* A negative total on a non-negative row is infeasible and rejected.
* A tiny positive total is kept.

Derivatives follow the reduced system:
* `sensitivities_wrt_logK` and `stoichiometric_log_sensitivity` solve on the active block (the removed rows and columns of H are exactly zero). The removed species have exactly zero derivatives.
* `newton_stoichiometric_sensitivity` accepts zeros that the totals prove and rejects a zero free concentration with a positive total.

**Fast path.** The reference path is `_robust_solve` (LAPACK solve with a
pseudo-inverse fallback). The fast path calls NumPy's `solve1` gufunc kernel
directly. Any failure on the fast path re-solves the point from the start on the
reference path. Cache keys include the algorithm identifier.

## 4. No false success (P0.3)

Every spectroscopy and NMR fit reports, in the results text (GUI log and
console), the results JSON / export_data and the XLSX (sheet `Scientific_status` of the core
writer; in the results report, the core validation record of the Diagnostics sheet):

| field | meaning |
|---|---|
| `optimizer_success` | the outer optimizer's own flag |
| `speciation_converged` | the final speciation was computed without error |
| `mass_balance_valid` | independent recomputation of T − Mc of the final speciation, per component and point, ≤ 1e-8 relative |
| `inner_solver_converged` | spectroscopy: inner absorptivity optimality verified |
| `physical_solution_valid` | finite, non-negative concentrations |
| `scientific_status` | `valid` / `valid_with_warnings` / `not_verified` (model or totals unavailable) / `invalid` |
| `uncertainty_status` | `not_available` when invalid |
| diagnostics | worst component and point, invalid points, constants at bounds, objective evaluations rejected because the speciation or inner solve failed, reasons |

An invalid result gets no conventional uncertainty: SE and % error are NaN for
the free constants, and fixed constants keep 0. The GUI fit chip shows it as
failed.

## 5. Evidence

* **P0 cases after the change** (`p0_speciation_cases_after.json`): every case in
  M, mM and µM, NR and LM, has a maximum relative balance or species error
  ≤ 1.5e-10, and Z gives exact zeros.
* **Campaign P1.5** (`validation/speciation_campaign.py`, 1200 random systems):
  1:1, 1:2, 2:1, simultaneous, competition, 2:2, three-component and protonation
  systems, weak to extreme binding, trace to concentrated totals, 416 exact zero
  totals, the three units, and the Free, Step by step and Non-cooperative
  settings. Each point is checked against a 50-digit decimal Newton reference
  (species ≤ 1e-8 relative, exact zeros, independent balances).
  * Branch: 7676 solves, **0 wrong, 0 raised**.
  * Same systems with the a207cb9 solvers: NR 911 ok / 1622 wrong / 1067 raised; LM 917 ok / 2683 wrong / 0 raised (silently wrong). Every failure is classified in the JSON.
* **Tests** (`tests/test_speciation_p0.py`, 45): cases A–D and Z per unit and
  solver, signed rows, infeasible totals, tiny totals, initial-guess acceptance,
  reduced sensitivities against central differences, the campaign
  counterexamples (extreme coupling, minor species, poor warm start, pure
  coordinate sweeps), `_solve_row` exactness.

## 6. Limits

* The acid–base module has its own speciation and does not use this core:
  closed-form fractions at known pH, and a 1-D charge balance solved with `brentq`
  (xtol 1e-12) for potentiometry. It is covered by its own tests, not by this
  campaign.
* Performance: the core is slower per call than a207cb9's unsafe solver; see
  `docs/FINAL_SCIENTIFIC_CONSOLIDATION.md` §10.
