# HM Fit: actual optimization architecture

This document describes the architecture as it is in the code, on branch
`validation/solver-optimizer-comparative-audit`, engine unchanged since b613159.
It is the Phase 1 deliverable of the comparative solver/optimizer audit
(`docs/SOLVER_OPTIMIZER_COMPARATIVE_AUDIT.md`). It describes; it does not prescribe.
The target architecture is in `docs/OPTIMIZATION_SIMPLIFICATION_PROPOSAL.md`.

## 1. Layers and dependencies

```
 GUI (Spectroscopy / NMR tab)                       GUI (Kinetics)           GUI (Acid-Base / pKa)
  "Algorithm for C": NR | LM                          "Trust-region            (no optimizer choice)
  "Optimizer": 13 names                                reflective (bounded)"
  "Multi-start": runs or seed range                    + Multi-start
        |                                                   |                         |
        v                                                   v                         v
 process_spectroscopy_data / process_nmr_data        hmfit/kinetics/fit/      hmfit_core/acid_base.py,
  (hmfit_core/processors/...)                         optimizer.py             potentiometry.py
   |  start points: run 0 = user's x0;                 least_squares(trf)       least_squares(trf)
   |  runs >= 1 = uniform in finite box,               (scaled residual)        xtol=ftol=gtol=1e-10
   |  else x0 + U(-1, 1); seeds None unless a range
   |  selection: lowest RMS over runs
   v
 _run_spectro_single_start  (spectroscopy_processor.py:1668)
   |  objective f_m = _evaluate_spectro_objective   <-- SAME scalar objective for every optimizer
   |      C = solver.concentraciones(log10 beta)        (RMS = sqrt(SSR/N); failed evaluation -> 1e50;
   |      E = inner linear (OLS: lstsq per column)       NMR: 1e9; exact-key cache of values)
   |  dispatch on the optimizer name (spectroscopy_processor.py:1747-1801):
   |      differential_evolution | dual_annealing | basinhopping | global_local | else minimize(method=name)
   |  best-so-far: returns the lowest value EVALUATED, not the optimizer's x
   v
 Equilibrium solver ("Algorithm for C")
   NewtonRaphson (nr_conc.py)  ---\
                                   >--  speciation_core.solve_point -> newton_log   (ONE algorithm:
   LevenbergMarquardt (lm_conc.py)-/     "log_balance_newton_trust_v1"; LM = same loop + lam*diag(H))
   NR only: private LAPACK solve1 fast path (bit-identical), exact-key solution cache (bootstrap only)
        |
        v
 Validation: compute_errors_spectro_varpro (SE), spectral_inner_optimality,
             build_scientific_status (hmfit_core/utils/scientific_status.py):
             optimizer flag + independent mass-balance check + inner optimality + bound proximity (1e-4)
```

## 2. Separation of responsibilities: what the audit found

| Concern | Where it lives | Separated? |
|---|---|---|
| Speciation solver | `solvers/` (shared core) | **Yes.** The NR and LM choice changes only the damping and the linear-solve path, never the solution (Phase 3). |
| Outer optimizer | 13-way dispatch inside `_run_spectro_single_start` (and a second, different copy in the GUI refit, `spectroscopy_tab.py:1800`, `nmr_tab.py:1335`) | **Partly.** The optimizer choice mixes local and global algorithms and global+local combinations (`global_local`), and has two copies whose settings differ. |
| Search strategy | `process_spectroscopy_data` (multi-start loop, start generation) | **Weakly.** Start generation is a single rule (uniform in the box). Strategy and optimizer are chosen independently but are not described as different concepts. DE, DA and basinhopping already contain a search strategy of their own. |
| Solution selection | best evaluated value over a run, and over runs | **Yes.** But it can silently replace the optimizer's answer. When Powell returns a point worse than its start, the start is reported. |
| Scientific validation | `build_scientific_status` | **Yes for chemistry**, **no for optimization.** There is no objective-improvement check, no local-optimality check (NMR has a diagnostic Nelder–Mead polish), no check for an alternative minimum, and no check that the result lies inside user bounds (CG and BFGS ignore them). |

## 3. Facts that the GUI labels hide

* "Algorithm for C: Newton-Raphson / Levenberg-Marquardt" names two variants of
  one solver. NR and LM share `speciation_core.newton_log`, with the same start,
  convergence test, trust region, line searches and coordinate sweeps. LM only adds
  Marquardt damping `lam * diag(H)`: lam0 = 1e-2, ×0.2 after a full step and ×10
  otherwise. LM is not on the fast LAPACK path and not in the bootstrap cache.
* `cg` and `bfgs` accept the Min/Max columns but SciPy discards them. The only trace
  is a RuntimeWarning that never reaches the user.
* `differential_evolution`, `dual_annealing`, `basinhopping` and `global_local`
  get `seed=None` unless the user types a seed *range* in Multi-start. A single run is
  then not reproducible. `dual_annealing` ignores the initial estimate.
* `differential_evolution` polishes with L-BFGS-B (SciPy default `polish=True`).
  `global_local` is DE (maxiter 200, popsize 10, tol 0.05, polish) followed by L-BFGS-B.
* The GUI bootstrap refit (`_refit_from_data`) uses other DE settings (maxiter =
  max_iter, tol = tol). When the requested optimizer reports failure it falls back
  silently to Nelder–Mead. Its tolerance options are passed to every method, which
  differs from the main fit, where SciPy defaults are used.
* NMR uses the same 13 names with three differences: DE only in the first IRLS
  cycle (later cycles run Powell), failed evaluations return 1e9, and a diagnostic
  Nelder–Mead polish runs at the end.
* Kinetics, Acid–Base and Potentiometry do not use this dispatch. They call
  `scipy.optimize.least_squares` (trust-region reflective, bounded, vector residual,
  2-point Jacobian).

## 4. Inventory tables

* Optimizers: the table in `validation/results/solver_optimizer_audit/inventory.json`
  (`optimizers`, with the SciPy default options probed from the installed SciPy
  1.18.1 under `scipy_defaults`), and the "Optimizer comparison" sheet of `summary.xlsx`.
* Speciation: `docs/SPECIATION_NUMERICAL_METHODS.md` and Phase 3 of the audit.
