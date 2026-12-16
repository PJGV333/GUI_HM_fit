# Pre-merge review: `feat/analytical-varpro-optimization` → `main`

Last development phase of the branch. Nothing was merged, tagged or released; `main` was not
modified. The merge decision belongs to the author.

## 1. Branch state

* `origin/main` = 5077e2e; it is an ancestor of the branch, so the branch is 0 behind and
  329 ahead (the HEAD of this phase, before the final documentation commit).
* A trial merge in an isolated worktree (`git merge --no-ff --no-commit`) reported **no
  conflicts**; a fast-forward is also possible.
* Size versus main, 1274 files:
  * code (`hmfit`, `hmfit_core`, `hmfit_gui_qt`): 94 files, +26 222/−3 425;
  * tests: 161 files, +21 559;
  * docs: 445 files;
  * the rest is validation scripts, results and benchmark data.
* This phase alone (f5f7927..HEAD): 49 files, +6 727/−596, of which code is 24 files
  (+1 940/−595) and tests 6 files (+635).

## 2. What this phase changed

| Phase | Change | Evidence |
|---|---|---|
| 1 | Bootstrap refits: defined limits per optimizer (validated defaults unless *Custom refit limits*); per-replicate acceptance checks | `docs/BOOTSTRAP_STRATEGIES.md` §6; `tests/test_refit_limits_and_acceptance.py` |
| 2 | Batched Newton–Raphson with a per-point reference fallback | `docs/BATCHED_NEWTON_RAPHSON.md`; `tests/test_batched_newton.py` |
| 3 | Lazy plotting (no discarded PNGs in fit workers) | `docs/LAZY_PLOTTING.md`; `tests/test_lazy_plotting.py` |
| 4 | Potentiometry: implicit pH sensitivities | `docs/POTENTIOMETRY_SENSITIVITIES.md`; `tests/test_potentiometry_sensitivities.py` |
| 5 | Kinetics: forward sensitivities and the exact VarPro Jacobian | `docs/KINETIC_SENSITIVITIES.md`; `tests/test_kinetic_sensitivities.py` |
| 6 | NMR: TRF for new projects, strategies, Suggest, Robust bootstrap | `docs/NMR_OPTIMIZATION_STRATEGIES.md`; `tests/test_nmr_strategies.py` |
| 7 | Re-profile and Amdahl analysis; native acceleration closed (no Rust) | `docs/NATIVE_ACCELERATION_ASSESSMENT.md` §5 |
| 8 | Check with real published data (Roelens/Vacca 2009) | §4 below; `validation/results/pre_merge/real_data_check.json` |

## 3. Performance (measured, Ryzen 9 7950X, Python 3.14, single-thread BLAS)

| Item | Before | After |
|---|---|---|
| Speciation, 30 / 100 / 300 points | 1× | 2.5–2.9× / 5.3–5.6× / 8.2–9.6× |
| Spectroscopy fit, 30–300 points | 1× | Powell 1.9–5.8×, TRF 1.3–1.8× |
| Time to results: Spectroscopy / NMR / acid–base | 0.29 / 0.25 / 0.17 s | 0.04 / 0.08 / 0.01 s |
| Potentiometry fit | 1× (finite differences) | 1.7–2.8× |
| Kinetics global fit, p = 2 / 3 / 4 | 1× (finite differences) | 1.0–1.3× / 1.3× / 2.1× (p = 1 keeps FD) |
| Literature NMR cases, TRF vs Powell (new default) | 0.21–1.48 s | 0.19–0.67 s |

Notes:
* Speciation species agree to ≤ 1.8e-10.
* Potentiometry: |Δθ| ≤ 3e-7.
* Kinetics: |Δk|/SE ≤ 9e-7.
* The time to results is the time until the page is drawn; the first page takes 30–56 ms.

## 4. Real data (Phase 8)

Source: the nine supported fitting cases of the literature benchmark (`docs/LITERATURE_BENCHMARK.md`).
They come from S. Roelens, A. Vacca et al., *Chem. Eur. J.* 2009:
* R09a: doi:10.1002/chem.200802298;
* R09b: doi:10.1002/chem.200900342.

The data are **measured** shifts printed in the SI tables; the reference is the **published**
HypNMR constants. The same pre-registered criteria (levels 1–3) are applied with unit weights.

| Configuration | Reproduce | No reproduce |
|---|---|---|
| Powell (historical) | 8 | 1 (r09a-qx-dil) |
| TRF (new default) | 8 | 1 (r09a-qx-dil) |
| TRF + guided multi-start (5) | 8 | 1 (r09a-qx-dil) |

* r09a-qx-dil is the documented case whose published RMS cannot be reached from the printed
  data (§6.2 of the benchmark). It is not an optimizer effect.
* TRF vs Powell: max |Δlog β| = 1.1e-3, below the printed precision.
* Multi-start vs TRF: ≤ 3e-5; it finds the same minimum.
* r09b-d-qx is not supported: its limiting shifts are fixed.

## 5. Integrity review

* **Projects**:
  * NMR saves and loads `optimization_strategy` / `strategy_options`;
  * old projects load with Local and their own optimizer (Powell when the key is absent);
  * Reset restores the new-project defaults in Spectroscopy and NMR.
* **Exports**:
  * `Optimization_validation` now carries the NMR strategy (same sheet as Spectroscopy);
  * export with lazy figures was verified (`tests/test_lazy_plotting.py`);
  * bootstrap `Replicates` gains refit settings and acceptance checks.
* **Cancel**: NMR strategies check cancellation in every objective evaluation and local
  run (test added).
* **Diagnostics**: Jacobian source reported for TRF/NMR, potentiometry and kinetics; batched
  NR statistics in `NewtonRaphson.batch_stats`.
* **Fixed parameters and bounds**: respected by every strategy and refit (tests in each phase).
* **Dependencies**: no new production dependency; JAX stays isolated, and Rust is not used.
* **Local paths**: none in code.
* **Whitespace**: `git diff --check` is clean in code. Remaining hits are in captured logs and
  a recorded patch, where the bytes are the evidence.
* **Orphan processes**: none started by this phase; the bootstrap process pool is unchanged.

## 6. Tests

See §8 for the final run. Each phase ran its focused tests and regressions; all passed:
* Phase 1: 8 + 192;
* Phase 2: 14 + 141;
* Phase 3: 141;
* Phase 4: 211;
* Phase 5: 83 + 20;
* Phase 6: 14 + 239.

Golden references were not modified. Total local test and benchmark time is in
`validation/results/pre_merge/test_time_ledger.csv` (budget 45 min).

## 7. Limitations (documented, not blockers)

* NMR with fewer than 20 points uses the per-point NR. Batching would be 1.7× faster on a
  15-point case, but the threshold is kept until a small equivalence check at 10–20 points
  with large constants exists.
* IRLS NMR uncertainty and bootstrap stay unavailable, with an explanation.
* Kinetics with one rate constant, NNLS amplitudes or temperature models keeps finite
  differences.
* Kinetics bootstraps run sequentially (the refit is not picklable).
* Auto search is experimental.
* Known xfails are unchanged, notably the bounded-Powell false minimum from the unprocessed-data
  audit.

## 8. Final test run and CI

Local, Python 3.14.10, NumPy 2.4.2, SciPy 1.17.1, Qt offscreen.

* **Ordinary suite** (`pytest`; excludes `slow` and `scientific_acceptance`), run once:
  1248 passed, 3 skipped, 21 xfailed, **1 failed**, in 240 s.
  * The failure was `test_gui_strategy_controls_and_legacy_optimizer_compatibility`. It
    asserted the *previous* contract: "NMR shows no strategy row and rejects non-local
    strategies".
  * This phase deliberately changes that contract (Phase 6 of the brief), so the assertion was
    updated to the new contract: row visible, Local and TRF by default. This is a GUI contract,
    not a scientific tolerance.
  * Rerun of that file and the NMR strategy tests: 34 passed.
* **Scientific acceptance** (`-m scientific_acceptance`): 4 passed.
* `-m slow` and the coverage campaigns were not run: they are out of the brief's scope, and
  their earlier validations stand.
* Cumulative local test and benchmark time for this phase: **11.8 min** of the 45 min
  budget (`validation/results/pre_merge/test_time_ledger.csv`).

CI on the final SHA is checked after the push; the outcome is in the final report.
