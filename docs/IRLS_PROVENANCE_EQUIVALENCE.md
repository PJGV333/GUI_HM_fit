# IRLS campaign: equivalence procedure between provenances (prepared, not run)

**Status:** prepared on 2026-12-02 and fixed **before** running it. Not run.

**Not authorized by this document:**
- combining rows from different provenances;
- resuming the campaign;
- changing the preregistration.

Each of those needs explicit authorization from the author.

**Status of the original campaign:** suspended with 250 completed realizations at `d43fc7b`. Its files (`validation/results/irls_campaign/raw/`) and its frozen worktree must not be modified. No estimates, intervals or coverage from it have been consulted.

## 1. Question

Does a later commit, which includes the Newton–Raphson fast path and every other production change after `d43fc7b`, produce exactly the same scientific rows as `d43fc7b` for the same realizations?

The comparison is **binary**. If any planned realization differs or is missing, combination is rejected.

## 2. Production changes since `d43fc7b` to be covered

The comparator records `git diff --stat d43fc7b..<new>` over `hmfit_core`, `hmfit` and the campaign scripts. Changes identified when this procedure was prepared:

| Change | Expected effect on the rows |
|---|---|
| SE correction for `Step by step` / `Non-cooperative` (`3d7d324`) | None: the campaign uses `Free` (settings Jacobian = `None`, unchanged path) |
| NMR local-optimality diagnostic (`0eb4d7c`) | None expected: it runs after the evaluation counters are accumulated, restores weights and objective state, never changes constants or SE, and full-refit replicas skip it. Its only output, the `local_optimality` key, is not among the campaign's recorded fields |
| Newton–Raphson fast path and bootstrap cache (`4e88010` and the safety review) | None: binary identity on everything tested |
| `nmr_irls_full_refit.py`: `local_optimality_check=False` in replicas | None: avoids the diagnostic in replicas |

**These expectations are hypotheses that the procedure tests.** None of them is admitted in advance as a justification for a difference. Any difference rejects.

## 3. Fixed plan

- **Realizations:** 0–4 of each of the six cells, 30 in total (`validation/irls_provenance_equivalence.py`, `PLAN`). Chosen without looking at their results: they are the first ones in the interleaved order, and all of them are complete in the original.
- **Same design, B=199 and the same seeds.** They are part of the cell contracts and of `irls_refit_campaign.py`, which is unchanged since `d43fc7b`. The comparator requires identical campaign contracts and cell contracts in both manifests.
- **Compared fields:** the whole row at every depth, including:
  - `data_sha256` and `truth`;
  - per method: constants, SE, intervals, bootstrap samples, failure counts and reasons, cycles, stop reasons, weights, `nfev`, the local check, `dof` and `t_quantile`;
  - `threads`.
- **Excluded fields:** only the `seconds` key (wall-clock time) at any depth. Provenance lives in the manifests, which are kept separate and checked for consistency.
- **Comparison:** arrays and lists element by element; floats by IEEE-754 bit pattern (JSON writes floats with exact round-trip `repr`); booleans and integers by type and value.
- **Verdict:**
  - `equivalent` only if all 30 are identical and the manifests are consistent;
  - otherwise `reject`. The report lists the paths of differing fields, never their values.

**Approximate cost:** 30 realizations ≈ 4.6 CPU-h with the original code, ≈ 1.8–2 CPU-h with the optimized code. With 4 processes at low priority: ~30–45 min.

## 4. Commands (to run later, with authorization)

```
INT=<integrated commit, see docs/CONSOLIDATION_RESUME.md>
ROOT=/home/unison-pjgv/Documentos/GitHub
E=$ROOT/GUI_HM_fit/validation/results/irls_campaign_equivalence   # NEW directory, its own manifest

# 1) separate frozen worktree (does not touch hmfit-irls-campaign at d43fc7b)
git -C $ROOT/GUI_HM_fit worktree add $ROOT/hmfit-irls-equivalence $INT
cd $ROOT/hmfit-irls-equivalence && git rev-parse HEAD && git status --short   # must be empty

# 2) recompute the 30 planned realizations (reps 0-4 of every cell) with the same contract
mkdir -p $E
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 \
  $ROOT/GUI_HM_fit/.venv/bin/python -m validation.irls_refit_campaign run $E/raw --n-rep 5 --workers 4 \
  >> $E/run.log 2>&1

# 3) compare (paths only; does not print results)
cd $ROOT/GUI_HM_fit
.venv/bin/python -m validation.irls_provenance_equivalence compare \
  validation/results/irls_campaign/raw $E/raw --json $E/equivalence_report.json
```

Step 3 exits with 0 only if the verdict is `equivalent`. The comparator was checked against the original directory compared with itself (30/30 identical, verdict only), and with synthetic tests in `tests/test_irls_provenance_equivalence.py`:
- one ulp in a bootstrap sample, `True`→`1`, a missing field, a missing realization or mixed provenance all reject;
- timing differences pass.

## 5. Afterwards (each step needs the author's authorization)

- **If `reject`:**
  - do not combine;
  - analyse the differing paths and classify the cause;
  - the remaining options are to run the whole campaign with the new code in a new directory (keeping the 250 as a non-confirmatory record), or to continue with `d43fc7b`.
- **If `equivalent`:**
  - propose amendment 2 of the preregistration, admitting rows from both provenances with traceability per realization (separate manifests, each row read from its own directory);
  - add to `irls_refit_campaign.py` an option that skips the realizations already completed in the original directory, after verifying its manifest. This is needed because the new directory would otherwise recompute realizations 0..N−1;
  - add a summary that reads both directories and reports the provenance of each row.

None of this is implemented or run.
