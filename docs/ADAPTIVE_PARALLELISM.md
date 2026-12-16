# Adaptive computing for independent replicates

Code: `hmfit_core/compute/resources.py` (detection, policy) and
`hmfit_core/compute/replicates.py` (runner). It is used by the full-refit bootstrap in
`hmfit_core/utils/errors.py::bootstrap_full_refit`, and through it by Spectroscopy, NMR,
acid-base and Kinetics. The GUI controls are in `hmfit_gui_qt/widgets/error_analysis_widget.py`
and `hmfit_gui_qt/workers/errors_worker.py`. Tests: `tests/test_bootstrap_strategies.py`.

Parallelism changes how fast the replicates are computed, never what is computed. The model,
the estimator, the tolerances, the number of replicates and the random numbers are the same
in every execution mode.

## 1. Resource detection (portable, never fails)

| Quantity | Source |
|---|---|
| Logical CPUs | `os.cpu_count()` |
| CPUs this process may use | `os.sched_getaffinity` (Linux), else all; capped by a cgroup v2/v1 CPU quota (containers, Flatpak) |
| Physical cores | Linux: distinct `(package, core_id)` of the allowed CPUs in sysfs. Windows: `GetLogicalProcessorInformationEx`. macOS: `sysctl hw.physicalcpu`. Unknown: half the CPUs when there are ≥ 4 (marked `estimated`) |
| Memory | `/proc/meminfo` (available), Windows `GlobalMemoryStatusEx`, macOS `hw.memsize` |
| BLAS | `numpy.show_config`; `threadpoolctl` when installed (optional, not a dependency) |

## 2. Policies

* **Auto** (default):
  1. Time the first replicates in this process (the pilot, §3).
  2. Use worker processes only if all of these hold:
     * the remaining work is estimated at more than 4 s sequentially;
     * a pool is estimated to finish sooner, including about 0.6 s of start-up per worker;
     * the task can be sent to processes (picklable).
  3. Workers = physical cores − 1, keeping one core for the GUI and the system; at least 1,
     at most the number of remaining replicates, and capped so that 300 MB per worker fits
     in half the available memory.
* **Sequential:** always in this process.
* **Manual workers:** the number chosen, capped by the CPUs this process may use.

Auto's choice by machine. The mapping is tested, and Auto was checked under CPU affinity on
the development machine:

| Physical cores | Workers (Auto) | Brief's guide |
|---|---|---|
| 1 | 1 | — |
| 2 | 1 | 1–2 |
| 4 | 3 | 2–3 |
| 6 | 5 | — |
| 8 | 7 | 6–7 |
| 16 | 15 | 12–15 |

Physical cores, not logical CPUs: SMT siblings add little to NumPy/SciPy-bound work and
compete for the same caches.

Fixed cases that always run sequentially:
* `fail_policy='stop'`, which needs ordered evaluation;
* `gc_collect`;
* tasks that cannot be pickled. Kinetics and NMR refits are GUI closures, so they run
  sequentially and are reported as such.

## 3. Pilot, time estimate and the long-run decision

* **Pilot.**
  * The first 5–10 replicates run in this process. The pilot stops at 10, or at 5 once it
    has taken ≥ 5 s.
  * They are part of the result, not a throw-away pilot.
* **Estimate.**
  * Remaining time is estimated from the 90th percentile of the pilot timings, because
    costs vary between replicates.
  * It uses the planned workers and a parallel efficiency of 0.75 per extra worker.
  * During the run the estimate is refined from the observed rate.
* **Thresholds on the estimated remaining time:**
  * **< 5 min:** continue silently.
  * **5–10 min:** continue, and show "Estimated remaining time about m:ss; continuing."
  * **> 10 min:** ask before going on, with four choices:
    * **Continue**;
    * **Reduce replicates**: proposes the number that fits in about 5 min. It keeps the
      first *n* replicates, which is exactly the run that *n* replicates would have given
      (§4), and it records `n_requested_initially`;
    * **Change strategy**: stops without a result, so that results of different strategies
      are never mixed;
    * **Cancel**.

  The question is asked from the worker thread through a Qt signal and a
  `threading.Event`. The GUI thread stays responsive, and Cancel also answers a pending
  question.

## 4. Reproducibility

* Replicate *b* uses `SeedSequence(seed, spawn_key=(b, stream))` (`docs/BOOTSTRAP_STRATEGIES.md` §3).
* Results are collected by index and returned in index order.
* The same seed gives identical samples with 1, 2, 4 or 15 workers. Measured with Powell at
  B = 200 (`samples_identical_to_first_run: true`) and tested with acid-base and Spectroscopy.

## 5. Execution details

* **Start method:** `spawn` on every platform. This is safe with Qt, BLAS and threads, and
  it is the same on Linux, Windows and macOS.
  * `multiprocessing.freeze_support()` is called in both GUI entry points
    (`hmfit_pyside6_entry.py`, `hmfit_gui_qt/__main__.py`) for PyInstaller builds.
  * Both entry points are guarded by `if __name__ == "__main__"`.
  * AppImage and Flatpak run the bundled interpreter (`sys.executable`); Flatpak CPU quotas
    are read from cgroups.
* **Task transfer and blocks.**
  * The task (data, model, refit settings) is pickled once and sent to each worker through
    the pool initializer.
  * Only lists of replicate indices travel. Blocks hold about 1 s of work, with at least 4
    blocks per worker for balance and at most 50 replicates.
  * At most 2 blocks per worker are queued, so a cancel discards little work.
* **BLAS threads.**
  * `OPENBLAS/OMP/MKL/VECLIB/NUMEXPR/BLIS_NUM_THREADS = 1` are set only while the pool
    starts, so that children inherit them. They are restored immediately: the parent's BLAS
    is untouched and no global setting changes permanently.
  * `threadpoolctl.threadpool_limits(1)` is applied in each worker when the package is
    available.
  * There is no nested parallelism: refits inside a worker do not start pools.
* **Cancel.**
  * The flag is checked between replicates in this process, and between waits (0.2 s) in
    pool mode.
  * A shared `Event` stops running blocks at their next replicate. Queued blocks are
    cancelled.
  * The pool is shut down with `cancel_futures=True` and joined, leaving no orphan
    processes. Measured: a 200-replicate Robust run on 2 workers was cancelled after the
    pilot and returned well within the 30 s test limit.
* **Progress.** Compact: `completed/total replicates · workers · elapsed · ~remaining · failed`,
  throttled to 10 updates/s, plus the progress bar with the ok/fail counts and the Cancel button.

## 6. Measured scaling

Ryzen 9 7950X (16 cores / 32 threads), Linux, single-thread BLAS. Spectroscopy full refit,
Powell, B = 200. Data: `validation/results/numerical_performance/bootstrap_scaling_powell_B200.json`.

| Workers | Wall time | Speed-up | Pool start-up (to first result) |
|---|---|---|---|
| 1 (sequential) | 78.2 s | 1.00 | — |
| 2 | 41.3 s | 1.89 | 1.27 s |
| 4 | 23.7 s | 3.30 | 1.29 s |
| Auto (15) | 11.4 s | 6.84 | 2.12 s |

* Every run includes its 10-replicate sequential pilot (about 3.4 s), so speed-up beyond 4
  workers is limited by that serial part.
* The parallel part alone scaled about 10× on 15 workers.
* Short runs stay sequential, as Auto intends. For example, Standard TRF with B = 200 is
  1.1 s in total, and a pool would cost more than it saves.

## 7. Limits

* Kinetics, NMR and other GUI-closure refits run sequentially. They would first have to be
  moved to picklable core objects, as was done for Spectroscopy (`SpectroscopyRefit`) and
  acid-base.
* Not measured on Windows, macOS or in a PyInstaller, AppImage or Flatpak build. The code
  paths are the standard library's; a packaged-build check is pending (see the final report).
* The equilibrium-solution cache (bitwise-identical reuse of NR solutions) lives in the
  parent. Workers do not share it. Results are identical because the cache only reuses
  exact solutions.
