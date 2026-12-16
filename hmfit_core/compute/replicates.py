# SPDX-License-Identifier: GPL-3.0-or-later
"""Run independent replicates (bootstrap refits) in this process or in a process pool.

docs/ADAPTIVE_PARALLELISM.md. Properties:

* replicate ``i`` draws its random numbers from ``SeedSequence(entropy, spawn_key=(i, stream))``:
  the same seed gives the same replicates whatever the number of workers, the block size,
  the completion order or sequential / parallel execution; results are returned in index
  order;
* the first replicates (5-10, :data:`PILOT_RANGE`) run in this process as a pilot; they are
  part of the result. Their timing chooses the execution plan and the time estimate, which
  is refined while the run proceeds;
* estimated remaining time below 5 min: continue; 5-10 min: report and continue; above
  10 min: ask ``confirm_cb`` (continue / reduce replicates / change strategy / cancel)
  before running the rest. Reducing keeps the first ``n`` replicates, i.e. exactly the run
  that ``n`` replicates would have given;
* the task is sent once to each worker (initializer) and only index blocks travel; every
  worker uses one BLAS thread (environment set for the pool's lifetime, then restored;
  threadpoolctl when installed); no nested pools;
* cancellation stops queued blocks at once and running blocks at their next replicate.
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import pickle
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager

import numpy as np

from .resources import PARALLEL_EFFICIENCY, plan_execution

PILOT_RANGE = (5, 10)
#: a pilot replicate this slow ends the pilot after the minimum count
PILOT_MIN_SECONDS = 1.0
ETA_INFORM_SECONDS = 5 * 60.0
ETA_CONFIRM_SECONDS = 10 * 60.0
BLAS_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")


class RunCancelled(RuntimeError):
    """The run was cancelled (by the user, or to change strategy)."""

    def __init__(self, message="Run cancelled.", reason="cancelled"):
        super().__init__(message)
        self.reason = reason


def replicate_rng(entropy, index, stream=0):
    """Generator of replicate ``index`` (``stream`` separates e.g. data and start draws)."""
    return np.random.default_rng(np.random.SeedSequence(entropy=entropy, spawn_key=(int(index), int(stream))))


def resolve_entropy(seed):
    """Entropy of a run: the seed itself, or fresh OS entropy (recorded) when None."""
    if seed is None:
        return int(np.random.SeedSequence().entropy)
    if isinstance(seed, (int, np.integer)):
        return int(seed)
    raise TypeError("seed must be an integer or None")


@contextmanager
def single_thread_blas_env(threads=1):
    """BLAS thread variables for child processes, restored afterwards (this process's BLAS
    is already initialized and is not affected)."""
    saved = {k: os.environ.get(k) for k in BLAS_ENV}
    try:
        for k in BLAS_ENV:
            os.environ[k] = str(int(threads))
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ----------------------------------------------------------------------------- worker side
_TASK = None
_CANCEL = None


def _init_worker(task_bytes, cancel_event, blas_threads):
    global _TASK, _CANCEL
    try:
        from threadpoolctl import threadpool_limits  # optional

        threadpool_limits(int(blas_threads))
    except Exception:
        pass
    _TASK = pickle.loads(task_bytes)
    _CANCEL = cancel_event


def _run_block(indices):
    out = []
    for i in indices:
        if _CANCEL is not None and _CANCEL.is_set():
            break
        t0 = time.perf_counter()
        rec = _TASK(int(i))
        out.append((int(i), rec, time.perf_counter() - t0))
    return out


# ----------------------------------------------------------------------------- parent side
def _fmt(seconds):
    if seconds is None or not math.isfinite(seconds):
        return "?"
    seconds = int(round(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


class _Progress:
    def __init__(self, cb, total, status_fn):
        self.cb, self.total, self.status_fn = cb, total, status_fn
        self.last = 0.0

    def __call__(self, done, *, workers, elapsed, eta, phase, force=False, note=None):
        if self.cb is None:
            return
        now = time.monotonic()
        if not force and now - self.last < 0.1 and done < self.total:
            return
        self.last = now
        payload = {"current": int(done), "total": int(self.total), "workers": int(workers),
                   "elapsed": float(elapsed), "eta": None if eta is None else float(eta), "phase": phase}
        payload.update(self.status_fn())
        if note:
            payload["note"] = note
        payload["text"] = (f"{done}/{self.total} replicates · {workers} worker{'s' if workers != 1 else ''} · "
                           f"{_fmt(elapsed)} elapsed" + (f" · ~{_fmt(eta)} left" if eta is not None else "")
                           + (f" · {payload['n_fail']} failed" if payload.get("n_fail") else ""))
        self.cb(payload)


def run_replicates(task, n, *, policy="auto", manual_workers=None, progress_cb=None, cancel_cb=None,
                   confirm_cb=None, status_fn=None, force_sequential_reason=None, pilot=PILOT_RANGE):
    """Run ``task(i)`` for i = 0..n-1; returns ``(records, report)`` with records in index order.

    ``status_fn(records_so_far)`` -> dict merged into every progress payload (e.g. failures).
    ``confirm_cb(estimate)`` -> {"action": "continue" | "reduce" | "change_strategy" | "cancel",
    "n": int}; called only when the estimated remaining time exceeds 10 min.
    """
    n = int(n)
    if n <= 0:
        raise ValueError("the number of replicates must be > 0")
    records = {}
    timings = {}
    t_start = time.monotonic()
    report = {"requested": n, "policy": policy, "pilot": 0, "workers": 1, "plan": None, "estimates": [],
              "decision": None, "parallel_startup_seconds": None, "seconds": None}

    def status():
        st = status_fn(records) if status_fn is not None else {}
        return st or {}

    progress = _Progress(progress_cb, n, status)

    def check_cancel():
        if cancel_cb is not None and cancel_cb():
            raise RunCancelled("Bootstrap cancelled.")

    # ---- pilot: the first replicates, in this process
    lo, hi = pilot
    i = 0
    while i < n:
        check_cancel()
        t0 = time.perf_counter()
        records[i] = task(i)
        timings[i] = time.perf_counter() - t0
        i += 1
        progress(i, workers=1, elapsed=time.monotonic() - t_start, eta=None, phase="pilot")
        if i >= hi or (i >= lo and sum(timings.values()) >= PILOT_MIN_SECONDS * lo):
            break
    report["pilot"] = i
    remaining = n - i
    if remaining == 0:
        report["seconds"] = time.monotonic() - t_start
        report["plan"] = {"workers": 1, "reason": "completed in the pilot"}
        progress(n, workers=1, elapsed=report["seconds"], eta=0.0, phase="done", force=True)
        return [records[k] for k in range(n)], report

    per = float(np.median(list(timings.values())))
    spread = float(np.percentile(list(timings.values()), 90)) if len(timings) > 1 else per
    if force_sequential_reason:
        plan = plan_execution(remaining, per, policy="sequential")
        plan.reason = force_sequential_reason
    else:
        plan = plan_execution(remaining, per, policy=policy, manual_workers=manual_workers)
    report["plan"] = plan.as_dict()
    w = plan.workers
    report["workers"] = w
    task_bytes = None
    if w > 1:
        try:
            task_bytes = pickle.dumps(task, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as exc:
            w = 1
            report["plan"]["workers"] = 1
            report["plan"]["reason"] = f"task cannot be sent to worker processes ({type(exc).__name__}); sequential"
            report["workers"] = 1

    def estimate(rem, per_task, workers):
        if workers <= 1:
            return rem * per_task
        return 0.6 * min(workers, 4) + rem * per_task / (1 + (workers - 1) * PARALLEL_EFFICIENCY)

    # pessimistic: the 90th percentile of the pilot timings (costs vary between replicates)
    eta = estimate(remaining, max(per, spread), w)
    report["estimates"].append({"after": i, "remaining_seconds": eta, "workers": w})
    n_target = n
    note = None
    if eta > ETA_CONFIRM_SECONDS and confirm_cb is not None:
        decision = dict(confirm_cb({"remaining_seconds": eta, "completed": i, "total": n, "workers": w,
                                    "seconds_per_replicate": per, "text": f"about {_fmt(eta)} remaining"}) or {})
        action = str(decision.get("action") or "continue")
        report["decision"] = dict(decision, action=action)
        if action == "cancel":
            raise RunCancelled("Bootstrap cancelled before the full run.", reason="cancelled")
        if action == "change_strategy":
            raise RunCancelled("Bootstrap stopped to change strategy; results of different strategies are "
                               "not mixed.", reason="change_strategy")
        if action == "reduce":
            n_target = max(i, min(n, int(decision.get("n") or n)))
            progress.total = n_target
    elif eta > ETA_INFORM_SECONDS:
        note = f"Estimated remaining time about {_fmt(eta)}; continuing."
    progress(i, workers=w, elapsed=time.monotonic() - t_start, eta=eta, phase="running", force=True, note=note)

    if w <= 1:
        t_run = time.monotonic()
        done_run = 0
        while i < n_target:
            check_cancel()
            t0 = time.perf_counter()
            records[i] = task(i)
            timings[i] = time.perf_counter() - t0
            i += 1
            done_run += 1
            rate = (time.monotonic() - t_run) / done_run
            progress(i, workers=1, elapsed=time.monotonic() - t_start, eta=(n_target - i) * rate, phase="running")
    else:
        chunk = max(1, int(plan.chunk_size))
        ctx = mp.get_context("spawn")
        cancel_event = ctx.Event()
        pending_idx = list(range(i, n_target))
        blocks = [pending_idx[k:k + chunk] for k in range(0, len(pending_idx), chunk)]
        t_pool = time.monotonic()
        with single_thread_blas_env(plan.blas_threads_per_worker):
            ex = ProcessPoolExecutor(max_workers=w, mp_context=ctx, initializer=_init_worker,
                                     initargs=(task_bytes, cancel_event, plan.blas_threads_per_worker))
            try:
                futures = set()
                next_block = 0
                done_run = 0
                first_done = None
                while next_block < len(blocks) or futures:
                    while next_block < len(blocks) and len(futures) < 2 * w:
                        futures.add(ex.submit(_run_block, blocks[next_block]))
                        next_block += 1
                    finished, futures = wait(futures, timeout=0.2, return_when=FIRST_COMPLETED)
                    if cancel_cb is not None and cancel_cb():
                        cancel_event.set()
                        for f in futures:
                            f.cancel()
                        raise RunCancelled("Bootstrap cancelled.")
                    for f in finished:
                        for idx, rec, sec in f.result():
                            records[idx] = rec
                            timings[idx] = sec
                            done_run += 1
                    if finished and first_done is None:
                        first_done = time.monotonic()
                        report["parallel_startup_seconds"] = first_done - t_pool
                    elapsed_run = time.monotonic() - t_pool
                    rem = (n_target - i) - done_run
                    eta = (rem * elapsed_run / done_run) if done_run else None
                    progress(i + done_run, workers=w, elapsed=time.monotonic() - t_start, eta=eta, phase="running")
            finally:
                cancel_event.set()
                ex.shutdown(wait=True, cancel_futures=True)
        missing = [k for k in range(n_target) if k not in records]
        if missing:
            raise RuntimeError(f"{len(missing)} replicates were not returned by the worker processes")
    report["seconds"] = time.monotonic() - t_start
    report["completed"] = n_target
    report["seconds_per_replicate_median"] = float(np.median([timings[k] for k in range(n_target)]))
    progress(n_target, workers=w, elapsed=report["seconds"], eta=0.0, phase="done", force=True)
    return [records[k] for k in range(n_target)], report
