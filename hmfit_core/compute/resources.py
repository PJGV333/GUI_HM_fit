# SPDX-License-Identifier: GPL-3.0-or-later
"""Portable detection of the computing resources and the worker policy (docs/ADAPTIVE_PARALLELISM.md).

Nothing here changes the chemistry, the precision, the convergence criteria or the number of
replicates: only how many processes run them. Detection never fails: an unknown quantity is
reported as such and a conservative value is used.
"""
from __future__ import annotations

import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field

POLICIES = ("auto", "sequential", "manual")

#: below this estimated sequential time a process pool is not worth starting (pool start-up
#: imports NumPy/SciPy/HM Fit in every worker: about 0.3-1 s each)
MIN_PARALLEL_SECONDS = 4.0
#: per-worker memory reserve (interpreter, NumPy/SciPy, data copies), MB
WORKER_MEMORY_MB = 300.0
#: speed-up assumed per extra worker before measurements exist (no perfect scaling)
PARALLEL_EFFICIENCY = 0.75


@dataclass
class Hardware:
    logical_cpus: int
    available_cpus: int                 # affinity / cgroup limits applied
    physical_cores: int
    physical_cores_source: str          # "sysfs", "sysctl", "windows", "estimated"
    memory_available_mb: float | None
    memory_total_mb: float | None
    blas: dict = field(default_factory=dict)
    platform: str = ""
    cpu_quota: float | None = None

    def as_dict(self):
        return asdict(self)


@dataclass
class ExecutionPlan:
    policy: str
    workers: int                        # 1 = in-process, sequential
    reason: str
    blas_threads_per_worker: int = 1
    chunk_size: int = 1
    hardware: dict = field(default_factory=dict)

    def as_dict(self):
        return asdict(self)


def _linux_physical_cores(allowed):
    seen = set()
    base = "/sys/devices/system/cpu"
    try:
        for cpu in allowed:
            topo = os.path.join(base, f"cpu{cpu}", "topology")
            with open(os.path.join(topo, "core_id")) as fh:
                core = fh.read().strip()
            try:
                with open(os.path.join(topo, "physical_package_id")) as fh:
                    pkg = fh.read().strip()
            except OSError:
                pkg = "0"
            seen.add((pkg, core))
    except (OSError, ValueError):
        return None
    return len(seen) or None


def _cgroup_quota():
    """CPUs allowed by a cgroup v2/v1 quota (containers), or None."""
    try:
        with open("/sys/fs/cgroup/cpu.max") as fh:
            quota, period = fh.read().split()[:2]
        if quota != "max":
            return float(quota) / float(period)
    except (OSError, ValueError):
        pass
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as fh:
            quota = float(fh.read())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as fh:
            period = float(fh.read())
        if quota > 0 and period > 0:
            return quota / period
    except (OSError, ValueError):
        pass
    return None


def _memory_mb():
    """(available, total) in MB; None when unknown."""
    if sys.platform.startswith("linux"):
        try:
            info = {}
            with open("/proc/meminfo") as fh:
                for line in fh:
                    key, val = line.split(":", 1)
                    info[key] = float(val.split()[0]) / 1024.0
            return info.get("MemAvailable"), info.get("MemTotal")
        except (OSError, ValueError):
            return None, None
    if sys.platform == "win32":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return st.ullAvailPhys / 2 ** 20, st.ullTotalPhys / 2 ** 20
        except Exception:
            return None, None
    if sys.platform == "darwin":
        try:
            total = float(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True,
                                         timeout=2).stdout) / 2 ** 20
            return None, total
        except Exception:
            return None, None
    return None, None


def _windows_physical_cores():
    try:
        import ctypes
        from ctypes import wintypes

        RelationProcessorCore = 0
        length = wintypes.DWORD(0)
        k32 = ctypes.windll.kernel32
        k32.GetLogicalProcessorInformationEx(RelationProcessorCore, None, ctypes.byref(length))
        buf = (ctypes.c_byte * length.value)()
        if not k32.GetLogicalProcessorInformationEx(RelationProcessorCore, buf, ctypes.byref(length)):
            return None
        count, offset = 0, 0
        while offset < length.value:
            size = ctypes.cast(ctypes.byref(buf, offset + 4), ctypes.POINTER(wintypes.DWORD)).contents.value
            count += 1
            offset += size
        return count or None
    except Exception:
        return None


def blas_info():
    """BLAS backend as NumPy reports it (and threadpoolctl when installed)."""
    out = {}
    try:
        import numpy as np

        cfg = np.show_config(mode="dicts") or {}
        bl = cfg.get("Build Dependencies", {}).get("blas", {})
        out = {"name": bl.get("name"), "version": bl.get("version")}
    except Exception:
        pass
    try:
        from threadpoolctl import threadpool_info  # optional

        out["threadpools"] = [{k: d.get(k) for k in ("internal_api", "num_threads", "version")}
                              for d in threadpool_info()]
    except Exception:
        pass
    return out


_HARDWARE = None


def detect_hardware(refresh=False) -> Hardware:
    """Logical CPUs, CPUs this process may use, physical cores, memory and BLAS."""
    global _HARDWARE
    if _HARDWARE is not None and not refresh:
        return _HARDWARE
    logical = os.cpu_count() or 1
    try:
        allowed = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        allowed = list(range(logical))
    available = len(allowed) or logical
    quota = _cgroup_quota()
    if quota is not None:
        available = max(1, min(available, int(quota)))
    physical, source = None, "estimated"
    if sys.platform.startswith("linux"):
        physical, source = _linux_physical_cores(allowed), "sysfs"
    elif sys.platform == "darwin":
        try:
            physical = int(subprocess.run(["sysctl", "-n", "hw.physicalcpu"], capture_output=True, text=True,
                                          timeout=2).stdout)
            source = "sysctl"
        except Exception:
            physical = None
    elif sys.platform == "win32":
        physical, source = _windows_physical_cores(), "windows"
    if not physical:
        # unknown topology: assume two hardware threads per core on machines with >= 4 threads
        physical, source = (max(1, available // 2) if available >= 4 else available), "estimated"
    physical = max(1, min(int(physical), available))
    avail_mb, total_mb = _memory_mb()
    _HARDWARE = Hardware(logical_cpus=int(logical), available_cpus=int(available), physical_cores=int(physical),
                         physical_cores_source=source, memory_available_mb=avail_mb, memory_total_mb=total_mb,
                         blas=blas_info(), platform=f"{platform.system()} {platform.machine()}", cpu_quota=quota)
    return _HARDWARE


def recommended_workers(hw: Hardware | None = None) -> int:
    """Workers for a long, CPU-bound job: one per physical core, one core left for the GUI
    and the system (2 cores -> 1, 4 -> 3, 6 -> 5, 8 -> 7, 16 -> 15), capped by memory."""
    hw = hw or detect_hardware()
    n = max(1, hw.physical_cores - 1)
    if hw.memory_available_mb:
        n = max(1, min(n, int(hw.memory_available_mb * 0.5 // WORKER_MEMORY_MB)))
    return n


def plan_execution(n_tasks, seconds_per_task=None, *, policy="auto", manual_workers=None,
                   startup_seconds_per_worker=0.6, hw: Hardware | None = None) -> ExecutionPlan:
    """How to run ``n_tasks`` independent tasks.

    sequential: always in this process. manual: ``manual_workers`` processes (capped by the
    CPUs this process may use). auto: in this process unless the estimated sequential time
    exceeds :data:`MIN_PARALLEL_SECONDS` and a pool is estimated to finish sooner after its
    start-up cost; then :func:`recommended_workers`, capped by the number of tasks.
    """
    policy = str(policy or "auto").lower()
    if policy not in POLICIES:
        raise ValueError(f"unknown execution policy {policy!r}; expected one of {', '.join(POLICIES)}")
    hw = hw or detect_hardware()
    n_tasks = max(int(n_tasks), 0)
    if policy == "sequential" or n_tasks <= 1:
        return ExecutionPlan(policy, 1, "sequential requested" if policy == "sequential" else "a single task",
                             hardware=hw.as_dict())
    if policy == "manual":
        w = max(1, min(int(manual_workers or 1), hw.available_cpus, n_tasks))
        return ExecutionPlan(policy, w, f"{w} workers requested", chunk_size=_chunk(seconds_per_task, n_tasks, w),
                             hardware=hw.as_dict())
    if seconds_per_task is None:
        return ExecutionPlan(policy, 1, "no timing yet", hardware=hw.as_dict())
    serial = float(seconds_per_task) * n_tasks
    w = min(recommended_workers(hw), n_tasks)
    if w <= 1:
        return ExecutionPlan(policy, 1, "one usable core", hardware=hw.as_dict())
    if serial < MIN_PARALLEL_SECONDS:
        return ExecutionPlan(policy, 1, f"estimated {serial:.1f} s sequentially: faster without a process pool",
                             hardware=hw.as_dict())
    parallel = startup_seconds_per_worker * min(w, 4) + serial / (1 + (w - 1) * PARALLEL_EFFICIENCY)
    if parallel >= serial:
        return ExecutionPlan(policy, 1, "a process pool would not finish sooner", hardware=hw.as_dict())
    return ExecutionPlan(policy, w, f"{w} workers on {hw.physical_cores} physical cores "
                                    f"(estimated {serial:.0f} s sequentially)",
                         chunk_size=_chunk(seconds_per_task, n_tasks, w), hardware=hw.as_dict())


def _chunk(seconds_per_task, n_tasks, workers):
    """Tasks per submitted block: about 1 s of work, at least 4 blocks per worker."""
    if not seconds_per_task or seconds_per_task <= 0:
        return 1
    by_time = max(1, int(round(1.0 / float(seconds_per_task))))
    by_balance = max(1, n_tasks // max(4 * workers, 1))
    return int(max(1, min(by_time, by_balance, 50)))
