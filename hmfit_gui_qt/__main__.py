# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import faulthandler
import os

_CRASH_LOG_FH = None


def _enable_crash_log() -> None:
    global _CRASH_LOG_FH
    if _CRASH_LOG_FH is not None:
        return

    crash_path = os.path.join(os.getcwd(), "hmfit_crash.log")
    try:
        _CRASH_LOG_FH = open(crash_path, "w", encoding="utf-8", buffering=1)
    except Exception:
        _CRASH_LOG_FH = None
        return

    os.environ.setdefault("PYTHONFAULTHANDLER", "1")
    try:
        faulthandler.enable(_CRASH_LOG_FH, all_threads=True)
    except Exception:
        pass


def main() -> int:
    import sys

    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        # check of a packaged copy, see self_test.py
        import matplotlib

        matplotlib.use("QtAgg")
        from .self_test import run

        return run(sys.argv[2])
    _enable_crash_log()
    from .main import main as _main

    return _main()


if __name__ == "__main__":
    # worker processes (bootstrap, multi-start) in frozen builds (PyInstaller); no-op otherwise
    import multiprocessing

    multiprocessing.freeze_support()
    raise SystemExit(main())
