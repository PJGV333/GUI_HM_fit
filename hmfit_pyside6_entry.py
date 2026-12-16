# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from hmfit_gui_qt.__main__ import main as gui_main

# Force PyInstaller to include Qt and GUI modules.
import hmfit_gui_qt.main  # noqa: F401


if __name__ == "__main__":
    # worker processes (bootstrap, multi-start) in frozen builds (PyInstaller); no-op otherwise
    import multiprocessing

    multiprocessing.freeze_support()
    raise SystemExit(gui_main())
