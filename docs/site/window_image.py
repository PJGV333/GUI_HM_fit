#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""The picture of the window in the README files and in the public web pages: tutorial 4, real data.

    python docs/site/window_image.py            # writes docs/images/window.png
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs/manual/tools"))
from gui import App, equilibrium  # noqa: E402
from tutorials import H11  # noqa: E402

if __name__ == "__main__":
    a = App((1380, 900))
    t = a.module(1)
    t.load_config(equilibrium("T03_nmr_musketeer_H1.xlsx", ["H", "G"], [[1, 1], [1, 2]], [3.0, 4.0], signals=H11))
    a.run(t)
    a.shot("window", out=ROOT / "docs/images")
