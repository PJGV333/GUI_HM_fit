"""The examples of the manual run as a user runs them and recover the true constants."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_examples_recover_the_constants():
    out = subprocess.run([sys.executable, str(ROOT / "examples" / "run_examples.py")], cwd=ROOT,
                         capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.count(" ok") == 7
