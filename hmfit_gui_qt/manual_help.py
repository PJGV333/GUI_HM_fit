# SPDX-License-Identifier: GPL-3.0-or-later
"""Opens the local manual (HTML or PDF) in the reader's own programs.

The manual is optional: a copy of HM Fit without it starts and calculates as usual, and the Help
menu says that the manual is missing. Nothing here uses the network.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QStandardPaths, QUrl
from PySide6.QtGui import QDesktopServices

from hmfit_gui_qt.version import VERSION

PAGES = {
    "manual": "index.html",
    "quick_start": "quick-start.html",
    "tutorials": "tutorials/index.html",
    "reference": "09-numerics.html",
    "troubleshooting": "13-troubleshooting.html",
    # F1: the chapter of the module on screen
    "spectroscopy": "05-spectroscopy.html",
    "nmr": "06-nmr.html",
    "acid_base": "07-acid-base.html",
    "kinetics": "08-kinetics.html",
}
PDF_NAME = "HMFit_Manual.pdf"


def manual_dir() -> Path | None:
    """Folder with index.html, or None. Order: HMFIT_MANUAL_DIR, the packaged copy, the source tree."""
    candidates = [os.getenv("HMFIT_MANUAL_DIR") or ""]
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        candidates.append(str(Path(bundle) / "hmfit_manual"))
    candidates.append(str(Path(__file__).resolve().parents[1] / "docs" / "manual" / "_build" / "html"))
    for c in candidates:
        if c and (Path(c) / "index.html").is_file():
            return Path(c)
    return None


def _temporary_bundle() -> bool:
    """The one-file programs and the AppImage remove their files when HM Fit closes."""
    bundle = getattr(sys, "_MEIPASS", None)
    if not bundle:
        return False
    return bool(os.getenv("APPIMAGE")) or Path(bundle).resolve().parent != Path(sys.executable).resolve().parent


def _stable_copy(source: Path) -> Path:
    """A copy in the user's cache, so an open page keeps working after HM Fit closes."""
    root = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.CacheLocation)
    if not root:
        return source
    stamp = f"{VERSION}-{int((source / 'index.html').stat().st_size)}"
    target = Path(root) / f"manual-{stamp}"
    if (target / "index.html").is_file():
        return target
    work = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="manual-", dir=target.parent))
        shutil.copytree(source, work, dirs_exist_ok=True)
        work.rename(target)
        return target
    except OSError:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)
        return target if (target / "index.html").is_file() else source


def _open(path: Path) -> bool:
    url = QUrl.fromLocalFile(str(path))
    if getattr(sys, "frozen", False) and sys.platform.startswith("linux") and not os.getenv("FLATPAK_ID"):
        # the packaged program puts its own libraries first; the browser must not load them
        env = dict(os.environ)
        for name in ("LD_LIBRARY_PATH", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH"):
            original = env.pop(f"{name}_ORIG", None)
            env.pop(name, None)
            if original:
                env[name] = original
        try:
            subprocess.Popen(["xdg-open", url.toString()], env=env, start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except OSError:
            pass
    return bool(QDesktopServices.openUrl(url))


def open_manual(topic: str = "manual") -> str:
    """Open a page of the manual. Returns "" or a message for the user."""
    folder = manual_dir()
    if folder is None:
        return ("The manual is not included in this copy of HM Fit.\n\n"
                "From the source code it is built with:\n"
                "python docs/manual/tools/build.py html")
    if _temporary_bundle():
        folder = _stable_copy(folder)
    page = folder / PAGES.get(topic, "index.html")
    if not page.is_file():
        page = folder / "index.html"
    return "" if _open(page) else f"No program could open the manual. It is here:\n{page}"


def open_manual_pdf() -> str:
    folder = manual_dir()
    if folder is None or not (folder / PDF_NAME).is_file():
        return "The PDF manual is not included in this copy of HM Fit."
    if _temporary_bundle():
        folder = _stable_copy(folder)
    return "" if _open(folder / PDF_NAME) else f"No program could open the PDF. It is here:\n{folder / PDF_NAME}"
