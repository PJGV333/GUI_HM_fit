"""Windows a test leaves behind are destroyed by Qt right after the test.

Many GUI tests build a tab or a window and drop it. Left alone, such a widget tree is later
destroyed by Python's cyclic garbage collector, at whatever moment it runs (often inside an
unrelated test), and with PySide6 6.10 on Python 3.14 that path can end in a segmentation fault
(~QWidget on a stale wrapper). Destroying the windows from Qt (``shiboken6.delete``) as soon as
the test ends takes that path away; the wrappers left in Python are then invalid and harmless.

Only parentless top-level widgets created during the test are destroyed: widgets of module or
session fixtures exist before the test starts and are kept.

The windows are listed with the cyclic garbage collector paused. ``topLevelWidgets()`` copies Qt's
list of raw widget pointers and then allocates one Python wrapper per pointer; a collection
triggered by one of those allocations can free a dropped window held only by cyclic garbage (for
example through a ``pytest.raises`` traceback) and, with it, the popups it owns that are still in
the copied list, so the next wrapper is built on freed memory (segmentation fault). With the
collector paused such a window survives the listing and is destroyed by Qt like any other.

The processors keep the progress callback of the last fit in module globals. A GUI test registers
its FitWorker there; once that worker is destroyed, a later test that calls the processor directly
would reach the dead worker. The callbacks a test registered are cleared after it.
"""
from __future__ import annotations

import gc
import sys
from contextlib import contextmanager

import pytest


@contextmanager
def _collector_paused():
    """Pause the cyclic garbage collector for the enclosed block only."""
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def _windows() -> dict[int, object]:
    if "PySide6.QtWidgets" not in sys.modules:
        return {}
    from PySide6.QtWidgets import QApplication, QWidget

    app = QApplication.instance()
    if app is None:
        return {}
    import shiboken6

    out = {}
    with _collector_paused():
        for w in app.topLevelWidgets():
            if isinstance(w, QWidget) and shiboken6.isValid(w) and w.parentWidget() is None:
                out[shiboken6.getCppPointer(w)[0]] = w
    return out


_PROCESSORS = ("hmfit_core.processors.nmr_processor", "hmfit_core.processors.spectroscopy_processor")


def _clear_progress_callbacks() -> None:
    for name in _PROCESSORS:
        module = sys.modules.get(name)
        if module is not None and hasattr(module, "set_progress_callback"):
            module.set_progress_callback(None)


@pytest.fixture(autouse=True)
def _destroy_windows_left_by_the_test():
    before = set(_windows())
    yield
    _clear_progress_callbacks()
    if "PySide6.QtWidgets" not in sys.modules:
        return
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent

    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    for address, w in _windows().items():
        if address not in before and shiboken6.isValid(w) and w.parentWidget() is None:
            w.hide()
            shiboken6.delete(w)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture(autouse=True, scope="session")
def _isolated_qsettings(tmp_path_factory):
    """Layout preferences (QSettings) written by GUI tests go to a temporary folder, never
    to the user's configuration."""
    try:
        from PySide6.QtCore import QSettings
    except Exception:  # Qt not installed: nothing to isolate
        yield
        return
    folder = str(tmp_path_factory.mktemp("qsettings"))
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    for scope in (QSettings.Scope.UserScope, QSettings.Scope.SystemScope):
        QSettings.setPath(QSettings.Format.IniFormat, scope, folder)
    yield
