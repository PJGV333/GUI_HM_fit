"""Windows a test leaves behind are destroyed by Qt right after the test.

Many GUI tests build a tab or a window and drop it. Left alone, such a widget tree is later
destroyed by Python's cyclic garbage collector, at whatever moment it runs (often inside an
unrelated test), and with PySide6 6.10 on Python 3.14 that path can end in a segmentation fault
(~QWidget on a stale wrapper). Destroying the windows from Qt (``shiboken6.delete``) as soon as
the test ends takes that path away; the wrappers left in Python are then invalid and harmless.

Only parentless top-level widgets created during the test are destroyed: widgets of module or
session fixtures exist before the test starts and are kept.

The processors keep the progress callback of the last fit in module globals. A GUI test registers
its FitWorker there; once that worker is destroyed, a later test that calls the processor directly
would reach the dead worker. The callbacks a test registered are cleared after it.
"""
from __future__ import annotations

import sys

import pytest


def _windows() -> dict[int, object]:
    if "PySide6.QtWidgets" not in sys.modules:
        return {}
    from PySide6.QtWidgets import QApplication, QWidget

    app = QApplication.instance()
    if app is None:
        return {}
    import shiboken6

    out = {}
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
