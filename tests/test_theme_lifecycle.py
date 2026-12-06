"""Theme connections must not keep closed windows alive.

Investigation of an intermittent segfault while switching theme in the full suite: the
global theme manager held every theme-following widget and plot controller strongly, and the
View › Theme actions held the main window through lambdas, so every window ever opened stayed
alive for the session and kept being redrawn on each theme change. These tests close and reopen
the main window and switch theme, the sequence that crashed.
"""
import gc
import sys
import weakref

import pytest

pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def slot_errors(monkeypatch):
    """Exceptions raised inside Qt slots and timers (PySide reports them via excepthook)."""
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *exc: errors.append(exc[1]))
    return errors


def _pump(qapp, rounds=5):
    for _ in range(rounds):
        qapp.processEvents()


def _window():
    from hmfit_gui_qt.main_window import MainWindow

    original = MainWindow.check_for_updates_on_startup
    MainWindow.check_for_updates_on_startup = lambda self: None
    try:
        win = MainWindow()
    finally:
        MainWindow.check_for_updates_on_startup = original
    win.resize(1366, 768)
    win.show()
    return win


def test_closed_main_window_is_freed_and_no_longer_redrawn(qapp, slot_errors, monkeypatch):
    from hmfit_gui_qt.plots.plot_controller import PlotController
    from hmfit_gui_qt.style.theme import apply_theme

    redraws = []
    original = PlotController._on_theme_changed
    monkeypatch.setattr(PlotController, "_on_theme_changed",
                        lambda self, tokens: (redraws.append(self), original(self, tokens)))
    try:
        refs = []
        for _cycle in range(3):                       # open, close, reopen ...
            win = _window()
            _pump(qapp)
            refs.append(weakref.ref(win))
            win.close()
            _pump(qapp)
            del win
            gc.collect()
            _pump(qapp)
            redraws.clear()
            apply_theme(qapp, "dark")
            apply_theme(qapp, "light")
            assert all(r() is None for r in refs), "a closed main window is still alive"
            assert redraws == [], "plots of a closed window were redrawn on a theme change"
        # the window in use still follows the theme
        live = _window()
        _pump(qapp)
        redraws.clear()
        apply_theme(qapp, "dark")
        assert len(redraws) >= 1
        live.close()
    finally:
        apply_theme(qapp, "light")
    assert slot_errors == []


def test_follow_theme_does_not_keep_its_owner_alive(qapp):
    from PySide6.QtWidgets import QWidget

    from hmfit_gui_qt.style.theme import apply_theme, follow_theme

    calls = []

    class Themed(QWidget):
        def __init__(self):
            super().__init__()
            follow_theme(self, self.on_theme)

        def on_theme(self, _tokens):
            calls.append(self)

    w = Themed()
    apply_theme(qapp, "dark")
    assert calls == [w]                               # a live owner is called
    ref = weakref.ref(w)
    calls.clear()
    del w
    gc.collect()
    assert ref() is None                              # the theme manager did not keep it
    apply_theme(qapp, "light")
    assert calls == []


def test_deferred_layout_work_is_dropped_with_its_panel(qapp, slot_errors):
    """The left-panel fitter scheduled work for a splitter that a closed window had deleted."""
    import shiboken6

    from hmfit_gui_qt.tabs.acid_base_workspace import AcidBaseWorkspace

    w = AcidBaseWorkspace()
    w.resize(1366, 740)
    w.show()
    w.start("titration")              # schedules the fitter (layout requests)
    shiboken6.delete(w)               # destroyed before the event loop runs the timer
    _pump(qapp)
    assert slot_errors == []
