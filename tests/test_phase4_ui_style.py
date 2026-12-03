"""Phase 4.2: shared visual system (tokens, themes, icons, roles)."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_semantic_colours_are_readable_in_both_themes():
    from hmfit_gui_qt.style.tokens import CONTRAST_PAIRS, DARK_TOKENS, LIGHT_TOKENS, contrast_ratio

    for tokens in (LIGHT_TOKENS, DARK_TOKENS):
        d = tokens.as_dict()
        low = [(a, b, round(contrast_ratio(d[a], d[b]), 2)) for a, b in CONTRAST_PAIRS
               if contrast_ratio(d[a], d[b]) < 4.5]
        assert low == [], (tokens.name, low)


def test_finished_is_never_green():
    """A finished fit is neutral: no green that could read as 'scientifically valid'."""
    from PySide6.QtGui import QColor

    from hmfit_gui_qt.style.tokens import DARK_TOKENS, LIGHT_TOKENS

    for tokens in (LIGHT_TOKENS, DARK_TOKENS):
        for name, value in tokens.as_dict().items():
            if name == "name":
                continue
            hue = QColor(value).hsvHue()
            sat = QColor(value).hsvSaturationF()
            assert not (90 <= hue <= 160 and sat > 0.35), (tokens.name, name, value)


def test_theme_switch_palette_icons_and_roles(qapp):
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QPushButton

    from hmfit_gui_qt.style.icons import ICON_NAMES, icon, set_icon
    from hmfit_gui_qt.style.theme import apply_theme, set_role, theme_manager

    seen = []
    theme_manager().changed.connect(lambda t: seen.append(t.name))
    apply_theme(qapp, "dark")
    assert theme_manager().is_dark()
    assert qapp.palette().color(QPalette.ColorRole.Window).lightness() < 80
    button = QPushButton("Process Data")
    set_icon(button, "process")
    set_role(button, "primary")
    assert button.property("hmRole") == "primary" and not button.icon().isNull()
    assert 'hmRole="primary"' in qapp.styleSheet()
    apply_theme(qapp, "light")
    assert qapp.palette().color(QPalette.ColorRole.Window).lightness() > 200
    assert seen[-2:] == ["dark", "light"]
    for name in ICON_NAMES:
        assert not icon(name).isNull(), name


def test_actions_bar_marks_primary_and_running_cancel(qapp):
    from hmfit_gui_qt.widgets.module_panels import ActionsBar

    bar = ActionsBar()
    assert bar.btn_process.property("hmRole") == "primary"
    bar.update_states(running=True)
    # not colour only: role, icon and the "Processing..." text all change
    assert bar.btn_cancel.property("hmRole") == "danger" and bar.btn_cancel.isEnabled()
    assert bar.btn_process.text() == "Processing..."
    bar.update_states(running=False)
    assert bar.btn_cancel.property("hmRole") == "action"


def test_left_panel_fits_content_and_actions_stay_visible(qapp, tmp_path):
    """No horizontal scroll bar at 1366x768 with data loaded; actions pinned outside the scroll."""
    import time

    from tools.ui_audit.phase4_capture import left_panel_metrics, make_inputs

    from hmfit_gui_qt import main_window

    original = main_window.MainWindow.check_for_updates_on_startup
    main_window.MainWindow.check_for_updates_on_startup = lambda self: None
    try:
        win = main_window.MainWindow()
    finally:
        main_window.MainWindow.check_for_updates_on_startup = original
    win.resize(1366, 768)
    win.show()

    def pump(seconds=0.3):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            qapp.processEvents()
            time.sleep(0.01)

    inputs = make_inputs(tmp_path)
    tabs = win.centralWidget()
    for index, key in ((0, "spectro"), (1, "nmr"), (2, "acid"), (3, None)):
        tabs.setCurrentIndex(index)
        tab = tabs.widget(index)
        if key:
            tab.load_config(inputs[key])
        pump()
        metrics = left_panel_metrics(tab)
        assert metrics["hscroll"] is False, (index, metrics)
        assert metrics["panel_width"] <= 0.55 * sum(metrics["splitter_sizes"]) + 1
        assert not tab._left_scroll.isAncestorOf(tab.actions_bar)
        assert tab.actions_bar.isVisible() and tab.btn_process.isVisible()
        # DATA / INPUT folds without disabling or losing anything
        group = tab._data_group
        group._collapse_button.click()
        pump(0.05)
        assert not group._collapse_inner.isVisible() and group.isVisible()
        group._collapse_button.click()
        pump(0.05)
        assert group._collapse_inner.isVisible()
    win.close()
