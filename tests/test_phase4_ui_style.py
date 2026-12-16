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


def test_result_states_come_from_core_flags_and_keep_values(qapp):
    import numpy as np

    from hmfit_gui_qt.style.tables import AT_BOUND, FITTED, FIXED, UNDEFINED
    from hmfit_gui_qt.widgets.error_analysis_widget import ErrorAnalysisWidget

    w = ErrorAnalysisWidget(lambda payload, **_k: {})
    w.set_errors_context({"param_names": ["K1", "K2", "K3", "K4"], "fixed_mask": [False, True, False, False],
                          "active_bound_mask": [True, False, False, False]})
    w._apply_errors_output({
        "param_names": ["K1", "K2", "K3", "K4"], "k_hat": [1.0, 2.0, 3.0, 4.123456789],
        "se_log10": [0.1, 0.0, np.nan, 0.01], "median": [1.0, 2.0, 3.0, 4.0], "ci_2p5": [0.9, 2.0, np.nan, 4.0],
        "ci_97p5": [1.1, 2.0, np.nan, 4.2], "perc_err": [1.0, 0.0, np.nan, 2.0], "corr": None, "summary": "",
        "param_status": ["", "fixed", "nonidentifiable", ""],
    })
    t = w.table_error_results
    status_col = t.columnCount() - 1
    assert t.horizontalHeaderItem(status_col).text() == "Status"
    assert [t.item(r, status_col).text() for r in range(4)] == [AT_BOUND, FIXED, UNDEFINED, FITTED]
    assert t.item(3, 1).text() == "4.12346"          # value text unchanged by the styling
    assert t.item(2, 7).text() == "—"                # undefined SE is never invented
    assert "Fixed parameter" in t.item(1, 0).toolTip() and not t.item(1, 0).icon().isNull()


def test_parameter_table_marks_fixed_rows_as_the_user_toggles(qapp):
    from PySide6.QtCore import Qt

    from hmfit_gui_qt.style.tables import style_parameter_table
    from hmfit_gui_qt.widgets.model_opt_plots import ModelOptPlotsWidget

    w = ModelOptPlotsWidget()
    w.set_param_row_count_override(2)
    table = w.params_table
    assert table.rowCount() == 2
    styler = style_parameter_table(table)
    fixed_col = [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())].index("Fixed")
    table.item(0, fixed_col).setCheckState(Qt.CheckState.Checked)
    assert styler.is_fixed(0) and not styler.is_fixed(1)
    assert table.item(0, 0).font().italic() and not table.item(0, 0).icon().isNull()
    assert table.item(0, 1).text() == table.item(0, 1).text().strip()   # text untouched
    table.item(0, fixed_col).setCheckState(Qt.CheckState.Unchecked)
    assert not table.item(0, 0).font().italic()


def test_console_filters_never_hide_warnings_and_export_keeps_everything(qapp, tmp_path):
    from hmfit_gui_qt.widgets.log_console import LogConsole, MessageKind

    log = LogConsole()
    log.begin_run("Spectroscopy", [("data", "run3.xlsx"), ("optimizer", "powell")])
    log.progress("Iteration 1")
    log.diagnostic("[UI] Log buffering: buffered=3")
    log.warning("Residuals are serially correlated")
    log.error("ERROR: singular matrix")
    log.result("Constant  log10(K)\nK1        3.1")
    log.end_run("warnings", "finished with 1 warning · 2.0 s")
    log.set_show_progress(False)
    log.set_show_diagnostics(False)
    view = log.toPlainText()
    assert "Iteration 1" not in view and "buffering" not in view
    assert "Residuals are serially correlated" in view and "singular matrix" in view and "K1        3.1" in view
    assert "Fit #1 · Spectroscopy" in view and "run3.xlsx" in view
    # result continuation (and wrapped) lines hang under the text column
    block = log.document().begin()
    while block.isValid() and not block.text().startswith("K1"):
        block = block.next()
    assert block.isValid() and block.blockFormat().leftMargin() > 0 and block.blockFormat().textIndent() == 0
    assert "K1        3.1" in log.export_text().splitlines()[-2]
    # filters never delete: the record and the export keep every message
    assert len(log.entries()) == 5
    exported = log.export_text()
    for text in ("Iteration 1", "buffering", "Residuals", "singular", "K1", "Fit #1", "finished with 1 warning"):
        assert text in exported
    log.set_show_timestamps(False)
    assert log.toPlainText().splitlines()[-2].startswith("WARN") or "WARN" in log.toPlainText()


def test_console_size_limit_keeps_view_and_record_consistent(qapp):
    from hmfit_gui_qt.widgets.log_console import LogConsole

    log = LogConsole()
    log.MAX_ENTRIES, log.TRIM = 50, 10
    for i in range(61):
        log.progress(f"line {i}")
    kept = [t for _k, t in log.entries()]
    assert len(kept) <= 50 and kept[-1] == "line 60"
    view = log.toPlainText()
    assert "older messages were removed" in view
    assert f"line {int(kept[0].split()[1]) - 1}" not in view.replace(kept[0], "")


def test_diagnostics_run_lifecycle_in_the_log(qapp, tmp_path):
    from hmfit_gui_qt.widgets.module_panels import DiagnosticsPanel

    panel = DiagnosticsPanel()
    panel.set_running_status("NMR", [("data", "d.xlsx")])
    assert panel.fit_chip.kind() == "running"
    result = {"success": True, "warnings": ["a bound is active"], "statistics": {"RMS": 0.0012},
              "uncertainty_notes": ["SE are conditional on the fixed parameters"],
              "stability_indicator": {"label": "Stable", "icon": "\u2705", "status": "ok", "cond": 2.0,
                                      "max_abs_corr": 0.1}}
    summary = panel.show_result_status(result)
    panel.finish_run(result)
    assert panel.fit_chip.kind() == "warning"
    assert panel.stability_chip.kind() == "finished" and "\u2705" not in panel.lbl_stability_light.text()
    text = panel.log.export_text()
    assert "Fit #1 · NMR" in text and "a bound is active" in text and "RMS 0.0012" in text
    if summary["notes"]:
        assert panel.uncertainty_chip.isVisibleTo(panel) and "Uncertainty notes" in text
    saved = panel.save_log(str(tmp_path / "log.txt"))
    assert saved and "Fit #1 · NMR" in (tmp_path / "log.txt").read_text(encoding="utf-8")
    panel.set_running_status("NMR")
    panel.set_failed_status("boom")
    assert panel.fit_chip.kind() == "error" and "Fit #2 failed" in panel.log.export_text()


def test_plots_pair_colours_follow_theme_and_export_in_publication_style(qapp, tmp_path, monkeypatch):
    import numpy as np
    from matplotlib.colors import to_hex
    from PySide6.QtWidgets import QFileDialog

    from hmfit_gui_qt.plots.plot_registry import PlotBuildResult, PlotSeries
    from hmfit_gui_qt.style.plots import pair_key
    from hmfit_gui_qt.style.theme import apply_theme, current_tokens
    from hmfit_gui_qt.tabs.nmr_tab import NMRTab

    assert pair_key("s1 obs") == pair_key("s1 fit") == "s1"
    apply_theme(qapp, "dark")
    try:
        tab = NMRTab()
        ctrl = tab._plot_controller
        x = [0.0, 1.0, 2.0]
        build = PlotBuildResult(series=[
            PlotSeries(x=x, y=[1.0, 2.0, 3.0], label="s1 obs", mode="markers", style={"markersize": 8}),
            PlotSeries(x=x, y=[1.1, 2.1, 2.9], label="s1 fit", mode="lines", style={"linewidth": 2.0, "linestyle": ":"}),
            PlotSeries(x=x, y=[3.0, 2.0, 1.0], label="s2 obs", mode="markers", style={}),
        ], title="Chemical shifts fit", x_label="[G]", y_label="Δδ (ppm)")
        ctrl._draw_plot(build)
        lines = tab.canvas_main.ax.get_lines()
        from hmfit_gui_qt.style.plots import fit_color

        # Observed: markers only. Fit: a dashed line without markers, in a shade of the
        # observed colour (paired, but distinguishable), drawn above the markers.
        assert lines[0].get_linestyle() == "None" and lines[0].get_marker() not in (None, "None", "")
        assert to_hex(lines[1].get_color()) == fit_color(lines[0].get_markeredgecolor(), current_tokens())
        assert to_hex(lines[0].get_markeredgecolor()) != to_hex(lines[2].get_markeredgecolor())
        assert lines[1].get_linestyle() == "--" and lines[1].get_marker() in ("None", None, "")
        assert lines[1].get_zorder() > lines[0].get_zorder()
        np.testing.assert_array_equal(lines[1].get_ydata(), [1.1, 2.1, 2.9])   # same data
        legend = tab.canvas_main.ax.get_legend()
        assert [t.get_text() for t in legend.get_texts()] == ["s1", "s2", "Observed", "Fit"]
        assert to_hex(tab.canvas_main.figure.get_facecolor()) == current_tokens().plot_bg

        from hmfit_gui_qt.plots.plot_registry import PlotPreset

        ctrl._plot_state.available_plots = [PlotPreset(id="nmr_shifts_fit", title="Chemical shifts fit")]
        ctrl._plot_state.active_plot_index = 0
        ctrl._plot_state.last_builds["nmr_shifts_fit"] = build
        out = tmp_path / "plot.png"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(out), "")))
        ctrl._on_export_plot_png()
        from matplotlib.image import imread

        img = imread(str(out))
        assert img[2, 2, :3].min() > 0.98                               # white page, not the dark theme
        assert to_hex(tab.canvas_main.figure.get_facecolor()) == current_tokens().plot_bg   # screen restored
    finally:
        apply_theme(qapp, "light")


def test_theme_change_skips_deleted_widgets(qapp):
    """Widgets that follow the theme and were deleted are never touched afterwards."""
    import shiboken6
    from PySide6.QtWidgets import QTableWidget, QTableWidgetItem

    from hmfit_gui_qt.style.tables import style_parameter_table
    from hmfit_gui_qt.style.theme import apply_theme
    from hmfit_gui_qt.widgets.log_console import LogConsole
    from hmfit_gui_qt.widgets.module_panels import DiagnosticsPanel
    from hmfit_gui_qt.widgets.mpl_canvas import MplCanvas

    table = QTableWidget(1, 2)
    table.setHorizontalHeaderLabels(["Name", "Fixed"])
    table.setItem(0, 0, QTableWidgetItem("k1"))
    style_parameter_table(table)
    widgets = [table, LogConsole(), DiagnosticsPanel(), MplCanvas()]
    for w in widgets:
        shiboken6.delete(w)
    qapp.processEvents()
    apply_theme(qapp, "dark")
    apply_theme(qapp, "light")
