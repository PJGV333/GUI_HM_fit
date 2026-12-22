#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Annotated pictures of the interface (Part IV of the manual), from the real window.

    python docs/manual/tools/captures.py [spectroscopy nmr acid_base kinetics results]

The numbers in the red circles are the order of ``marks``; the text of the manual uses them.
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from gui import WORK, App, equilibrium
from tutorials import H11, kin

UV = lambda **k: equilibrium("T02_uvvis_1_2.xlsx", ["H", "G"], [[1, 1], [1, 2]], [4.0, 8.0], silent=[1], **k)


def on_dialog(a, name, click, marks=lambda d: ()):
    """Press something that opens a modal dialog, take its picture and close it."""
    from PySide6.QtWidgets import QDialog

    done = []
    old = QDialog.exec

    def exec_(dlg):
        dlg.show()
        a.pump(0.5)
        a.shot(name, widget=dlg, marks=marks(dlg))
        done.append(dlg)
        dlg.hide()
        return 0

    QDialog.exec = exec_
    try:
        click()
        a.pump(0.3)
    finally:
        QDialog.exec = old
    assert done, name


def left(a, last, top=None):
    """Rectangle of the panel at the left of the plot, down to ``last``."""
    from PySide6.QtCore import QPoint, QRect
    from PySide6.QtWidgets import QSplitter

    pos = lambda w: w.mapTo(a.win, QPoint(0, 0))
    split = last.parentWidget()
    while not (isinstance(split, QSplitter) and split.orientation().name == "Horizontal"):
        split = split.parentWidget()
    side = next(split.widget(i) for i in range(split.count()) if split.widget(i).isAncestorOf(last))
    y = pos(top or side).y() - (12 if top else 0)
    return QRect(pos(side).x(), y, side.width(), min(pos(last).y() + last.height() + 14, a.win.height()) - y)


def by_text(root, cls, text):
    return next(w for w in root.findChildren(cls) if w.text() == text)


def spectroscopy():
    from hmfit_gui_qt.widgets.results_workspace import ResultsWorkspace

    a = App((1240, 860))
    t = a.module(0)
    ws = t.findChildren(ResultsWorkspace)[0]
    a.shot("ui_empty", marks=[a.tabs.tabBar(), t._data_group, t.model_opt_plots, t.btn_process, ws])
    a.win.resize(1440, 1000)
    t.load_config(UV())
    a.pump(0.4)
    m = t.model_opt_plots
    a.shot("ui_spec_data", crop=[t._data_group], pad=14, marks=[
        t.btn_choose_file, t.btn_determine_pka, t.combo_spectra_sheet, t.combo_conc_sheet, t.combo_channels_mode, t.edit_channels_spec, t.chk_efa,
        t.combo_baseline_mode, t.combo_weighting_mode, t.combo_eps_solver_mode])
    m.tabs.setCurrentIndex(0)
    a.pump()
    a.shot("ui_model_matrix", widget=m, marks=[m.radio_mode_matrix, m.radio_mode_equations, m.spin_n_components, m.spin_n_species, m.btn_define_model, m.btn_expand_matrix, m.model_table])
    on_dialog(a, "ui_matrix_editor", m.btn_expand_matrix.click)
    m.radio_mode_equations.click()
    a.pump()
    a.shot("ui_model_equations", widget=m, marks=[m.radio_mode_equations, m.btn_expand_equations])
    on_dialog(a, "ui_equation_editor", m.btn_expand_equations.click)
    m.radio_mode_matrix.click()
    m.tabs.setCurrentIndex(1)
    m.btn_advanced.setChecked(True)
    m.chk_multistart.setChecked(True)
    a.win.resize(1440, 1500)
    a.pump(0.4)
    a.shot("ui_optimization", widget=m, marks=[m.combo_model_settings, m.combo_optimizer, m.combo_strategy, m.chk_multistart, m.btn_advanced, m.combo_algorithm, m.btn_suggest, m.params_table])
    m.chk_multistart.setChecked(False)
    a.win.resize(1440, 1000)
    a.run(t)
    a.win.resize(1240, 900)
    a.pump(0.5)
    a.shot("ui_after_fit", marks=[t.btn_plot_prev, t.btn_plot_next, *[w for w in t.findChildren(__import__("matplotlib.backends.backend_qtagg", fromlist=["x"]).NavigationToolbar2QT)][:1],
                                  ws.tabs.tabBar(), ws.btn_max_plot, ws.btn_max_results, ws.btn_restore_layout])
    a.win.resize(1440, 1000)
    m.tabs.setCurrentIndex(2)
    a.pump()
    a.shot("ui_plots", widget=m, marks=[m.combo_preset, m.combo_x_axis, m.combo_vary_along, m.edit_title, m.combo_trace, m.btn_apply_plot_edit, m.btn_export_png, m.btn_export_csv])
    m.tabs.setCurrentIndex(3)
    a.win.resize(1440, 1300)
    a.pump(0.4)
    e = m.errors_panel
    e.combo_error_method.setCurrentIndex(3)
    a.pump(0.3)
    a.shot("ui_errors", widget=m, marks=[m.errors_panel.combo_error_method, m.errors_panel.spin_error_b, m.errors_panel.edit_error_seed, m.errors_panel.combo_error_block, m.errors_panel.combo_error_strategy, m.errors_panel.combo_error_execution, m.errors_panel.btn_error_compute, m.errors_panel.btn_error_export])
    a.win.resize(1440, 1000)


def results():
    a = App((1180, 620))
    t = a.module(1)
    t.load_config(equilibrium("T03_nmr_musketeer_H1.xlsx", ["H", "G"], [[1, 1], [1, 2]], [3.0, 4.0], signals=H11))
    a.run(t)
    from hmfit_gui_qt.widgets.results_workspace import ResultsWorkspace

    w = t.findChildren(ResultsWorkspace)[0]
    w.btn_max_results.click()
    a.pump(0.3)
    a.shot("ui_results", widget=w, marks=[w.tabs.tabBar(), w.table, w.btn_copy_selected, w.btn_copy_table, w.spin_decimals, w.btn_full_report, w.btn_save_results])
    w.tabs.setCurrentIndex(1)
    a.pump(0.3)
    a.shot("ui_diagnostics", widget=w, marks=[w.chk_diag_technical, w.btn_expand])
    w.tabs.setCurrentIndex(2)
    a.pump(0.3)
    a.shot("ui_console", widget=w, marks=[w.chk_autoscroll, w.chk_show_technical, w.btn_copy_log, w.btn_save_log, w.btn_clear_log])
    w.tabs.setCurrentIndex(0)
    from hmfit_gui_qt.widgets.results_workspace import FullReportDialog

    w.btn_full_report.click()
    a.pump(0.5)
    dlg = next(d for d in a.app.topLevelWidgets() if isinstance(d, FullReportDialog))
    a.shot("ui_full_report", widget=dlg)


def nmr():
    a = App()
    t = a.module(1)
    t.load_config(equilibrium("T03_nmr_musketeer_H1.xlsx", ["H", "G"], [[1, 1]], [3.0], signals=H11))
    a.pump(0.4)
    a.shot("ui_nmr_data", crop=[t._data_group], pad=14, marks=[t.btn_choose_file, t.combo_conc_sheet, t.combo_shift_sheet, t.btn_signals_all, t.combo_weights])
    a.win._help_menu.popup(a.win.mapToGlobal(a.win.menuBar().geometry().bottomLeft()))
    a.shot("ui_help_menu", widget=a.win._help_menu)
    a.win._help_menu.hide()


def acid_base():
    a = App((1180, 860))
    ws = a.module(2)
    a.shot("ui_ab_start", crop=[ws.btn_start_titration.parentWidget(), ws.btn_start_nmr.parentWidget(), ws.btn_start_simulation.parentWidget(), ws.btn_start_open, ws.lbl_classic], pad=14, marks=[ws.btn_start_titration, ws.btn_start_uvvis, ws.btn_start_nmr, ws.btn_start_simulation, ws.btn_start_open, ws.lbl_classic])
    ws.btn_start_uvvis.click()
    a.pump()
    ws.load_known_ph_file("uvvis", str(WORK / "T07_pka_uvvis.csv"))
    a.pump(0.4)
    from hmfit_gui_qt.widgets.known_ph_data import KnownPHDataPanel

    k = ws.findChildren(KnownPHDataPanel)[0]
    a.shot("ui_ab_known_ph", crop=[left(a, k.table_samples, k.btn_import)], marks=[w for w in (k.btn_import, k.combo_scale, k.table_columns, k.btn_concentrations, k.table_samples) if w.isVisibleTo(a.win)])
    on_dialog(a, "ui_ab_concentrations", k.btn_concentrations.click)
    ws.open_classic_editor()
    a.pump(0.5)
    a.shot("ui_ab_classic", widget=ws._classic.window())


def acid_base_simulation():
    a = App()
    ws = a.module(2)
    ws.btn_start_simulation.click()
    a.pump(0.3)
    if ws.btn_process.isEnabled():
        a.run(ws)
    a.result("ui_ab_simulation", ws, height=640, plot=400)
    ws._go_to_step("chemistry")
    a.pump(0.3)
    a.shot("ui_ab_equilibria", crop=[left(a, ws.table_eq, ws.btn_template)], marks=[ws.btn_template, ws.edit_name, ws.spin_charge, ws.spin_protons, ws.table_eq])


def kinetics():
    import pandas as pd
    from PySide6.QtWidgets import QDialog, QPushButton

    from hmfit.kinetics.data.fit_dataset import KineticsFitDataset
    from hmfit.kinetics.gui.import_wizard import ImportWizard

    a = App()
    t = a.module(3)
    a.shot("ui_kin_empty")
    wiz = ImportWizard(parent=a.win)
    wiz.load_paths([str(WORK / "T10_soil_S03.csv")])
    wiz.resize(900, 640)
    wiz.show()
    a.pump(0.4)
    for i in range(1, 5):
        a.shot(f"ui_kin_wizard_{i}", widget=wiz)
        n = next((b for b in wiz.findChildren(QPushButton) if b.text().startswith("Next") and b.isEnabled() and b.isVisibleTo(wiz)), None)
        if n is None:
            break
        n.click()
        a.pump(0.3)
    wiz.hide()
    m = t.model_opt_plots
    m.set_mechanism_text("species: A, B\nA -> B ; k1\n")
    t._on_validate_mechanism()
    df = pd.read_csv(WORK / "T10_soil_S03.csv")
    t._add_datasets([KineticsFitDataset(t=df.iloc[:, 0].to_numpy(float), y0={"A": 1.0, "B": 0.0}, D=df.iloc[:, 1:].to_numpy(float), technique="scalar",
                                        channel_labels=["parent_pct"], name="T10_soil_S03", time_unit="d", observation_mode="common", observed_species=["A"], loader_kind="matrix")])
    t._update_fit_state()
    a.pump(0.4)
    b = m.mechanism_builder if hasattr(m, "mechanism_builder") else m.builder
    a.shot("ui_kin_main", crop=[left(a, b.btn_validate, t.btn_import_dataset)], marks=[t.btn_import_dataset, t.btn_signal_species, m.combo_hypothesis, b.btn_view_table, b.btn_view_text, b.btn_add_reaction, b.edit_fixed, b.btn_validate])
    on_dialog(a, "ui_kin_signal_species", t.btn_signal_species.click)


if __name__ == "__main__":
    ALL = [spectroscopy, results, nmr, acid_base, acid_base_simulation, kinetics]
    want = sys.argv[1:] or [f.__name__ for f in ALL]
    if len(want) == 1:
        globals()[want[0]]()
        print(want[0], "ok")
        sys.stdout.flush()
        os._exit(0)
    with ThreadPoolExecutor(4) as pool:
        for k, r in pool.map(lambda k: (k, subprocess.run([sys.executable, __file__, k], capture_output=True, text=True, timeout=300)), want):
            print(r.stdout or f"{k} FAILED\n{r.stderr[-900:]}", end="")
