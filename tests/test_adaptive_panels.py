"""Left-side geometry and modal parameter edits. No optimizer is run."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

from hmfit_gui_qt.widgets.adaptive_panels import ParameterEditor
from hmfit_gui_qt.widgets.module_panels import decorate_module


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def settle(app):
    for _ in range(8):
        app.processEvents()


@pytest.fixture
def nmr(app, tmp_path):
    from hmfit_gui_qt.tabs.nmr_tab import NMRTab

    tab = NMRTab()
    decorate_module(tab)
    tab._module_layout._settings = QSettings(str(tmp_path / "layout.ini"), QSettings.Format.IniFormat)
    tab._populate_conc_columns(["R", "Q", "X"])
    tab.model_opt_plots.tabs.setCurrentIndex(1)
    tab.show()
    yield tab
    tab.close()


@pytest.mark.parametrize("width,height", [(1366, 768), (1920, 1080)])
def test_parameters_and_channels(app, nmr, width, height):
    nmr.resize(width, height)
    mop = nmr.model_opt_plots
    table = mop.params_table
    for signals, params in [(3, 1), (3, 3), (3, 5), (10, 6), (30, 20)]:
        nmr._populate_signals([f"NH-{i}" for i in range(signals)])
        mop.set_model_dimensions(3, params)
        settle(app)
        assert table.rowCount() == params
        assert table.viewport().height() >= sum(table.rowHeight(i) for i in range(min(params, 6)))
        assert table.horizontalScrollBar().maximum() == 0
        if signals == 30:
            assert nmr.channel_spec_widget.scroll.verticalScrollBar().maximum() > 0
            assert table.verticalScrollBar().maximum() > 0
        assert nmr.btn_process.isVisibleTo(nmr)
        assert nmr.btn_reset.isVisibleTo(nmr)

    split = nmr._input_split
    top = split.sizes()[0]
    split.moveSplitter(top - 40, 1)
    settle(app)
    assert split.manual and split.sizes()[0] < top
    nmr._module_layout.restore_default()
    settle(app)
    assert not split.manual and split.sizes()[0] == top


def test_edit_cancel_validate_and_apply(app, nmr, monkeypatch):
    mop = nmr.model_opt_plots
    mop.set_model_dimensions(3, 3)
    table = mop.params_table
    for i in range(3):
        table.item(i, 1).setText("3")
    editor = ParameterEditor(table, "binding")
    editor.draft.item(0, 1).setText("5")
    editor.draft.item(0, 4).setCheckState(Qt.CheckState.Checked)
    editor.reject()
    assert table.item(0, 1).text() == "3"
    assert table.item(0, 4).checkState() == Qt.CheckState.Unchecked

    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
    editor = ParameterEditor(table, "binding")
    editor.draft.item(0, 1).setText("6.12")
    editor.draft.item(0, 4).setCheckState(Qt.CheckState.Checked)
    editor.draft.item(1, 2).setText("4")
    editor.draft.item(1, 3).setText("2")
    editor.accept()
    assert warnings and table.item(0, 1).text() == "3"
    editor.draft.item(1, 2).setText("1")
    editor.draft.item(1, 3).setText("5")
    editor.accept()
    assert editor.result() == QDialog.DialogCode.Accepted
    values, bounds, fixed = mop.get_optimization()
    assert values[0] == 6.12 and fixed[0]
    assert bounds[:2] == [(6.12, 6.12), (1.0, 5.0)]


@pytest.mark.parametrize("module", ["spectroscopy", "kinetics", "classic", "acid"])
def test_other_parameter_editors(app, module):
    if module == "spectroscopy":
        from hmfit_gui_qt.tabs.spectroscopy_tab import SpectroscopyTab

        tab = SpectroscopyTab()
        tab.list_channels.addItems([str(n) for n in range(300, 500)])
        tab.model_opt_plots.set_model_dimensions(2, 3)
        tab.model_opt_plots.tabs.setCurrentIndex(1)
        table = tab.model_opt_plots.params_table
        kind = "binding"
    elif module == "kinetics":
        from hmfit_gui_qt.tabs.kinetics_tab import KineticsTab

        tab = KineticsTab()
        tab.model_opt_plots.set_params(["k1", "k2", "k3"])
        tab.model_opt_plots.tabs.setCurrentIndex(1)
        table = tab.model_opt_plots.params_table
        kind = module
    elif module == "classic":
        from hmfit_gui_qt.tabs.acid_base_tab import AcidBaseTab

        tab = AcidBaseTab()
        tab.model_opt_tabs.setCurrentIndex(1)
        table = tab.parameters_table
        kind = module
    else:
        from hmfit_gui_qt.tabs.acid_base_workspace import AcidBaseWorkspace

        tab = AcidBaseWorkspace()
        table = tab.table_params
        kind = module
    try:
        decorate_module(tab)
        tab.resize(1366, 768)
        tab.show()
        settle(app)
        editor = ParameterEditor(table, kind)
        editor.show()
        settle(app)
        assert editor.draft.rowCount() == table.rowCount()
        assert editor.draft.columnCount() == table.columnCount()
        editor.reject()
        if module == "spectroscopy":
            assert tab.list_channels.verticalScrollBar().maximum() > 0
    finally:
        tab.close()
