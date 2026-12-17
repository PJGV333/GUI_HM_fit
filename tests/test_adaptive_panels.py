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


# ---------------------------------------------------------------------------------------------
# Effective working area of the Model tab (regression: the stoichiometric matrix showed a
# fraction of one row and the dimension spin boxes were clipped, while the old tests passed).
# These tests measure what the user can actually see, not only that widgets exist.

def full_rows(table):
    """Rows completely visible in the table's viewport."""
    height, seen = table.viewport().height(), 0
    for r in range(table.rowCount()):
        seen += table.rowHeight(r)
        if seen > height:
            return r
    return table.rowCount()


def squeezed(root):
    """Visible widgets under ``root`` laid out below their own minimum height."""
    from PySide6.QtWidgets import QHeaderView, QLabel, QScrollBar, QSplitterHandle, QWidget

    bad = []
    for w in root.findChildren(QWidget):
        if (not w.isVisible() or isinstance(w, (QScrollBar, QSplitterHandle, QHeaderView))
                or w.objectName().startswith("qt_") or (isinstance(w, QLabel) and w.wordWrap())):
            continue
        if w.height() + 1 < w.minimumSizeHint().height():
            bad.append(f"{type(w).__name__} {w.height()}<{w.minimumSizeHint().height()}")
    return bad


CASES = {"A": (2, 1, 3), "B": (3, 5, 3), "C": (4, 10, 15), "D": (4, 14, 30)}


@pytest.mark.parametrize("width,height", [(1366, 768), (1920, 1080)])
@pytest.mark.parametrize("case", sorted(CASES))
def test_model_tab_working_area(app, nmr, case, width, height):
    n_comp, n_extra, n_signals = CASES[case]
    nmr.resize(width, height)
    mop = nmr.model_opt_plots
    nmr._populate_conc_columns(["H", "G", "X", "Y"][:n_comp])
    nmr._populate_signals([f"NH-{i}" for i in range(n_signals)])
    mop.set_model_dimensions(n_comp, n_extra)
    mop.tabs.setCurrentIndex(0)
    settle(app)
    column = nmr._left_scroll.widget()
    matrix = mop.model_table
    rows = n_comp + n_extra
    # whole rows: all of a small matrix, at least six of a larger one (never one clipped row)
    assert full_rows(matrix) >= min(rows, 6)
    for spin in (mop.spin_n_components, mop.spin_n_species):
        assert spin.height() >= spin.minimumSizeHint().height()
    # the two modes on one aligned row, or one per line at the same x
    a, b = mop.radio_mode_matrix, mop.radio_mode_equations
    pa, pb = a.mapTo(column, a.rect().topLeft()), b.mapTo(column, b.rect().topLeft())
    assert pa.y() == pb.y() or pa.x() == pb.x()
    assert squeezed(column) == []
    # the matrix is reachable: the column scrolls instead of shrinking it
    assert nmr._left_scroll.widget().height() >= nmr._left_scroll.widget().minimumSizeHint().height()

    mop.tabs.setCurrentIndex(1)
    settle(app)
    params = mop.params_table
    assert full_rows(params) >= min(params.rowCount(), 5)
    assert squeezed(column) == []
    mop.tabs.setCurrentIndex(0)
    settle(app)
    assert full_rows(matrix) >= min(rows, 6)


def test_columns_share_width_or_scroll(app, nmr):
    nmr.resize(1366, 768)
    mop = nmr.model_opt_plots
    mop.set_model_dimensions(2, 1)
    mop.tabs.setCurrentIndex(0)
    settle(app)
    matrix = mop.model_table
    used = sum(matrix.columnWidth(c) for c in range(matrix.columnCount()))
    assert used >= matrix.viewport().width() - 2          # no wide empty area with 2 components
    mop.set_model_dimensions(25, 2)
    settle(app)
    assert matrix.horizontalScrollBar().maximum() > 0     # many components: horizontal scrolling
    assert min(matrix.columnWidth(c) for c in range(25)) >= matrix.horizontalHeader().minimumSectionSize()


def test_equation_editor_lines_and_assignment(app, nmr):
    nmr.resize(1366, 768)
    mop = nmr.model_opt_plots
    mop.tabs.setCurrentIndex(0)
    mop.set_model_definition_mode("equations")
    settle(app)
    editor = mop.equation_editor.editor
    assert editor.viewport().height() >= 6 * editor.fontMetrics().lineSpacing()
    assert squeezed(nmr._left_scroll.widget()) == []
    assert mop.model_definition_stack.minimumSizeHint() == mop.model_definition_stack.currentWidget().minimumSizeHint()
    mop.set_model_definition_mode("matrix")
    settle(app)
    assert mop.model_definition_mode() == "matrix" and not mop.radio_mode_equations.isChecked()


def test_mode_row_wraps_aligned(app):
    from PySide6.QtWidgets import QRadioButton

    from hmfit_gui_qt.widgets.adaptive_panels import ChoiceRow

    from PySide6.QtWidgets import QVBoxLayout, QWidget

    host = QWidget()                                # as in the Model tab: inside a layout
    a, b = QRadioButton("Stoichiometric matrix"), QRadioButton("Equation editor")
    row = ChoiceRow("Model definition", [a, b])
    QVBoxLayout(host).addWidget(row)
    host.resize(1000, 200)
    host.show()
    settle(app)
    assert row.is_horizontal() and a.y() == b.y()
    host.resize(row.minimumSizeHint().width() + 30, 200)
    settle(app)
    assert not row.is_horizontal() and a.x() == b.x() and b.y() > a.y()
    # the height of the wrapped arrangement is part of the minimum: nothing below loses it
    assert row.minimumSizeHint().height() >= a.height() + b.height()
    host.close()


def test_flow_layout_minimum_follows_wrapping(app):
    from PySide6.QtWidgets import QPushButton, QVBoxLayout, QWidget

    from hmfit_gui_qt.widgets.layout_utils import FlowLayout

    host = QWidget()
    outer = QVBoxLayout(host)
    flow = FlowLayout()
    for i in range(6):
        flow.addWidget(QPushButton(f"Option number {i}"))
    outer.addLayout(flow)
    host.resize(160, 400)
    host.show()
    settle(app)
    assert flow.minimumSize().height() == flow.heightForWidth(flow.geometry().width())
    assert flow.minimumSize().height() > QPushButton("x").sizeHint().height() * 3
    host.close()


def test_splitter_per_tab_and_restore(app, nmr):
    nmr.resize(1366, 768)
    mop = nmr.model_opt_plots
    nmr._populate_signals([f"NH-{i}" for i in range(15)])
    mop.set_model_dimensions(3, 5)
    mop.tabs.setCurrentIndex(0)
    settle(app)
    split = nmr._input_split
    auto_model = split.sizes()[0]
    split.moveSplitter(auto_model - 60, 1)
    settle(app)
    dragged = split.sizes()[0]
    assert split.manual and dragged < auto_model
    mop.tabs.setCurrentIndex(1)                    # Optimization keeps its own automatic share
    settle(app)
    assert not split.manual
    mop.tabs.setCurrentIndex(0)                    # the drag on Model is kept
    settle(app)
    assert split.manual and split.sizes()[0] == dragged
    nmr._module_layout.restore_default()
    settle(app)
    assert not split.manual and split.sizes()[0] == auto_model


def test_matrix_editor_cancel_and_accept(app, nmr, monkeypatch):
    from hmfit_gui_qt.widgets.adaptive_panels import MatrixEditor

    mop = nmr.model_opt_plots
    mop.set_model_dimensions(2, 2)
    mop.params_table.item(0, 1).setText("3.5")
    params_before = mop.get_optimization()
    matrix = mop.model_table
    before = mop.get_modelo()

    dialog = MatrixEditor(matrix, "Edit stoichiometric matrix")
    assert dialog.draft.rowCount() == 4 and dialog.draft.columnCount() == 2
    assert [dialog.draft.horizontalHeaderItem(c).text() for c in range(2)] == ["C1", "C2"]
    dialog.draft.item(2, 0).setText("1")
    dialog.draft.selectRow(3)
    dialog.reject()
    assert mop.get_modelo() == before and mop.get_non_abs_species() == []

    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
    dialog = MatrixEditor(matrix, "Edit stoichiometric matrix")
    dialog.draft.item(2, 0).setText("abc")
    dialog.accept()
    assert warnings and mop.get_modelo() == before
    dialog.draft.item(2, 0).setText("1")
    dialog.draft.item(2, 1).setText("2")
    dialog.draft.selectRow(3)
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert mop.get_modelo()[2] == [1.0, 2.0]
    assert mop.get_non_abs_species() == [3]
    assert mop.get_optimization() == params_before        # parameters untouched


def test_equations_dialog_cancel_and_accept(app, nmr):
    from hmfit_gui_qt.widgets.adaptive_panels import EquationsEditorDialog

    mop = nmr.model_opt_plots
    editor = mop.equation_editor.editor
    editor.setPlainText("H + G = HG")
    dialog = EquationsEditorDialog(editor)
    dialog.draft.setPlainText("H + G = HG\nH + 2 G = HG2")
    dialog.reject()
    assert editor.toPlainText() == "H + G = HG"
    dialog = EquationsEditorDialog(editor)
    dialog.draft.setPlainText("H + G = HG\nH + 2 G = HG2")
    dialog.accept()
    assert editor.toPlainText() == "H + G = HG\nH + 2 G = HG2"
    editor.undo()                                   # one undo step restores the previous text
    assert editor.toPlainText() == "H + G = HG"


def test_folding_data_gives_the_column_to_the_model(app, nmr):
    nmr.resize(1366, 768)
    mop = nmr.model_opt_plots
    nmr._populate_signals([f"NH-{i}" for i in range(15)])
    mop.set_model_dimensions(4, 10)
    mop.tabs.setCurrentIndex(0)
    settle(app)
    split = nmr._input_split
    before = split.sizes()[1]
    nmr._data_group._collapse_button.click()
    settle(app)
    assert split.sizes()[1] >= before
    matrix = mop.model_table
    assert matrix.horizontalScrollBar().maximum() == 0          # four components never scroll
    assert full_rows(matrix) >= 6 and squeezed(nmr._left_scroll.widget()) == []
    nmr._data_group._collapse_button.click()
    settle(app)
    assert nmr.channel_spec_widget.isVisible()
