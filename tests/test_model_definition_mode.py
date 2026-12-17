"""Model definition selector (Stoichiometric matrix | Equation editor).

Regression for the bug where both radio buttons stayed checked (the wrapping row
reparented the first button, so Qt's per-parent automatic exclusivity no longer covered
the pair). Real mouse clicks (QTest), every implementation of the selector:
ModelOptPlotsWidget in NMR and Spectroscopy, and the classic Acid-base tab. Also the
coherence between the mode on screen and the model a calculation would use. No fit is run.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QTabWidget  # noqa: E402


@pytest.fixture(autouse=True)
def _no_modal_dialogs(monkeypatch):
    """A modal message box would block an offscreen test: fail instead of hanging."""
    from PySide6.QtWidgets import QMessageBox

    def box(*args, **_kw):
        raise AssertionError(f"unexpected dialog: {args[1:3]}")

    for kind in ("warning", "critical", "information", "question"):
        monkeypatch.setattr(QMessageBox, kind, staticmethod(box))


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _pump(qapp, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.01)


def _reveal(widget):
    """Make every tab containing ``widget`` current (a click needs a visible button)."""
    child, parent = widget, widget.parentWidget()
    while parent is not None:
        if isinstance(parent, QTabWidget):
            for i in range(parent.count()):
                if parent.widget(i).isAncestorOf(child) or parent.widget(i) is child:
                    parent.setCurrentIndex(i)
        child, parent = parent, parent.parentWidget()


class _Selector:
    """Uniform access to one implementation of the selector."""

    def __init__(self, kind, tab):
        self.kind, self.tab = kind, tab
        if kind == "acid_base":
            tab.chk_advanced_mode.setChecked(True)
            self.matrix, self.equations = tab.radio_model_matrix, tab.radio_model_equations
            self.stack = tab.model_definition_stack
        else:
            w = tab.model_opt_plots
            self.matrix, self.equations, self.stack = w.radio_mode_matrix, w.radio_mode_equations, w.model_definition_stack
        _reveal(self.matrix)

    def mode(self):
        return (self.tab._model_definition_mode() if self.kind == "acid_base"
                else self.tab.model_opt_plots.model_definition_mode())

    def set_text(self, text):
        if self.kind == "acid_base":
            self.tab.equation_editor.setPlainText(text)
        else:
            self.tab.model_opt_plots.equation_editor.set_text(text)

    def text(self):
        if self.kind == "acid_base":
            return self.tab.equation_editor.toPlainText()
        return self.tab.model_opt_plots.equation_editor.text()

    def matrix_data(self):
        if self.kind == "acid_base":
            return self.tab._stoich_matrix_rows()
        return self.tab.model_opt_plots.get_modelo()

    def issue(self):
        if self.kind == "acid_base":
            return self.tab._model_definition_issue()
        return self.tab.model_opt_plots.model_definition_issue()


def _make(kind):
    if kind == "nmr":
        from hmfit_gui_qt.tabs.nmr_tab import NMRTab

        tab = NMRTab()
        tab.model_opt_plots.set_model_dimensions(2, 1)
        tab.model_opt_plots.set_modelo([[1, 0], [0, 1], [1, 1]])
    elif kind == "spectroscopy":
        from hmfit_gui_qt.tabs.spectroscopy_tab import SpectroscopyTab

        tab = SpectroscopyTab()
        tab.model_opt_plots.set_model_dimensions(2, 2)
        tab.model_opt_plots.set_modelo([[1, 0], [0, 1], [1, 1], [1, 2]])
    else:
        from hmfit_gui_qt.tabs.acid_base_tab import AcidBaseTab

        tab = AcidBaseTab()
    tab.resize(1366, 900)
    tab.show()
    return tab


KINDS = ["nmr", "spectroscopy", "acid_base"]


@pytest.mark.parametrize("kind", KINDS)
def test_one_click_switches_and_exactly_one_mode_is_checked(qapp, kind):
    tab = _make(kind)
    try:
        sel = _Selector(kind, tab)
        _pump(qapp, 0.05)
        sel.set_text("A + B <=> AB ; 3")
        matrix_before, text_before = sel.matrix_data(), sel.text()
        assert sel.matrix.isChecked() and not sel.equations.isChecked() and sel.mode() == "matrix"
        for button, mode, page in ((sel.matrix, "matrix", 0), (sel.equations, "equations", 1),
                                   (sel.matrix, "matrix", 0), (sel.equations, "equations", 1),
                                   (sel.matrix, "matrix", 0)):
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)          # one click, no extra
            assert [sel.matrix.isChecked(), sel.equations.isChecked()].count(True) == 1
            assert button.isChecked() and sel.mode() == mode and sel.stack.currentIndex() == page
            assert sel.matrix_data() == matrix_before and sel.text() == text_before   # nothing lost
        for _ in range(2):                                   # clicking the active mode keeps it
            QTest.mouseClick(sel.matrix, Qt.MouseButton.LeftButton)
            assert sel.matrix.isChecked() and not sel.equations.isChecked() and sel.mode() == "matrix"
    finally:
        tab.close()


def test_instances_do_not_share_the_selection(qapp):
    tabs = [_make("nmr"), _make("nmr"), _make("spectroscopy")]
    try:
        sels = [_Selector(k, t) for k, t in zip(("nmr", "nmr", "spectroscopy"), tabs)]
        QTest.mouseClick(sels[0].equations, Qt.MouseButton.LeftButton)
        assert sels[0].mode() == "equations"
        assert sels[1].mode() == "matrix" and sels[2].mode() == "matrix"
        assert sels[1].matrix.isChecked() and sels[2].matrix.isChecked()
        QTest.mouseClick(sels[2].equations, Qt.MouseButton.LeftButton)
        assert sels[0].mode() == "equations" and sels[2].mode() == "equations" and sels[1].mode() == "matrix"
    finally:
        for t in tabs:
            t.close()


def _nmr_config(tmp):
    from validation import literature_benchmark as lb

    case = lb.load_case("r09a-r1-11-3n")
    conc, shifts = lb.numeric_table(case)
    return lb.gui_config(case, str(Path(tmp) / "caseB.xlsx"), conc, shifts)


def test_nmr_restore_reset_and_process_coherence(qapp, tmp_path):
    from hmfit_gui_qt.tabs.nmr_tab import NMRTab

    cfg = _nmr_config(tmp_path)
    tab = NMRTab()
    tab.show()
    try:
        w = tab.model_opt_plots
        tab.load_config(cfg)                                  # older config: no mode key -> matrix
        assert w.model_definition_mode() == "matrix" and w.model_definition_issue() is None
        model = w.get_modelo()
        # a hidden editor restored from a config never rewrites the matrix
        w.equation_editor.set_text("T_R + 2 T_G <=> RG2 ; 2.5")
        _pump(qapp, 1.2)
        assert w.get_modelo() == model
        sel = _Selector("nmr", tab)
        w.equation_editor.clear()
        QTest.mouseClick(sel.equations, Qt.MouseButton.LeftButton)
        assert "empty" in (w.model_definition_issue() or "")          # empty editor: refused
        with pytest.raises(ValueError):
            w.raise_if_model_definition_issue()
        w.equation_editor.set_text("T_R + T_G <=> RG ; 2.5")
        assert "not been parsed" in (w.model_definition_issue() or "")
        _pump(qapp, 1.2)
        assert w.model_definition_issue() is None                       # parsed and applied
        config = tab._collect_config()
        assert config["model_definition_mode"] == "equations" and config["modelo"] == w.get_modelo()
        w.set_modelo([[1, 0], [0, 1], [2, 1]])                          # matrix edited afterwards
        assert "no longer corresponds" in (w.model_definition_issue() or "")
        w.equation_editor.set_text("T_R + T_G <=> ")                    # incomplete equations
        _pump(qapp, 1.2)
        assert w.model_definition_issue() is not None
        assert w.get_modelo() == [[1, 0], [0, 1], [2, 1]]              # invalid text never overwrites
        QTest.mouseClick(sel.matrix, Qt.MouseButton.LeftButton)
        assert w.model_definition_issue() is None                       # the matrix on screen is used
        # restoring a configuration saved in equation mode
        tab.load_config(dict(cfg, model_definition_mode="equations", equation_text="T_R + T_G <=> RG ; 2.5"))
        assert w.model_definition_mode() == "equations" and sel.equations.isChecked()
        assert w.model_definition_stack.currentIndex() == 1
        tab.reset_tab()
        assert w.model_definition_mode() == "matrix" and sel.matrix.isChecked() and not sel.equations.isChecked()
    finally:
        tab.close()


def test_acid_base_visible_mode_is_the_processed_mode(qapp):
    tab = _make("acid_base")
    try:
        sel = _Selector("acid_base", tab)
        tab._load_template("simple_monoprotic")
        assert sel.mode() == "matrix" and tab._model_definition_issue() is None
        assert tab._acid_base_model_config()["definition_mode"] == "matrix"
        QTest.mouseClick(sel.equations, Qt.MouseButton.LeftButton)
        assert tab.model_definition_stack.currentIndex() == 1
        with pytest.raises(ValueError):                  # existing rule: no equations, no model
            tab._acid_base_model_config()
        # empty editor while the hidden tables still hold the template: refused, not used silently
        tab.equation_editor.clear()
        assert "empty" in (tab._model_definition_issue() or "")
        tab.equation_editor.setPlainText("L + H <=> HL ; pKa=4.50")
        assert "Apply equations" in (tab._model_definition_issue() or "")
        tab._apply_equations_model()
        assert tab._model_definition_issue() is None
        assert tab._acid_base_model_config()["definition_mode"] == "equations"
        tab.equation_editor.setPlainText("L + H <=> HL ; pKa=5.00")        # edited after applying
        assert tab._model_definition_issue() is not None
        QTest.mouseClick(sel.matrix, Qt.MouseButton.LeftButton)
        assert tab._model_definition_issue() is None and tab.model_definition_stack.currentIndex() == 0
        model = tab._acid_base_model_config()
        model["definition_mode"] = "equations"
        tab._populate_model_from_definition(model)                         # restore (Import Config)
        assert sel.equations.isChecked() and not sel.matrix.isChecked() and sel.mode() == "equations"
    finally:
        tab.close()
