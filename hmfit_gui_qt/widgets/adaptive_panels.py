"""Content-based sizing for the input/optimization column and parameter editing."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QItemSelectionModel, QObject, QRect, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPalette, QTextCursor, QTextDocument
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QDialogButtonBox, QGridLayout, QHeaderView, QLabel,
    QListWidget, QMessageBox, QPlainTextEdit, QScrollArea, QSplitter, QSplitterHandle, QStackedWidget,
    QStyle, QTabWidget, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

from hmfit_gui_qt.widgets.param_validation import parameter_issues


def table_rows_height(table: QTableWidget, rows: int, *, empty_rows: int = 1) -> int:
    """Outer height of ``table`` showing its first ``rows`` rows completely.

    Uses the real header, frame, row heights and (when columns overflow) the horizontal
    scroll bar, so it follows the font, the style and the DPI."""
    height = 2 * table.frameWidth()
    if not table.horizontalHeader().isHidden():
        height += table.horizontalHeader().sizeHint().height()
    if table.horizontalScrollBar().maximum() > 0:
        height += table.horizontalScrollBar().sizeHint().height()
    shown = min(rows, table.rowCount())
    height += sum(table.rowHeight(i) for i in range(shown))
    if shown == 0:
        height += empty_rows * table.verticalHeader().defaultSectionSize()
    return height


class _WrapPin(QObject):
    """Keeps the minimum height of word-wrapped labels equal to what their text needs at their
    current width. Qt layouts take the one-line minimum of such a label, so a label that wraps
    in a narrow column otherwise takes its extra lines from its neighbours (tables, spin boxes)."""

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind in (QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.FontChange) and isinstance(obj, QLabel):
            _pin_label(obj)
        elif kind == QEvent.Type.LayoutRequest and not isinstance(obj, QLabel):
            for label in obj.findChildren(QLabel, options=Qt.FindChildOption.FindDirectChildrenOnly):
                if label.wordWrap():
                    _pin_label(label)
        return False


def _might_be_rich(text: str) -> bool:
    from PySide6 import QtGui

    return bool(QtGui.Qt.mightBeRichText(text))


def wrapped_label_height(label: QLabel, width: int) -> int:
    """Height ``label`` needs to show its whole text wrapped at ``width``.

    Computed from the font, not with ``QLabel.heightForWidth``, which never returns less than
    the label's current minimum height (a minimum set at a narrower width would stick)."""
    pad_w = label.width() - label.contentsRect().width() + 2 * label.margin()
    pad_h = label.height() - label.contentsRect().height() + 2 * label.margin()
    inner = max(1, width - pad_w - (max(0, label.indent()) if label.indent() > 0 else 0))
    text = label.text()
    if label.textFormat() == Qt.TextFormat.RichText or (
            label.textFormat() == Qt.TextFormat.AutoText and _might_be_rich(text)):
        doc = QTextDocument()
        doc.setDocumentMargin(0)
        doc.setDefaultFont(label.font())
        doc.setHtml(text)
        doc.setTextWidth(inner)
        body = int(doc.size().height() + 0.999)
    else:
        body = label.fontMetrics().boundingRect(QRect(0, 0, inner, 1 << 20),
                                                int(Qt.TextFlag.TextWordWrap), text).height()
    return max(body, label.fontMetrics().height()) + pad_h


def _pin_label(label: QLabel) -> None:
    if not label.wordWrap() or label.width() <= 0 or not label.text():
        return
    needed = wrapped_label_height(label, label.width())
    if label.minimumHeight() != needed:
        label.setMinimumHeight(needed)


def pin_wrapped_labels(root: QWidget) -> None:
    """Make every word-wrapped label under ``root`` reserve the lines it really uses."""
    pin = getattr(root, "_hm_wrap_pin", None)
    if pin is None:
        pin = root._hm_wrap_pin = _WrapPin(root)
    for label in root.findChildren(QLabel):
        if label.wordWrap() and not getattr(label, "_hm_wrap_pinned", False):
            label._hm_wrap_pinned = True
            label.installEventFilter(pin)
            parent = label.parentWidget()
            if parent is not None and not getattr(parent, "_hm_wrap_parent", False):
                parent._hm_wrap_parent = True
                parent.installEventFilter(pin)


class MatrixTable(QTableWidget):
    """Stoichiometric matrix whose height follows its rows and whose columns share the width.

    The minimum (complete rows always visible) applies to the scrollable input column, never
    to the window: on a short screen the column scrolls rather than the matrix collapsing."""

    MIN_ROWS = 6
    PREF_ROWS = 10
    keep_item_alignment = True     # coefficients stay centred in every column (style_table)

    def __init__(self, *args):
        super().__init__(*args)
        for signal in (self.model().rowsInserted, self.model().rowsRemoved, self.model().modelReset,
                       self.model().columnsInserted, self.model().columnsRemoved):
            signal.connect(self._shape_changed)
        self.horizontalScrollBar().rangeChanged.connect(self.updateGeometry)
        self.horizontalHeader().setMinimumSectionSize(self._comfortable_width())
        self._balance_pending = False

    def _comfortable_width(self) -> int:
        return self.fontMetrics().horizontalAdvance("-00.000") + 2 * self.fontMetrics().averageCharWidth()

    def _shape_changed(self, *_):
        self.balance_columns()
        self.updateGeometry()

    MAX_COLUMNS_SHOWN = 6   # beyond this many components the matrix scrolls horizontally

    def _columns_width(self) -> int:
        """Width showing up to MAX_COLUMNS_SHOWN coefficient columns comfortably: the input
        panel is never narrowed below it (e.g. when DATA / INPUT is folded)."""
        shown = min(self.columnCount(), self.MAX_COLUMNS_SHOWN)
        if shown == 0:
            return 0
        return (self.verticalHeader().sizeHint().width() + shown * self._comfortable_width()
                + self.verticalScrollBar().sizeHint().width() + 2 * self.frameWidth())

    def minimumSizeHint(self):
        width = max(super().minimumSizeHint().width(), self._columns_width())
        return QSize(width, table_rows_height(self, self.MIN_ROWS, empty_rows=3))

    def sizeHint(self):
        width = max(super().sizeHint().width(), self._columns_width())
        return QSize(width, table_rows_height(self, self.PREF_ROWS, empty_rows=3))

    def balance_columns(self):
        """Few components: the columns share the width. Many: comfortable width and scrolling."""
        header = self.horizontalHeader()
        n = self.columnCount()
        if n == 0:
            return
        width = self._comfortable_width()
        for c in range(n):
            width = max(width, header.sectionSizeHint(c))
        fits = n * width <= self.viewport().width()
        mode = QHeaderView.ResizeMode.Stretch if fits else QHeaderView.ResizeMode.Interactive
        for c in range(n):
            if header.sectionResizeMode(c) != mode:
                header.setSectionResizeMode(c, mode)
            if not fits and header.sectionSize(c) < width:
                header.resizeSection(c, width)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self._balance_pending:
            self._balance_pending = True
            QTimer.singleShot(0, self, self._balance_now)

    def _balance_now(self):
        self._balance_pending = False
        self.balance_columns()
        self.viewport().update()

    def expand_button(self, title: str, hint_label: QLabel | None = None):
        return expand_tool_button(self.parentWidget(), "Edit the stoichiometric matrix in a larger window",
                                  "Expand stoichiometric matrix editor", lambda: self._expand(title, hint_label))

    def _expand(self, title, hint_label):
        if self.isEnabled() and self.columnCount():
            dialog = MatrixEditor(self, title, hint_label.text() if hint_label is not None else "")
            dialog.exec()
            dialog.deleteLater()


class CurrentPageStack(QStackedWidget):
    """A stacked widget as large as its *current* page (Qt otherwise uses the largest)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.currentChanged.connect(lambda *_: self.updateGeometry())

    def sizeHint(self):
        page = self.currentWidget()
        return page.sizeHint() if page is not None else super().sizeHint()

    def minimumSizeHint(self):
        page = self.currentWidget()
        return page.minimumSizeHint() if page is not None else super().minimumSizeHint()


class ChoiceRow(QWidget):
    """A title on its own line and options aligned on one row, or one per line when narrow.

    Unlike a flow layout, the height it takes is part of its minimum size, so wrapping never
    steals height from the controls below it."""

    def __init__(self, title: str, buttons, parent=None):
        super().__init__(parent)
        self._buttons = list(buttons)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.title = QLabel(title, self)
        outer.addWidget(self.title)
        self._grid = QGridLayout()
        self._grid.setContentsMargins(self.fontMetrics().averageCharWidth(), 0, 0, 0)
        outer.addLayout(self._grid)
        self._horizontal = None
        self._arrange(True)

    def _row_width(self) -> int:
        spacing = max(0, self._grid.horizontalSpacing()) + 2 * self.fontMetrics().averageCharWidth()
        margins = self._grid.contentsMargins()
        return (sum(b.sizeHint().width() for b in self._buttons) + spacing * (len(self._buttons) - 1)
                + margins.left() + margins.right())

    def is_horizontal(self) -> bool:
        return bool(self._horizontal)

    def _arrange(self, horizontal: bool):
        if horizontal == self._horizontal:
            return
        self._horizontal = horizontal
        for b in self._buttons:
            self._grid.removeWidget(b)
        for i, b in enumerate(self._buttons):
            self._grid.addWidget(b, 0 if horizontal else i, i if horizontal else 0)
        for c in range(len(self._buttons) + 1):
            self._grid.setColumnStretch(c, 0)
        if horizontal:
            spacing = 2 * self.fontMetrics().averageCharWidth()
            for c in range(len(self._buttons) - 1):
                self._grid.setColumnMinimumWidth(c, self._buttons[c].sizeHint().width() + spacing)
        else:
            for c in range(len(self._buttons)):
                self._grid.setColumnMinimumWidth(c, 0)
        self._grid.setColumnStretch(len(self._buttons) if horizontal else 1, 1)
        self.updateGeometry()

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        # The narrow arrangement decides the minimum width: the row never widens the panel.
        narrow = max((b.minimumSizeHint().width() for b in self._buttons), default=0)
        margins = self._grid.contentsMargins()
        return QSize(max(self.title.minimumSizeHint().width(), narrow + margins.left()), hint.height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._arrange(self.width() >= self._row_width())


class LinesEdit(QPlainTextEdit):
    """A text editor that asks for whole lines: at least ``min_lines``, ideally ``pref_lines``."""

    def __init__(self, parent=None, *, min_lines: int = 6, pref_lines: int = 10):
        super().__init__(parent)
        self._lines = (min_lines, pref_lines)

    def _height(self, lines: int) -> int:
        margins = self.contentsMargins()
        doc = int(2 * self.document().documentMargin())
        return lines * self.fontMetrics().lineSpacing() + doc + margins.top() + margins.bottom() \
            + 2 * self.frameWidth()

    def minimumSizeHint(self):
        return QSize(super().minimumSizeHint().width(), self._height(self._lines[0]))

    def sizeHint(self):
        return QSize(super().sizeHint().width(), self._height(self._lines[1]))


def expand_tool_button(parent, tooltip: str, accessible: str, slot):
    """"Expand" button opening a larger, resizable editor (theme-following icon)."""
    from hmfit_gui_qt.style.icons import set_icon

    button = QToolButton(parent)
    button.setText("Expand")
    button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    set_icon(button, "expand")
    button.setToolTip(tooltip)
    button.setAccessibleName(accessible)
    button.clicked.connect(slot)
    return button


def _dialog_size(dialog, width_chars: int, height_lines: int, content_width: int = 0):
    area = dialog.screen().availableGeometry()
    fm = dialog.fontMetrics()
    dialog.resize(min(int(area.width() * .9), max(width_chars * fm.averageCharWidth(), content_width)),
                  min(int(area.height() * .85), height_lines * fm.height()))


class MatrixEditor(QDialog):
    """Modal transaction on the stoichiometric matrix: coefficients and species selection.

    The matrix in the panel stays the only model. Cancel leaves it untouched; OK writes the
    edited coefficients and the selection back. Dimensions, parameters, constraints and
    signal assignments are not touched, and no fit is run."""

    def __init__(self, source: QTableWidget, title: str = "Edit stoichiometric matrix", hint: str = ""):
        super().__init__(source)
        self.source = source
        self._initial = self._snapshot()
        self.setWindowTitle(title)
        self.setSizeGripEnabled(True)
        layout = QVBoxLayout(self)
        if hint:
            label = QLabel(hint, self)
            label.setWordWrap(True)
            layout.addWidget(label)
        rows, cols = source.rowCount(), source.columnCount()
        draft = self.draft = MatrixTable(rows, cols, self)
        draft.setAlternatingRowColors(True)
        draft.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        draft.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        h_labels, v_labels = self._initial["headers"]
        draft.setHorizontalHeaderLabels(h_labels)
        draft.setVerticalHeaderLabels(v_labels)
        for r in range(rows):
            for c in range(cols):
                original = source.item(r, c)
                item = original.clone() if original is not None else QTableWidgetItem("")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                draft.setItem(r, c, item)
        selection = draft.selectionModel()
        for r in self._initial["selected"]:
            selection.select(draft.model().index(r, 0),
                             QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)
        layout.addWidget(draft, 1)
        flags = QDialogButtonBox.StandardButton
        buttons = QDialogButtonBox(flags.Ok | flags.Cancel, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        content = draft.verticalHeader().sizeHint().width() + cols * draft._comfortable_width() * 2 + 48
        _dialog_size(self, 70, 6 + 2 * min(rows, 24), content)

    @staticmethod
    def _headers(table):
        def label(orientation, n):
            return [str(table.model().headerData(i, orientation) or "") for i in range(n)]
        return (label(Qt.Orientation.Horizontal, table.columnCount()),
                label(Qt.Orientation.Vertical, table.rowCount()))

    def _snapshot(self, table=None):
        table = table or self.source
        cells = {}
        for r in range(table.rowCount()):
            for c in range(table.columnCount()):
                item = table.item(r, c)
                cells[r, c] = item.text() if item is not None else ""
        selected = sorted({i.row() for i in table.selectionModel().selectedRows()}) \
            if table.selectionModel() is not None else []
        return {"cells": cells, "selected": selected, "headers": self._headers(table)}

    def accept(self):
        self.draft.setFocus()   # finish the cell being edited before reading it
        src = self.source
        current = self._snapshot()
        if current["cells"].keys() != self._initial["cells"].keys() \
                or current["headers"] != self._initial["headers"] or not src.isEnabled():
            QMessageBox.warning(self, "Stoichiometric matrix", "The model changed. Cancel and reopen the editor.")
            return
        edited = self._snapshot(self.draft)
        bad = []
        for (r, c), text in edited["cells"].items():
            try:
                float(text.strip())
            except ValueError:
                bad.append(f"{edited['headers'][1][r] or r + 1} / {edited['headers'][0][c] or c + 1}: "
                           f"'{text}' is not a number")
        if bad:
            QMessageBox.warning(self, "Stoichiometric matrix", "\n".join(bad[:12]))
            return
        for (r, c), text in edited["cells"].items():
            if text != current["cells"][r, c]:
                item = src.item(r, c)
                if item is None:
                    item = QTableWidgetItem("")
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    src.setItem(r, c, item)
                item.setText(text.strip())
        if edited["selected"] != current["selected"]:
            selection = src.selectionModel()
            selection.clearSelection()
            for r in edited["selected"]:
                selection.select(src.model().index(r, 0),
                                 QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)
        super().accept()


class EquationsEditorDialog(QDialog):
    """Larger editor for the equations. OK puts the text back in the panel's editor, which
    validates it exactly as when typing there (the parser, component assignment and messages
    are the panel's). Cancel changes nothing."""

    def __init__(self, editor: QPlainTextEdit, status: str = ""):
        super().__init__(editor)
        self.source = editor
        self.setWindowTitle("Edit equations")
        self.setSizeGripEnabled(True)
        layout = QVBoxLayout(self)
        intro = QLabel("One equilibrium per line. The model is validated when you apply the text.", self)
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.draft = LinesEdit(self, min_lines=10, pref_lines=20)
        self.draft.setFont(editor.font())
        self.draft.setPlaceholderText(editor.placeholderText())
        self.draft.setPlainText(editor.toPlainText())
        self.draft.setLineWrapMode(editor.lineWrapMode())
        layout.addWidget(self.draft, 1)
        if status:
            self.status = QLabel(f"Current status: {status}", self)
            self.status.setWordWrap(True)
            layout.addWidget(self.status)
        flags = QDialogButtonBox.StandardButton
        buttons = QDialogButtonBox(flags.Ok | flags.Cancel, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        _dialog_size(self, 90, 28)

    def accept(self):
        text = self.draft.toPlainText()
        if text != self.source.toPlainText():
            cursor = QTextCursor(self.source.document())
            cursor.select(QTextCursor.SelectionType.Document)
            cursor.insertText(text)          # one undo step in the panel's editor
        super().accept()


class RowsScrollArea(QScrollArea):
    """A short list fits its rows. Longer ones scroll within the data section."""

    def setWidget(self, widget):
        super().setWidget(widget)
        widget.installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.LayoutRequest and obj is self.widget():
            self.updateGeometry()
        return super().eventFilter(obj, event)

    def sizeHint(self):
        hint = super().sizeHint()
        child = self.widget()
        if child is not None:
            line = self.fontMetrics().lineSpacing()
            h = min(child.sizeHint().height(), 14 * line)
            hint.setHeight(max(2 * line, h) + 2 * self.frameWidth())
        return hint

    def minimumSizeHint(self):
        return QSize(super().minimumSizeHint().width(), min(self.sizeHint().height(),
                                                           4 * self.fontMetrics().lineSpacing()))


class ChannelList(QListWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.model().rowsInserted.connect(self.updateGeometry)
        self.model().rowsRemoved.connect(self.updateGeometry)
        self.model().modelReset.connect(self.updateGeometry)

    def sizeHint(self):
        hint = super().sizeHint()
        line = max(self.sizeHintForRow(0), self.fontMetrics().lineSpacing())
        hint.setHeight(min(8, max(2, self.count())) * line + 2 * self.frameWidth())
        return hint


def _active_page(controls):
    """The visible page of the settings tabs (Model, Optimization, ...), if any."""
    tabs = controls if isinstance(controls, QTabWidget) else getattr(controls, "tabs", None)
    return tabs if isinstance(tabs, QTabWidget) else None


def preferred_height(controls) -> int:
    """Height the *current* settings page asks for.

    ``QTabWidget.sizeHint`` is the largest page, hidden ones included (Errors, Plots), so it
    cannot be used to share the column. The minimum already follows the current page only;
    add what that page wants beyond its own minimum."""
    tabs = _active_page(controls)
    page = tabs.currentWidget() if tabs is not None else None
    base = controls.minimumSizeHint().height()
    if page is None:
        return max(base, controls.sizeHint().height())
    return base + max(0, page.sizeHint().height() - page.minimumSizeHint().height())


class _GripHandle(QSplitterHandle):
    """A splitter handle that shows a grip, in light and dark palettes alike."""

    def __init__(self, orientation, parent):
        super().__init__(orientation, parent)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setToolTip("Drag to share the column between the data and the settings")

    def paintEvent(self, event):
        painter = QPainter(self)
        role = QPalette.ColorRole.Highlight if self.underMouse() else QPalette.ColorRole.Mid
        color = self.palette().color(role)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        w = min(self.width() - 8, 6 * self.fontMetrics().height())
        h = max(2, min(4, self.height() - 2))
        painter.drawRoundedRect((self.width() - w) / 2, (self.height() - h) / 2, w, h, h / 2, h / 2)
        line = QColor(color)
        line.setAlpha(90)
        painter.setPen(line)
        y = self.height() // 2
        painter.drawLine(0, y, (self.width() - w) // 2 - 4, y)
        painter.drawLine((self.width() + w) // 2 + 4, y, self.width(), y)

    def enterEvent(self, event):
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.update()
        super().leaveEvent(event)


class InputSplitter(QSplitter):
    """Data (top) and settings tabs (bottom) of the input column.

    The column sits in a scroll area: when the screen is short the column scrolls, nothing is
    squeezed below what it needs. The working area of the current settings tab (stoichiometric
    matrix, equation editor, parameter table, ...) gets its preferred height first, then the
    data section up to its natural height; anything left goes to the settings. A drag by the
    user is kept per settings tab and is never undone automatically."""

    def __init__(self, data, controls):
        super().__init__(Qt.Orientation.Vertical)
        self._manual: dict[int, int] = {}
        self.setChildrenCollapsible(False)
        self.addWidget(data)
        self.addWidget(controls)
        self.setStretchFactor(0, 0)
        self.setStretchFactor(1, 1)
        self.splitterMoved.connect(self._remember)
        self.setHandleWidth(max(self.handleWidth(), (2 * self.fontMetrics().height()) // 3))
        tabs = _active_page(controls)
        if tabs is not None:
            tabs.currentChanged.connect(lambda *_: (self.updateGeometry(), self._fit_data()))

    def createHandle(self):
        return _GripHandle(self.orientation(), self)

    DATA_EXTRA_LINES = 12   # natural height of the data lists kept, up to this many text lines

    def _data_comfort(self) -> int:
        """Data height never taken by the settings: its natural height (short lists in full),
        bounded so that long lists scroll inside the data section."""
        data = self.widget(0)
        d_min = data.minimumSizeHint().height()
        if self._folded():
            return d_min
        extra = max(0, data.sizeHint().height() - d_min)
        return d_min + min(extra, self.DATA_EXTRA_LINES * self.fontMetrics().lineSpacing())

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        if self.count() == 2:
            # The column scrolls (outer scroll area): short data lists and the working area of
            # the current settings tab both keep their comfortable size; the window does not.
            hint.setHeight(hint.height() + self._data_comfort() - self.widget(0).minimumSizeHint().height())
        return hint

    def _key(self) -> int:
        tabs = _active_page(self.widget(1)) if self.count() == 2 else None
        return tabs.currentIndex() if tabs is not None else 0

    @property
    def manual(self) -> bool:
        """True when the user has set the share of the current settings tab."""
        return self._key() in self._manual

    def _remember(self, *_):
        self._manual[self._key()] = self.sizes()[0]

    def restore_default(self):
        self._manual.clear()
        self._fit_data()

    def _folded(self) -> bool:
        folded = getattr(self.widget(0), "_collapse_inner", None)
        return folded is not None and folded.isHidden()

    def _target_top(self, available: int) -> int:
        data, controls = self.widget(0), self.widget(1)
        d_min = data.minimumSizeHint().height()
        if self._folded():
            return d_min
        c_min = controls.minimumSizeHint().height()
        top_max = max(d_min, available - c_min)
        manual = self._manual.get(self._key())
        if manual is not None:
            return max(d_min, min(manual, top_max))
        c_pref = max(c_min, preferred_height(controls))
        d_pref = max(d_min, data.sizeHint().height())
        d_comfort = min(self._data_comfort(), top_max)
        # 1. comfortable data and the minimum working area; 2. the working area up to its
        # preferred size; 3. the data up to its natural size; 4. the rest to the settings.
        controls_h = max(c_min, min(c_pref, available - d_comfort))
        return max(d_comfort, min(d_pref, available - controls_h, top_max))

    def _fit_data(self):
        if self.count() != 2 or not self.isVisible():
            return
        available = self.height() - self.handleWidth()
        top = self._target_top(available)
        if self.sizes()[0] != top:
            self.setSizes([top, max(1, available - top)])

    def event(self, event):
        result = super().event(event)
        if event.type() in (QEvent.Type.LayoutRequest, QEvent.Type.Resize, QEvent.Type.Show):
            self._fit_data()
        return result


class ParameterTable(QTableWidget):
    """Reserve up to six rows inside the *scrollable* column, never on the window."""

    def __init__(self, *args):
        super().__init__(*args)
        self.model().rowsInserted.connect(self.updateGeometry)
        self.model().rowsRemoved.connect(self.updateGeometry)
        self.model().modelReset.connect(self.updateGeometry)
        self.horizontalScrollBar().rangeChanged.connect(self.updateGeometry)

    MIN_ROWS = 6        # always reachable without scrolling the table
    PREF_ROWS = 12      # shown when the column has room

    def _rows_height(self, rows=MIN_ROWS):
        # The wrapped heading and the viewport share the layout's rounding
        # budget. Leave one style spacing so a fractional row never triggers
        # a scrollbar on a short panel, even with a different system font.
        gap = self.style().pixelMetric(QStyle.PixelMetric.PM_LayoutVerticalSpacing, None, self)
        return table_rows_height(self, rows, empty_rows=1) + max(0, gap)

    def minimumSizeHint(self):
        return QSize(super().minimumSizeHint().width(), self._rows_height(self.MIN_ROWS))

    def sizeHint(self):
        return QSize(super().sizeHint().width(), self._rows_height(self.PREF_ROWS))

    def configure_columns(self):
        header = self.horizontalHeader()
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(self.fontMetrics().horizontalAdvance("-0.000") + 10)
        for col in range(self.columnCount()):
            mode = QHeaderView.ResizeMode.Stretch if col in (1, 2, 3) else QHeaderView.ResizeMode.ResizeToContents
            header.setSectionResizeMode(col, mode)

    def expand_button(self, kind):
        return expand_tool_button(self.parentWidget(), "Edit parameters in a larger window",
                                  "Expand parameter editor", lambda: self._expand(kind))

    def _expand(self, kind):
        if self.isEnabled():
            dialog = ParameterEditor(self, kind)
            dialog.exec()
            dialog.deleteLater()


class ParameterEditor(QDialog):
    """A modal transaction. Only changed cells go through the original item handlers."""

    def __init__(self, source, kind):
        super().__init__(source)
        self.source = source
        self.kind = kind
        self._initial = self._snapshot()
        self.setWindowTitle("Edit parameters")
        self.setSizeGripEnabled(True)
        layout = QVBoxLayout(self)
        draft = self.draft = QTableWidget(source.rowCount(), source.columnCount(), self)
        draft.setAlternatingRowColors(True)
        draft.setHorizontalHeaderLabels([source.horizontalHeaderItem(c).text()
                                         for c in range(source.columnCount())])
        for r in range(source.rowCount()):
            for c in range(source.columnCount()):
                original = source.item(r, c)
                box = source.cellWidget(r, c)
                if isinstance(box, QCheckBox):
                    item = QTableWidgetItem()
                    item.setFlags(Qt.ItemFlag.ItemIsUserCheckable |
                                  (Qt.ItemFlag.ItemIsEnabled if box.isEnabled() else Qt.ItemFlag.NoItemFlags))
                    item.setCheckState(box.checkState())
                elif original is not None:
                    item = original.clone()
                else:
                    item = QTableWidgetItem()
                    item.setFlags(Qt.ItemFlag.NoItemFlags)
                draft.setItem(r, c, item)
        if kind in ("binding", "kinetics"):
            draft.itemChanged.connect(self._fixed_changed)
        draft.resizeColumnsToContents()
        draft.horizontalHeader().setMinimumSectionSize(self.fontMetrics().horizontalAdvance("-000.000") + 12)
        if kind in ("binding", "kinetics"):
            for col in (1, 2, 3):
                draft.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)
        else:
            draft.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(draft)
        flags = QDialogButtonBox.StandardButton
        buttons = QDialogButtonBox(flags.Ok | flags.Cancel, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        area = self.screen().availableGeometry()
        self.resize(min(int(area.width() * .9), max(54 * self.fontMetrics().height(), draft.horizontalHeader().length() + 64)),
                    min(int(area.height() * .8), 25 * self.fontMetrics().height()))

    def _fixed_changed(self, item):
        if item.column() not in (1, 4):
            return
        r = item.row()
        fixed = self.draft.item(r, 4).checkState() == Qt.CheckState.Checked
        for c in (2, 3):
            bound = self.draft.item(r, c)
            if fixed:
                bound.setText(self.draft.item(r, 1).text())
                bound.setFlags(bound.flags() & ~Qt.ItemFlag.ItemIsEditable)
            else:
                bound.setFlags(bound.flags() | Qt.ItemFlag.ItemIsEditable)

    def _snapshot(self):
        src = self.source
        cells = {}
        for r in range(src.rowCount()):
            for c in range(src.columnCount()):
                item = src.item(r, c)
                box = src.cellWidget(r, c)
                if isinstance(box, QCheckBox):
                    cells[r, c] = ("", box.checkState())
                elif item is not None:
                    cells[r, c] = (item.text(), item.checkState())
        return cells

    def _issues(self):
        issues = []
        for r in range(self.draft.rowCount()):
            cells = [self.draft.item(r, c) for c in range(self.draft.columnCount())]
            if self.kind in ("binding", "kinetics"):
                fields = [cell.text() for cell in cells[:4]]
                fixed = cells[4].checkState() == Qt.CheckState.Checked
                issues.extend(parameter_issues(*fields, fixed=fixed, require_inside=self.kind == "kinetics"))
            elif self.kind == "classic" or cells[3].flags() & Qt.ItemFlag.ItemIsEditable:
                label = cells[0 if self.kind == "classic" else 1].text()
                issues.extend(parameter_issues(label, *(cell.text() for cell in cells[2:5]),
                                               value_required=False))
        return issues

    def accept(self):
        self.draft.setFocus()  # finish the last cell editor before validating
        src = self.source
        if self._snapshot() != self._initial or not src.isEnabled():
            QMessageBox.warning(self, "Parameters", "The model changed. Cancel and reopen the editor.")
            return
        issues = self._issues()
        if issues:
            QMessageBox.warning(self, "Parameters", "\n".join(issues))
            return
        # Unfix rows before writing any edited bounds. Existing itemChanged
        # handlers remain responsible for derived values and project updates.
        for (r, c), (_, state) in self._initial.items():
            new_state = self.draft.item(r, c).checkState()
            if new_state != state:
                box = src.cellWidget(r, c)
                if isinstance(box, QCheckBox):
                    box.setCheckState(new_state)
                else:
                    src.item(r, c).setCheckState(new_state)
        for (r, c), (text, _) in self._initial.items():
            item = self.draft.item(r, c)
            if item.flags() & Qt.ItemFlag.ItemIsEditable and item.text() != text:
                src.item(r, c).setText(item.text())
        super().accept()
