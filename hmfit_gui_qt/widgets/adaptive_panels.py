"""Content-based sizing for the input/optimization column and parameter editing."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QHeaderView, QListWidget, QMessageBox,
    QScrollArea, QSplitter, QStyle, QTableWidget, QTableWidgetItem, QToolButton,
    QVBoxLayout,
)

from hmfit_gui_qt.widgets.param_validation import parameter_issues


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


class InputSplitter(QSplitter):
    """The outer scroll area handles short screens. Never resize over a user drag."""

    def __init__(self, data, controls):
        super().__init__(Qt.Orientation.Vertical)
        self.manual = False
        self._manual_top = None
        self.setChildrenCollapsible(False)
        self.addWidget(data)
        self.addWidget(controls)
        self.setStretchFactor(0, 0)
        self.setStretchFactor(1, 1)
        self.splitterMoved.connect(self._remember)
        self.setHandleWidth(max(self.handleWidth(), self.fontMetrics().height() // 2))
        self.handle(1).setStyleSheet("QSplitterHandle:hover { background: palette(highlight); }")
        self.handle(1).setToolTip("Drag to resize data and settings")

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        if self.count() == 2:
            # Keep the natural height of short lists even on laptops. The outer
            # viewport can scroll and the handle still has room to move.
            data = self.widget(0)
            extra = max(0, data.sizeHint().height() - data.minimumSizeHint().height())
            hint.setHeight(hint.height() + min(extra, 10 * self.fontMetrics().lineSpacing()))
        return hint

    def _remember(self, *_):
        self.manual = True
        self._manual_top = self.sizes()[0]

    def restore_default(self):
        self.manual = False
        self._fit_data()

    def _fit_data(self):
        if self.count() != 2:
            return
        available = self.height() - self.handleWidth()
        top = self.widget(0)
        folded = getattr(top, "_collapse_inner", None)
        if folded is not None and folded.isHidden():
            if self.sizes()[0] != top.minimumSizeHint().height():
                self.setSizes([top.minimumSizeHint().height(), available])
            return
        if self.manual:
            if self._manual_top is not None and self.sizes()[0] < self._manual_top:
                target = min(self._manual_top, available - self.widget(1).minimumSizeHint().height())
                if target > self.sizes()[0]:
                    self.setSizes([target, available - target])
            return
        target = max(top.minimumSizeHint().height(),
                     min(top.sizeHint().height(), available - self.widget(1).minimumSizeHint().height()))
        if self.sizes()[0] != target:
            self.setSizes([target, max(1, available - target)])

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

    def _rows_height(self):
        # The wrapped heading and the viewport share the layout's rounding
        # budget. Leave one style spacing so a fractional row never triggers
        # a scrollbar on a short panel, even with a different system font.
        gap = self.style().pixelMetric(QStyle.PixelMetric.PM_LayoutVerticalSpacing, None, self)
        height = self.horizontalHeader().sizeHint().height() + 2 * self.frameWidth() + max(0, gap)
        if self.horizontalScrollBar().maximum() > 0:
            height += self.horizontalScrollBar().sizeHint().height()
        return height + sum(self.rowHeight(i) for i in range(min(6, self.rowCount()))) + (
            0 if self.rowCount() else self.verticalHeader().defaultSectionSize())

    def minimumSizeHint(self):
        return QSize(super().minimumSizeHint().width(), self._rows_height())

    def sizeHint(self):
        return QSize(super().sizeHint().width(), self._rows_height())

    def configure_columns(self):
        header = self.horizontalHeader()
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(self.fontMetrics().horizontalAdvance("-0.000") + 10)
        for col in range(self.columnCount()):
            mode = QHeaderView.ResizeMode.Stretch if col in (1, 2, 3) else QHeaderView.ResizeMode.ResizeToContents
            header.setSectionResizeMode(col, mode)

    def expand_button(self, kind):
        button = QToolButton(self.parentWidget())
        button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarMaxButton))
        button.setToolTip("Edit parameters in a larger window")
        button.setAccessibleName("Expand parameter editor")
        button.clicked.connect(lambda: self._expand(kind))
        return button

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
