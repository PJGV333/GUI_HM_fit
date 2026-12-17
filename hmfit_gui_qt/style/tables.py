"""Shared presentation of the tables of HM fit (display only: never changes cell text).

* ``style_table``: one look for every table - alternating rows, bold header, compact rows,
  grid in the theme's border colour, sensible selection, numbers right-aligned through a
  delegate (the item text, and therefore what is read back or exported, is unchanged).
* ``ParameterTableStyler``: marks fixed parameters in the input parameter tables (theme
  background, italic, lock icon and tooltip) as the user toggles them.
* ``row_state`` / ``apply_row_state``: one visual vocabulary for parameter states in result
  tables - fitted, fixed, at a bound, undefined - always with a text or icon, never colour
  alone. States come from what the core reports (``param_status``, ``fixed_mask``,
  ``active_bound_mask``); nothing is inferred here.
"""
from __future__ import annotations

import re
from typing import Any, Sequence

from PySide6.QtCore import QModelIndex, QObject, Qt
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QHeaderView,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
)

_NUMBER = re.compile(r"^\s*[-+−]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?\s*%?\s*$")
UNDEFINED_TEXTS = {"—", "–", "-", "nan", "n/a"}

FITTED = "fitted"
FIXED = "fixed"
AT_BOUND = "at bound"
UNDEFINED = "undefined"
STATE_TOOLTIPS = {
    FITTED: "Fitted parameter.",
    FIXED: "Fixed parameter: kept at its value, not fitted (no standard error is estimated).",
    AT_BOUND: "At a bound: the optimizer stopped on a parameter limit (reported by the fit); "
              "the uncertainty there is not reliable.",
    UNDEFINED: "Uncertainty undefined for this parameter (see the note in the row tooltip).",
}


def is_numeric_text(text: str) -> bool:
    t = str(text or "").strip()
    return bool(_NUMBER.match(t)) or t.lower() in UNDEFINED_TEXTS


class NumericAlignDelegate(QStyledItemDelegate):
    """Right-aligns cells whose text is a number (display only)."""

    def initStyleOption(self, option: QStyleOptionViewItem, index: QModelIndex) -> None:  # noqa: N802
        super().initStyleOption(option, index)
        if index.column() > 0 and is_numeric_text(str(index.data(Qt.ItemDataRole.DisplayRole) or "")):
            option.displayAlignment = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter


def style_table(table: QTableWidget, *, row_numbers: bool | None = None, select: str | None = None,
                stretch: str | None = None) -> QTableWidget:
    """Apply the shared table look.

    ``row_numbers``: show the vertical header (None keeps the table's choice).
    ``select``: "rows", "items" or "none" (None keeps it).
    ``stretch``: "last" (columns fit their contents, the last one fills the rest), "all"
    or None (keep).
    """
    table.setAlternatingRowColors(True)
    table.setWordWrap(False)
    table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
    table.setShowGrid(True)
    table.setCornerButtonEnabled(False)
    header = table.horizontalHeader()
    bold = QFont(header.font())
    bold.setBold(True)
    header.setFont(bold)
    header.setHighlightSections(False)
    header.setDefaultAlignment(Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignVCenter)
    height = table.fontMetrics().height() + 10
    table.verticalHeader().setDefaultSectionSize(height)
    table.verticalHeader().setMinimumSectionSize(height - 4)
    if row_numbers is not None:
        table.verticalHeader().setVisible(bool(row_numbers))
    if select == "rows":
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    elif select == "items":
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
    elif select == "none":
        table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
    if stretch == "last":
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
    elif stretch == "all":
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    # A matrix of numbers (e.g. stoichiometric coefficients) keeps its own, uniform alignment:
    # its first column is a value, not a row label.
    if not isinstance(table.itemDelegate(), NumericAlignDelegate) and not getattr(table, "keep_item_alignment", False):
        table.setItemDelegate(NumericAlignDelegate(table))
    return table


# ---------------------------------------------------------------- parameter states
def row_state(index: int, *, param_status: Sequence[str] | None = None, fixed_mask: Sequence[Any] | None = None,
              active_bound_mask: Sequence[Any] | None = None) -> str:
    """State of parameter ``index`` from the core's own flags (nothing inferred)."""
    def flag(seq) -> bool:
        try:
            return bool(seq is not None and len(seq) > index and bool(seq[index]))
        except Exception:
            return False

    code = ""
    if param_status is not None and len(param_status) > index:
        code = str(param_status[index] or "")
    if code == "fixed" or flag(fixed_mask):
        return FIXED
    if code in {"nonidentifiable", "dof", "failed"}:
        return UNDEFINED
    if flag(active_bound_mask):
        return AT_BOUND
    return FITTED


def _state_colours(state: str) -> tuple[str | None, str | None]:
    from hmfit_gui_qt.style.theme import current_tokens

    t = current_tokens()
    return {
        FIXED: (t.param_fixed_bg, t.param_fixed_text),
        AT_BOUND: (t.param_bound_bg, None),
        UNDEFINED: (t.warning_bg, None),
    }.get(state, (None, None))


def apply_row_state(table: QTableWidget, row: int, state: str, *, name_col: int = 0,
                    extra_tooltip: str = "") -> None:
    """Colour + italic + icon + tooltip for one row (the cell text is not changed)."""
    from hmfit_gui_qt.style.icons import icon

    bg, fg = _state_colours(state)
    for col in range(table.columnCount()):
        item = table.item(row, col)
        if item is None:
            continue
        item.setBackground(QBrush(QColor(bg)) if bg else QBrush())
        item.setForeground(QBrush(QColor(fg)) if fg else QBrush())
        font = item.font()
        font.setItalic(state == FIXED)
        item.setFont(font)
    name = table.item(row, name_col)
    if name is not None:
        icon_name = {FIXED: "lock", AT_BOUND: "warning", UNDEFINED: "warning"}.get(state)
        name.setIcon(icon(icon_name, "warning" if state != FIXED else "param_fixed_text") if icon_name else icon_none())
        tip = STATE_TOOLTIPS.get(state, "") if state != FITTED else ""
        if extra_tooltip:
            tip = f"{tip}\n{extra_tooltip}".strip()
        name.setToolTip(tip)


def icon_none():
    from PySide6.QtGui import QIcon

    return QIcon()


class ParameterTableStyler(QObject):
    """Marks fixed rows of an input parameter table as the user edits it.

    The fixed state is read from the column whose header is "Fixed" (checked = fixed) or
    "Fit" (checked = fitted, as in Acid-base), either a checkable item or a QCheckBox cell
    widget. Nothing in the table is changed except backgrounds, fonts and icons.
    """

    def __init__(self, table: QTableWidget) -> None:
        super().__init__(table)
        self._table = table
        self._hooked: set[int] = set()
        self._busy = False
        model = table.model()
        model.dataChanged.connect(lambda *_a: self.refresh())
        model.rowsInserted.connect(lambda *_a: self.refresh())
        model.modelReset.connect(lambda *_a: self.refresh())
        model.headerDataChanged.connect(lambda *_a: self.refresh())
        from hmfit_gui_qt.style.theme import follow_theme

        follow_theme(table, self._on_theme_changed)
        self.refresh()

    def _on_theme_changed(self, _tokens) -> None:
        self.refresh()

    def _state_column(self) -> tuple[int | None, bool]:
        for col in range(self._table.columnCount()):
            item = self._table.horizontalHeaderItem(col)
            text = (item.text() if item is not None else "").strip().lower()
            if text.startswith("fixed"):
                return col, True
            if text in {"fit", "fit / fixed"}:
                return col, False
        return None, True

    def is_fixed(self, row: int) -> bool:
        col, checked_means_fixed = self._state_column()
        if col is None:
            return False
        widget = self._table.cellWidget(row, col)
        if isinstance(widget, QCheckBox):
            if id(widget) not in self._hooked:
                self._hooked.add(id(widget))
                widget.toggled.connect(lambda *_a: self.refresh())
            checked = widget.isChecked()
        else:
            item = self._table.item(row, col)
            if item is None or not (item.flags() & Qt.ItemFlag.ItemIsUserCheckable):
                return False
            checked = item.checkState() == Qt.CheckState.Checked
        return checked if checked_means_fixed else not checked

    def refresh(self) -> None:
        import shiboken6

        # model signals can still arrive while the table is being destroyed
        if self._busy or not shiboken6.isValid(self._table) or not shiboken6.isValid(self):
            return
        self._busy = True
        try:
            model = self._table.model()
            model.blockSignals(True)
            try:
                for row in range(self._table.rowCount()):
                    apply_row_state(self._table, row, FIXED if self.is_fixed(row) else FITTED)
            finally:
                model.blockSignals(False)
            self._table.viewport().update()
        finally:
            self._busy = False


def fit_columns(table: QTableWidget, *, min_chars: int = 7) -> None:
    """Columns as wide as their contents (and header), never narrower than ``min_chars``
    digits; the last column takes the remaining width."""
    header = table.horizontalHeader()
    header.setMinimumSectionSize(table.fontMetrics().horizontalAdvance("0" * min_chars) + 12)
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    header.setStretchLastSection(True)


def style_parameter_table(table: QTableWidget) -> ParameterTableStyler:
    style_table(table, select="items")
    fit_columns(table)
    styler = getattr(table, "_hm_param_styler", None)
    if styler is None:
        styler = ParameterTableStyler(table)
        table._hm_param_styler = styler
    return styler


__all__ = [
    "FITTED", "FIXED", "AT_BOUND", "UNDEFINED", "STATE_TOOLTIPS", "NumericAlignDelegate", "ParameterTableStyler",
    "apply_row_state", "fit_columns", "is_numeric_text", "row_state", "style_parameter_table", "style_table",
]
