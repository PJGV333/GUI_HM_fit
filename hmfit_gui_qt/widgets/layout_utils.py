# SPDX-License-Identifier: GPL-3.0-or-later
"""Layout helpers shared by the four module tabs.

``setup_left_panel`` gives every module the same left column:

* the scrollable settings (DATA / INPUT and the Model / Optimization / Plots / Errors
  sub-tabs) on top, and the ActionsBar pinned below it, outside the scroll area, so that
  Process Data and Cancel are always visible;
* a width that follows the content: the panel grows to the width its controls need (no
  horizontal scroll bar, nothing cut) and takes at least ``MIN_FRACTION`` of the window on
  large screens, but never more than ``MAX_FRACTION``, so the plot keeps the main role.
  The width is re-checked when the content changes (a file is loaded, a table fills in)
  and when the window is resized, but only until the user drags the splitter: from then
  on the user's width is kept exactly (QSplitter itself keeps each pane above its
  minimum), and neither content changes nor plots move the divider back.

``ModuleLayout`` adds per-module persistence (QSettings, stored as fractions so it adapts
to another monitor) and the reversible Maximize plot / Maximize results / Restore layout
actions. ``FlowLayout``, ``ElidedLabel``, ``relax_combo`` and ``fit_hidden_pages`` keep
controls from imposing large minimum widths (see docs/RESPONSIVE_GUI.md).
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QSettings, QSize, Qt, QTimer
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (QComboBox, QGridLayout, QHBoxLayout, QGroupBox, QLabel, QLayout, QScrollArea, QSizePolicy, QSplitter,
                               QStyle, QTabWidget, QToolButton, QVBoxLayout, QWidget, QWidgetItem)

from hmfit_gui_qt.style.tokens import SPACE_M

MIN_FRACTION = 0.30
MAX_FRACTION = 0.55
COMFORT_PX = 8


def needed_width(scroll: QScrollArea) -> int:
    content = scroll.widget()
    if content is None:
        return 0
    return (
        content.minimumSizeHint().width()
        + scroll.verticalScrollBar().sizeHint().width()
        + 2 * scroll.frameWidth()
        + COMFORT_PX
    )


def left_panel_target(splitter: QSplitter, scroll: QScrollArea, *, user_width: int | None = None,
                      max_fraction: float = MAX_FRACTION, min_fraction: float = MIN_FRACTION) -> int | None:
    """Width of the left panel: what the content needs, at least ``min_fraction`` of the
    window (or the width the user chose with the splitter), at most ``max_fraction``."""
    sizes = splitter.sizes()
    total = int(sum(sizes))
    if total <= 0 or len(sizes) < 2 or scroll.widget() is None:
        return None
    floor = int(min_fraction * total) if user_width is None else int(user_width)
    return min(max(needed_width(scroll), floor), int(max_fraction * total))


def fit_left_panel(splitter: QSplitter, scroll: QScrollArea, *, user_width: int | None = None,
                   max_fraction: float = MAX_FRACTION, min_fraction: float = MIN_FRACTION) -> None:
    target = left_panel_target(splitter, scroll, user_width=user_width,
                               max_fraction=max_fraction, min_fraction=min_fraction)
    sizes = splitter.sizes()
    if target is None or sizes[0] == target:
        return
    total = int(sum(sizes))
    splitter.setSizes([target, total - target] + [0] * (len(sizes) - 2))


class _LeftPanelFitter(QObject):
    """Keeps the width fitted; a splitter drag by the user becomes the new floor."""

    def __init__(self, tab: QWidget, splitter: QSplitter, scroll: QScrollArea) -> None:
        super().__init__(tab)
        self._splitter, self._scroll = splitter, scroll
        self._pending = False
        self.user_width: int | None = None
        tab.installEventFilter(self)
        splitter.installEventFilter(self)
        if scroll.widget() is not None:
            scroll.widget().installEventFilter(self)
        splitter.splitterMoved.connect(self._on_user_moved)

    def _on_user_moved(self, *_args) -> None:
        self.user_width = self._splitter.sizes()[0]

    def schedule(self) -> None:
        if not self._pending:
            self._pending = True
            # With ``self`` as context Qt drops the call if the panel is destroyed first.
            QTimer.singleShot(0, self, self._run)

    def _run(self) -> None:
        import shiboken6

        self._pending = False
        if not (shiboken6.isValid(self._splitter) and shiboken6.isValid(self._scroll)):
            return
        # After a manual drag (or a restored preference) the user's width is final: no
        # automatic fitting can move the divider back.
        if self.user_width is not None:
            return
        if self._splitter.isVisible():
            fit_left_panel(self._splitter, self._scroll)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        if event.type() in (QEvent.Type.Show, QEvent.Type.LayoutRequest, QEvent.Type.Resize):
            self.schedule()
        return False


def setup_left_panel(tab: QWidget, splitter: QSplitter, scroll: QScrollArea,
                     actions_bar: QWidget | None = None) -> QWidget:
    """Pin ``actions_bar`` below ``scroll`` in the splitter and keep the width fitted."""
    panel: QWidget = scroll
    if actions_bar is not None:
        index = max(0, splitter.indexOf(scroll))
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, SPACE_M, SPACE_M)
        layout.setSpacing(0)
        splitter.insertWidget(index, panel)
        layout.addWidget(scroll, 1)          # reparented: leaves the splitter, stays alive
        layout.addWidget(actions_bar)
    tab._left_panel = panel
    tab._left_scroll = scroll
    tab._left_panel_fitter = _LeftPanelFitter(tab, splitter, scroll)
    return panel


class _CornerButton(QObject):
    """Keeps a button in the top-right corner of a group box, on the title line."""

    def __init__(self, group: QGroupBox, button: QToolButton) -> None:
        super().__init__(group)
        self._group, self._button = group, button
        group.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self._button.adjustSize()
            self._button.move(self._group.width() - self._button.width() - SPACE_M, 0)
            self._button.raise_()
        return False


def make_collapsible(group: QGroupBox, *, collapsed: bool = False) -> QToolButton:
    """Let the user fold a section (e.g. DATA / INPUT) to give room to the sub-tabs.

    The section's contents move into an inner widget that is hidden or shown; nothing is
    disabled and no state is lost. The toggle sits on the title line (no extra height).
    """
    from hmfit_gui_qt.style.icons import set_icon

    inner = QWidget(group)
    old_layout = group.layout()
    if old_layout is not None:
        inner.setLayout(old_layout)          # Qt moves the layout and its widgets
    outer = QVBoxLayout(group)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.addWidget(inner)
    button = QToolButton(group)
    button.setAutoRaise(True)
    button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    button.setCursor(Qt.CursorShape.PointingHandCursor)

    def apply(fold: bool) -> None:
        inner.setVisible(not fold)
        button.setText("Show" if fold else "Hide")
        set_icon(button, "next" if fold else "collapse")
        button.setToolTip(("Show" if fold else "Hide") + f" the {group.title()} section")
        button.adjustSize()
        button.move(group.width() - button.width() - SPACE_M, 0)

    button.clicked.connect(lambda: apply(inner.isVisible()))
    group._collapse_corner = _CornerButton(group, button)
    group._collapse_inner = inner
    group._collapse_button = button
    apply(collapsed)
    return button


class _PathLabelFilter(QObject):
    def eventFilter(self, label, event) -> bool:  # noqa: N802 (Qt API)
        if event.type() in (QEvent.Type.Paint, QEvent.Type.Resize):
            text = label.text()
            fits = label.fontMetrics().horizontalAdvance(text) <= label.contentsRect().width()
            align = Qt.AlignmentFlag.AlignLeft if fits else Qt.AlignmentFlag.AlignRight
            if label.alignment() & (Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignRight) != align:
                label.setAlignment(align | Qt.AlignmentFlag.AlignVCenter)
            tip = "" if fits else text
            if label.toolTip() != tip:
                label.setToolTip(tip)
        return False


def make_path_label(label: QLabel) -> None:
    """A label showing a file path never forces the panel wider: when the path does not
    fit, its end (the file name) stays visible and the full path is in the tooltip.
    The label's text is unchanged."""
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    label.setMinimumWidth(60)
    label._path_filter = _PathLabelFilter(label)
    label.installEventFilter(label._path_filter)


def fit_left_panel_on_first_show(tab: QWidget, splitter: QSplitter, scroll: QScrollArea) -> None:
    """Width fitting only (kept for callers without an ActionsBar)."""
    setup_left_panel(tab, splitter, scroll, None)



def reflow_label_grid(grid: QGridLayout, pairs_per_row: int = 2, wide_span: int = 4) -> None:
    """Rearrange a label/field grid into ``pairs_per_row`` pairs per row (in place).

    Each original row is read left to right; a QLabel starts a pair and the widgets that
    follow it are its field (several fields share one cell). A field that spanned at least
    ``wide_span`` columns, and an unlabelled widget at the start of a row (a check box
    spanning the row), get a row of their own. The widgets, their visibility and their
    signals are untouched; only the grid positions change.
    """
    from PySide6.QtWidgets import QLabel as _QLabel

    entries = []
    for i in range(grid.count()):
        item = grid.itemAt(i)
        r, c, rs, cs = grid.getItemPosition(i)
        entries.append((r, c, cs, item.widget()))
    if any(w is None for *_x, w in entries):
        return  # nested layouts: leave the grid as it is
    rows: dict[int, list[tuple[int, int, QWidget]]] = {}
    for r, c, cs, w in entries:
        rows.setdefault(r, []).append((c, cs, w))
    units: list[tuple[QWidget | None, list[QWidget], bool]] = []
    for r in sorted(rows):
        current: list = []
        for c, cs, w in sorted(rows[r], key=lambda t: t[0]):
            if isinstance(w, _QLabel):
                current = [w, [], False]
                units.append(current)
            elif current:
                current[1].append(w)
                current[2] = current[2] or cs >= wide_span
            else:
                units.append([None, [w], True])
        current = []
    for _r, _c, _cs, w in entries:
        grid.removeWidget(w)
    for c in range(grid.columnCount()):
        grid.setColumnStretch(c, 0)
    cols = 2 * pairs_per_row
    for k in range(pairs_per_row):
        grid.setColumnStretch(2 * k + 1, 1)
    row, slot = 0, 0
    for label, fields, wide in units:
        if wide and slot:
            row, slot = row + 1, 0
        col = 2 * slot
        if label is not None:
            grid.addWidget(label, row, col)
        target_col = col + 1 if label is not None else col
        span = (cols - target_col) if wide else 1
        if len(fields) == 1:
            grid.addWidget(fields[0], row, target_col, 1, span)
        else:
            box = QHBoxLayout()
            box.setContentsMargins(0, 0, 0, 0)
            for f in fields:
                box.addWidget(f, 1)
            grid.addLayout(box, row, target_col, 1, span)
        if wide:
            row, slot = row + 1, 0
        else:
            slot += 1
            if slot >= pairs_per_row:
                row, slot = row + 1, 0


def row_to_flow(parent_layout, row) -> "FlowLayout | None":
    """Replace the horizontal ``row`` (already in ``parent_layout``) by a wrapping row.

    A label and the control after it stay together (one unit that wraps as a whole);
    stretches are dropped. Widgets keep their objects, signals and visibility.
    """
    from PySide6.QtWidgets import QLabel as _QLabel

    index = next((i for i in range(parent_layout.count()) if parent_layout.itemAt(i).layout() is row), -1)
    if index < 0:
        return None
    host = parent_layout.parentWidget()
    widgets = [row.itemAt(i).widget() for i in range(row.count()) if row.itemAt(i).widget() is not None]
    flow = FlowLayout(spacing=SPACE_M)
    pending: QWidget | None = None
    for w in widgets:
        row.removeWidget(w)
        if isinstance(w, _QLabel) and pending is None:
            pending = w
            continue
        if pending is not None:
            unit = QWidget(host)
            box = QHBoxLayout(unit)
            box.setContentsMargins(0, 0, 0, 0)
            box.setSpacing(4)
            box.addWidget(pending)
            box.addWidget(w)
            # the unit follows its field: hidden together, shown together
            _follow_visibility(unit, w)
            flow.addWidget(unit)
            pending = None
        else:
            flow.addWidget(w)
    if pending is not None:
        flow.addWidget(pending)
    parent_layout.takeAt(index)
    parent_layout.insertLayout(index, flow)
    row.setParent(None)
    return flow


class _VisibilityFollower(QObject):
    def __init__(self, unit: QWidget, field: QWidget) -> None:
        super().__init__(unit)
        self._unit = unit
        field.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        if event.type() == QEvent.Type.HideToParent:
            self._unit.setVisible(False)
        elif event.type() == QEvent.Type.ShowToParent:
            self._unit.setVisible(True)
        return False


def _follow_visibility(unit: QWidget, field: QWidget) -> None:
    _VisibilityFollower(unit, field)


__all__ = [
    "row_to_flow",
    "reflow_label_grid","FlowLayout", "ElidedLabel", "ModuleLayout", "relax_combo", "relax_combos", "fit_hidden_pages", "make_collapsible", "make_path_label", "fit_left_panel", "fit_left_panel_on_first_show", "left_panel_target", "needed_width", "setup_left_panel"]


# --------------------------------------------------------------------------- flow layout
class FlowLayout(QLayout):
    """Left-to-right layout that wraps onto new lines: its minimum width is that of the
    widest item, so a row of controls never forces its panel wider. Hidden widgets take
    no space."""

    def __init__(self, parent: QWidget | None = None, *, spacing: int = 6, line_spacing: int = 4) -> None:
        super().__init__(parent)
        self._items: list = []
        self._h, self._v = spacing, line_spacing
        self._width: int | None = None        # width of the last geometry
        self._wrapped_h = 0                   # height the items take at that width
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:  # noqa: N802 (Qt API)
        self._items.append(item)

    def addWidget(self, widget: QWidget) -> None:  # noqa: N802 (Qt API)
        self.addChildWidget(widget)
        self.addItem(QWidgetItem(widget))
        self.invalidate()

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):  # noqa: N802 (Qt API)
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):  # noqa: N802 (Qt API)
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):  # noqa: N802 (Qt API)
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 (Qt API)
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 (Qt API)
        return self._do_layout(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802 (Qt API)
        super().setGeometry(rect)
        height = self._do_layout(rect, apply=True)
        self._width = rect.width()
        if height != self._wrapped_h:
            # The minimum height follows the lines actually used (see minimumSize); ask the
            # parent layout to account for it once this pass is over.
            self._wrapped_h = height
            QTimer.singleShot(0, self, self.invalidate)

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        w = h = 0
        for item in self._visible():
            hint = item.sizeHint()
            w += hint.width() + (self._h if w else 0)
            h = max(h, hint.height())
        m = self.contentsMargins()
        return QSize(w + m.left() + m.right(), h + m.top() + m.bottom())

    def minimumSize(self) -> QSize:  # noqa: N802 (Qt API)
        size = QSize()
        for item in self._visible():
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        size += QSize(m.left() + m.right(), m.top() + m.bottom())
        # Wrapped onto several lines, the row needs them all: parent layouts (which ignore
        # height-for-width inside scroll areas and splitters) must not take them from the
        # controls below.
        if self._width is not None and self._width > 0:
            size.setHeight(max(size.height(), self.heightForWidth(self._width)))
        return size

    def _visible(self):
        return [i for i in self._items if not (i.widget() is not None and i.widget().isHidden())]

    def _do_layout(self, rect: QRect, *, apply: bool) -> int:
        m = self.contentsMargins()
        area = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, line_h = area.x(), area.y(), 0
        for item in self._visible():
            hint = item.sizeHint()
            w = min(hint.width(), max(area.width(), item.minimumSize().width()))
            if x > area.x() and x + w > area.right() + 1:
                x, y = area.x(), y + line_h + self._v
                line_h = 0
            if apply:
                item.setGeometry(QRect(QPoint(x, y), QSize(w, hint.height())))
            x += w + self._h
            line_h = max(line_h, hint.height())
        return y + line_h - rect.y() + m.bottom()


class ElidedLabel(QLabel):
    """One-line label that elides its text instead of imposing its width; the full text
    is in the tooltip when it does not fit. ``text()`` is always the full text."""

    def __init__(self, text: str = "", parent: QWidget | None = None, *, mode=Qt.TextElideMode.ElideRight) -> None:
        super().__init__(text, parent)
        self._mode = mode
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(40)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        return QSize(40, super().minimumSizeHint().height())

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt API)
        painter = QPainter(self)
        rect = self.contentsRect()
        text = self.fontMetrics().elidedText(self.text(), self._mode, rect.width())
        tip = self.text() if text != self.text() else ""
        if self.toolTip() != tip and not getattr(self, "_fixed_tip", False):
            self.setToolTip(tip)
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.drawText(rect, int(self.alignment() | Qt.AlignmentFlag.AlignVCenter), text)


# --------------------------------------------------------------------------- relaxing minimum widths
class _ComboPopupWidth(QObject):
    def __init__(self, combo: QComboBox) -> None:
        super().__init__(combo)
        self._combo = combo
        model = combo.model()
        for sig in (model.rowsInserted, model.rowsRemoved, model.modelReset, model.dataChanged):
            sig.connect(self.update)
        self.update()

    def update(self, *_args) -> None:
        view = self._combo.view()
        width = view.sizeHintForColumn(0) + self._combo.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent) + 16
        view.setMinimumWidth(max(width, 0))


def relax_combo(combo: QComboBox, min_chars: int = 10) -> None:
    """The closed combo needs only ``min_chars`` characters (elided, full text in the
    tooltip); its popup still shows every item in full."""
    if getattr(combo, "_hm_relaxed", False):
        return
    combo._hm_relaxed = True
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(min_chars)
    policy = combo.sizePolicy()
    policy.setHorizontalPolicy(QSizePolicy.Policy.Expanding if policy.horizontalPolicy() != QSizePolicy.Policy.Fixed
                               else QSizePolicy.Policy.Fixed)
    combo.setSizePolicy(policy)
    combo._hm_popup = _ComboPopupWidth(combo)

    def sync_tip(*_a) -> None:
        if not combo.toolTip() or getattr(combo, "_hm_auto_tip", False):
            combo._hm_auto_tip = True
            combo.setToolTip(combo.currentText())

    combo.currentTextChanged.connect(sync_tip)
    sync_tip()


def relax_combos(root: QWidget, min_chars: int = 10) -> None:
    for combo in root.findChildren(QComboBox):
        relax_combo(combo, min_chars)


class _HiddenPages(QObject):
    def __init__(self, tabs: QTabWidget) -> None:
        super().__init__(tabs)
        self._tabs = tabs
        tabs.currentChanged.connect(self.apply)
        self.apply(tabs.currentIndex())

    def apply(self, index: int) -> None:
        for i in range(self._tabs.count()):
            page = self._tabs.widget(i)
            policy = QSizePolicy.Policy.Preferred if i == index else QSizePolicy.Policy.Ignored
            page.setSizePolicy(policy, policy)
            page.updateGeometry()
        self._tabs.updateGeometry()


def fit_hidden_pages(tabs: QTabWidget) -> None:
    """A tab widget is only as wide as its *current* page needs (Qt otherwise uses the
    widest page, hidden ones included)."""
    if getattr(tabs, "_hm_pages", None) is None:
        tabs._hm_pages = _HiddenPages(tabs)


# --------------------------------------------------------------------------- module layout
SETTINGS_PREFIX = "layout"


class ModuleLayout(QObject):
    """Splitter preferences of one module and the reversible maximize actions.

    Stored per module in QSettings as fractions (left panel share of the window, plot
    share of the right area), so a layout saved on one monitor is adapted to another and
    can never place a pane outside the window. Reset Calculation does not touch them.
    """

    DEFAULT_PLOT_FRACTION = 0.62

    def __init__(self, tab: QWidget, key: str, main: QSplitter, right: QSplitter | None,
                 settings: QSettings | None = None) -> None:
        super().__init__(tab)
        self._tab, self.key, self.main, self.right = tab, key, main, right
        self._settings = settings
        self._saved_sizes: tuple[list[int], list[int] | None] | None = None
        self.maximized: str | None = None
        self._restoring = False
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(400)
        self._save_timer.timeout.connect(self.save)
        main.splitterMoved.connect(self._on_moved)
        if right is not None:
            right.splitterMoved.connect(self._on_moved)
            for i in range(right.count()):
                right.setCollapsible(i, False)
        self._restored = False
        tab.installEventFilter(self)

    def settings(self) -> QSettings:
        return self._settings if self._settings is not None else QSettings()

    def _k(self, name: str) -> str:
        return f"{SETTINGS_PREFIX}/{self.key}/{name}"

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        if event.type() == QEvent.Type.Show and not self._restored:
            self._restored = True
            QTimer.singleShot(0, self, self.restore)
        return False

    def _on_moved(self, *_args) -> None:
        if self._restoring:
            return
        if self.maximized is None:
            self._save_timer.start()

    # ---- persistence ----
    def save(self) -> None:
        if self.maximized is not None:
            return
        s = self.settings()
        sizes = self.main.sizes()
        total = sum(sizes)
        if total > 0 and len(sizes) >= 2:
            s.setValue(self._k("left_fraction"), sizes[0] / total)
        if self.right is not None:
            rs = self.right.sizes()
            rt = sum(rs)
            if rt > 0 and len(rs) >= 2:
                s.setValue(self._k("plot_fraction"), rs[0] / rt)

    def _fraction(self, name: str) -> float | None:
        value = self.settings().value(self._k(name))
        try:
            f = float(value)
        except (TypeError, ValueError):
            return None
        return f if 0.05 <= f <= 0.95 else None

    def restore(self) -> None:
        """Apply the stored preferences, clamped to the current window."""
        import shiboken6

        if not (shiboken6.isValid(self.main) and self.main.isVisible()):
            return
        self._restoring = True
        try:
            left = self._fraction("left_fraction")
            if left is not None:
                total = sum(self.main.sizes())
                width = int(round(left * total))
                fitter = getattr(self._tab, "_left_panel_fitter", None)
                self.main.setSizes([width, total - width] + [0] * (self.main.count() - 2))
                if fitter is not None:
                    fitter.user_width = self.main.sizes()[0]
            plot = self._fraction("plot_fraction")
            if plot is not None and self.right is not None:
                rt = sum(self.right.sizes())
                h = int(round(plot * rt))
                self.right.setSizes([h, rt - h])
                if hasattr(self._tab, "_auto_bottom"):
                    self._tab._auto_bottom = False
        finally:
            self._restoring = False

    # ---- maximize / restore ----
    def _remember(self) -> None:
        if self.maximized is None:
            self._saved_sizes = (self.main.sizes(), self.right.sizes() if self.right is not None else None)

    def _apply_right(self, plot_share: float | None) -> None:
        if self.right is None:
            return
        total = sum(self.right.sizes())
        if plot_share is None:
            return
        bottom_min = self.right.widget(1).minimumSizeHint().height() if self.right.count() > 1 else 0
        top_min = self.right.widget(0).minimumSizeHint().height()
        if plot_share >= 1.0:
            self.right.setSizes([total - bottom_min, bottom_min])
        else:
            self.right.setSizes([top_min, total - top_min])

    def toggle_maximize(self, target: str) -> None:
        """``target`` is 'plot' or 'results'; the same action again restores the previous
        proportions."""
        if self.maximized == target:
            self.restore_previous()
            return
        if self.maximized is not None:
            self.restore_previous()
        self._remember()
        self._restoring = True
        try:
            self._apply_right(1.0 if target == "plot" else 0.0)
        finally:
            self._restoring = False
        self.maximized = target

    def restore_previous(self) -> None:
        if self._saved_sizes is not None:
            self._restoring = True
            try:
                main, right = self._saved_sizes
                self.main.setSizes(main)
                if right is not None and self.right is not None:
                    self.right.setSizes(right)
            finally:
                self._restoring = False
        self.maximized = None
        self._saved_sizes = None

    def restore_default(self) -> None:
        """A functional initial layout (and forget the stored preferences)."""
        s = self.settings()
        s.remove(f"{SETTINGS_PREFIX}/{self.key}")
        self.maximized = None
        self._saved_sizes = None
        input_split = getattr(self._tab, "_input_split", None)
        if input_split is not None:
            input_split.restore_default()
        fitter = getattr(self._tab, "_left_panel_fitter", None)
        if fitter is not None:
            fitter.user_width = None
        self._restoring = True
        try:
            total = sum(self.main.sizes())
            scroll = getattr(self._tab, "_left_scroll", None)
            target = left_panel_target(self.main, scroll) if scroll is not None else None
            if target is None:
                target = int(0.38 * total)
            self.main.setSizes([target, total - target] + [0] * (self.main.count() - 2))
            if self.right is not None:
                rt = sum(self.right.sizes())
                h = int(round(self.DEFAULT_PLOT_FRACTION * rt))
                self.right.setSizes([h, rt - h])
            if hasattr(self._tab, "_auto_bottom"):
                self._tab._auto_bottom = True
        finally:
            self._restoring = False
