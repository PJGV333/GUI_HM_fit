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
  and when the window is resized. Once the user drags the splitter, that width is kept
  (it only grows if the content needs more).
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtWidgets import QGroupBox, QLabel, QScrollArea, QSizePolicy, QSplitter, QToolButton, QVBoxLayout, QWidget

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
        if self._splitter.isVisible():
            fit_left_panel(self._splitter, self._scroll, user_width=self.user_width)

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


__all__ = ["make_collapsible", "make_path_label", "fit_left_panel", "fit_left_panel_on_first_show", "left_panel_target", "needed_width", "setup_left_panel"]
