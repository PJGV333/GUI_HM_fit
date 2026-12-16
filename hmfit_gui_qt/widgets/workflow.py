# SPDX-License-Identifier: GPL-3.0-or-later
"""Workflow guidance shared by the technique modules.

``WorkflowBar`` shows the stages of an analysis (data, model, conditions, parameters,
results) as buttons with their state, so a first-time user sees what is done and what is
missing while an experienced user can jump to any stage. ``ReadinessBanner`` names the
first thing still missing before a fit and offers the action that completes it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QWidget,
)

from hmfit_gui_qt.style.theme import current_tokens, follow_theme


@dataclass(frozen=True)
class SemanticColors:
    """Colours of the workflow widgets, taken from the shared design tokens.

    ``ok`` is the plain text colour on purpose: a completed stage or a finished fit is
    never shown in green (see hmfit_gui_qt.style.tokens).
    """

    text: str
    muted: str
    border: str
    surface: str
    accent: str
    ok: str
    warn: str
    warn_bg: str
    warn_border: str
    error: str
    error_bg: str
    info: str
    info_bg: str
    info_border: str


def semantic_colors(_widget: QWidget | None = None) -> SemanticColors:
    t = current_tokens()
    return SemanticColors(
        text=t.text, muted=t.text_muted, border=t.border, surface=t.base, accent=t.accent,
        ok=t.text, warn=t.warning, warn_bg=t.warning_bg, warn_border=t.warning,
        error=t.error, error_bg=t.error_bg, info=t.info, info_bg=t.info_bg, info_border=t.border,
    )

# Step states, in the order a stage normally goes through them.
IDLE = "idle"            # not reachable yet (depends on an earlier stage)
TODO = "todo"            # reachable, nothing entered yet
ATTENTION = "attention"  # something here blocks the fit
DONE = "done"            # complete
WARN = "warn"            # complete, with warnings worth reading
BUSY = "busy"            # running

_GLYPH = {IDLE: "○", TODO: "○", ATTENTION: "!", DONE: "✓", WARN: "⚠", BUSY: "…"}


@dataclass
class Issue:
    """Something that prevents fitting, and the action that resolves it."""

    step: str
    message: str
    action_text: str
    action: Callable[[], None]


def _set_style_once(widget: QWidget, style: str) -> None:
    """Set a style sheet only when it changes: a new sheet emits PaletteChange again."""
    if widget.styleSheet() != style:
        widget.setStyleSheet(style)


class _StepButton(QToolButton):
    def __init__(self, key: str, index: int, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.key = key
        self._index = index
        self._title = title
        self._status = ""
        self._state = IDLE
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAutoRaise(True)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._refresh()

    def set_state(self, state: str, status: str) -> None:
        self._state = state
        self._status = status
        self.setProperty("stepState", state)
        self._refresh()
        self.style().unpolish(self)
        self.style().polish(self)

    def state(self) -> str:
        return self._state

    def status(self) -> str:
        return self._status

    def _refresh(self) -> None:
        glyph = _GLYPH.get(self._state, "○")
        self.setText(f"{glyph}  {self._index}. {self._title}\n{self._status}")
        self.setToolTip(f"{self._title}: {self._status}\nClick to go to this stage.")

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        hint = super().sizeHint()
        return QSize(max(hint.width(), 118), max(hint.height(), 40))


class WorkflowBar(QFrame):
    step_clicked = Signal(str)

    def __init__(self, steps: list[tuple[str, str]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("workflowBar")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(2)
        self._buttons: dict[str, _StepButton] = {}
        for idx, (key, title) in enumerate(steps, 1):
            if idx > 1:
                sep = QLabel("›", self)
                sep.setObjectName("workflowSep")
                layout.addWidget(sep)
            btn = _StepButton(key, idx, title, self)
            btn.clicked.connect(lambda _c=False, k=key: self.step_clicked.emit(k))
            self._buttons[key] = btn
            layout.addWidget(btn)
        layout.addStretch(1)
        self._trailing = QHBoxLayout()
        self._trailing.setSpacing(6)
        layout.addLayout(self._trailing)
        self._apply_style()
        follow_theme(self, self._apply_style)

    def add_trailing_widget(self, widget: QWidget) -> None:
        self._trailing.addWidget(widget)

    def set_step(self, key: str, state: str, status: str) -> None:
        btn = self._buttons.get(key)
        if btn is not None:
            btn.set_state(state, status)

    def step_button(self, key: str) -> _StepButton | None:
        return self._buttons.get(key)

    def _apply_style(self, _tokens=None) -> None:
        c = semantic_colors(self)
        _set_style_once(
            self,
            f"""
QFrame#workflowBar {{ border-bottom: 1px solid {c.border}; }}
QLabel#workflowSep {{ color: {c.muted}; padding: 0 2px; }}
QToolButton {{ text-align: left; padding: 3px 10px; border-radius: 6px;
               border: 1px solid transparent; color: {c.muted}; }}
QToolButton:hover {{ border-color: {c.border}; }}
QToolButton[stepState="todo"] {{ color: {c.text}; }}
QToolButton[stepState="done"] {{ color: {c.text}; }}
QToolButton[stepState="busy"] {{ color: {c.accent}; }}
QToolButton[stepState="attention"] {{ color: {c.error}; background: {c.error_bg};
                                     border-color: {c.error}; }}
QToolButton[stepState="warn"] {{ color: {c.warn}; background: {c.warn_bg};
                                border-color: {c.warn_border}; }}
"""
        )


class ReadinessBanner(QFrame):
    """One line naming what is missing before a fit, with the action that completes it."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("readinessBanner")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 5, 8, 5)
        layout.setSpacing(10)
        self.lbl_icon = QLabel("→", self)
        layout.addWidget(self.lbl_icon)
        self.lbl_message = QLabel("", self)
        self.lbl_message.setWordWrap(True)
        layout.addWidget(self.lbl_message, 1)
        self.lbl_more = QLabel("", self)
        layout.addWidget(self.lbl_more)
        self.btn_action = QPushButton("", self)
        self.btn_action.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_action.clicked.connect(self._run_action)
        layout.addWidget(self.btn_action)
        self._action: Callable[[], None] | None = None
        self._issue: Issue | None = None
        self._apply_style()
        follow_theme(self, self._apply_style)
        self.setVisible(False)

    @property
    def issue(self) -> Issue | None:
        return self._issue

    def show_issue(self, issue: Issue | None, *, remaining: int = 0, prefix: str = "To fit:") -> None:
        self._issue = issue
        if issue is None:
            self._action = None
            self.setVisible(False)
            return
        self.lbl_message.setText(f"<b>{prefix}</b> {issue.message}")
        self.lbl_more.setText(f"+{remaining} more" if remaining > 0 else "")
        self.lbl_more.setVisible(remaining > 0)
        self.btn_action.setText(issue.action_text)
        self._action = issue.action
        self.setVisible(True)

    def _run_action(self) -> None:
        if self._action is not None:
            self._action()

    def _apply_style(self, _tokens=None) -> None:
        c = semantic_colors(self)
        _set_style_once(
            self,
            f"""
QFrame#readinessBanner {{ background: {c.info_bg}; border-bottom: 1px solid {c.info_border}; }}
QFrame#readinessBanner QLabel {{ color: {c.text}; background: transparent; }}
"""
        )
        _set_style_once(self.lbl_icon, f"color: {c.accent}; font-weight: 700;")
        _set_style_once(self.lbl_more, f"color: {c.muted};")


__all__ = [
    "ATTENTION",
    "BUSY",
    "DONE",
    "IDLE",
    "Issue",
    "ReadinessBanner",
    "TODO",
    "WARN",
    "WorkflowBar",
]
