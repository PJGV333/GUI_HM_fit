"""Console shared by every module tab.

Messages carry a kind (``MessageKind``) so that their presentation can later be changed
in one place (``LogConsole.format_message``) without touching the tabs.  In this phase the
presentation is unchanged: the text is written as before, and the kind is recorded.
"""
from __future__ import annotations

from PySide6 import QtGui
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QPlainTextEdit


class MessageKind:
    INFO = "info"            # state changes, "Ready", file loaded, export done
    PROGRESS = "progress"    # messages streamed by the worker while fitting
    WARNING = "warning"      # anything the user must read before trusting a result
    ERROR = "error"          # failures (fit, configuration, export)
    RESULT = "result"        # the fit report (results_text) and final summaries
    DIAGNOSTIC = "diagnostic"  # technical detail (stability diagnostics, buffering stats)

    ALL = (INFO, PROGRESS, WARNING, ERROR, RESULT, DIAGNOSTIC)


_ERROR_TOKENS = ("error", "traceback", "failed")
_WARNING_TOKENS = ("warning", "not reliable", "advertencia")


def classify_message(text: str) -> str:
    """Kind of a message written through the legacy ``append_text`` call."""
    head = str(text or "").lstrip().lower()[:200]
    if head.startswith(("error", "fit error", "config error")) or any(t in head[:40] for t in _ERROR_TOKENS):
        return MessageKind.ERROR
    if any(t in head for t in _WARNING_TOKENS):
        return MessageKind.WARNING
    return MessageKind.INFO


class LogConsole(QPlainTextEdit):
    MAX_ENTRIES = 5000

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self._autoscroll = True
        self._entries: list[tuple[str, str]] = []

        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
        font.setPointSize(10)
        self.setFont(font)
        self.setStyleSheet(
            """
QPlainTextEdit {
  background: #0f111a;
  color: #e6e6e6;
  border: 1px solid #333;
}
"""
        )

    def set_autoscroll(self, enabled: bool) -> None:
        self._autoscroll = bool(enabled)

    # ---- presentation hook (one place for future colours, prefixes, filtering) ----
    def format_message(self, kind: str, text: str) -> str:  # noqa: ARG002 - kind used by later phases
        return str(text)

    # ---- writing ----
    def append_message(self, text: str, kind: str = MessageKind.INFO) -> None:
        kind = kind if kind in MessageKind.ALL else MessageKind.INFO
        self._entries.append((kind, str(text)))
        if len(self._entries) > self.MAX_ENTRIES:
            del self._entries[: len(self._entries) - self.MAX_ENTRIES]
        self.appendPlainText(self.format_message(kind, str(text)))
        if self._autoscroll:
            self.moveCursor(QTextCursor.MoveOperation.End)
            self.ensureCursorVisible()

    def append_text(self, text: str) -> None:
        """Legacy entry point: the kind is inferred from the text."""
        self.append_message(text, classify_message(str(text)))

    def info(self, text: str) -> None:
        self.append_message(text, MessageKind.INFO)

    def progress(self, text: str) -> None:
        self.append_message(text, MessageKind.PROGRESS)

    def warning(self, text: str) -> None:
        self.append_message(text, MessageKind.WARNING)

    def error(self, text: str) -> None:
        self.append_message(text, MessageKind.ERROR)

    def result(self, text: str) -> None:
        self.append_message(text, MessageKind.RESULT)

    def diagnostic(self, text: str) -> None:
        self.append_message(text, MessageKind.DIAGNOSTIC)

    # ---- reading ----
    def entries(self, kind: str | None = None) -> list[tuple[str, str]]:
        return [e for e in self._entries if kind is None or e[0] == kind]

    def clear(self) -> None:  # noqa: D401 - Qt slot
        self._entries.clear()
        super().clear()
