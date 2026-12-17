"""Console shared by every module tab.

Every message is a typed entry (``MessageKind``) with its time. The view is rendered from
the entries:

    14:03:41  INFO    Config imported from /data/run3.json
    ── Fit #2 · Spectroscopy · started 14:03:52 ───────────────────────────
              data       spectro.xlsx
              optimizer  powell · Newton-Raphson
    14:03:52  RUN     Iteration 3 …
    14:03:55  RESULT  Constant | log10(K) ± SE …        (multi-line blocks keep their
                      …                                   alignment under the text column)
    14:03:55  WARN    Residuals are serially correlated …
    ── Fit #2 finished with 1 warning · 3.1 s ──────────────────────────────

* Each kind has a text tag (INFO, RUN, WARN, ERROR, RESULT, DIAG) and a theme colour, so it
  can be told apart without colour.
* Filters (progress messages, technical diagnostics, timestamps) change only the view;
  warnings, errors and results are always shown, and Copy / Save always export the whole
  log. Nothing is ever removed from the record except by Clear or the size limit.
* Size limit: at most ``MAX_ENTRIES`` entries are kept; the oldest ``TRIM`` are dropped at
  once, a notice says so, and the view is rebuilt from what is kept (view and record agree).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime

from PySide6 import QtGui
from PySide6.QtGui import QColor, QFont, QTextBlockFormat, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import QTextEdit


class MessageKind:
    INFO = "info"            # state changes, "Ready", file loaded, export done
    PROGRESS = "progress"    # messages streamed by the worker while fitting
    WARNING = "warning"      # anything the user must read before trusting a result
    ERROR = "error"          # failures (fit, configuration, export)
    RESULT = "result"        # the fit report (results_text) and final summaries
    DIAGNOSTIC = "diagnostic"  # technical detail (stability diagnostics, buffering stats)
    ITERATION = "iteration"    # optimizer iteration lines ("Iter 12: f(x)=...")

    ALL = (INFO, PROGRESS, WARNING, ERROR, RESULT, DIAGNOSTIC, ITERATION)
    ALWAYS_SHOWN = (WARNING, ERROR, RESULT)


TAGS = {
    MessageKind.INFO: "INFO",
    MessageKind.PROGRESS: "RUN",
    MessageKind.WARNING: "WARN",
    MessageKind.ERROR: "ERROR",
    MessageKind.RESULT: "RESULT",
    MessageKind.DIAGNOSTIC: "DIAG",
    MessageKind.ITERATION: "ITER",
}
_TOKEN_FOR_KIND = {
    MessageKind.INFO: "info",
    MessageKind.PROGRESS: "progress",
    MessageKind.WARNING: "warning",
    MessageKind.ERROR: "error",
    MessageKind.RESULT: "result",
    MessageKind.DIAGNOSTIC: "diagnostic",
    MessageKind.ITERATION: "progress",
}
TIME_WIDTH = 10   # "14:03:41  "
TAG_WIDTH = 8     # "RESULT  "

_ERROR_TOKENS = ("error", "traceback", "failed")
_WARNING_TOKENS = ("warning", "not reliable", "advertencia")


# Technical lines hidden unless "Technical details" is on (they stay in the history, Copy
# and Save): debug output, internal shapes and maps, routine preflight checks.
_TECHNICAL_PREFIXES = ("[debug]", "[ui]", "preflight", "stoichiometry map generated", "stoich_mat",
                       "timing (s)", "debug:", "[diag]", "shapes:", "using stoichiometry-based")


def is_technical_line(line: str) -> bool:
    head = str(line or "").strip().lower()
    return head.startswith(_TECHNICAL_PREFIXES) or "[debug]" in head[:40]


def is_iteration_line(line: str) -> bool:
    head = str(line or "").strip()
    return head.startswith("Iter ") and ":" in head[:16]


def classify_message(text: str) -> str:
    """Kind of a message written through the legacy ``append_text`` call (fallback only:
    the modules use the explicit methods)."""
    head = str(text or "").lstrip().lower()[:200]
    if head.startswith(("error", "fit error", "config error")) or any(t in head[:40] for t in _ERROR_TOKENS):
        return MessageKind.ERROR
    if any(t in head for t in _WARNING_TOKENS):
        return MessageKind.WARNING
    return MessageKind.INFO


@dataclass
class LogEntry:
    kind: str
    text: str
    stamp: float = field(default_factory=time.time)
    role: str = ""          # "" message, "header" / "footer" run rules, "config" summary lines

    def time_text(self) -> str:
        return datetime.fromtimestamp(self.stamp).strftime("%H:%M:%S")


class LogConsole(QTextEdit):
    MAX_ENTRIES = 50000
    TRIM = 2000

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setAcceptRichText(False)
        # Long lines wrap at the widget width; a hanging indent keeps wrapped and continuation
        # lines under the text column, so the times and tags stay a clean left column.
        self.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        self.setUndoRedoEnabled(False)
        self._autoscroll = True
        self._entries: list[LogEntry] = []
        self._dropped = 0
        self._show_progress = True
        self._show_diagnostics = True
        self._show_time = True
        self._show_iterations = True
        self._run_counter = 0

        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
        font.setPointSize(max(9, self.font().pointSize()))   # follows the desktop; never shrunk below 9 pt
        self.setFont(font)
        from hmfit_gui_qt.style.theme import follow_theme

        follow_theme(self, self._on_theme_changed)
        self._apply_colours()

    # ---- theme ----
    def _tokens(self):
        from hmfit_gui_qt.style.theme import current_tokens

        return current_tokens()

    def _apply_colours(self) -> None:
        t = self._tokens()
        self.setStyleSheet(
            f"QTextEdit {{ background: {t.console_bg}; color: {t.console_text}; "
            f"border: 1px solid {t.border}; selection-background-color: {t.selection}; "
            f"selection-color: {t.selection_text}; }}"
        )

    def _on_theme_changed(self, _tokens) -> None:
        self._apply_colours()
        self.rerender()

    # ---- options ----
    def set_autoscroll(self, enabled: bool) -> None:
        self._autoscroll = bool(enabled)

    def set_show_progress(self, show: bool) -> None:
        self._show_progress = bool(show)
        self.rerender()

    def set_show_diagnostics(self, show: bool) -> None:
        self._show_diagnostics = bool(show)
        self.rerender()

    def set_show_iterations(self, show: bool) -> None:
        self._show_iterations = bool(show)
        self.rerender()

    def set_show_timestamps(self, show: bool) -> None:
        self._show_time = bool(show)
        self.rerender()

    def is_visible_kind(self, kind: str) -> bool:
        if kind in MessageKind.ALWAYS_SHOWN:
            return True
        if kind == MessageKind.PROGRESS:
            return self._show_progress
        if kind == MessageKind.DIAGNOSTIC:
            return self._show_diagnostics
        if kind == MessageKind.ITERATION:
            return self._show_progress and self._show_iterations
        return True

    # ---- presentation hook ----
    def format_message(self, kind: str, text: str) -> str:  # noqa: ARG002 - kept for subclasses
        return str(text)

    def _formats(self) -> dict[str, QTextCharFormat]:
        t = self._tokens()

        def fmt(color: str, *, bold: bool = False, italic: bool = False) -> QTextCharFormat:
            f = QTextCharFormat()
            f.setForeground(QColor(color))
            if bold:
                f.setFontWeight(QFont.Weight.Bold)
            f.setFontItalic(italic)
            return f

        out = {
            "time": fmt(t.console_muted),
            "rule": fmt(t.console_muted),
            "header": fmt(t.info, bold=True),
            "config_key": fmt(t.console_muted),
            "config_value": fmt(t.console_text),
            "text": fmt(t.console_text),
        }
        for kind, token in _TOKEN_FOR_KIND.items():
            out[f"tag:{kind}"] = fmt(getattr(t, token), bold=True)
        out[f"text:{MessageKind.WARNING}"] = fmt(t.warning)
        out[f"text:{MessageKind.ERROR}"] = fmt(t.error)
        out[f"text:{MessageKind.PROGRESS}"] = fmt(t.progress)
        out[f"text:{MessageKind.DIAGNOSTIC}"] = fmt(t.diagnostic)
        out[f"text:{MessageKind.RESULT}"] = fmt(t.result)
        out["footer:failed"] = fmt(t.error, bold=True)
        out["footer:warnings"] = fmt(t.warning, bold=True)
        out["footer:finished"] = fmt(t.console_text, bold=True)
        return out

    def _prefix_width(self) -> int:
        return (TIME_WIDTH if self._show_time else 0) + TAG_WIDTH

    def _block_format(self, hanging: bool) -> QTextBlockFormat:
        fmt = QTextBlockFormat()
        if hanging:
            indent = float(self.fontMetrics().horizontalAdvance(" " * self._prefix_width()))
            fmt.setLeftMargin(indent)
            fmt.setTextIndent(-indent)
        return fmt

    def _render_entry(self, cursor: QTextCursor, entry: LogEntry, formats: dict[str, QTextCharFormat],
                      first: bool) -> None:
        hanging = entry.role not in ("header", "footer")
        if first:
            cursor.setBlockFormat(self._block_format(hanging))
        else:
            cursor.insertBlock(self._block_format(hanging))
        if entry.role in ("header", "footer"):
            text = f"── {entry.text} "
            width = 78
            fmt_key = "header" if entry.role == "header" else f"footer:{entry.kind if entry.kind in ('failed', 'warnings', 'finished') else 'finished'}"
            cursor.insertText(text, formats.get(fmt_key, formats["header"]))
            cursor.insertText("─" * max(4, width - len(text)), formats["rule"])
            return
        if entry.role == "config":
            key, _, value = entry.text.partition("\t")
            cursor.insertText(" " * self._prefix_width() + f"{key:<12}", formats["config_key"])
            cursor.insertText(value, formats["config_value"])
            return
        kind = entry.kind if entry.kind in MessageKind.ALL else MessageKind.INFO
        if self._show_time:
            cursor.insertText(f"{entry.time_text():<{TIME_WIDTH}}", formats["time"])
        cursor.insertText(f"{TAGS[kind]:<{TAG_WIDTH}}", formats[f"tag:{kind}"])
        body = formats.get(f"text:{kind}", formats["text"])
        lines = self.format_message(kind, entry.text).split("\n")
        continuation = self._block_format(True)
        continuation.setTextIndent(0)
        for i, line in enumerate(lines):
            if i:
                cursor.insertBlock(continuation)
            cursor.insertText(line, body)

    def rerender(self) -> None:
        bar = self.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 2
        super().clear()
        cursor = QTextCursor(self.document())
        formats = self._formats()
        first = True
        if self._dropped:
            notice = LogEntry(MessageKind.INFO, f"{self._dropped} older messages were removed (the console keeps "
                                                f"the last {self.MAX_ENTRIES}).")
            self._render_entry(cursor, notice, formats, first)
            first = False
        for entry in self._entries:
            if entry.role == "" and not self.is_visible_kind(entry.kind):
                continue
            self._render_entry(cursor, entry, formats, first)
            first = False
        if self._autoscroll or at_end:
            self.moveCursor(QTextCursor.MoveOperation.End)
            self.ensureCursorVisible()

    def _append_entry(self, entry: LogEntry) -> None:
        self._entries.append(entry)
        if len(self._entries) > self.MAX_ENTRIES:
            drop = len(self._entries) - self.MAX_ENTRIES + self.TRIM
            del self._entries[:drop]
            self._dropped += drop
            self.rerender()
            return
        if entry.role == "" and not self.is_visible_kind(entry.kind):
            return
        cursor = QTextCursor(self.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self._render_entry(cursor, entry, self._formats(), self.document().isEmpty())
        if self._autoscroll:
            self.moveCursor(QTextCursor.MoveOperation.End)
            self.ensureCursorVisible()

    # ---- writing ----
    def append_message(self, text: str, kind: str = MessageKind.INFO) -> None:
        kind = kind if kind in MessageKind.ALL else MessageKind.INFO
        text = str(text)
        if kind in (MessageKind.INFO, MessageKind.PROGRESS) and text.strip():
            # Split technical and iteration lines into their own entries so the filters can
            # hide them without losing the rest of a (buffered) message.
            groups: list[tuple[str, list[str]]] = []
            for line in text.strip("\n").split("\n"):
                k = (MessageKind.DIAGNOSTIC if is_technical_line(line) else
                     MessageKind.ITERATION if is_iteration_line(line) else kind)
                if groups and groups[-1][0] == k:
                    groups[-1][1].append(line)
                else:
                    groups.append((k, [line]))
            if len(groups) > 1 or groups[0][0] != kind:
                for k, lines in groups:
                    self._append_entry(LogEntry(k, "\n".join(lines)))
                return
        self._append_entry(LogEntry(kind, text.strip("\n") if text.strip() else text))

    def append_text(self, text: str) -> None:
        """Legacy entry point: the kind is inferred from the text."""
        self.append_message(text, classify_message(str(text)))

    def stream(self, text: str) -> None:
        """A message streamed by a worker: progress unless it reads as a warning or error."""
        kind = classify_message(str(text))
        self.append_message(text, MessageKind.PROGRESS if kind == MessageKind.INFO else kind)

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

    # ---- calculation runs ----
    def begin_run(self, title: str, summary: list[tuple[str, str]] | None = None) -> int:
        """Header of a calculation with a short configuration summary."""
        self._run_counter += 1
        stamp = time.time()
        when = datetime.fromtimestamp(stamp).strftime("%H:%M:%S")
        self._append_entry(LogEntry(MessageKind.INFO, f"Fit #{self._run_counter} · {title} · started {when}",
                                    stamp, role="header"))
        for key, value in summary or []:
            if str(value).strip():
                self._append_entry(LogEntry(MessageKind.INFO, f"{key}\t{value}", stamp, role="config"))
        return self._run_counter

    def end_run(self, outcome: str, text: str) -> None:
        """Footer of the current calculation; ``outcome`` is finished / warnings / failed."""
        self._append_entry(LogEntry(outcome, f"Fit #{max(1, self._run_counter)} {text}", role="footer"))

    # ---- reading ----
    def entries(self, kind: str | None = None) -> list[tuple[str, str]]:
        """Messages as (kind, text); run headers / summaries are not messages."""
        return [(e.kind, e.text) for e in self._entries if e.role == "" and (kind is None or e.kind == kind)]

    def records(self) -> list[LogEntry]:
        return list(self._entries)

    def messages_text(self) -> str:
        """The message texts only, one after the other (no times or tags)."""
        return "\n".join(e.text for e in self._entries if e.role == "")

    def export_text(self) -> str:
        """The whole log as plain text with times and tags, regardless of the filters."""
        lines: list[str] = []
        if self._dropped:
            lines.append(f"[{self._dropped} older messages were removed by the size limit]")
        for e in self._entries:
            if e.role in ("header", "footer"):
                lines.append(f"── {e.text} ──")
            elif e.role == "config":
                key, _, value = e.text.partition("\t")
                lines.append(" " * (TIME_WIDTH + TAG_WIDTH) + f"{key:<12}{value}")
            else:
                prefix = f"{e.time_text():<{TIME_WIDTH}}{TAGS.get(e.kind, 'INFO'):<{TAG_WIDTH}}"
                body = e.text.split("\n")
                lines.append(prefix + body[0])
                lines.extend(" " * len(prefix) + line for line in body[1:])
        return "\n".join(lines) + ("\n" if lines else "")

    def clear(self) -> None:  # noqa: D401 - Qt slot
        self._entries.clear()
        self._dropped = 0
        super().clear()


__all__ = ["LogConsole", "LogEntry", "MessageKind", "TAGS", "classify_message", "is_technical_line", "is_iteration_line"]
