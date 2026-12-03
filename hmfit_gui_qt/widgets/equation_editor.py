from __future__ import annotations

from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from hmfit_gui_qt.style.theme import set_text_kind
from hmfit_core.utils.graph_gui_parser import normalize_equilibria_text, parse_multiline_equilibria


class _ParserWorkerSignals(QtCore.QObject):
    parsed_finished = QtCore.Signal(int, str, dict)
    parsed_error = QtCore.Signal(int, str)


class _ParserWorker(QtCore.QRunnable):
    def __init__(self, seq: int, text: str, normalized_text: str) -> None:
        super().__init__()
        self.seq = int(seq)
        self.text = str(text or "")
        self.normalized_text = str(normalized_text or "")
        self.signals = _ParserWorkerSignals()

    @QtCore.Slot()
    def run(self) -> None:
        try:
            graph, solver_inputs = parse_multiline_equilibria(self.text)
            # Fuerza el cálculo de rutas globales en el hilo worker.
            graph.resolve_global_pathways()
            self.signals.parsed_finished.emit(self.seq, self.normalized_text, solver_inputs)
        except Exception as exc:
            self.signals.parsed_error.emit(self.seq, str(exc))


class EquationEditorWidget(QtWidgets.QWidget):
    model_parsed = QtCore.Signal(dict)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._last_normalized_text = ""
        self._last_solver_inputs: dict[str, Any] | None = None
        self._parse_seq = 0
        self._thread_pool = QtCore.QThreadPool.globalInstance()
        self._active_workers: dict[int, _ParserWorker] = {}
        self._build_ui()
        self._build_debounce_timer()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.editor = QtWidgets.QPlainTextEdit(self)
        self.editor.setPlaceholderText(
            "Ejemplo:\n"
            "H + G <=> HG ; 4.5\n"
            "H + G <=> HG ; logB=4.5"
        )
        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
        self.editor.setFont(font)
        layout.addWidget(self.editor, 1)

        self.lbl_status = QtWidgets.QLabel("Escribe ecuaciones para validar el modelo.", self)
        self.lbl_status.setWordWrap(True)
        layout.addWidget(self.lbl_status)

    def _build_debounce_timer(self) -> None:
        self._debounce_timer = QtCore.QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.setInterval(500)
        self._debounce_timer.timeout.connect(self._validate_and_parse)
        self.editor.textChanged.connect(self._on_text_changed)

    @QtCore.Slot()
    def _on_text_changed(self) -> None:
        self._debounce_timer.start()

    @QtCore.Slot()
    def _validate_and_parse(self) -> None:
        text = self.editor.toPlainText()
        normalized_text = normalize_equilibria_text(text)
        if normalized_text and normalized_text == self._last_normalized_text and self._last_solver_inputs is not None:
            self.lbl_status.setText("Model parsed (cached).")
            set_text_kind(self.lbl_status, "info")
            self.model_parsed.emit(dict(self._last_solver_inputs))
            return
        self._parse_seq += 1
        seq = self._parse_seq

        self.lbl_status.setText("Parsing model…")
        set_text_kind(self.lbl_status, "muted")

        worker = _ParserWorker(seq=seq, text=text, normalized_text=normalized_text)
        worker.signals.parsed_finished.connect(
            self._on_worker_parsed_finished, QtCore.Qt.ConnectionType.QueuedConnection
        )
        worker.signals.parsed_error.connect(
            self._on_worker_parsed_error, QtCore.Qt.ConnectionType.QueuedConnection
        )
        self._active_workers[seq] = worker
        self._thread_pool.start(worker)

    @QtCore.Slot(int, str, dict)
    def _on_worker_parsed_finished(self, seq: int, normalized_text: str, solver_inputs: dict) -> None:
        self._active_workers.pop(int(seq), None)
        if int(seq) != int(self._parse_seq):
            return
        self._last_normalized_text = str(normalized_text or "")
        self._last_solver_inputs = dict(solver_inputs)
        self.lbl_status.setText("Model parsed.")
        set_text_kind(self.lbl_status, "info")
        self.model_parsed.emit(dict(solver_inputs))

    @QtCore.Slot(int, str)
    def _on_worker_parsed_error(self, seq: int, message: str) -> None:
        self._active_workers.pop(int(seq), None)
        if int(seq) != int(self._parse_seq):
            return
        self._last_normalized_text = ""
        self._last_solver_inputs = None
        self.lbl_status.setText(str(message))
        set_text_kind(self.lbl_status, "error")

    def set_text(self, text: str) -> None:
        self.editor.setPlainText(text)

    def text(self) -> str:
        return self.editor.toPlainText()

    def get_text(self) -> str:
        return self.editor.toPlainText().strip()

    def clear(self) -> None:
        self.editor.clear()
