from __future__ import annotations

import threading
from typing import Any, Callable

from PySide6.QtCore import QObject, QThread, Signal


class ErrorsWorker(QThread):
    progress = Signal(object)
    result = Signal(object)
    error = Signal(str)
    cancelled = Signal()
    #: emitted (from the worker thread) when a long run needs a decision; answer with
    #: set_confirm_decision() from the GUI thread
    confirm_requested = Signal(object)

    def __init__(self, run_fn: Callable[..., Any], *, payload: dict[str, Any], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._run_fn = run_fn
        self._payload = dict(payload)
        self._cancel_requested = False
        self._confirm_event = threading.Event()
        self._confirm_decision: dict[str, Any] | None = None
        self.cancel_reason: str | None = None

    def request_cancel(self) -> None:
        self._cancel_requested = True
        self.requestInterruption()

    def set_confirm_decision(self, decision: dict[str, Any]) -> None:
        self._confirm_decision = dict(decision or {})
        self._confirm_event.set()

    def _confirm(self, estimate: dict[str, Any]) -> dict[str, Any]:
        self._confirm_event.clear()
        self._confirm_decision = None
        self.confirm_requested.emit(dict(estimate))
        while not self._confirm_event.wait(0.1):
            if self._is_cancelled():
                return {"action": "cancel"}
        return dict(self._confirm_decision or {"action": "continue"})

    def _is_cancelled(self) -> bool:
        return bool(self._cancel_requested or self.isInterruptionRequested())

    def run(self) -> None:
        try:
            from hmfit_core.utils.errors import BootstrapCancelled
        except Exception:  # pragma: no cover - optional at runtime
            BootstrapCancelled = None

        try:
            def _progress(payload: object) -> None:
                self.progress.emit(payload)

            payload = dict(self._payload)
            opts = dict(payload.get("options") or {})
            opts.setdefault("confirm_cb", self._confirm)
            payload["options"] = opts
            res = self._run_fn(payload, progress_cb=_progress, cancel_cb=self._is_cancelled)
            self.result.emit(res)
        except Exception as exc:
            if BootstrapCancelled is not None and isinstance(exc, BootstrapCancelled):
                self.cancel_reason = getattr(exc, "reason", "cancelled")
                self.cancelled.emit()
            else:
                self.error.emit(str(exc))

    def thread(self) -> QThread:
        return self
