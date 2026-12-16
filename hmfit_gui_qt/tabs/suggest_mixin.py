"""Suggest initial values (guided start), shared by the Spectroscopy and NMR tabs."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from hmfit_core.api import suggest_spectroscopy_initial_values
from hmfit_gui_qt.workers.fit_worker import FitWorker


class SuggestInitialValuesMixin:
    """Needs ``model_opt_plots``, ``log``, ``_collect_config`` and ``_suggest_worker``.

    The suggestion reads the totals, model, parameterization, fixed constants and bounds of
    the tab's configuration (the same keys in Spectroscopy and NMR) and never runs a fit."""

    def _suggest_function(self):
        """The suggestion routine (resolved at call time; tabs may override)."""
        return suggest_spectroscopy_initial_values

    # ---- Suggest initial values ---------------------------------------------------------
    def _on_suggest_initial_values(self) -> None:
        if self._suggest_worker is not None:
            return
        try:
            cfg = self._collect_config()
        except Exception as exc:
            QMessageBox.warning(self, "Suggest initial values", str(exc))
            return
        if not cfg.get("file_path"):
            QMessageBox.warning(self, "Suggest initial values", "Load the data first.")
            return
        self.model_opt_plots.set_suggest_busy(True)
        worker = FitWorker(self._suggest_function(), config=cfg, parent=self)
        self._suggest_worker = worker
        worker.result.connect(self._on_suggestion_result, Qt.ConnectionType.QueuedConnection)
        worker.error.connect(self._on_suggestion_error, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(self._on_suggestion_finished, Qt.ConnectionType.QueuedConnection)
        worker.start()

    def _on_suggestion_error(self, message: str) -> None:
        QMessageBox.warning(self, "Suggest initial values", f"No suggestion: {message}")

    def _on_suggestion_finished(self) -> None:
        worker, self._suggest_worker = self._suggest_worker, None
        self.model_opt_plots.set_suggest_busy(False)
        if worker is not None:
            worker.deleteLater()

    def _suggestion_rows(self, result: dict[str, Any]) -> list[str]:
        names = [self.model_opt_plots.params_table.item(r, 0).text()
                 if self.model_opt_plots.params_table.item(r, 0) is not None else f"K{r + 1}"
                 for r in range(self.model_opt_plots.params_table.rowCount())]
        current, _, _ = self.model_opt_plots.get_optimization()
        rows = []
        for i, v in enumerate(result.get("values") or []):
            name = names[i] if i < len(names) else f"K{i + 1}"
            cur = current[i] if i < len(current) else float("nan")
            note = (" (fixed: kept)" if i in result.get("kept_fixed", [])
                    else " (clipped to a bound)" if i in result.get("clipped_to_bounds", []) else "")
            rows.append(f"{name}: {cur:.4g} -> {float(v):.4g}{note}")
        return rows

    def _confirm_suggestion(self, result: dict[str, Any]) -> bool:
        box = QMessageBox(self)
        box.setWindowTitle("Suggest initial values")
        box.setIcon(QMessageBox.Icon.Question)
        box.setText("Suggested initial values (no fit has been run):\n\n" + "\n".join(self._suggestion_rows(result))
                    + "\n\nApply them to the parameter table? You can edit them afterwards.")
        box.setDetailedText(str(result.get("procedure", "")))
        apply_btn = box.addButton("Apply", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        return box.clickedButton() is apply_btn

    def _on_suggestion_result(self, result: object) -> None:
        if not isinstance(result, dict):
            return
        rows = self._suggestion_rows(result)
        self.log.info("Suggested initial values (guided start; seed: none, deterministic): " + "; ".join(rows))
        self.log.info("Procedure: " + str(result.get("procedure", "")))
        if not self._confirm_suggestion(result):
            self.log.info("Suggestion not applied.")
            return
        current, bounds, fixed = self.model_opt_plots.get_optimization()
        self.model_opt_plots.set_optimization(initial_k=list(result["values"]), bounds=bounds, fixed_mask=fixed)
        self.log.info("Suggestion applied to the parameter table (the fit has not been started).")

