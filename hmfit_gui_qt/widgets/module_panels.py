"""Panels shared by the four module tabs (composition, no technique-specific logic).

* ``ActionsBar``: Import Config, Export Config | Reset Calculation, Process Data, Cancel,
  Save results (+ optional technique buttons), always in this order, with one rule for
  their enabled state (``update_states``).
* ``DiagnosticsPanel``: "Diagnostics / Log" header, an optional technique summary widget,
  the fit status line, the stability indicator, Autoscroll / Show stability diagnostics /
  Clear log and the ``LogConsole``.
"""
from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from hmfit_gui_qt.widgets.fit_status import summarize_fit
from hmfit_gui_qt.widgets.log_console import LogConsole

PROCESS_TEXT = "Process Data"
PROCESS_RUNNING_TEXT = "Processing..."
NO_DATA_TOOLTIP = "Load the experimental data first."


class ActionsBar(QGroupBox):
    """Main actions of a module, in the same order and with the same states everywhere."""

    def __init__(self, parent: QWidget | None = None, *, extra: list[tuple[str, str]] | None = None) -> None:
        super().__init__("", parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        self.btn_import = QPushButton("Import Config", self)
        self.btn_export = QPushButton("Export Config", self)
        self.btn_reset = QPushButton("Reset Calculation", self)
        self.btn_process = QPushButton(PROCESS_TEXT, self)
        self.btn_cancel = QPushButton("Cancel", self)
        self.btn_save = QPushButton("Save results", self)
        self.btn_import.setToolTip("Load a saved configuration (JSON). Previous results are cleared.")
        self.btn_export.setToolTip("Save the current configuration (JSON).")
        self.btn_reset.setToolTip("Return the module to its initial state: data, model, settings and results are cleared.")
        self.btn_save.setToolTip("Save the results of the last successful calculation.")
        for button in (self.btn_import, self.btn_export):
            layout.addWidget(button)
        layout.addStretch(1)
        for button in (self.btn_reset, self.btn_process, self.btn_cancel, self.btn_save):
            layout.addWidget(button)
        self.extra_buttons: dict[str, QPushButton] = {}
        for attr, text in extra or []:
            button = QPushButton(text, self)
            layout.addWidget(button)
            self.extra_buttons[attr] = button
            setattr(self, attr, button)
        self.btn_cancel.setEnabled(False)
        self.btn_save.setEnabled(False)

    def connect_reset(self, reset: Callable[[], None], has_work: Callable[[], bool]) -> None:
        """Reset Calculation with one rule in every module: confirm only when work would be lost.

        ``has_work`` reports loaded data, a defined model or results; with nothing to lose the
        module is reset at once. ``reset`` itself never asks (tests and Import Config call it).
        """
        def on_clicked() -> None:
            if has_work() and not confirm_reset(self):
                return
            reset()

        self.btn_reset.clicked.connect(on_clicked)

    def update_states(self, *, running: bool, can_process: bool = True, process_hint: str = "",
                      has_result: bool = False, result_ok: bool = False) -> None:
        """One rule for every module.

        running      -> only Cancel is enabled;
        idle         -> Import/Export/Reset enabled; Process needs ``can_process``;
                        Save needs a successful result.
        """
        idle = not running
        self.btn_import.setEnabled(idle)
        self.btn_export.setEnabled(idle)
        self.btn_reset.setEnabled(idle)
        self.btn_process.setEnabled(idle and bool(can_process))
        self.btn_process.setText(PROCESS_RUNNING_TEXT if running else PROCESS_TEXT)
        self.btn_process.setToolTip("" if (running or can_process) else (process_hint or NO_DATA_TOOLTIP))
        self.btn_cancel.setEnabled(running)
        self.btn_save.setEnabled(idle and bool(has_result) and bool(result_ok))


RESET_CONFIRM_TEXT = (
    "Reset Calculation returns the module to its initial state.\n\n"
    "The loaded data, the model, the settings and the results of this module will be "
    "cleared. Configurations and results already saved to disk are not affected."
)


def confirm_reset(parent: QWidget | None) -> bool:
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle("Reset Calculation")
    box.setText("Discard the current work in this module?")
    box.setInformativeText(RESET_CONFIRM_TEXT)
    reset_button = box.addButton("Reset", QMessageBox.ButtonRole.DestructiveRole)
    box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(QMessageBox.StandardButton.Cancel)
    box.exec()
    return box.clickedButton() is reset_button


def format_stability(indicator: dict[str, Any] | None) -> str:
    """Text of the stability indicator (shared by every module)."""
    if not indicator:
        return "Stability: -"
    label = indicator.get("label", "Unknown")
    icon = indicator.get("icon", "")
    parts = []
    for key, name, fmt in (("cond", "cond", "{:.2e}"), ("max_abs_corr", "max|r|", "{:.3f}")):
        value = indicator.get(key)
        try:
            parts.append(f"{name}={fmt.format(float(value))}" if value is not None else f"{name}=n/a")
        except Exception:
            parts.append(f"{name}=n/a")
    reasons = indicator.get("reasons", []) or []
    reason = " (singular)" if "singular" in reasons else (" (high correlation)" if "high correlation" in reasons else "")
    return f"Stability: {icon} {label}{reason} ({', '.join(parts)})"


class DiagnosticsPanel(QWidget):
    """Diagnostics / Log area of a module."""

    def __init__(self, parent: QWidget | None = None, *, stability_toggle: bool = True,
                 summary_widget: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.lbl_title = QLabel("Diagnostics / Log", self)
        layout.addWidget(self.lbl_title)
        if summary_widget is not None:
            summary_widget.setParent(self)
            layout.addWidget(summary_widget, 1)

        status_row = QHBoxLayout()
        self.lbl_fit_status = QLabel("Fit: -", self)
        self.lbl_fit_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        status_row.addWidget(self.lbl_fit_status)
        self.lbl_stability_light = QLabel("Stability: -", self)
        self.lbl_stability_light.setStyleSheet("font-weight: bold; margin-left: 10px;")
        status_row.addWidget(self.lbl_stability_light)
        status_row.addStretch(1)
        layout.addLayout(status_row)

        controls = QHBoxLayout()
        self.chk_autoscroll = QCheckBox("Autoscroll", self)
        self.chk_autoscroll.setChecked(True)
        controls.addWidget(self.chk_autoscroll)
        self.chk_show_diag = QCheckBox("Show stability diagnostics", self)
        self.chk_show_diag.setChecked(False)
        self.chk_show_diag.setToolTip("Append the full stability diagnostics to the fit report.")
        self.chk_show_diag.setVisible(bool(stability_toggle))
        controls.addWidget(self.chk_show_diag)
        controls.addStretch(1)
        self.btn_clear_log = QPushButton("Clear log", self)
        controls.addWidget(self.btn_clear_log)
        layout.addLayout(controls)

        self.log = LogConsole(self)
        self.log.setMinimumHeight(160)
        self.chk_autoscroll.toggled.connect(self.log.set_autoscroll)
        self.btn_clear_log.clicked.connect(self.log.clear)
        layout.addWidget(self.log, 1)

    # ---- result status ----
    def clear_result_status(self) -> None:
        self.lbl_fit_status.setText("Fit: -")
        self.lbl_fit_status.setToolTip("")
        self.lbl_stability_light.setText("Stability: -")

    def set_running_status(self) -> None:
        self.clear_result_status()
        self.lbl_fit_status.setText("Fit: running...")

    def set_failed_status(self, message: str = "") -> None:
        self.clear_result_status()
        self.lbl_fit_status.setText("Fit: failed")
        self.lbl_fit_status.setToolTip(str(message or ""))

    def show_result_status(self, result: dict[str, Any] | None,
                           indicator: dict[str, Any] | None = None) -> dict[str, Any]:
        summary = summarize_fit(result)
        self.lbl_fit_status.setText(summary["label"])
        tips = [f"- {w}" for w in summary["warnings"]]
        if summary["notes"]:
            tips += ["Uncertainty notes:"] + [f"- {n}" for n in summary["notes"]]
        self.lbl_fit_status.setToolTip("\n".join(tips))
        if indicator is None and isinstance(result, dict):
            indicator = result.get("stability_indicator")
        self.lbl_stability_light.setText(format_stability(indicator))
        return summary


__all__ = ["ActionsBar", "DiagnosticsPanel", "confirm_reset", "format_stability", "PROCESS_TEXT", "PROCESS_RUNNING_TEXT"]
