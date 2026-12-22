"""Panels shared by the four module tabs (composition, no technique-specific logic).

* ``ActionsBar``: files - Import Config, Export Config, Save results - on the left and the
  calculation - Reset Calculation, Process Data (primary), Cancel (+ optional technique
  buttons) - on the right, always in this order, with one rule for their enabled state
  (``update_states``). The two groups wrap into two rows on narrow panels.
* ``DiagnosticsPanel``: "Diagnostics / Log" header, an optional technique summary widget,
  the fit status line, the stability indicator, Autoscroll / Show stability diagnostics /
  Clear log and the ``LogConsole``.
"""
from __future__ import annotations

import time
from typing import Any, Callable

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QBoxLayout,
    QCheckBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from hmfit_gui_qt.style.icons import icon, set_icon
from hmfit_gui_qt.style.theme import mark_section, set_chip, set_role, set_text_kind
from hmfit_gui_qt.style.tokens import ACTION_MIN_HEIGHT, ICON_SIZE, SPACE_L, SPACE_M, SPACE_S
from hmfit_gui_qt.widgets.fit_status import summarize_fit
from hmfit_gui_qt.widgets.log_console import LogConsole

PROCESS_TEXT = "Process Data"
PROCESS_RUNNING_TEXT = "Processing..."
NO_DATA_TOOLTIP = "Load the experimental data first."


class ActionsBar(QGroupBox):
    """Main actions of a module, in the same order and with the same states everywhere."""

    def __init__(self, parent: QWidget | None = None, *, extra: list[tuple[str, str]] | None = None) -> None:
        super().__init__("", parent)
        self.setProperty("hmActions", True)
        # Two groups: configuration (left) and calculation (right). They share one row when
        # the panel is wide enough and wrap into two rows when it is not, so the bar never
        # forces the left panel wider than its content (see _arrange).
        self._config_box = QWidget(self)
        self._calc_box = QWidget(self)
        # Each group wraps on its own as well (very narrow panel: one button per line), so
        # the bar's minimum width is that of its widest button.
        from hmfit_gui_qt.widgets.layout_utils import FlowLayout

        config_row = FlowLayout(self._config_box, spacing=SPACE_M, line_spacing=SPACE_M)
        calc_row = FlowLayout(self._calc_box, spacing=SPACE_M, line_spacing=SPACE_M)
        self._layout = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
        self._layout.setContentsMargins(0, SPACE_M, 0, 0)
        self._layout.setSpacing(SPACE_M)
        self._one_row: bool | None = None
        self.btn_import = QPushButton("Import Config", self)
        self.btn_export = QPushButton("Export Config", self)
        self.btn_reset = QPushButton("Reset Calculation", self)
        self.btn_process = QPushButton(PROCESS_TEXT, self)
        self.btn_cancel = QPushButton("Cancel", self)
        self.btn_save = QPushButton("Save results", self)
        self.btn_import.setToolTip("Load a saved configuration (JSON), or open an HM Fit results workbook (XLSX) to "
                                   "restore and repeat its calculation. Previous results are cleared.")
        self.btn_export.setToolTip("Save the current configuration (JSON).")
        self.btn_reset.setToolTip("Return the module to its initial state: data, model, settings and results are cleared.")
        self.btn_save.setToolTip("Save the results of the last successful calculation: report and reproducible "
                                 "project in one XLSX workbook.")
        # Configuration actions (secondary) on the left; the calculation on the right, with
        # Process Data as the primary action and Cancel highlighted while a fit runs.
        for button, name in ((self.btn_import, "import"), (self.btn_export, "export"), (self.btn_reset, "reset"),
                             (self.btn_process, "process"), (self.btn_cancel, "cancel"), (self.btn_save, "save")):
            set_icon(button, name)
            button.setMinimumHeight(ACTION_MIN_HEIGHT)
            set_role(button, "action")
        set_icon(self.btn_process, "process", "accent_text")
        set_role(self.btn_process, "primary")
        self.btn_process.setDefault(False)
        self.btn_process.setAutoDefault(False)
        # Files (left): Import Config, Export Config, Save results.
        # Calculation (right): Reset Calculation, Process Data, Cancel (+ technique extras).
        for button in (self.btn_import, self.btn_export, self.btn_save):
            button.setParent(self._config_box)
            config_row.addWidget(button)
        for button in (self.btn_reset, self.btn_process, self.btn_cancel):
            button.setParent(self._calc_box)
            calc_row.addWidget(button)
        self.extra_buttons: dict[str, QPushButton] = {}
        for attr, text in extra or []:
            button = QPushButton(text, self._calc_box)
            button.setMinimumHeight(ACTION_MIN_HEIGHT)
            set_role(button, "action")
            calc_row.addWidget(button)
            self.extra_buttons[attr] = button
            setattr(self, attr, button)
        self.btn_cancel.setEnabled(False)
        self.btn_save.setEnabled(False)
        self._arrange(True)

    # ---- adaptive arrangement ----
    def buttons_in_order(self) -> list[QPushButton]:
        return [self.btn_import, self.btn_export, self.btn_save, self.btn_reset, self.btn_process,
                self.btn_cancel, *self.extra_buttons.values()]

    def _one_row_width(self) -> int:
        m = self._layout.contentsMargins()
        return (self._config_box.sizeHint().width() + self._calc_box.sizeHint().width()
                + 3 * SPACE_M + m.left() + m.right())

    def _arrange(self, one_row: bool) -> None:
        if one_row == self._one_row:
            return
        self._one_row = one_row
        while self._layout.count():
            self._layout.takeAt(0)
        if one_row:
            self._layout.setDirection(QBoxLayout.Direction.LeftToRight)
            self._layout.addWidget(self._config_box)
            self._layout.addStretch(1)
            self._layout.addWidget(self._calc_box)
        else:
            self._layout.setDirection(QBoxLayout.Direction.TopToBottom)
            self._layout.addWidget(self._config_box, 0, Qt.AlignmentFlag.AlignLeft)
            self._layout.addWidget(self._calc_box, 0, Qt.AlignmentFlag.AlignRight)
        self.updateGeometry()

    def minimumSizeHint(self):  # noqa: N802 (Qt API) - the two-row arrangement
        m = self._layout.contentsMargins()
        width = max(self._config_box.minimumSizeHint().width(), self._calc_box.minimumSizeHint().width())
        height = (self._config_box.minimumSizeHint().height() + self._calc_box.minimumSizeHint().height()
                  + SPACE_M + m.top() + m.bottom())
        return QSize(width + m.left() + m.right(), height)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 (Qt API)
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 (Qt API)
        m = self._layout.contentsMargins()
        inner = max(1, width - m.left() - m.right())
        cfg = self._config_box.layout().heightForWidth(inner)
        calc = self._calc_box.layout().heightForWidth(inner)
        if width >= self._one_row_width():
            return max(cfg, calc) + m.top() + m.bottom()
        return cfg + calc + SPACE_M + m.top() + m.bottom()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self._arrange(event.size().width() >= self._one_row_width())
        super().resizeEvent(event)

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
        # Not only colour: while running Cancel turns into a filled red button with a stop
        # icon and Process Data reads "Processing...".
        set_role(self.btn_cancel, "danger" if running else "action")
        set_icon(self.btn_cancel, "cancel", "accent_text" if running else "text")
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


def stability_kind(indicator: dict[str, Any] | None) -> str:
    """Chip kind of the numerical stability indicator (never 'valid', never green)."""
    status = str((indicator or {}).get("status") or "").lower()
    if status == "critical":
        return "error"
    if status in {"warn", "warning"}:
        return "warning"
    return "finished" if indicator else "neutral"


def format_stability(indicator: dict[str, Any] | None) -> str:
    """Text of the stability indicator (shared by every module).

    The core's own icon (a green check for "Stable") is not shown: numerical conditioning
    is a diagnostic, not a proof of validity, so the chip uses neutral colours instead.
    """
    if not indicator:
        return "Stability: -"
    label = indicator.get("label", "Unknown")
    parts = []
    for key, name, fmt in (("cond", "cond", "{:.2e}"), ("max_abs_corr", "max|r|", "{:.3f}")):
        value = indicator.get(key)
        try:
            parts.append(f"{name}={fmt.format(float(value))}" if value is not None else f"{name}=n/a")
        except Exception:
            parts.append(f"{name}=n/a")
    reasons = indicator.get("reasons", []) or []
    reason = " (singular)" if "singular" in reasons else (" (high correlation)" if "high correlation" in reasons else "")
    if reason and reason.strip(" ()").lower() in str(label).lower():
        reason = ""                                # the label already says it
    return f"Stability: {label}{reason} ({', '.join(parts)})"


CHIP_ICONS = {"neutral": None, "running": "running", "finished": "finished", "warning": "warning",
              "error": "error", "note": "info"}
CHIP_ICON_ROLES = {"running": "info", "finished": "text_muted", "warning": "warning", "error": "error",
                   "note": "diagnostic"}


class StatusChip(QFrame):
    """Icon + text status badge; the kind is shown by the icon and the words, not colour only."""

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 2, 8, 2)
        layout.setSpacing(5)
        self.icon_label = QLabel(self)
        self.icon_label.setFixedSize(ICON_SIZE, ICON_SIZE)
        layout.addWidget(self.icon_label)
        self.label = QLabel(text, self)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.label)
        self._kind = ""
        self._icon_name: str | None = None
        self.set_state("neutral", text)
        from hmfit_gui_qt.style.theme import follow_theme

        follow_theme(self, self._refresh_icon)

    def kind(self) -> str:
        return self._kind

    def _refresh_icon(self, *_args) -> None:
        name = self._icon_name or CHIP_ICONS.get(self._kind)
        if name:
            self.icon_label.setPixmap(icon(name, CHIP_ICON_ROLES.get(self._kind, "text")).pixmap(ICON_SIZE, ICON_SIZE))
            self.icon_label.show()
        else:
            self.icon_label.clear()
            self.icon_label.hide()

    def set_state(self, kind: str, text: str, tooltip: str | None = None, icon_name: str | None = None) -> None:
        self._kind = kind
        self._icon_name = icon_name
        self.label.setText(text)
        if tooltip is not None:
            self.label.setToolTip(tooltip)
            self.setToolTip(tooltip)
        set_chip(self, kind)
        self._refresh_icon()


def _elapsed_text(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, sec = divmod(int(round(seconds)), 60)
    return f"{minutes} min {sec:02d} s"


class LegacyDiagnosticsPanel(QWidget):
    """Former Diagnostics / Log area (kept for reference; modules use ResultsWorkspace)."""

    def __init__(self, parent: QWidget | None = None, *, stability_toggle: bool = True,
                 summary_widget: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, SPACE_S, 0, 0)
        layout.setSpacing(SPACE_S)

        header = QHBoxLayout()
        self.lbl_title = QLabel("Diagnostics / Log", self)
        self.lbl_title.setProperty("hmHeading", "panel")
        header.addWidget(self.lbl_title)
        header.addStretch(1)
        self.btn_copy_log = QToolButton(self)
        self.btn_save_log = QToolButton(self)
        self.btn_clear_log = QToolButton(self)
        for button, text, name, tip in (
            (self.btn_copy_log, "Copy", "copy", "Copy the whole log (all messages, regardless of the filters)."),
            (self.btn_save_log, "Save…", "save", "Save the whole log to a text file."),
            (self.btn_clear_log, "Clear log", "clear", "Remove every message from this console."),
        ):
            button.setText(text)
            button.setToolTip(tip)
            button.setAutoRaise(True)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            set_icon(button, name)
            header.addWidget(button)
        layout.addLayout(header)

        if summary_widget is not None:
            summary_widget.setParent(self)
            layout.addWidget(summary_widget, 1)

        status_row = QHBoxLayout()
        status_row.setSpacing(SPACE_M)
        self.fit_chip = StatusChip("Fit: -", self)
        self.stability_chip = StatusChip("Stability: -", self)
        self.uncertainty_chip = StatusChip("Uncertainty: see notes", self)
        self.uncertainty_chip.setVisible(False)
        self.lbl_fit_status = self.fit_chip.label
        self.lbl_stability_light = self.stability_chip.label
        for chip in (self.fit_chip, self.stability_chip, self.uncertainty_chip):
            status_row.addWidget(chip)
        status_row.addStretch(1)
        layout.addLayout(status_row)

        controls = QHBoxLayout()
        controls.setSpacing(SPACE_L)
        self.chk_autoscroll = QCheckBox("Autoscroll", self)
        self.chk_autoscroll.setChecked(True)
        self.chk_timestamps = QCheckBox("Times", self)
        self.chk_timestamps.setChecked(True)
        self.chk_show_progress = QCheckBox("Progress", self)
        self.chk_show_progress.setChecked(True)
        self.chk_show_progress.setToolTip("Show the messages streamed while a calculation runs.")
        self.chk_show_technical = QCheckBox("Technical details", self)
        self.chk_show_technical.setChecked(True)
        self.chk_show_technical.setToolTip(
            "Show technical diagnostics (DIAG). Warnings, errors and results are always shown; "
            "Copy and Save always include everything.")
        self.chk_show_diag = QCheckBox("Show stability diagnostics", self)
        self.chk_show_diag.setChecked(False)
        self.chk_show_diag.setToolTip("Append the full stability diagnostics to the fit report (next fit).")
        self.chk_show_diag.setVisible(bool(stability_toggle))
        lbl_show = QLabel("Show:", self)
        set_text_kind(lbl_show, "muted")
        for widget in (self.chk_autoscroll, self.chk_timestamps, lbl_show, self.chk_show_progress,
                       self.chk_show_technical, self.chk_show_diag):
            controls.addWidget(widget)
        controls.addStretch(1)
        layout.addLayout(controls)

        self.log = LogConsole(self)
        self.log.setMinimumHeight(160)
        self.chk_autoscroll.toggled.connect(self.log.set_autoscroll)
        self.chk_timestamps.toggled.connect(self.log.set_show_timestamps)
        self.chk_show_progress.toggled.connect(self.log.set_show_progress)
        self.chk_show_technical.toggled.connect(self.log.set_show_diagnostics)
        self.btn_clear_log.clicked.connect(self.log.clear)
        self.btn_copy_log.clicked.connect(self.copy_log)
        self.btn_save_log.clicked.connect(self.save_log)
        layout.addWidget(self.log, 1)
        self._run_started: float | None = None

    # ---- log actions ----
    def copy_log(self) -> None:
        from PySide6.QtWidgets import QApplication

        QApplication.clipboard().setText(self.log.export_text())

    def save_log(self, path: str | None = None) -> str | None:
        if not path:
            from PySide6.QtWidgets import QFileDialog

            path, _ = QFileDialog.getSaveFileName(self, "Save log", "hmfit_log.txt", "Text (*.txt *.log)")
        if not path:
            return None
        try:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(self.log.export_text())
        except Exception as exc:
            self.log.error(f"Could not save the log: {exc}")
            return None
        self.log.info(f"Log saved to {path}")
        return path

    # ---- result status ----
    def clear_result_status(self) -> None:
        self.fit_chip.set_state("neutral", "Fit: -", "")
        self.stability_chip.set_state("neutral", "Stability: -", "")
        self.uncertainty_chip.setVisible(False)

    def set_running_status(self, title: str | None = None, summary: list[tuple[str, str]] | None = None) -> None:
        self.clear_result_status()
        self.fit_chip.set_state("running", "Fit: running...", "A calculation is running; Cancel stops it.")
        self._run_started = time.monotonic()
        if title:
            self.log.begin_run(title, summary)

    def _elapsed(self) -> str:
        if self._run_started is None:
            return ""
        return _elapsed_text(time.monotonic() - self._run_started)

    def set_failed_status(self, message: str = "") -> None:
        elapsed = self._elapsed()
        self.clear_result_status()
        self.fit_chip.set_state("error", "Fit: failed", str(message or ""))
        if self._run_started is not None:
            self.log.end_run("failed", "failed" + (f" · {elapsed}" if elapsed else ""))
        self._run_started = None

    def show_result_status(self, result: dict[str, Any] | None,
                           indicator: dict[str, Any] | None = None) -> dict[str, Any]:
        summary = summarize_fit(result)
        tips = [f"- {w}" for w in summary["warnings"]]
        if summary["notes"]:
            tips += ["Uncertainty notes:"] + [f"- {n}" for n in summary["notes"]]
        kind = {"failed": "error", "warnings": "warning"}.get(summary["status"], "finished")
        self.fit_chip.set_state(kind, summary["label"], "\n".join(tips))
        if indicator is None and isinstance(result, dict):
            indicator = result.get("stability_indicator")
        kind = stability_kind(indicator)
        # an "info" mark rather than a check: good conditioning is not a proof of validity
        self.stability_chip.set_state(kind, format_stability(indicator),
                                      "Numerical conditioning of the fitted parameters (a diagnostic, "
                                      "not a validation).", icon_name="info" if kind == "finished" else None)
        notes = summary["notes"]
        self.uncertainty_chip.setVisible(bool(notes))
        if notes:
            self.uncertainty_chip.set_state("note", "Uncertainty: conditional (see notes)",
                                            "\n".join(f"- {n}" for n in notes))
        return summary

    def finish_run(self, result: dict[str, Any] | None) -> None:
        """Close the run in the log (after the fit report): warnings and uncertainty notes
        as their own entries, then a footer with the outcome, RMS and elapsed time."""
        if self._run_started is None:
            return
        summary = summarize_fit(result)
        elapsed = self._elapsed()
        # What the fit report (results_text, already in the log) states is not repeated.
        report = str(result.get("results_text") or "") if isinstance(result, dict) else ""
        warnings = [w for w in summary["warnings"] if str(w) not in report]
        notes = [n for n in summary["notes"] if str(n) not in report]
        if warnings:
            self.log.warning(f"Warnings reported by the fit ({len(warnings)}):\n"
                             + "\n".join(f"• {w}" for w in warnings))
        if notes:
            self.log.result("Uncertainty notes:\n" + "\n".join(f"• {n}" for n in notes))
        parts = [summary["label"].replace("Fit: ", "", 1)]
        stats = (result or {}).get("statistics") if isinstance(result, dict) else None
        rms = stats.get("RMS") if isinstance(stats, dict) else None
        try:
            if rms is not None:
                parts.append(f"RMS {float(rms):.6g}")
        except Exception:
            pass
        if elapsed:
            parts.append(elapsed)
        self.log.end_run(summary["status"], " · ".join(parts))
        self._run_started = None


# Icons of the controls the four modules share by name (composition: no per-module code).
MODULE_ICONS = {
    "btn_choose_file": "folder",
    "btn_import_dataset": "import",
    "btn_validate": "validate",
    "btn_plot_prev": "prev",
    "btn_plot_next": "next",
    "btn_export_png": "image",
    "btn_export_csv": "table",
    "btn_render_graphs": "chart",
    "btn_error_compute": "compute",
    "btn_error_export": "table",
}


def decorate_module(tab: QWidget) -> None:
    """Shared visual treatment of a module tab: section heading and action icons."""
    mop = getattr(tab, "model_opt_plots", None)
    holders = [tab, mop, getattr(mop, "errors_panel", None), getattr(tab, "errors_panel", None)]
    for holder in holders:
        if holder is None:
            continue
        for attr, name in MODULE_ICONS.items():
            widget = getattr(holder, attr, None)
            if isinstance(widget, QPushButton):
                set_icon(widget, name)
    group = getattr(tab, "_data_group", None)
    if isinstance(group, QGroupBox):
        if getattr(group, "_collapse_button", None) is None:
            from hmfit_gui_qt.widgets.layout_utils import make_collapsible

            make_collapsible(group)
        mark_section(group)
    from PySide6.QtWidgets import QTableWidget

    from hmfit_gui_qt.style.tables import style_parameter_table, style_table

    for table in tab.findChildren(QTableWidget):
        style_table(table)
    for holder in (tab, mop):
        for attr in ("params_table", "parameters_table"):
            table = getattr(holder, attr, None) if holder is not None else None
            if isinstance(table, QTableWidget):
                style_parameter_table(table)
    from hmfit_gui_qt.widgets.results_integration import wire_module

    wire_module(tab)
    path_label = getattr(tab, "lbl_file_status", None)
    if isinstance(path_label, QLabel):
        from hmfit_gui_qt.widgets.layout_utils import make_path_label

        make_path_label(path_label)
    nxt = getattr(tab, "btn_plot_next", None)
    if isinstance(nxt, QPushButton):
        nxt.setLayoutDirection(Qt.LayoutDirection.RightToLeft)  # chevron after the text


def summary_items(config: dict[str, Any] | None, spec: list[tuple[str, Any]]) -> list[tuple[str, str]]:
    """Run-header lines from a configuration: (label, key or callable); absent keys are skipped."""
    items: list[tuple[str, str]] = []
    config = config or {}
    for label, getter in spec:
        try:
            value = getter(config) if callable(getter) else config.get(getter)
        except Exception:
            value = None
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        if isinstance(value, bool):
            value = "yes" if value else "no"
        items.append((label, str(value)))
    return items


__all__ = ["summary_items", "StatusChip", "decorate_module", "MODULE_ICONS","ActionsBar", "DiagnosticsPanel", "confirm_reset", "format_stability", "PROCESS_TEXT", "PROCESS_RUNNING_TEXT"]


def __getattr__(name: str):
    # DiagnosticsPanel is the shared Results | Diagnostics | Console workspace (imported
    # lazily: results_workspace imports StatusChip & co. from this module).
    if name == "DiagnosticsPanel":
        from hmfit_gui_qt.widgets.results_workspace import ResultsWorkspace

        return ResultsWorkspace
    raise AttributeError(name)
