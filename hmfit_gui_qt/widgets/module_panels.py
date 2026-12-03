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

from typing import Any, Callable

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QBoxLayout,
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from hmfit_gui_qt.style.icons import set_icon
from hmfit_gui_qt.style.theme import mark_section, set_role
from hmfit_gui_qt.style.tokens import ACTION_MIN_HEIGHT, PANEL_MARGIN, SPACE_M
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
        config_row = QHBoxLayout(self._config_box)
        calc_row = QHBoxLayout(self._calc_box)
        for row in (config_row, calc_row):
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(SPACE_M)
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
        self.btn_import.setToolTip("Load a saved configuration (JSON). Previous results are cleared.")
        self.btn_export.setToolTip("Save the current configuration (JSON).")
        self.btn_reset.setToolTip("Return the module to its initial state: data, model, settings and results are cleared.")
        self.btn_save.setToolTip("Save the results of the last successful calculation.")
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
        self.lbl_title.setProperty("hmHeading", "panel")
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
    path_label = getattr(tab, "lbl_file_status", None)
    if isinstance(path_label, QLabel):
        from hmfit_gui_qt.widgets.layout_utils import make_path_label

        make_path_label(path_label)
    nxt = getattr(tab, "btn_plot_next", None)
    if isinstance(nxt, QPushButton):
        nxt.setLayoutDirection(Qt.LayoutDirection.RightToLeft)  # chevron after the text


__all__ = ["decorate_module", "MODULE_ICONS","ActionsBar", "DiagnosticsPanel", "confirm_reset", "format_stability", "PROCESS_TEXT", "PROCESS_RUNNING_TEXT"]
