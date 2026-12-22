from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from PySide6.QtCore import Qt, Signal
from hmfit_gui_qt.widgets.adaptive_panels import ParameterTable
from PySide6.QtWidgets import (
    QAbstractItemView,
    QStyledItemDelegate,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QHeaderView,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QToolButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from hmfit_gui_qt.widgets.error_analysis_widget import ErrorAnalysisWidget

from hmfit_gui_qt.widgets.scientific_spinbox import ScientificDoubleSpinBox


from hmfit_gui_qt.widgets.mechanism_builder import MECHANISM_TEMPLATES, MechanismBuilder  # noqa: E402


def _coerce_float(value: object, *, default: float = 0.0) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except Exception:
        return float(default)


def _coerce_float_or_none(value: object) -> float | None:
    s = str(value or "").strip()
    if not s:
        return None
    try:
        v = float(s)
    except Exception:
        return None
    if v != v:  # NaN
        return None
    return v


def _coerce_int(value: object, *, default: int = 0) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except Exception:
        return int(default)


class _CompactNumberDelegate(QStyledItemDelegate):
    """Show numbers with 6 significant digits; the cell keeps (and edits) the full text."""

    def displayText(self, value, locale):  # noqa: N802 (Qt API)
        text = str(value or "")
        try:
            number = float(text)
        except (TypeError, ValueError):
            return text
        if not np.isfinite(number):
            return text
        return f"{number:.6g}"


@dataclass(frozen=True)
class KineticsParamState:
    param_names: list[str]
    values: list[float]
    bounds: list[tuple[float | None, float | None]]
    fixed_mask: list[bool]
    log_mask: list[bool]


class KineticsModelOptPlotsWidget(QWidget):
    validate_requested = Signal()
    metadata_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._in_table_update = False
        self.errors_panel: ErrorAnalysisWidget | None = None
        self._build_ui()

    # ---- UI ----
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.tabs = QTabWidget(self)
        outer.addWidget(self.tabs, 1)

        # --- Mechanism tab ---
        model_tab = QWidget(self.tabs)
        self.tabs.addTab(model_tab, "Mechanism")
        model_layout = QVBoxLayout(model_tab)
        model_layout.setSpacing(6)

        # Hypotheses: alternative mechanisms explored on the same runs and conditions.
        hyp_row = QHBoxLayout()
        hyp_row.setSpacing(6)
        lbl_hyp = QLabel("Hypothesis", model_tab)
        lbl_hyp.setProperty("hmHeading", "panel")
        hyp_row.addWidget(lbl_hyp)
        self.combo_hypothesis = QComboBox(model_tab)
        self.combo_hypothesis.setToolTip(
            "Mechanisms compared on the same runs and concentrations. Each keeps its own "
            "mechanism and parameter estimates."
        )
        self.combo_hypothesis.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_hypothesis.setMinimumContentsLength(12)
        hyp_row.addWidget(self.combo_hypothesis, 1)
        self.btn_hypothesis_duplicate = QPushButton("Duplicate", model_tab)
        self.btn_hypothesis_duplicate.setToolTip(
            "Copy this hypothesis to try a variant; runs and concentrations are shared."
        )
        hyp_row.addWidget(self.btn_hypothesis_duplicate)
        self.btn_hypothesis_menu = QToolButton(model_tab)
        self.btn_hypothesis_menu.setText("⋯")
        self.btn_hypothesis_menu.setAutoRaise(True)
        self.btn_hypothesis_menu.setToolTip("Rename or remove the hypothesis")
        self.btn_hypothesis_menu.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        hyp_row.addWidget(self.btn_hypothesis_menu)
        model_layout.addLayout(hyp_row)

        self.mechanism_builder = MechanismBuilder(model_tab)
        self.mechanism_builder.validate_requested.connect(self.validate_requested.emit)
        model_layout.addWidget(self.mechanism_builder)
        model_layout.addStretch(1)
        # Former names, used by the module tab and the tests.
        self.mechanism_edit = self.mechanism_builder.text_edit
        self.btn_validate = self.mechanism_builder.btn_validate
        self.lbl_mechanism_state = self.mechanism_builder.lbl_state

        # Initial and constant concentrations belong to a dataset: the module tab places
        # this block next to the dataset selector (``conditions_box``).
        self.conditions_box = QWidget(self)
        cond_layout = QVBoxLayout(self.conditions_box)
        cond_layout.setContentsMargins(0, 0, 0, 0)
        cond_layout.setSpacing(4)
        self.lbl_conditions_hint = QLabel(
            "Species appear here once the mechanism is validated.", self.conditions_box
        )
        self.lbl_conditions_hint.setWordWrap(True)
        cond_layout.addWidget(self.lbl_conditions_hint)
        self.y0_table = self._make_species_table(self.conditions_box, "Initial conc.")
        cond_layout.addWidget(self.y0_table)
        self.fixed_table = self._make_species_table(self.conditions_box, "Constant conc.")
        cond_layout.addWidget(self.fixed_table)
        self._concentration_unit = ""
        self._refresh_conditions_visibility()

        # --- Parameters tab ---
        opt_tab = QWidget(self.tabs)
        self.tabs.addTab(opt_tab, "Parameters")
        opt_layout = QVBoxLayout(opt_tab)
        opt_layout.setSpacing(6)

        params_head = QLabel("Initial estimates", opt_tab)
        params_head.setProperty("hmfitRole", "sectionTitle")
        params_row = QHBoxLayout()
        params_row.addWidget(params_head, 1)
        opt_layout.addLayout(params_row)
        self.lbl_params_hint = QLabel(
            "Suggested from the data's time span; edit a value to keep your own. "
            "Fixed parameters are not estimated.", opt_tab
        )
        self.lbl_params_hint.setWordWrap(True)
        self.lbl_params_hint.setProperty("hmfitRole", "hint")
        opt_layout.addWidget(self.lbl_params_hint)
        self.params_table = ParameterTable(opt_tab)
        params_row.addWidget(self.params_table.expand_button("kinetics"))
        self.params_table.setColumnCount(7)
        self.params_table.setHorizontalHeaderLabels(["Name", "Value", "Min", "Max", "Fixed", "Log10", "Units"])
        self.params_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.params_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.params_table.setAlternatingRowColors(True)
        self.params_table.verticalHeader().setVisible(False)
        self.params_table.itemChanged.connect(self._on_params_item_changed)
        self._number_delegate = _CompactNumberDelegate(self.params_table)
        for col in (1, 2, 3):
            self.params_table.setItemDelegateForColumn(col, self._number_delegate)
        opt_layout.addWidget(self.params_table, 1)

        opt_head = QLabel("Optimizer", opt_tab)
        opt_head.setProperty("hmfitRole", "sectionTitle")
        opt_layout.addWidget(opt_head)
        opt_form = QFormLayout()
        opt_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.combo_algorithm = QComboBox(opt_tab)
        # Only the algorithm that actually runs is offered: every former entry
        # ("least_squares", "trust-region", "multistart") executed SciPy's bounded
        # trust-region reflective method, and multi-start is the checkbox below.
        self.combo_algorithm.addItem(self.tr("Trust-region reflective (bounded)"), "trust-region")
        self.combo_algorithm.setToolTip(
            self.tr(
                "Bounded trust-region reflective least squares (SciPy 'trf'). "
                "Use the Multi-start option to try several starting points."
            )
        )
        opt_form.addRow(self.tr("Algorithm"), self.combo_algorithm)

        self.combo_backend = QComboBox(opt_tab)
        self.combo_backend.addItem("SciPy", "scipy")
        self.combo_backend.setToolTip("SciPy is the supported kinetics backend.")
        opt_form.addRow("Backend", self.combo_backend)

        self.chk_multistart = QCheckBox("Multi-start", opt_tab)
        self.edit_multistart = QLineEdit(opt_tab)
        self.edit_multistart.setPlaceholderText("runs or seed range (e.g. 10 or 1-10)")
        self.edit_multistart.setEnabled(False)
        self.chk_multistart.toggled.connect(self.edit_multistart.setEnabled)
        multi_widget = QWidget(opt_tab)
        multi_layout = QHBoxLayout(multi_widget)
        multi_layout.setContentsMargins(0, 0, 0, 0)
        multi_layout.addWidget(self.chk_multistart)
        multi_layout.addWidget(self.edit_multistart, 1)
        opt_form.addRow("Starts", multi_widget)

        self.chk_nnls = QCheckBox("NNLS (A >= 0)", opt_tab)
        self.chk_nnls.setToolTip("Constrain the molar response profiles to be non-negative.")
        opt_form.addRow("Responses", self.chk_nnls)

        opt_layout.addLayout(opt_form)

        # --- Plots tab ---
        plots_tab = QWidget(self.tabs)
        self.tabs.addTab(plots_tab, "Plot")
        plots_layout = QVBoxLayout(plots_tab)

        plot_group = QGroupBox("Plots", plots_tab)
        plot_form = QGridLayout(plot_group)
        self.combo_preset = QComboBox(plot_group)
        self.combo_preset.addItem("Select a preset...")
        self.combo_x_axis = QComboBox(plot_group)
        self.combo_x_axis.addItem("Select X axis...")
        self.list_y_series = QListWidget(plot_group)
        self.list_y_series.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        self.combo_vary_along = QComboBox(plot_group)
        self.combo_vary_along.addItem("Auto")

        plot_form.addWidget(QLabel("Preset"), 0, 0)
        plot_form.addWidget(self.combo_preset, 0, 1)
        plot_form.addWidget(QLabel("X axis"), 1, 0)
        plot_form.addWidget(self.combo_x_axis, 1, 1)
        plot_form.addWidget(QLabel("Y series"), 2, 0)
        plot_form.addWidget(self.list_y_series, 2, 1)
        plot_form.addWidget(QLabel("Vary along"), 3, 0)
        plot_form.addWidget(self.combo_vary_along, 3, 1)
        plots_layout.addWidget(plot_group)

        edit_group = QGroupBox("Edit plot", plots_tab)
        edit_grid = QGridLayout(edit_group)
        self.edit_title = QLineEdit(edit_group)
        self.edit_xlabel = QLineEdit(edit_group)
        self.edit_ylabel = QLineEdit(edit_group)
        self.combo_trace = QComboBox(edit_group)
        self.combo_trace.addItem("Select trace...")
        self.edit_trace_name = QLineEdit(edit_group)
        self.btn_apply_plot_edit = QPushButton("Apply", edit_group)
        self.btn_reset_plot_edit = QPushButton("Reset", edit_group)

        edit_grid.addWidget(QLabel("Title"), 0, 0)
        edit_grid.addWidget(self.edit_title, 0, 1)
        edit_grid.addWidget(QLabel("X axis label"), 1, 0)
        edit_grid.addWidget(self.edit_xlabel, 1, 1)
        edit_grid.addWidget(QLabel("Y axis label"), 2, 0)
        edit_grid.addWidget(self.edit_ylabel, 2, 1)
        edit_grid.addWidget(QLabel("Trace"), 3, 0)
        edit_grid.addWidget(self.combo_trace, 3, 1)
        edit_grid.addWidget(QLabel("New trace name"), 4, 0)
        edit_grid.addWidget(self.edit_trace_name, 4, 1)
        btns = QHBoxLayout()
        btns.addWidget(self.btn_apply_plot_edit)
        btns.addWidget(self.btn_reset_plot_edit)
        edit_grid.addLayout(btns, 5, 0, 1, 2)
        plots_layout.addWidget(edit_group)

        export_row = QHBoxLayout()
        # Wired by the tab's PlotController, as in Spectroscopy and NMR.
        self.btn_export_png = QPushButton("Export PNG", plots_tab)
        self.btn_export_png.setEnabled(False)
        self.btn_export_csv = QPushButton("Export CSV", plots_tab)
        self.btn_export_csv.setEnabled(False)
        export_row.addWidget(self.btn_export_png)
        export_row.addWidget(self.btn_export_csv)
        export_row.addStretch(1)
        plots_layout.addLayout(export_row)
        plots_layout.addStretch(1)

        # --- Errors tab ---
        errors_tab = QWidget(self.tabs)
        self.tabs.addTab(errors_tab, "Errors")
        self._build_errors_tab(errors_tab)

    def use_template(self, index: int) -> None:
        self.mechanism_builder.use_template(index)

    # ---- Model helpers ----
    def set_mechanism_text(self, text: str) -> None:
        self.mechanism_builder.set_text(str(text or ""))

    def mechanism_text(self) -> str:
        return self.mechanism_builder.text()

    def set_summary_text(self, text: str) -> None:
        """Kept for callers: the validation state line shows it."""
        self.mechanism_builder.set_state("error" if str(text or "").strip() else None, str(text or ""))

    def _make_species_table(self, parent: QWidget, value_header: str) -> QTableWidget:
        table = QTableWidget(parent)
        table.setColumnCount(2)
        table.setProperty("valueHeader", value_header)
        table.setHorizontalHeaderLabels(["Species", value_header])
        header = table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        table.verticalHeader().setVisible(False)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        return table

    def _fit_table_height(self, table: QTableWidget) -> None:
        rows = table.rowCount()
        height = table.horizontalHeader().sizeHint().height() + 2 * table.frameWidth()
        for row in range(rows):
            height += max(table.rowHeight(row), 26)
            table.setRowHeight(row, max(table.rowHeight(row), 26))
        table.setFixedHeight(height)

    def set_concentration_unit(self, unit: str | None) -> None:
        self._concentration_unit = str(unit or "").strip()
        for table in (self.y0_table, self.fixed_table):
            base = str(table.property("valueHeader") or "Concentration")
            unit_text = self._concentration_unit or "unit not set"
            table.setHorizontalHeaderLabels(["Species", f"{base} ({unit_text})"])

    def _refresh_conditions_visibility(self) -> None:
        has_dyn = self.y0_table.rowCount() > 0
        has_fix = self.fixed_table.rowCount() > 0
        self.y0_table.setVisible(has_dyn)
        self.fixed_table.setVisible(has_fix)
        self.lbl_conditions_hint.setVisible(not (has_dyn or has_fix))

    def set_species_tables(self, dynamic_species: Iterable[str], fixed_species: Iterable[str]) -> None:
        dyn = [str(s) for s in (dynamic_species or [])]
        fix = [str(s) for s in (fixed_species or [])]
        self._populate_species_table(self.y0_table, dyn)
        self._populate_species_table(self.fixed_table, fix)
        for table in (self.y0_table, self.fixed_table):
            self._fit_table_height(table)
        self._refresh_conditions_visibility()

    def _populate_species_table(self, table: QTableWidget, species: list[str]) -> None:
        table.setRowCount(len(species))
        for row, name in enumerate(species):
            item = QTableWidgetItem(str(name))
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            table.setItem(row, 0, item)
            # Unrounded value, scientific notation accepted: the former 6-decimal spin box
            # silently turned 2.5e-7 M into 0 and 1.5e-6 M into 2e-6 M.
            value_spin = ScientificDoubleSpinBox(table)
            value_spin.setSingleStep(1e-3)
            value_spin.setToolTip("Concentration, e.g. 0.001 or 2.5e-6 (decimal point).")
            value_spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            value_spin.setKeyboardTracking(False)
            value_spin.valueChanged.connect(lambda _value=None: self.metadata_changed.emit())
            table.setCellWidget(row, 1, value_spin)
        table.verticalHeader().setVisible(False)

    def set_y0_values(self, values: dict[str, float] | None) -> None:
        self._set_species_values(self.y0_table, values)

    def set_fixed_conc_values(self, values: dict[str, float] | None) -> None:
        self._set_species_values(self.fixed_table, values)

    def _set_species_values(self, table: QTableWidget, values: dict[str, float] | None) -> None:
        lookup = values or {}
        for row in range(table.rowCount()):
            name_item = table.item(row, 0)
            value_widget = table.cellWidget(row, 1)
            if name_item is None:
                continue
            name = name_item.text().strip()
            if not name:
                continue
            value = float(lookup.get(name, 0.0))
            if isinstance(value_widget, QDoubleSpinBox):
                value_widget.blockSignals(True)
                value_widget.setValue(value)
                value_widget.blockSignals(False)
            else:
                value_item = table.item(row, 1)
                if value_item is None:
                    continue
                value_item.setText(f"{value:.6g}")

    def get_y0_values(self) -> dict[str, float]:
        return self._read_species_table(self.y0_table)

    def get_fixed_conc_values(self) -> dict[str, float]:
        return self._read_species_table(self.fixed_table)

    def _read_species_table(self, table: QTableWidget) -> dict[str, float]:
        output: dict[str, float] = {}
        for row in range(table.rowCount()):
            name_item = table.item(row, 0)
            if name_item is None:
                continue
            name = name_item.text().strip()
            if not name:
                continue
            value_widget = table.cellWidget(row, 1)
            if isinstance(value_widget, QDoubleSpinBox):
                output[name] = float(value_widget.value())
            else:
                value_item = table.item(row, 1)
                if value_item is None:
                    output[name] = 0.0
                else:
                    output[name] = _coerce_float(value_item.text(), default=0.0)
        return output

    # ---- Parameters ----
    def set_params(self, params: Iterable[str], default_log: Iterable[str] = ()) -> None:
        names = [str(p) for p in (params or [])]
        default_log = set(default_log)
        previous = {}
        for row in range(self.params_table.rowCount()):
            name_item = self.params_table.item(row, 0)
            if name_item:
                previous[name_item.text()] = [self.params_table.item(row, col).clone() for col in range(1, 6)]
        self.params_table.blockSignals(True)
        self.params_table.setRowCount(len(names))
        for row, name in enumerate(names):
            name_item = QTableWidgetItem(name)
            name_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            self.params_table.setItem(row, 0, name_item)

            for col, default in ((1, "1.0"), (2, "0"), (3, "")):
                item = QTableWidgetItem(default)
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.params_table.setItem(row, col, item)

            fixed_item = QTableWidgetItem()
            fixed_item.setFlags(
                Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
            )
            fixed_item.setCheckState(Qt.CheckState.Unchecked)
            self.params_table.setItem(row, 4, fixed_item)

            log_item = QTableWidgetItem()
            log_item.setFlags(
                Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
            )
            log_item.setCheckState(Qt.CheckState.Checked if name in default_log else Qt.CheckState.Unchecked)
            self.params_table.setItem(row, 5, log_item)
            if name in previous:
                for col, item in enumerate(previous[name], 1):
                    if col in (2, 3, 4) or item.data(Qt.ItemDataRole.UserRole) == "user":
                        self.params_table.setItem(row, col, item)
        self.params_table.blockSignals(False)

        self.params_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in range(1, self.params_table.columnCount()):
            self.params_table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)

    def validate_parameter_table(self) -> list[str]:
        """Readable problems with the typed parameter table (raw text, before coercion)."""
        from hmfit_gui_qt.widgets.param_validation import parameter_issues

        issues: list[str] = []
        for row in range(self.params_table.rowCount()):
            cells = [self.params_table.item(row, col) for col in range(5)]
            name = cells[0].text().strip() if cells[0] is not None else ""
            if not name:
                continue
            texts = [c.text() if c is not None else "" for c in cells[1:4]]
            fixed = bool(cells[4] and cells[4].checkState() == Qt.CheckState.Checked)
            issues += parameter_issues(name, texts[0], texts[1], texts[2], fixed=fixed, require_inside=True)
        return issues

    def get_params_state(self) -> KineticsParamState:
        param_names: list[str] = []
        values: list[float] = []
        bounds: list[tuple[float | None, float | None]] = []
        fixed_mask: list[bool] = []
        log_mask: list[bool] = []

        for row in range(self.params_table.rowCount()):
            name_item = self.params_table.item(row, 0)
            value_item = self.params_table.item(row, 1)
            min_item = self.params_table.item(row, 2)
            max_item = self.params_table.item(row, 3)
            fixed_item = self.params_table.item(row, 4)
            log_item = self.params_table.item(row, 5)

            name = name_item.text().strip() if name_item is not None else ""
            if not name:
                continue
            value = _coerce_float(value_item.text() if value_item else "", default=0.0)
            min_val = _coerce_float_or_none(min_item.text() if min_item else "")
            max_val = _coerce_float_or_none(max_item.text() if max_item else "")
            fixed = bool(fixed_item and fixed_item.checkState() == Qt.CheckState.Checked)
            log_flag = bool(log_item and log_item.checkState() == Qt.CheckState.Checked)

            param_names.append(name)
            values.append(value)
            bounds.append((min_val, max_val))
            fixed_mask.append(fixed)
            log_mask.append(log_flag)

        return KineticsParamState(
            param_names=param_names,
            values=values,
            bounds=bounds,
            fixed_mask=fixed_mask,
            log_mask=log_mask,
        )

    def set_params_state(self, state: KineticsParamState) -> None:
        self.set_params(state.param_names)
        self._in_table_update = True
        try:
            for row, name in enumerate(state.param_names):
                value = state.values[row] if row < len(state.values) else 0.0
                min_val = state.bounds[row][0] if row < len(state.bounds) else None
                max_val = state.bounds[row][1] if row < len(state.bounds) else None
                fixed = state.fixed_mask[row] if row < len(state.fixed_mask) else False
                log_flag = state.log_mask[row] if row < len(state.log_mask) else False

                self.params_table.item(row, 1).setText(str(value))
                self.params_table.item(row, 2).setText("" if min_val is None else str(min_val))
                self.params_table.item(row, 3).setText("" if max_val is None else str(max_val))
                self.params_table.item(row, 4).setCheckState(
                    Qt.CheckState.Checked if fixed else Qt.CheckState.Unchecked
                )
                self.params_table.item(row, 5).setCheckState(
                    Qt.CheckState.Checked if log_flag else Qt.CheckState.Unchecked
                )
                for col in range(1, 6):
                    self.params_table.item(row, col).setData(Qt.ItemDataRole.UserRole, "user")
        finally:
            self._in_table_update = False

    def _on_params_item_changed(self, item: QTableWidgetItem) -> None:
        if self._in_table_update:
            return
        row = item.row()
        if item.column() in (1, 2, 3, 4, 5):
            self._in_table_update = True
            try:
                item.setData(Qt.ItemDataRole.UserRole, "user")
            finally:
                self._in_table_update = False
        if item.column() != 4:
            return
        fixed = item.checkState() == Qt.CheckState.Checked
        if not fixed:
            return
        value_item = self.params_table.item(row, 1)
        min_item = self.params_table.item(row, 2)
        max_item = self.params_table.item(row, 3)
        if value_item is None or min_item is None or max_item is None:
            return
        value_text = value_item.text().strip()
        min_item.setText(value_text)
        max_item.setText(value_text)

    # ---- Multi-start ----
    def get_multi_start(self) -> tuple[int, list[int] | None]:
        """Runs and seeds typed (None: generated and recorded). Text that is not a run count, a
        seed range or a seed list is an error, never a silent default."""
        from hmfit_core.optimization.multistart_seeds import parse_multistart_text

        if not self.chk_multistart.isChecked():
            return 1, None
        raw = (self.edit_multistart.text() or "").strip()
        return parse_multistart_text(raw) if raw else (10, None)

    def set_multi_start(self, runs: int | None, seeds: list[int] | None = None) -> None:
        from hmfit_core.optimization.multistart_seeds import MultiStartSeedError, format_multistart_text, parse_seed

        try:
            runs_val = max(1, int(runs or 1))
        except (TypeError, ValueError):
            runs_val = 1
        try:                       # files of earlier versions may hold None: seeds that were not recorded
            seq = [parse_seed(v) for v in seeds] if isinstance(seeds, (list, tuple)) else []
        except MultiStartSeedError:
            seq = []
        on = runs_val > 1 or len(seq) > 1
        self.chk_multistart.setChecked(on)
        self.edit_multistart.setText(format_multistart_text(runs_val, seq if on else None) if on else "")

    # ---- Errors tab ----
    def _build_errors_tab(self, parent: QWidget) -> None:
        layout = QVBoxLayout(parent)
        self.errors_panel = ErrorAnalysisWidget(
            self._compute_errors_payload,
            parent,
            methods=KINETICS_ERROR_METHODS,
            block_options=[
                ("Time point / spectrum (keeps wavelength correlation)", "row"),
                ("Data element (i.i.d. noise)", "element"),
            ],
            block_tooltip=(
                "Time point / spectrum (recommended for spectra): the errors of one spectrum stay together "
                "(lamp drift, baseline offsets). With few times the interval tends to be too short.\n"
                "Data element: every value is independent. Right for one signal per time.\n"
                "Bootstrap type 'Residual' always draws single data elements."
            ),
            bootstrap_kinds=[("Wild", "wild"), ("Residual", "residual")],
            result_headers=["Parameter", "Estimate", "Median", "CI 2.5", "CI 97.5", "CI 16", "CI 84", "SE", "%err"],
            infer_parameter_label=False,  # k1, k2 are rate constants, not log10 K
            export_fn=export_kinetics_errors_xlsx,
        )
        layout.addWidget(self.errors_panel)

    # ---- Errors tab ----
    def set_errors_context(self, context: dict[str, Any] | None, *, auto_compute: bool = False) -> None:
        self.errors_panel.set_errors_context(context, auto_compute=auto_compute)

    def _compute_errors_payload(
        self,
        payload: dict[str, Any],
        *,
        progress_cb=None,
        cancel_cb=None,
    ) -> dict[str, Any]:
        ctx = payload.get("ctx") or {}
        options = payload.get("options") or {}
        return self._compute_errors_from_context(
            ctx,
            options=options,
            progress_cb=progress_cb,
            cancel_cb=cancel_cb,
        )

    def _compute_errors_from_context(
        self,
        ctx: dict[str, Any],
        *,
        options: dict[str, Any] | None = None,
        progress_cb=None,
        cancel_cb=None,
    ) -> dict[str, Any]:
        from hmfit_core.utils.errors import (
            block_wild_multipliers,
            bootstrap_accounting,
            bootstrap_full_refit,
            bootstrap_linearized_wild,
            bootstrap_quality_notes,
            hc1_rescale_factor,
            lm_damped_step,
            nonidentifiable_parameters,
            t_quantile,
            wild_multipliers,
        )

        options = options or {}
        method = str(options.get("method") or "analytic")
        seed = options.get("seed")
        wild = str(options.get("wild") or "rademacher")
        bootstrap_kind = str(options.get("bootstrap_kind") or "wild")
        if method == "bootstrap_linear":
            bootstrap_kind = "wild"             # the linearized bootstrap has only the wild form
        lam = float(options.get("lam") or 1e-3)
        B = int(options.get("B") or 0)
        include_16_84 = bool(options.get("include_16_84"))
        # None: the refit uses the main fit's settings (custom limits only on request)
        max_iter = None if options.get("max_iter") is None else int(options["max_iter"])
        tol = None if options.get("tol") is None else float(options["tol"])
        fail_policy = str(options.get("fail_policy") or "skip")
        wild_block = str(options.get("wild_block") or "row")

        _pn = ctx.get("param_names")
        param_names = list(_pn) if _pn is not None else []
        k_hat_raw = ctx.get("k_hat")
        k_hat = np.asarray(k_hat_raw if k_hat_raw is not None else [], dtype=float).ravel()
        if k_hat.size == 0:
            raise ValueError("Missing fitted parameters.")

        jac_raw = ctx.get("jac")
        jac = np.asarray(jac_raw if jac_raw is not None else [], dtype=float)
        residuals_raw = ctx.get("residuals")
        residuals = np.asarray(
            residuals_raw if residuals_raw is not None else [], dtype=float
        ).ravel()
        nobs = residuals.size
        p = k_hat.size
        if jac.size == 0 or jac.shape[0] != nobs or jac.shape[1] != p:
            jac = np.asarray(jac_raw if jac_raw is not None else [], dtype=float)

        log_params = set(ctx.get("log_params") or [])
        jac_lin = jac
        if jac.size and log_params and param_names:
            scale = np.ones(p, dtype=float)
            for idx, name in enumerate(param_names):
                if name in log_params:
                    scale[idx] = np.log(10.0) * max(float(k_hat[idx]), 1e-300)
            jac_lin = jac / scale[None, :]

        fixed_raw = ctx.get("fixed_mask")
        fixed_arr = np.zeros(p, dtype=bool)
        if fixed_raw is not None:
            fm = np.asarray(fixed_raw, dtype=bool).reshape(-1)
            if fm.size == p:
                fixed_arr = fm.copy()
            elif fm.size != 0:
                raise ValueError(f"fixed_mask has {fm.size} entries for {p} parameters.")
        # NOTE: a zero Jacobian column means "not identifiable", never "fixed".
        free_idx = np.where(~fixed_arr)[0]
        if ctx.get("n_linear") is None:
            # the fit could not count its linear coefficients: no dof, no error analysis
            raise ValueError("The number of linear coefficients of this fit is unknown; degrees of freedom and "
                             "uncertainties cannot be computed (see the fit notes).")
        n_linear = int(ctx.get("n_linear"))
        dof_ctx = ctx.get("dof")
        # titration/time point index of each residual (datasets concatenated, rows=time)
        groups = None
        d_obs_ctx = ctx.get("D_obs")
        if isinstance(d_obs_ctx, (list, tuple)) and d_obs_ctx:
            parts, offset = [], 0
            for arr in d_obs_ctx:
                shp = np.asarray(arr).shape
                if len(shp) == 2:
                    parts.append(np.repeat(np.arange(shp[0]) + offset, shp[1]))
                    offset += shp[0]
            if parts:
                cand = np.concatenate(parts)
                if cand.size == nobs:
                    groups = cand
        lev = hc1_rescale_factor(nobs, int(free_idx.size) + n_linear)

        cov = None
        se = None
        corr = None
        if method == "analytic":
            cov = ctx.get("covariance")
            if cov is None and jac_lin.size:
                s2 = ctx.get("sigma2")
                if s2 is None:
                    dof_fb = nobs - int(free_idx.size) - n_linear
                    # dof <= 0: the residual variance is undefined (no silent clamp to 1).
                    s2 = np.sum(residuals**2) / float(dof_fb) if dof_fb > 0 else np.nan
                cov = float(s2) * np.linalg.pinv(jac_lin.T @ jac_lin)
            if cov is not None:
                cov = np.asarray(cov, dtype=float)
                se = np.sqrt(np.clip(np.diag(cov), 0, np.inf))
                denom = np.outer(se, se)
                corr = np.divide(cov, denom, out=np.zeros_like(cov), where=denom != 0)
        else:
            if jac_lin.size == 0:
                raise ValueError("Jacobian not available for bootstrap.")

        samples = None
        boot_summary = None
        n_success = None
        n_fail = None

        if method == "bootstrap_linear":
            samples = np.tile(k_hat, (B, 1))
            if free_idx.size:
                boot = bootstrap_linearized_wild(
                    k_hat[free_idx],
                    jac_lin[:, free_idx].T,
                    residuals,
                    B,
                    seed=seed,
                    wild=wild,
                    rcond=1e-10,
                    ridge=0.0,
                    groups=groups if wild_block == "row" else None,
                    n_linear=n_linear,
                )
                samples[:, free_idx] = boot["samples"]
        elif method == "bootstrap_onestep":
            # NOTE: this reuses the Jacobian at k_hat, so it is a damped variant of the
            # linearized bootstrap. The damping is Marquardt-scaled (lam*diag(JtJ)); an
            # unscaled lam*I made the step ~0 whenever JtJ was small (e.g. k in M^-1 s^-1),
            # underestimating the uncertainty by orders of magnitude.
            rng = np.random.default_rng(seed)
            samples = np.tile(k_hat, (B, 1)).astype(float)
            J_free_T = jac_lin[:, free_idx].T
            r_scaled = residuals * lev
            for b in range(B):
                if bootstrap_kind == "residual":
                    idx = rng.integers(0, nobs, size=nobs)
                    r_star = r_scaled[idx]
                elif groups is not None and wild_block == "row":
                    _, inv = np.unique(groups, return_inverse=True)
                    r_star = r_scaled * wild_multipliers(rng, int(inv.max()) + 1, kind=wild)[inv]
                else:
                    r_star = r_scaled * wild_multipliers(rng, nobs, kind=wild)
                if free_idx.size:
                    samples[b, free_idx] = k_hat[free_idx] - lm_damped_step(J_free_T, r_star, lam=lam)
            if free_idx.size:
                nonid = nonidentifiable_parameters(J_free_T)
                samples[:, free_idx[nonid]] = np.nan
        elif method == "bootstrap_full_refit":
            if "refit_fn" not in ctx:
                raise ValueError("Missing refit function for full refit bootstrap.")
            refit_fn = ctx.get("refit_fn")
            if not callable(refit_fn):
                raise ValueError("Invalid refit function for full refit bootstrap.")

            D_hat_raw = ctx.get("D_hat")
            D_obs_raw = ctx.get("D_obs")
            if isinstance(D_hat_raw, (list, tuple)) and isinstance(D_obs_raw, (list, tuple)):
                if len(D_hat_raw) != len(D_obs_raw):
                    raise ValueError("D_hat list length does not match D_obs.")
                d_hat_list = [np.asarray(arr, dtype=float) for arr in D_hat_raw]
                d_obs_list = [np.asarray(arr, dtype=float) for arr in D_obs_raw]
                if not d_hat_list or not d_obs_list:
                    raise ValueError("Missing fitted data for bootstrap.")

                r_hat_list = []
                for hat, obs in zip(d_hat_list, d_obs_list, strict=True):
                    if hat.shape != obs.shape:
                        raise ValueError("D_hat shape does not match D_obs.")
                    r_hat_list.append(obs - hat)

                r_hat_list = [r * lev for r in r_hat_list]

                def make_data_star_fn(rng, wild=wild):
                    data_star = []
                    for r_hat, d_hat in zip(r_hat_list, d_hat_list, strict=True):
                        if bootstrap_kind == "residual":
                            flat = r_hat.ravel()
                            idx = rng.integers(0, flat.size, size=flat.size)
                            r_star = flat[idx].reshape(r_hat.shape)
                        else:
                            v = block_wild_multipliers(rng, r_hat.shape, kind=wild, block=wild_block)
                            r_star = r_hat * v
                        data_star.append(d_hat + r_star)
                    return data_star
            else:
                D_hat = np.asarray(D_hat_raw if D_hat_raw is not None else [], dtype=float)
                D_obs = np.asarray(D_obs_raw if D_obs_raw is not None else [], dtype=float)
                if D_hat.size == 0 or D_obs.size == 0:
                    raise ValueError("Missing fitted data for bootstrap.")
                if D_hat.shape != D_obs.shape:
                    raise ValueError("D_hat shape does not match D_obs.")

                r_hat = (D_obs - D_hat) * lev

                def make_data_star_fn(rng, wild=wild):
                    if bootstrap_kind == "residual":
                        flat = r_hat.ravel()
                        idx = rng.integers(0, flat.size, size=flat.size)
                        r_star = flat[idx].reshape(r_hat.shape)
                    else:
                        v = block_wild_multipliers(rng, r_hat.shape, kind=wild, block=wild_block)
                        r_star = r_hat * v
                    return D_hat + r_star

            boot_summary = bootstrap_full_refit(
                k_hat,
                make_data_star_fn,
                refit_fn,
                B,
                seed=seed,
                wild=wild,
                max_iter=max_iter,
                tol=tol,
                fail_policy=fail_policy,
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
                # Standard strategy; the kinetics data and refit are closures, so the replicates
                # run in this process (the long-run estimate and decision still apply)
                execution={"policy": str(options.get("execution_policy") or "auto"),
                           "workers": options.get("workers")},
                confirm_cb=options.get("confirm_cb"),
            )
            samples = boot_summary["samples"]
            n_success = boot_summary.get("n_success")
            n_fail = boot_summary.get("n_fail")
            corr = boot_summary.get("corr")

        if method == "analytic":
            if se is None:
                # No covariance available: undefined, not "fixed" (SE = 0 means fixed only).
                se = np.full_like(k_hat, np.nan)
            z95 = t_quantile(dof_ctx, 0.975)
            z68 = t_quantile(dof_ctx, 0.8413447460685429)
            median = k_hat.copy()
            ci_2p5 = k_hat - z95 * se
            ci_97p5 = k_hat + z95 * se
            ci_16 = k_hat - z68 * se if include_16_84 else None
            ci_84 = k_hat + z68 * se if include_16_84 else None
            # log10-optimised parameters: interval symmetric in log10(k) -> multiplicative in k
            for idx, name in enumerate(param_names):
                if name in log_params and k_hat[idx] > 0 and np.isfinite(se[idx]):
                    se_log = se[idx] / (np.log(10.0) * k_hat[idx])
                    ci_2p5[idx] = k_hat[idx] * 10.0 ** (-z95 * se_log)
                    ci_97p5[idx] = k_hat[idx] * 10.0 ** (z95 * se_log)
                    if include_16_84:
                        ci_16[idx] = k_hat[idx] * 10.0 ** (-z68 * se_log)
                        ci_84[idx] = k_hat[idx] * 10.0 ** (z68 * se_log)
            perc_err = 100.0 * se / np.maximum(np.abs(k_hat), 1e-300)
        else:
            if samples is None or samples.size == 0:
                raise ValueError("Bootstrap samples are empty.")
            median = np.median(samples, axis=0)
            ci_2p5 = np.percentile(samples, 2.5, axis=0)
            ci_97p5 = np.percentile(samples, 97.5, axis=0)
            ci_16 = np.percentile(samples, 16.0, axis=0) if include_16_84 else None
            ci_84 = np.percentile(samples, 84.0, axis=0) if include_16_84 else None
            ddof = 1 if samples.shape[0] > 1 else 0
            se = np.std(samples, axis=0, ddof=ddof)
            perc_err = np.zeros_like(se)
            if np.any(se > 0):
                perc_err = 100.0 * se / np.maximum(np.abs(median), 1e-300)
            if corr is None and samples.shape[0] >= 2:
                corr = np.atleast_2d(np.corrcoef(samples, rowvar=False))
                corr = np.nan_to_num(corr, nan=0.0)
                for i in range(corr.shape[0]):
                    corr[i, i] = 1.0

        from hmfit_core.utils.errors import enforce_uncertainty_convention, parameter_status_codes

        nonid_mask = np.zeros(p, dtype=bool)
        if jac_lin.size and free_idx.size:
            nonid_mask[free_idx] = nonidentifiable_parameters(np.asarray(jac_lin, dtype=float)[:, free_idx].T)
        dof_eff = dof_ctx if dof_ctx is not None else nobs - int(free_idx.size) - n_linear
        # log10 constants the data do not locate: no uncertainty from a linearization
        loose, loose_notes = np.zeros(p, dtype=bool), []
        if method != "bootstrap_full_refit" and se is not None:
            from hmfit_core.utils.errors import not_located_log10

            with np.errstate(all="ignore"):
                se_log_all = np.where([n in log_params for n in param_names],
                                      np.asarray(se, dtype=float) / (np.log(10.0) * np.abs(k_hat)), np.nan)
            loose, loose_notes = not_located_log10(se_log_all, dof_eff, names=param_names, exclude=fixed_arr | nonid_mask)
        se, ci_2p5, ci_97p5, corr, (ci_16, ci_84), conv_notes = enforce_uncertainty_convention(
            k_hat,
            se,
            ci_2p5,
            ci_97p5,
            corr,
            fixed_mask=fixed_arr,
            nonidentifiable=nonid_mask | loose,
            dof=dof_eff,
            extra_ci=(ci_16, ci_84),
        )
        perc_err = np.where(np.isnan(se), np.nan, np.where(se == 0.0, 0.0, np.asarray(perc_err, dtype=float)))

        summary = self._build_errors_summary(
            method=method,
            B=B,
            seed=seed,
            wild=wild,
            lam=lam,
            bootstrap_kind=bootstrap_kind,
            max_iter=max_iter,
            tol=tol,
            fail_policy=fail_policy,
            n_success=n_success,
            n_fail=n_fail,
        )
        resampling = {}
        extra = [f"n_obs={nobs}, free params={int(free_idx.size)}, linear params (A)={n_linear}, dof={dof_ctx}"]
        if method == "analytic":
            extra.append("CI from Student-t; log10-fitted parameters get multiplicative CIs.")
        else:
            from hmfit_core.utils.errors import describe_resampling

            by_row = wild_block == "row" and groups is not None and bootstrap_kind != "residual"
            resampling = describe_resampling(
                block="row" if by_row else "element", n_units=int(np.unique(groups).size) if by_row else nobs,
                point_name="time point (spectrum)", J=jac_lin[:, free_idx].T if free_idx.size else None,
                groups=groups, n_params_free=int(free_idx.size), kind=bootstrap_kind)
            extra.append(resampling["text"])
            extra.extend(f"NOTE: {note}" for note in resampling["notes"])
        if method == "bootstrap_full_refit" and n_success is not None:
            for note in bootstrap_quality_notes(int(n_success or 0), int(n_fail or 0), B):
                extra.append(f"WARNING: {note}")
        extra.extend(f"WARNING: {note}" for note in [*conv_notes, *loose_notes])
        # Conditions of the fit under which no error method is trustworthy (not converged,
        # serially correlated residuals): repeated here so they travel with the numbers.
        extra.extend(f"WARNING: {note}" for note in (ctx.get("fit_warnings") or []))
        summary = summary + "\n" + "\n".join(extra)

        return {
            "param_names": param_names,
            "k_hat": k_hat,
            "median": median,
            "ci_2p5": ci_2p5,
            "ci_97p5": ci_97p5,
            "ci_16": ci_16,
            "ci_84": ci_84,
            "se": se,
            "perc_err": perc_err,
            "corr": corr,
            "summary": summary,
            "method": method,
            "B": B,
            "seed": seed,
            "wild": wild,
            "lam": lam,
            "max_iter": max_iter,
            "tol": tol,
            "n_success": n_success,
            "n_fail": n_fail,
            "bootstrap_kind": None if method == "analytic" else bootstrap_kind,
            **{k: resampling.get(k) for k in ("resample_by", "n_resampling_units", "n_effective_units")},
            "bootstrap_accounting": bootstrap_accounting(boot_summary),
            "dof": dof_eff,
            "param_status": parameter_status_codes(se, fixed_mask=fixed_arr, nonidentifiable=nonid_mask, dof=dof_eff,
                                                   not_located=loose),
        }

    def _build_errors_summary(
        self,
        *,
        method: str,
        B: int,
        seed: int | None,
        wild: str,
        lam: float,
        bootstrap_kind: str,
        max_iter: int | None = None,
        tol: float | None = None,
        fail_policy: str | None = None,
        n_success: int | None = None,
        n_fail: int | None = None,
    ) -> str:
        method_labels = {
            "analytic": "Analytical (covariance)",
            "bootstrap_linear": "Bootstrap (linearized)",
            "bootstrap_onestep": "Bootstrap (one-step LM)",
            "bootstrap_full_refit": "Bootstrap (full refit)",
        }
        lines = [f"Method: {method_labels.get(method, method)}"]
        if method != "analytic":
            seed_txt = "random" if seed is None else str(seed)
            if method == "bootstrap_full_refit":
                lines.append("method=full_refit")
                lines.append(f"B={B}, seed={seed_txt}, bootstrap={bootstrap_kind}, wild={wild}")
                if max_iter is not None and tol is not None:
                    lines.append(f"max_iter={int(max_iter)}, tol={float(tol):.3g}")
                if fail_policy:
                    lines.append(f"fail_policy={fail_policy}")
                if n_success is not None and n_fail is not None:
                    lines.append(f"n_success={int(n_success)}, n_fail={int(n_fail)}")
            else:
                lines.append(f"B={B}, seed={seed_txt}, bootstrap={bootstrap_kind}, wild={wild}, lambda={lam:g}")
        return "\n".join(lines)


KINETICS_ERROR_METHODS = [
    ("Analytical (covariance)", "analytic"),
    ("Bootstrap (linearized)", "bootstrap_linear"),
    ("Bootstrap (one-step LM)", "bootstrap_onestep"),
    ("Bootstrap (full refit)", "bootstrap_full_refit"),
]


def export_kinetics_errors_xlsx(path: str, output: dict[str, Any]) -> None:
    """Kinetics errors workbook: Results, Correlation and Meta sheets (unchanged layout)."""
    import pandas as pd

    from hmfit_core.utils.errors import PARAM_STATUS_NOTES

    names_raw = output.get("param_names")
    param_names = list(names_raw) if names_raw is not None else []
    df = pd.DataFrame(
        {
            "Parameter": param_names,
            "Estimate": output.get("k_hat"),
            "Median": output.get("median"),
            "CI 2.5": output.get("ci_2p5"),
            "CI 97.5": output.get("ci_97p5"),
            "CI 16": output.get("ci_16"),
            "CI 84": output.get("ci_84"),
            "SE": output.get("se"),
            "%err": output.get("perc_err"),
            # numeric NaN is kept above; the reason goes here
            "Note": [
                PARAM_STATUS_NOTES.get(code, "")
                for code in (list(output.get("param_status") or []) + [""] * len(param_names))[: len(param_names)]
            ],
        }
    )
    method_raw = str(output.get("method") or "")
    seed_raw = output.get("seed") if method_raw != "analytic" else None
    seed_val = "random" if seed_raw is None and method_raw != "analytic" else seed_raw
    b_val = output.get("B") if method_raw != "analytic" else None
    meta_rows = [
        ("method", method_raw),
        ("B", b_val),
        ("seed", seed_val),
        ("wild_type", output.get("wild")),
        ("lambda", output.get("lam")),
        ("max_iter", output.get("max_iter")),
        ("tol", output.get("tol")),
        ("n_success", output.get("n_success")),
        ("n_fail", output.get("n_fail")),
        ("bootstrap_type", output.get("bootstrap_kind")),
        ("resample_by", output.get("resample_by")),
        ("resampling_units", output.get("n_resampling_units")),
        ("effective_units", output.get("n_effective_units")),
    ]
    df_meta = pd.DataFrame(meta_rows, columns=["Key", "Value"])
    corr = output.get("corr")
    if corr is None:
        df_corr = pd.DataFrame({"Correlation": ["Not available (n<2)"]})
    else:
        df_corr = pd.DataFrame(corr, index=param_names, columns=param_names)
    with pd.ExcelWriter(path) as writer:
        df.to_excel(writer, sheet_name="Results", index=False)
        df_corr.to_excel(writer, sheet_name="Correlation")
        df_meta.to_excel(writer, sheet_name="Meta", index=False)
