from __future__ import annotations

from typing import Any, Callable

import numpy as np

from PySide6.QtCore import Qt, Signal

UNDEFINED_MARK = "\u2014"  # em dash: shown instead of "nan"; exports keep numeric NaN


def status_reason_text(tr, code: str) -> str:
    """Tooltip text explaining why a reported uncertainty is 0 or undefined."""
    reasons = {
        "fixed": tr("Fixed parameter: it was not estimated, so it has no uncertainty (SE = 0)."),
        "bound": tr("Undefined: parameter at a bound; its standard error is not valid."),
        "nonidentifiable": tr(
            "Undefined: this parameter is not identifiable from these data "
            "(the data carry no information about it)."
        ),
        "dof": tr("Undefined: insufficient degrees of freedom (dof \u2264 0). Add data points or fix parameters."),
        "efa_rank": tr("Not reported: EFA keeps fewer singular values than absorbing species, so the constants "
                       "may be shifted or imprecise. Keep more singular values or switch EFA off."),
        "failed": tr("Undefined: the error analysis could not compute this value."),
    }
    return reasons.get(str(code or ""), "")


CORR_UNDEFINED_TOOLTIP = (
    "Undefined: the correlation involves a fixed or non-identifiable parameter, "
    "or the degrees of freedom are insufficient."
)


def _parameter_space_label(param_names: list[str]) -> str | None:
    """Label of the reported quantity when every parameter shares it."""
    names = [str(n).strip().lower() for n in param_names]
    if not names:
        return None
    if all(n.startswith("pka") for n in names):
        return "pKa"
    if all(n.startswith("log_beta") or n.startswith("logbeta") for n in names):
        return "log \u03b2"
    if all(n.startswith("k") and n[1:].isdigit() for n in names):
        return "log10K"
    return None
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from hmfit_gui_qt.style.tables import style_table
from hmfit_gui_qt.workers.errors_worker import ErrorsWorker


DEFAULT_METHODS = [
    ("Analytical covariance", "analytic"),
    ("Bootstrap (linearized + wild)", "bootstrap_linear"),
    ("Bootstrap (one-step LM)", "bootstrap_onestep"),
    ("Bootstrap (full refit, audit)", "bootstrap_full_refit_audit"),
]
DEFAULT_BLOCKS = [
    ("Titration point (keeps channel correlation)", "row"),
    ("Data element (i.i.d. noise)", "element"),
]
DEFAULT_BLOCK_TOOLTIP = (
    "Titration point (default): the errors of one sample stay together (baseline shift, dilution, "
    "pipetting). With few points, or when few of them decide the constant, the interval is too short: "
    "the result says how many points count.\n"
    "Data element: every value has its own error. Better with few points, but only if the noise of "
    "neighbouring wavelengths or signals is really independent; if not, the interval can be half of "
    "what it should be.\n"
    "Neither option covers errors shared by consecutive samples: repeat the titration."
)
FULL_REFIT_METHODS = frozenset({"bootstrap_full_refit_audit", "bootstrap_full_refit"})
#: replicates proposed when a method is selected; a value the user typed is kept when the
#: method changes (only a value still equal to the previous method's default is replaced)
DEFAULT_REPLICATES = {"bootstrap_linear": 1000, "bootstrap_onestep": 500, "bootstrap_full_refit_audit": 200,
                      "bootstrap_full_refit": 200}
BOOTSTRAP_STRATEGY_ITEMS = [
    ("Standard (1 start)", "standard"),
    ("Robust (5 starts)", "robust"),
]
BOOTSTRAP_STRATEGY_TOOLTIP = (
    "Standard: every replicate is refitted once, from the fitted constants (a bootstrap conditional on "
    "the selected minimum).\n"
    "Robust: every replicate is refitted from 5 starts (the fitted constants, the guided start when "
    "available and deterministic perturbations within the bounds; fixed constants stay fixed); the "
    "best converged refit is kept and other minima are reported. About 5 times slower; use it when "
    "identifiability or competing solutions are suspected. Neither guarantees the global minimum."
)
EXECUTION_ITEMS = [
    ("Auto", "auto"),
    ("Sequential", "sequential"),
    ("Manual workers", "manual"),
]
EXECUTION_TOOLTIP = (
    "Auto: the first replicates are timed in this process; worker processes are started only when "
    "they finish sooner (one per physical core, one core left free).\n"
    "Sequential: one process.\nManual workers: the number of processes chosen here.\n"
    "The results do not depend on this choice: every replicate has its own random stream."
)
DEFAULT_RESULT_HEADERS = ["Parameter", "Estimate", "Median", "CI 2.5", "CI 97.5", "CI 16", "CI 84", "SE", "%err(K)"]


def limitations_first(summary: Any) -> str:
    """The summary as shown: warnings and notes on top, where they are read without scrolling."""
    lines = str(summary or "").splitlines()
    top = [ln for key in ("WARNING:", "NOTE:") for ln in lines if ln.strip().startswith(key)]
    return "\n".join(top + [ln for ln in lines if ln not in top])


class ErrorAnalysisWidget(QWidget):
    """Errors panel shared by every module.

    The technique decides which methods exist and how they are computed
    (``compute_payload_fn``); the panel only collects options, runs the worker and shows
    the output.  Options for a technique: ``methods`` (label, key), ``block_options`` and
    ``block_tooltip`` (resampling unit), ``bootstrap_kinds`` (an extra "Bootstrap type"
    choice, sent as ``bootstrap_kind``), ``result_headers``, ``infer_parameter_label``
    (pKa / log beta / log10K in the headers) and ``export_fn(path, output)``.
    """

    output_ready = Signal(object)

    def __init__(
        self,
        compute_payload_fn: Callable[..., dict[str, Any]],
        parent: QWidget | None = None,
        *,
        methods: list[tuple[str, str]] | None = None,
        block_options: list[tuple[str, str]] | None = None,
        block_tooltip: str | None = None,
        bootstrap_kinds: list[tuple[str, str]] | None = None,
        result_headers: list[str] | None = None,
        infer_parameter_label: bool = True,
        export_fn: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self._compute_payload_fn = compute_payload_fn
        self._methods = list(methods or DEFAULT_METHODS)
        self._block_options = list(block_options or DEFAULT_BLOCKS)
        self._block_tooltip = DEFAULT_BLOCK_TOOLTIP if block_tooltip is None else str(block_tooltip)
        self._bootstrap_kinds = list(bootstrap_kinds or [])
        self._result_headers = list(result_headers or DEFAULT_RESULT_HEADERS)
        self._infer_parameter_label = bool(infer_parameter_label)
        self._export_fn = export_fn
        self.combo_error_bootstrap: QComboBox | None = None
        self._errors_context: dict[str, Any] | None = None
        self._errors_last_output: dict[str, Any] | None = None
        self._errors_worker: ErrorsWorker | None = None
        self._results_ci_columns: tuple[int | None, int | None] = (None, None)
        self._build_ui()
        self._refresh_idle_state()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        controls_grid = QGridLayout()
        controls_grid.setColumnStretch(1, 1)
        controls_grid.setColumnStretch(3, 1)
        controls_grid.setColumnStretch(5, 1)
        controls_grid.setColumnStretch(7, 1)

        controls_grid.addWidget(QLabel("Error method"), 0, 0)
        self.combo_error_method = QComboBox(self)
        for label, key in self._methods:
            self.combo_error_method.addItem(label, key)
        self.combo_error_method.setToolTip(
            "Analytical: linearized covariance (fast; reliable when the model is well identified).\n"
            "Linearized + wild: same linearization, robust to heteroscedastic noise.\n"
            "One-step LM: re-linearizes on each bootstrap replicate.\n"
            "Full refit: refits every replicate; the reference method for non-linear / "
            "poorly identified models (slow)."
        )
        self.combo_error_method.currentIndexChanged.connect(self._on_error_method_changed)
        controls_grid.addWidget(self.combo_error_method, 0, 1, 1, 7)

        controls_grid.addWidget(QLabel("B (replicates)"), 1, 0)
        self.spin_error_b = QSpinBox(self)
        self.spin_error_b.setRange(50, 5000)
        self.spin_error_b.setValue(500)
        controls_grid.addWidget(self.spin_error_b, 1, 1)

        controls_grid.addWidget(QLabel("Seed"), 1, 2)
        self.edit_error_seed = QLineEdit(self)
        self.edit_error_seed.setPlaceholderText("optional")
        controls_grid.addWidget(self.edit_error_seed, 1, 3)

        controls_grid.addWidget(QLabel("Wild type"), 1, 4)
        self.combo_error_wild = QComboBox(self)
        self.combo_error_wild.addItem("Rademacher (+/-1)", "rademacher")
        self.combo_error_wild.addItem("Mammen", "mammen")
        controls_grid.addWidget(self.combo_error_wild, 1, 5)

        controls_grid.addWidget(QLabel("LM lambda"), 1, 6)
        self.spin_error_lambda = QDoubleSpinBox(self)
        self.spin_error_lambda.setDecimals(6)
        self.spin_error_lambda.setRange(0.0, 1e6)
        self.spin_error_lambda.setSingleStep(1e-3)
        self.spin_error_lambda.setValue(1e-3)
        controls_grid.addWidget(self.spin_error_lambda, 1, 7)

        self.lbl_error_max_iter = QLabel("Max iter", self)
        controls_grid.addWidget(self.lbl_error_max_iter, 2, 0)
        self.spin_error_max_iter = QSpinBox(self)
        self.spin_error_max_iter.setRange(5, 10000)
        self.spin_error_max_iter.setValue(30)
        controls_grid.addWidget(self.spin_error_max_iter, 2, 1)

        self.lbl_error_tol = QLabel("Tol", self)
        controls_grid.addWidget(self.lbl_error_tol, 2, 2)
        self.spin_error_tol = QDoubleSpinBox(self)
        self.spin_error_tol.setDecimals(12)
        self.spin_error_tol.setRange(1e-12, 1e-2)
        self.spin_error_tol.setSingleStep(1e-8)
        self.spin_error_tol.setValue(1e-8)
        controls_grid.addWidget(self.spin_error_tol, 2, 3)
        self.chk_error_custom_limits = QCheckBox("Custom refit limits", self)
        self.chk_error_custom_limits.setChecked(False)
        self.chk_error_custom_limits.setToolTip(
            "Off (default): every replicate is refitted with the optimizer's validated settings "
            "(TRF: the main fit's tolerances; acid-base: 1e-10; Powell and other minimizers: "
            "30 iterations, tol 1e-8).\n"
            "On: Max iter and Tol below are used.\n"
            "  TRF / least squares: Max iter = maximum residual evaluations (max_nfev); "
            "Tol = ftol = xtol = gtol.\n"
            "  Powell and other minimizers: Max iter = iterations (maxiter); Tol = xtol = ftol.\n"
            "The effective settings are recorded in the report.")
        self.chk_error_custom_limits.toggled.connect(self._on_error_custom_limits_changed)
        controls_grid.addWidget(self.chk_error_custom_limits, 6, 0, 1, 4)

        self.lbl_error_fail_policy = QLabel("Fail policy", self)
        controls_grid.addWidget(self.lbl_error_fail_policy, 2, 4)
        self.combo_error_fail_policy = QComboBox(self)
        self.combo_error_fail_policy.addItem("Skip failed replicates", "skip")
        self.combo_error_fail_policy.addItem("Stop on first failure", "stop")
        controls_grid.addWidget(self.combo_error_fail_policy, 2, 5, 1, 3)

        self.lbl_error_block = QLabel("Resample by", self)
        controls_grid.addWidget(self.lbl_error_block, 3, 0)
        self.combo_error_block = QComboBox(self)
        for label, key in self._block_options:
            self.combo_error_block.addItem(label, key)
        self.combo_error_block.setToolTip(self._block_tooltip)
        controls_grid.addWidget(self.combo_error_block, 3, 1, 1, 7)

        if self._bootstrap_kinds:
            controls_grid.addWidget(QLabel("Bootstrap type", self), 4, 0)
            self.combo_error_bootstrap = QComboBox(self)
            for label, key in self._bootstrap_kinds:
                self.combo_error_bootstrap.addItem(label, key)
            self.combo_error_bootstrap.currentIndexChanged.connect(lambda _i: self._on_error_method_changed())
            controls_grid.addWidget(self.combo_error_bootstrap, 4, 1, 1, 3)

        self.lbl_error_strategy = QLabel("Refit strategy", self)
        controls_grid.addWidget(self.lbl_error_strategy, 5, 0)
        self.combo_error_strategy = QComboBox(self)
        for label, key in BOOTSTRAP_STRATEGY_ITEMS:
            self.combo_error_strategy.addItem(label, key)
        self.combo_error_strategy.setToolTip(BOOTSTRAP_STRATEGY_TOOLTIP)
        controls_grid.addWidget(self.combo_error_strategy, 5, 1, 1, 3)
        self.lbl_error_execution = QLabel("Execution", self)
        controls_grid.addWidget(self.lbl_error_execution, 5, 4)
        self.combo_error_execution = QComboBox(self)
        for label, key in EXECUTION_ITEMS:
            self.combo_error_execution.addItem(label, key)
        self.combo_error_execution.setToolTip(EXECUTION_TOOLTIP)
        self.combo_error_execution.currentIndexChanged.connect(self._on_error_execution_changed)
        controls_grid.addWidget(self.combo_error_execution, 5, 5)
        self.spin_error_workers = QSpinBox(self)
        try:
            from hmfit_core.compute.resources import detect_hardware, recommended_workers

            _hw = detect_hardware()
            self.spin_error_workers.setRange(1, max(1, _hw.available_cpus))
            self.spin_error_workers.setValue(recommended_workers(_hw))
        except Exception:
            self.spin_error_workers.setRange(1, 64)
            self.spin_error_workers.setValue(1)
        self.spin_error_workers.setToolTip("Worker processes (Manual workers).")
        controls_grid.addWidget(self.spin_error_workers, 5, 6, 1, 2)
        self._b_default_method: str | None = None

        # Two label/field pairs per row: the panel keeps a moderate minimum width and the
        # left pane can be narrowed (the Errors page used to impose ~640 px on it).
        from hmfit_gui_qt.widgets.layout_utils import FlowLayout, reflow_label_grid

        reflow_label_grid(controls_grid, pairs_per_row=2)
        layout.addLayout(controls_grid)

        self.lbl_error_audit_warning = QLabel("", self)
        self.lbl_error_audit_warning.setWordWrap(True)
        self.lbl_error_audit_warning.setVisible(False)
        layout.addWidget(self.lbl_error_audit_warning)

        flags_row = FlowLayout()
        self.chk_error_ci_16_84 = QCheckBox("Include 16/84 percentiles", self)
        self.chk_error_ci_16_84.setChecked(False)
        self.chk_error_ci_16_84.toggled.connect(self._apply_errors_ci_visibility)
        flags_row.addWidget(self.chk_error_ci_16_84)

        self.chk_error_show_corr = QCheckBox("Show correlation matrix", self)
        self.chk_error_show_corr.setChecked(True)
        self.chk_error_show_corr.toggled.connect(self._apply_errors_corr_visibility)
        flags_row.addWidget(self.chk_error_show_corr)

        self.btn_error_compute = QPushButton("Compute", self)
        self.btn_error_compute.clicked.connect(self._on_error_compute_clicked)
        flags_row.addWidget(self.btn_error_compute)
        self.btn_error_export = QPushButton("Export XLSX", self)
        self.btn_error_export.setEnabled(False)
        self.btn_error_export.clicked.connect(self._on_error_export_clicked)
        flags_row.addWidget(self.btn_error_export)
        layout.addLayout(flags_row)

        progress_row = QHBoxLayout()
        self.lbl_error_status = QLabel("", self)
        progress_row.addWidget(self.lbl_error_status)
        self.progress_error = QProgressBar(self)
        self.progress_error.setVisible(False)
        self.progress_error.setTextVisible(True)
        self.progress_error.setFormat("Working...")
        progress_row.addWidget(self.progress_error, 1)
        self.btn_error_cancel = QPushButton("Cancel", self)
        self.btn_error_cancel.setEnabled(False)
        self.btn_error_cancel.clicked.connect(self._on_error_cancel_clicked)
        progress_row.addWidget(self.btn_error_cancel)
        layout.addLayout(progress_row)

        layout.addWidget(QLabel("Results", self))
        self.table_error_results = QTableWidget(self)
        style_table(self.table_error_results)
        self.table_error_results.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table_error_results.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table_error_results.setAlternatingRowColors(True)
        self.table_error_results.verticalHeader().setVisible(False)
        layout.addWidget(self.table_error_results, 1)

        self.lbl_error_extra = QLabel("Derived tables", self)
        self.lbl_error_extra.setVisible(False)
        layout.addWidget(self.lbl_error_extra)
        self.tabs_error_extra = QTabWidget(self)
        self.tabs_error_extra.setVisible(False)
        layout.addWidget(self.tabs_error_extra)

        self.lbl_error_corr = QLabel("Correlation matrix", self)
        layout.addWidget(self.lbl_error_corr)
        self.table_error_corr = QTableWidget(self)
        style_table(self.table_error_corr)
        self.table_error_corr.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table_error_corr.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table_error_corr.setAlternatingRowColors(True)
        layout.addWidget(self.table_error_corr)

        layout.addWidget(QLabel("Summary", self))
        self.text_error_summary = QPlainTextEdit(self)
        self.text_error_summary.setReadOnly(True)
        self.text_error_summary.setMinimumHeight(90)
        layout.addWidget(self.text_error_summary)

        self._set_default_results_headers()
        self._apply_errors_ci_visibility()
        self._apply_errors_corr_visibility()
        self._on_error_method_changed()

    def _set_default_results_headers(self) -> None:
        columns = self._label_columns(list(self._result_headers))
        self.table_error_results.setColumnCount(len(columns))
        self.table_error_results.setHorizontalHeaderLabels(columns)
        header = self.table_error_results.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for col in range(1, len(columns)):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)
        self._results_ci_columns = (5, 6)

    def _status_reason(self, code: str) -> str:
        return status_reason_text(self.tr, code)

    def _label_columns(self, columns: list[str]) -> list[str]:
        """Show the real parameter (pKa, log beta, log10K) in Estimate/SE headers."""
        label = getattr(self, "_param_label", None)
        out = []
        for name in columns:
            key = str(name).strip()
            if label and key in {"Estimate", "Estimate log10K"}:
                out.append(self.tr("Estimate ({0})").replace("{0}", label))
            elif label and key in {"SE", "SE(log10K)"}:
                out.append(self.tr("SE ({0})").replace("{0}", label))
            elif key == "Estimate log10K":
                out.append(self.tr("Estimate"))
            elif key == "SE(log10K)":
                out.append(self.tr("SE"))
            else:
                out.append(key)
        return out

    def _row_reason(self, row: int) -> str:
        status = list(getattr(self, "_param_status", None) or [])
        return self._status_reason(status[row]) if 0 <= row < len(status) else ""

    def set_supported_methods(self, supported_methods: set[str] | list[str], *, default: str = "analytic") -> None:
        supported = {str(method) for method in supported_methods}
        model = self.combo_error_method.model()
        for idx in range(self.combo_error_method.count()):
            method = str(self.combo_error_method.itemData(idx) or "")
            item = model.item(idx)
            if item is not None:
                item.setEnabled(method in supported)
        current_method = str(self.combo_error_method.currentData() or "")
        if current_method not in supported:
            default_index = self.combo_error_method.findData(default)
            if default_index >= 0:
                self.combo_error_method.setCurrentIndex(default_index)
            else:
                for idx in range(self.combo_error_method.count()):
                    method = str(self.combo_error_method.itemData(idx) or "")
                    if method in supported:
                        self.combo_error_method.setCurrentIndex(idx)
                        break

    def _parameter_label(self, names) -> str | None:
        if not self._infer_parameter_label:
            return None
        return _parameter_space_label([str(v) for v in (names or [])])

    @staticmethod
    def is_full_refit(method: str) -> bool:
        return str(method) in FULL_REFIT_METHODS

    def has_errors_context(self) -> bool:
        return bool(self._errors_context)

    def last_output(self) -> dict[str, Any] | None:
        return self._errors_last_output

    # Set by the module: returns the run id of the calculation the context belongs to, so an
    # uncertainty analysis is attached to that run only (never to another fit).
    run_id_provider = None

    def set_errors_context(self, context: dict[str, Any] | None, *, auto_compute: bool = False) -> None:
        if context is not None and callable(self.run_id_provider):
            context = dict(context)
            context.setdefault("run_id", self.run_id_provider())
        self._errors_context = context
        self._errors_last_output = None
        self._param_status = []
        names = (context or {}).get("parameter_names") or (context or {}).get("param_names") or []
        self._param_label = self._parameter_label(names)
        self.btn_error_export.setEnabled(False)
        self._clear_errors_tables()
        self._set_default_results_headers()
        self._refresh_idle_state()
        if context and auto_compute:
            self.combo_error_method.setCurrentIndex(0)
            self._on_error_compute_clicked()

    def compute_now(self) -> dict[str, Any]:
        if not self._errors_context:
            raise ValueError("Run a fit first.")
        options = self._collect_errors_options()
        payload = {"ctx": dict(self._errors_context), "options": options}
        self._errors_last_options = dict(options) if isinstance(options, dict) else {}
        output = self._compute_errors_payload(payload)
        self._apply_errors_output(output)
        return output

    def _refresh_idle_state(self) -> None:
        running = self._errors_worker is not None
        has_context = bool(self._errors_context)
        controls = [
            self.combo_error_method,
            self.spin_error_b,
            self.edit_error_seed,
            self.combo_error_wild,
            self.spin_error_lambda,
            self.spin_error_max_iter,
            self.spin_error_tol,
            self.combo_error_fail_policy,
            self.combo_error_block,
            self.chk_error_ci_16_84,
            self.chk_error_show_corr,
            self.combo_error_strategy,
            self.combo_error_execution,
            self.chk_error_custom_limits,
        ]
        if self.combo_error_bootstrap is not None:
            controls.append(self.combo_error_bootstrap)
        for widget in controls:
            widget.setEnabled((not running) and has_context)
        self._on_error_execution_changed()
        self._on_error_custom_limits_changed()
        self._update_robust_availability()
        self.btn_error_compute.setEnabled((not running) and has_context)
        self.btn_error_cancel.setEnabled(running)
        self.btn_error_export.setEnabled((not running) and self._errors_last_output is not None)

    def _on_error_method_changed(self) -> None:
        method = str(self.combo_error_method.currentData() or "")
        is_bootstrap = method.startswith("bootstrap")
        is_onestep = method == "bootstrap_onestep"
        is_full_refit = self.is_full_refit(method)
        self.spin_error_b.setEnabled(is_bootstrap and self._errors_worker is None and bool(self._errors_context))
        if self.combo_error_bootstrap is not None:
            self.combo_error_bootstrap.setEnabled(      # the linearized bootstrap has only the wild form
                is_bootstrap and method != "bootstrap_linear" and self._errors_worker is None
                and bool(self._errors_context))
        self.combo_error_wild.setEnabled(is_bootstrap and self._errors_worker is None and bool(self._errors_context))
        self.spin_error_lambda.setEnabled(is_onestep and self._errors_worker is None and bool(self._errors_context))
        residual = (self.combo_error_bootstrap is not None and method != "bootstrap_linear"
                    and self.combo_error_bootstrap.currentData() == "residual")     # always single data elements
        self.combo_error_block.setEnabled(
            is_bootstrap and not residual and self._errors_worker is None and bool(self._errors_context))
        self.lbl_error_max_iter.setVisible(is_full_refit)
        self.spin_error_max_iter.setVisible(is_full_refit)
        self.lbl_error_tol.setVisible(is_full_refit)
        self.spin_error_tol.setVisible(is_full_refit)
        self.chk_error_custom_limits.setVisible(is_full_refit)
        self._on_error_custom_limits_changed()
        self.lbl_error_fail_policy.setVisible(is_full_refit)
        self.combo_error_fail_policy.setVisible(is_full_refit)
        self.lbl_error_audit_warning.setText(
            f"Warning: {self.combo_error_method.currentText()} can take several minutes. "
            "Use Cancel to stop the computation if needed."
        )
        self.lbl_error_audit_warning.setVisible(is_full_refit)
        for widget in (self.lbl_error_strategy, self.combo_error_strategy, self.lbl_error_execution,
                       self.combo_error_execution, self.spin_error_workers):
            widget.setVisible(is_full_refit)
        self._apply_default_replicates(method)

    def _apply_default_replicates(self, method: str) -> None:
        """Propose the method's default B, keeping a value the user typed."""
        new_default = DEFAULT_REPLICATES.get(method)
        if new_default is None:
            return
        old_default = DEFAULT_REPLICATES.get(self._b_default_method) if self._b_default_method else None
        current = int(self.spin_error_b.value())
        # untouched: still the previous method's default, or the widget's initial value
        if self._b_default_method is None or current == old_default:
            self.spin_error_b.setValue(int(new_default))
        self._b_default_method = method

    def _on_error_custom_limits_changed(self) -> None:
        idle = self._errors_worker is None and bool(self._errors_context)
        custom = self.chk_error_custom_limits.isChecked()
        self.spin_error_max_iter.setEnabled(custom and idle)
        self.spin_error_tol.setEnabled(custom and idle)

    def _on_error_execution_changed(self) -> None:
        manual = str(self.combo_error_execution.currentData() or "auto") == "manual"
        self.spin_error_workers.setEnabled(manual and self._errors_worker is None and bool(self._errors_context))

    def _update_robust_availability(self) -> None:
        """Robust is offered only where the refit supports several starts (Spectroscopy and
        acid-base imposed-pH fits: context key ``robust_bootstrap``)."""
        supported = bool((self._errors_context or {}).get("robust_bootstrap"))
        model = self.combo_error_strategy.model()
        idx = self.combo_error_strategy.findData("robust")
        item = model.item(idx) if hasattr(model, "item") and idx >= 0 else None
        if item is not None:
            item.setEnabled(supported)
            item.setToolTip("" if supported else "Not available for this technique or fit.")
        if not supported and self.combo_error_strategy.currentData() == "robust":
            self.combo_error_strategy.setCurrentIndex(self.combo_error_strategy.findData("standard"))

    def _apply_errors_ci_visibility(self) -> None:
        show = bool(self.chk_error_ci_16_84.isChecked())
        for column in self._results_ci_columns:
            if column is not None and 0 <= column < self.table_error_results.columnCount():
                self.table_error_results.setColumnHidden(column, not show)

    def _apply_errors_corr_visibility(self) -> None:
        show = bool(self.chk_error_show_corr.isChecked())
        self.lbl_error_corr.setVisible(show)
        self.table_error_corr.setVisible(show)

    def _parse_error_seed(self) -> int | None:
        raw = str(self.edit_error_seed.text() or "").strip()
        if not raw:
            return None
        try:
            return int(raw)
        except ValueError as exc:
            raise ValueError("Seed must be an integer.") from exc

    def _collect_errors_options(self) -> dict[str, Any]:
        seed = self._parse_error_seed()
        method = str(self.combo_error_method.currentData() or "analytic")
        if seed is None and method.startswith("bootstrap"):
            # Always record the seed so every bootstrap result can be reproduced.
            import secrets

            seed = int(secrets.randbelow(2**31 - 1))
        options = {
            "method": method,
            "seed": seed,
            "wild_block": str(self.combo_error_block.currentData() or "row"),
            "wild": str(self.combo_error_wild.currentData() or "rademacher"),
            "lam": float(self.spin_error_lambda.value()),
            "B": int(self.spin_error_b.value()),
            "include_16_84": bool(self.chk_error_ci_16_84.isChecked()),
            # None: the optimizer's validated defaults (see the Custom refit limits tooltip)
            "max_iter": int(self.spin_error_max_iter.value()) if self.chk_error_custom_limits.isChecked() else None,
            "tol": float(self.spin_error_tol.value()) if self.chk_error_custom_limits.isChecked() else None,
            "fail_policy": str(self.combo_error_fail_policy.currentData() or "skip"),
            "bootstrap_strategy": str(self.combo_error_strategy.currentData() or "standard"),
            "execution_policy": str(self.combo_error_execution.currentData() or "auto"),
            "workers": int(self.spin_error_workers.value()),
        }
        if self.combo_error_bootstrap is not None:
            options["bootstrap_kind"] = str(self.combo_error_bootstrap.currentData() or "wild")
        return options

    def _on_error_compute_clicked(self) -> None:
        if self._errors_worker is not None:
            QMessageBox.information(self, "Errors", "An errors computation is already running.")
            return
        if not self._errors_context:
            QMessageBox.warning(self, "Errors", "Run a fit first.")
            return
        try:
            options = self._collect_errors_options()
        except Exception as exc:
            QMessageBox.warning(self, "Errors", str(exc))
            return
        payload = {"ctx": dict(self._errors_context), "options": options}
        self._errors_last_options = dict(options) if isinstance(options, dict) else {}
        self._start_errors_worker(payload)

    def _start_errors_worker(self, payload: dict[str, Any]) -> None:
        self._errors_last_output = None
        self.btn_error_export.setEnabled(False)
        self._set_errors_busy(True, payload.get("options") or {})
        self._errors_worker = ErrorsWorker(self._compute_errors_payload, payload=payload, parent=self)
        self._errors_worker.confirm_requested.connect(self._on_error_confirm_requested,
                                                      Qt.ConnectionType.QueuedConnection)
        worker_thread = self._errors_worker.thread()
        worker_thread.finished.connect(self._on_error_thread_finished, Qt.ConnectionType.QueuedConnection)
        self._errors_worker.progress.connect(self._on_error_progress, Qt.ConnectionType.QueuedConnection)
        self._errors_worker.result.connect(self._on_error_worker_result, Qt.ConnectionType.QueuedConnection)
        self._errors_worker.error.connect(self._on_error_worker_error, Qt.ConnectionType.QueuedConnection)
        self._errors_worker.cancelled.connect(self._on_error_worker_cancelled, Qt.ConnectionType.QueuedConnection)
        self._errors_worker.finished.connect(self._on_error_worker_finished, Qt.ConnectionType.QueuedConnection)
        self._errors_worker.start()

    def _compute_errors_payload(
        self,
        payload: dict[str, Any],
        *,
        progress_cb=None,
        cancel_cb=None,
    ) -> dict[str, Any]:
        return self._compute_payload_fn(payload, progress_cb=progress_cb, cancel_cb=cancel_cb)

    def _on_error_confirm_requested(self, estimate: object) -> None:
        """Long run (estimated > 10 min): Continue / Reduce replicates / Change strategy / Cancel."""
        worker = self._errors_worker
        if worker is None:
            return
        est = dict(estimate) if isinstance(estimate, dict) else {}
        secs = float(est.get("remaining_seconds") or 0.0)
        per = float(est.get("seconds_per_replicate") or 0.0)
        done = int(est.get("completed") or 0)
        total = int(est.get("total") or 0)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Errors")
        box.setText(f"The bootstrap is estimated to need about {secs / 60:.0f} more minutes "
                    f"({done}/{total} replicates done, {per:.2f} s each, {est.get('workers', 1)} worker(s)).")
        box.setInformativeText("Continue, run fewer replicates, stop to change the strategy, or cancel.")
        b_cont = box.addButton("Continue", QMessageBox.ButtonRole.AcceptRole)
        b_red = box.addButton("Reduce replicates", QMessageBox.ButtonRole.ActionRole)
        b_chg = box.addButton("Change strategy", QMessageBox.ButtonRole.ActionRole)
        b_can = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(b_cont)
        box.exec()
        clicked = box.clickedButton()
        decision = {"action": "continue"}
        if clicked is b_red:
            from PySide6.QtWidgets import QInputDialog

            # replicates that fit in about 5 minutes at the measured rate
            suggestion = done + int(300.0 / max(secs / max(total - done, 1), 1e-9))
            n, ok = QInputDialog.getInt(self, "Errors", "Number of replicates:",
                                        max(done, min(total, suggestion)), max(done, 1), total)
            decision = {"action": "reduce", "n": int(n)} if ok else {"action": "continue"}
        elif clicked is b_chg:
            decision = {"action": "change_strategy"}
        elif clicked is b_can:
            decision = {"action": "cancel"}
        worker.set_confirm_decision(decision)

    def _set_errors_busy(self, running: bool, options: dict[str, Any]) -> None:
        if running:
            self._configure_errors_progress(options)
            self.lbl_error_status.setText("Computing errors...")
        else:
            self.lbl_error_status.setText("")
            self.progress_error.setVisible(False)
        self._refresh_idle_state()

    def _configure_errors_progress(self, options: dict[str, Any]) -> None:
        method = str(options.get("method") or "")
        self.progress_error.setVisible(True)
        if self.is_full_refit(method):
            total = max(int(options.get("B") or 0), 1)
            self.progress_error.setRange(0, total)
            self.progress_error.setValue(0)
            self.progress_error.setFormat("Bootstrap %v/%m")
        else:
            self.progress_error.setRange(0, 0)
            self.progress_error.setFormat("Working...")

    def _on_error_progress(self, payload: object) -> None:
        if isinstance(payload, dict):
            current = payload.get("current")
            total = payload.get("total")
            n_success = payload.get("n_success")
            n_fail = payload.get("n_fail")
            if total is not None:
                try:
                    total_int = int(total)
                    current_int = int(current or 0)
                except Exception:
                    return
                if total_int > 0:
                    self.progress_error.setRange(0, total_int)
                    self.progress_error.setValue(current_int)
                    if n_success is not None and n_fail is not None:
                        self.progress_error.setFormat(
                            f"Bootstrap {current_int}/{total_int} (ok {int(n_success)}, fail {int(n_fail)})"
                        )
                    if payload.get("text"):
                        self.lbl_error_status.setText(str(payload.get("note") or payload["text"]))
            return
        if isinstance(payload, str):
            self.lbl_error_status.setText(str(payload))

    def _on_error_cancel_clicked(self) -> None:
        if self._errors_worker is None:
            return
        self._errors_worker.request_cancel()
        self.lbl_error_status.setText("Cancelling...")

    def _on_error_worker_result(self, output: dict[str, Any]) -> None:
        self._apply_errors_output(output)

    def _on_error_worker_error(self, message: str) -> None:
        QMessageBox.critical(self, "Errors", str(message))

    def _on_error_worker_cancelled(self) -> None:
        reason = getattr(self._errors_worker, "cancel_reason", None) if self._errors_worker is not None else None
        if reason == "change_strategy":
            self.text_error_summary.setPlainText(
                "Stopped to change the strategy: choose another method, strategy or number of replicates "
                "and press Compute. No partial result is kept.")
            self.lbl_error_status.setText("Stopped.")
            return
        self.text_error_summary.setPlainText("Cancelled by user.")
        self.lbl_error_status.setText("Cancelled.")

    def _on_error_worker_finished(self) -> None:
        self._set_errors_busy(False, {})

    def _on_error_thread_finished(self) -> None:
        self._errors_worker = None
        self._refresh_idle_state()

    def _apply_errors_output(self, output: dict[str, Any]) -> None:
        self._param_status = list(output.get("param_status") or [])
        self._param_label = self._parameter_label(output.get("param_names") or [])
        if output.get("results_columns") and output.get("results_rows") is not None:
            columns = [str(value) for value in (output.get("results_columns") or [])]
            rows = list(output.get("results_rows") or [])
            self._populate_results_table(columns, rows)
        else:
            self._populate_legacy_results(output)

        corr = output.get("corr")
        param_names = [str(value) for value in (output.get("param_names") or [])]
        if corr is not None and self.chk_error_show_corr.isChecked():
            self._populate_corr_table(np.asarray(corr, dtype=float), param_names)
        else:
            self._clear_corr_table()

        self._apply_result_states(output)
        self._render_extra_tables(list(output.get("extra_tables") or []))
        self.text_error_summary.setPlainText(limitations_first(output.get("summary")))
        self._errors_last_output = output
        self._refresh_idle_state()
        tagged = dict(output)
        tagged.setdefault("run_id", (self._errors_context or {}).get("run_id"))
        tagged.setdefault("options", dict(getattr(self, "_errors_last_options", {}) or {}))
        self.output_ready.emit(tagged)

    def _apply_result_states(self, output: dict[str, Any]) -> None:
        """Status column (fitted / fixed / at bound / undefined) from the core's own flags.

        Display only: the output (and the exported workbook) is not changed.
        """
        from hmfit_gui_qt.style.tables import STATE_TOOLTIPS, apply_row_state, fit_columns, row_state

        table = self.table_error_results
        headers = [table.horizontalHeaderItem(c).text() if table.horizontalHeaderItem(c) else ""
                   for c in range(table.columnCount())]
        if any(h.strip().lower() == "status" for h in headers):
            return
        ctx = self._errors_context or {}

        def as_list(value):
            return list(value) if value is not None else None

        status = as_list(output.get("param_status"))
        fixed = as_list(ctx.get("fixed_mask"))
        bound = as_list(ctx.get("active_bound_mask"))
        col = table.columnCount()
        table.setColumnCount(col + 1)
        table.setHorizontalHeaderItem(col, QTableWidgetItem("Status"))
        fit_columns(table, min_chars=6)
        for row in range(table.rowCount()):
            state = row_state(row, param_status=status, fixed_mask=fixed, active_bound_mask=bound)
            item = QTableWidgetItem(state)
            item.setToolTip(STATE_TOOLTIPS.get(state, ""))
            table.setItem(row, col, item)
            apply_row_state(table, row, state, extra_tooltip=self._row_reason(row) or "")

    def _pka_equilibria(self) -> dict[str, str]:
        eq = list((self._errors_context or {}).get("pka_equilibria") or [])
        return {f"pKa{i + 1}": str(v) for i, v in enumerate(eq) if v}

    def _populate_results_table(self, columns: list[str], rows: list[Any]) -> None:
        self.table_error_results.clear()
        self.table_error_results.setColumnCount(len(columns))
        self.table_error_results.setHorizontalHeaderLabels(self._label_columns(columns))
        self.table_error_results.setRowCount(len(rows))
        ci16_col = None
        ci84_col = None
        for idx, name in enumerate(columns):
            normalized = name.strip().lower().replace("%", "").replace(".", "").replace(" ", "")
            if normalized in {"ci16", "p16"}:
                ci16_col = idx
            if normalized in {"ci84", "p84"}:
                ci84_col = idx
        self._results_ci_columns = (ci16_col, ci84_col)
        header = self.table_error_results.horizontalHeader()
        if columns:
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for col in range(1, len(columns)):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)
        equilibria = self._pka_equilibria()
        for row_idx, row in enumerate(rows):
            values = list(row) if isinstance(row, (list, tuple)) else [row]
            if values and str(values[0]) in equilibria:
                # Show which equilibrium each pKa belongs to (HM fit order: pKa1 = most basic site).
                values[0] = f"{values[0]} ({equilibria[str(values[0])]})"
            reason = self._row_reason(row_idx)
            for col_idx, value in enumerate(values[: len(columns)]):
                align_left = col_idx == 0
                self._set_table_cell(
                    self.table_error_results, row_idx, col_idx, value, align_left=align_left,
                    tooltip=reason if (col_idx == 0 or self._is_undefined(value)) else None,
                )
        self._apply_errors_ci_visibility()

    def _populate_legacy_results(self, output: dict[str, Any]) -> None:
        self._set_default_results_headers()
        def arr(key: str) -> np.ndarray:
            value = output.get(key)
            return np.asarray(value if value is not None else [], dtype=float)

        names_raw = output.get("param_names")
        param_names = list(names_raw) if names_raw is not None else []
        k_hat, median, ci_2p5, ci_97p5 = arr("k_hat"), arr("median"), arr("ci_2p5"), arr("ci_97p5")
        ci_16 = output.get("ci_16")
        ci_84 = output.get("ci_84")
        se_log10 = arr("se_log10") if output.get("se_log10") is not None else arr("se")
        perc_err = arr("perc_err")
        self.table_error_results.setRowCount(len(param_names))
        for row, name in enumerate(param_names):
            self._set_table_cell(self.table_error_results, row, 0, str(name), align_left=True,
                                 tooltip=self._row_reason(row) or None)
            self._set_table_cell(self.table_error_results, row, 1, self._fmt_num(k_hat, row))
            self._set_table_cell(self.table_error_results, row, 2, self._fmt_num(median, row))
            self._set_table_cell(self.table_error_results, row, 3, self._fmt_num(ci_2p5, row))
            self._set_table_cell(self.table_error_results, row, 4, self._fmt_num(ci_97p5, row))
            self._set_table_cell(self.table_error_results, row, 5, self._fmt_num(ci_16, row))
            self._set_table_cell(self.table_error_results, row, 6, self._fmt_num(ci_84, row))
            self._set_table_cell(self.table_error_results, row, 7, self._fmt_num(se_log10, row))
            self._set_table_cell(self.table_error_results, row, 8, self._fmt_num(perc_err, row))
            reason = self._row_reason(row)
            if reason:
                for col in range(1, 9):
                    item = self.table_error_results.item(row, col)
                    if item is not None and item.text() == UNDEFINED_MARK:
                        item.setToolTip(reason)
        self._apply_errors_ci_visibility()

    def _render_extra_tables(self, extra_tables: list[dict[str, Any]]) -> None:
        self.tabs_error_extra.clear()
        has_tables = False
        for table_def in extra_tables:
            name = str(table_def.get("name") or "Table")
            columns = [str(value) for value in (table_def.get("columns") or [])]
            rows = list(table_def.get("rows") or [])
            row_headers = [str(value) for value in (table_def.get("row_headers") or [])]
            table = QTableWidget(self.tabs_error_extra)
            style_table(table)
            table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
            table.setAlternatingRowColors(True)
            table.setColumnCount(len(columns))
            table.setHorizontalHeaderLabels(columns)
            table.setRowCount(len(rows))
            if row_headers and len(row_headers) == len(rows):
                table.setVerticalHeaderLabels(row_headers)
            else:
                table.verticalHeader().setVisible(False)
            header = table.horizontalHeader()
            for col in range(len(columns)):
                header.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch if col else QHeaderView.ResizeMode.ResizeToContents)
            for row_idx, row in enumerate(rows):
                values = list(row) if isinstance(row, (list, tuple)) else [row]
                for col_idx, value in enumerate(values[: len(columns)]):
                    self._set_table_cell(table, row_idx, col_idx, value, align_left=(col_idx == 0))
            self.tabs_error_extra.addTab(table, name)
            has_tables = True
        self.lbl_error_extra.setVisible(has_tables)
        self.tabs_error_extra.setVisible(has_tables)

    def _set_table_cell(
        self,
        table: QTableWidget,
        row: int,
        col: int,
        value: Any,
        *,
        align_left: bool = False,
        tooltip: str | None = None,
    ) -> None:
        text = str(value) if value is not None else ""
        if isinstance(value, (float, np.floating)):
            text = UNDEFINED_MARK if not np.isfinite(float(value)) else f"{float(value):.6g}"
        elif text.strip().lower() == "nan":
            text = UNDEFINED_MARK
        item = QTableWidgetItem(text)
        if tooltip:
            item.setToolTip(tooltip)
        if align_left:
            item.setTextAlignment(int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter))
        else:
            item.setTextAlignment(int(Qt.AlignmentFlag.AlignCenter))
        table.setItem(row, col, item)

    def _fmt_num(self, arr: Any, idx: int) -> str:
        if arr is None:
            return ""
        try:
            val = float(np.asarray(arr).ravel()[idx])
        except Exception:
            return ""
        if not np.isfinite(val):
            return UNDEFINED_MARK
        return f"{val:.6g}"

    @staticmethod
    def _is_undefined(value: Any) -> bool:
        if isinstance(value, (float, np.floating)):
            return not np.isfinite(float(value))
        return str(value).strip().lower() == "nan"

    def _populate_corr_table(self, corr: np.ndarray, param_names: list[str]) -> None:
        if corr.size == 0:
            self._clear_corr_table()
            return
        p = corr.shape[0]
        self.table_error_corr.clear()
        self.table_error_corr.setRowCount(p)
        self.table_error_corr.setColumnCount(p)
        self.table_error_corr.setHorizontalHeaderLabels(param_names)
        self.table_error_corr.setVerticalHeaderLabels(param_names)
        self.table_error_corr.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for i in range(p):
            for j in range(p):
                val = corr[i, j]
                if np.isfinite(val):
                    self._set_table_cell(self.table_error_corr, i, j, f"{val:.3f}")
                else:
                    self._set_table_cell(
                        self.table_error_corr, i, j, UNDEFINED_MARK,
                        tooltip=self.tr(CORR_UNDEFINED_TOOLTIP),
                    )

    def _clear_corr_table(self) -> None:
        self.table_error_corr.clear()
        self.table_error_corr.setRowCount(0)
        self.table_error_corr.setColumnCount(0)

    def _clear_errors_tables(self) -> None:
        self.table_error_results.setRowCount(0)
        self._clear_corr_table()
        self.tabs_error_extra.clear()
        self.tabs_error_extra.setVisible(False)
        self.lbl_error_extra.setVisible(False)
        self.text_error_summary.clear()

    def _on_error_export_clicked(self) -> None:
        if not self._errors_last_output:
            QMessageBox.information(self, "Errors", "Compute errors first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export errors", "errors.xlsx", "Excel (*.xlsx)")
        if not path:
            return
        if not str(path).lower().endswith(".xlsx"):
            path = f"{path}.xlsx"
        if self._export_fn is not None:
            try:
                self._export_fn(str(path), self._errors_last_output)
            except Exception as exc:
                QMessageBox.critical(self, "Export error", str(exc))
            return
        try:
            import pandas as pd

            output = self._errors_last_output
            frames = output.get("export_frames")
            with pd.ExcelWriter(path) as writer:
                if isinstance(frames, dict) and frames:
                    for sheet_name, data in frames.items():
                        df = self._to_frame(data)
                        if df is None or df.empty:
                            continue
                        use_index = str(sheet_name) in {"Covariance", "Correlation"}
                        df.to_excel(writer, sheet_name=str(sheet_name)[:31], index=use_index)
                else:
                    param_names = list(output.get("param_names") or [])
                    df = pd.DataFrame(
                        {
                            "Parameter": param_names,
                            "Estimate": output.get("k_hat"),
                            "Median": output.get("median"),
                            "CI 2.5": output.get("ci_2p5"),
                            "CI 97.5": output.get("ci_97p5"),
                            "CI 16": output.get("ci_16"),
                            "CI 84": output.get("ci_84"),
                            "SE": output.get("se_log10"),
                            "%err(K)": output.get("perc_err"),
                            "Note": self._export_notes(output, len(param_names)),
                        }
                    )
                    df.to_excel(writer, sheet_name="Results", index=False)
                    corr = output.get("corr")
                    if corr is not None:
                        pd.DataFrame(corr, index=param_names, columns=param_names).to_excel(
                            writer,
                            sheet_name="Correlation",
                        )
                summary = str(output.get("summary") or "").strip()
                if summary:
                    pd.DataFrame({"summary": summary.splitlines()}).to_excel(
                        writer,
                        sheet_name="Summary",
                        index=False,
                    )
        except Exception as exc:
            QMessageBox.critical(self, "Export error", str(exc))

    def _export_notes(self, output: dict[str, Any], n: int) -> list[str]:
        """Plain-text reason per parameter; numeric NaN is kept in the value columns."""
        from hmfit_core.utils.errors import PARAM_STATUS_NOTES

        status = list(output.get("param_status") or [])
        return [PARAM_STATUS_NOTES.get(status[i], "") if i < len(status) else "" for i in range(n)]

    def _to_frame(self, data: Any):
        import pandas as pd

        if data is None:
            return None
        if isinstance(data, pd.DataFrame):
            return data
        if isinstance(data, dict):
            return pd.DataFrame(data)
        return pd.DataFrame(data)
