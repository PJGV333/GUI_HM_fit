# SPDX-License-Identifier: GPL-3.0-or-later
"""Results workspace shared by the four modules: Results | Diagnostics | Console.

It sits below the main plot. Everything it shows comes from a ``RunRecord``
(hmfit_core.reporting.run_record) built when a calculation ends; tables are never parsed
from console text.

* Results     - compact run header, outcome chip, parameter table (QTableView + model,
                multi-cell selection, Ctrl+C copies tab-separated full-precision values),
                global statistics, important warnings, actions (Copy selected, Copy table,
                decimals, Full report, Save results, Maximize results).
* Diagnostics - Check | Status | Details in ten sections; statuses are words with a
                symbol (Passed / Warning / Failed / Not assessed / Not applicable), never
                colour only and never "None"; technical rows on demand.
* Console     - the chronological log (filters only hide; the history is kept).

``ResultsWorkspace`` keeps the API of the former ``DiagnosticsPanel`` (status chips,
``log``, ``set_running_status`` ...), so every module uses it unchanged and adds:
``configure(module=..., project_provider=...)`` and ``config=`` when a run starts.
"""
from __future__ import annotations

import datetime as _dt
import time
from typing import Any, Callable

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut, QTextDocument
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QScrollArea,
    QApplication,
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableView,
    QTabWidget,
    QTextBrowser,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from hmfit_core.reporting.formatting import NOT_AVAILABLE, copy_text, format_number
from hmfit_core.reporting.run_record import (
    DIAGNOSTIC_SECTIONS,
    FAILED,
    NOT_APPLICABLE,
    NOT_ASSESSED,
    OUTCOME_CONVERGED,
    OUTCOME_FAILED,
    OUTCOME_INVALID,
    OUTCOME_LIMITATIONS,
    PASSED,
    WARNING,
    RunRecord,
    build_run_record,
)
from hmfit_gui_qt.style.icons import set_icon
from hmfit_gui_qt.style.theme import set_text_kind
from hmfit_gui_qt.style.tokens import SPACE_L, SPACE_M, SPACE_S
from hmfit_gui_qt.widgets.fit_status import summarize_fit
from hmfit_gui_qt.widgets.layout_utils import ElidedLabel, FlowLayout
from hmfit_gui_qt.widgets.log_console import LogConsole

STATUS_SYMBOL = {PASSED: "✔", WARNING: "⚠", FAILED: "✖", NOT_ASSESSED: "○", NOT_APPLICABLE: "–"}
STATUS_RANK = {FAILED: 4, WARNING: 3, PASSED: 2, NOT_ASSESSED: 1, NOT_APPLICABLE: 0}

TAB_RESULTS, TAB_DIAGNOSTICS, TAB_CONSOLE = 0, 1, 2


def status_text(status: str) -> str:
    return f"{STATUS_SYMBOL.get(status, '○')} {status}"


def _elapsed_text(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, sec = divmod(int(round(seconds)), 60)
    return f"{minutes} min {sec:02d} s"


# --------------------------------------------------------------------------- table model
def columns_for(module: str) -> list[tuple[str, str, str]]:
    """(key, header, number kind) of the Results table of a module."""
    if module in ("spectroscopy", "nmr"):
        return [("species", "Species", "text"), ("name", "Parameter", "text"),
                ("value", "log10 K / log10 β", "log"), ("se", "SE(log10)", "se_log"),
                ("linear_value", "K / β", "linear"), ("rel_se_pct", "Relative SE (%)", "percent"),
                ("status", "Status", "text")]
    if module == "acid_base":
        return [("reaction", "Reaction", "text"), ("name", "Parameter", "text"), ("value", "Value", "log"),
                ("se", "Standard error", "se_log"), ("units", "Unit", "text"), ("ci_low", "CI low", "log"),
                ("ci_high", "CI high", "log"), ("status", "Status", "text")]
    return [("reaction", "Reaction", "text"), ("name", "Parameter", "text"), ("value", "k", "linear"),
            ("se", "SE(k)", "linear"), ("log10_value", "log10(k)", "log"), ("rel_se_pct", "Relative SE (%)", "percent"),
            ("units", "Unit", "text"), ("ci_low", "CI low", "linear"), ("ci_high", "CI high", "linear"),
            ("status", "Status", "text")]


class ResultTableModel(QAbstractTableModel):
    """Read-only table of parameter rows (display rounded; copy at full precision)."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._columns: list[tuple[str, str, str]] = []
        self._rows: list[dict[str, Any]] = []
        self.precision: dict[str, int] = {}

    def set_rows(self, columns: list[tuple[str, str, str]], rows: list[dict[str, Any]]) -> None:
        self.beginResetModel()
        # hide columns without any value (e.g. CI when no interval was computed)
        keep = [c for c in columns if c[2] == "text" or any(r.get(c[0]) is not None for r in rows)]
        self._columns, self._rows = keep, list(rows)
        self.endResetModel()

    def set_precision(self, decimals: int) -> None:
        self.precision = {"log": decimals, "se_log": decimals}
        if self._rows:
            self.dataChanged.emit(self.index(0, 0), self.index(len(self._rows) - 1, len(self._columns) - 1))

    def rowCount(self, parent=QModelIndex()) -> int:  # noqa: N802 (Qt API)
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent=QModelIndex()) -> int:  # noqa: N802 (Qt API)
        return 0 if parent.isValid() else len(self._columns)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802 (Qt API)
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole and \
                0 <= section < len(self._columns):
            return self._columns[section][1]
        return None

    def raw(self, row: int, col: int) -> Any:
        key = self._columns[col][0]
        r = self._rows[row]
        if key == "se" and r.get("status") == "Fixed":
            return None
        return r.get(key)

    def display(self, row: int, col: int) -> str:
        key, _h, kind = self._columns[col]
        r = self._rows[row]
        value = r.get(key)
        if key in ("se", "rel_se_pct") and r.get("status") == "Fixed":
            return "Fixed"
        if kind == "text":
            return "" if value is None else str(value)
        if value is None:
            return NOT_AVAILABLE if key in ("se", "rel_se_pct", "linear_value") else ""
        return format_number(value, kind, self.precision.get(kind))

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        row, col = index.row(), index.column()
        key, _h, kind = self._columns[col]
        if role == Qt.ItemDataRole.DisplayRole:
            return self.display(row, col)
        if role == Qt.ItemDataRole.ToolTipRole:
            r = self._rows[row]
            value = r.get(key)
            if key == "status":
                return {"Free": "Fitted (free parameter).", "Fixed": "Held at its initial value; not determined by "
                        "the fit and without an uncertainty.", "At bound": "At a bound: the standard error is not "
                        "valid.", "Derived": "Derived from the fitted parameters."}.get(str(value), str(value or ""))
            if key == "se" and value is None and r.get("status") != "Fixed":
                return "The standard error could not be estimated for this parameter."
            if isinstance(value, float):
                return f"{copy_text(value)}" + (f"\nMethod: {r.get('uncertainty_method')}" if key == "se" and
                                                r.get("uncertainty_method") else "")
            return None
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return int((Qt.AlignmentFlag.AlignLeft if kind == "text" else Qt.AlignmentFlag.AlignRight)
                       | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.UserRole:
            return self.raw(row, col)
        return None

    def headers(self) -> list[str]:
        return [c[1] for c in self._columns]

    def to_tsv(self, indexes: list | None = None, *, header: bool = True) -> str:
        """Tab-separated text (Excel / LibreOffice) with full-precision numbers."""
        if indexes is None:
            rows = range(len(self._rows))
            cols = range(len(self._columns))
        else:
            if not indexes:
                return ""
            rows = sorted({i.row() for i in indexes})
            cols = sorted({i.column() for i in indexes})
            wanted = {(i.row(), i.column()) for i in indexes}
        lines = []
        if header:
            lines.append("\t".join(self._columns[c][1] for c in cols))
        for r in rows:
            cells = []
            for c in cols:
                if indexes is not None and (r, c) not in wanted:
                    cells.append("")
                    continue
                raw = self.raw(r, c)
                kind = self._columns[c][2]
                cells.append(copy_text(raw) if kind != "text" or raw is None else str(raw))
                if self._columns[c][0] in ("se", "rel_se_pct") and self._rows[r].get("status") == "Fixed":
                    cells[-1] = "Fixed"
            lines.append("\t".join(cells))
        return "\n".join(lines)


class _CopyTableView(QTableView):
    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.matches(QKeySequence.StandardKey.Copy):
            model = self.model()
            if isinstance(model, ResultTableModel):
                QApplication.clipboard().setText(model.to_tsv(self.selectedIndexes(), header=False))
                return
        super().keyPressEvent(event)


# --------------------------------------------------------------------------- full report
class FullReportDialog(QDialog):
    """Resizable report of one run with section navigation, search, copy and save."""

    def __init__(self, record: RunRecord, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        from hmfit_core.reporting.full_report import report_sections, to_html, to_text

        self.record = record
        self.setWindowTitle(f"Full report · {record.module_title} · {record.run_id}")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.setSizeGripEnabled(True)
        self.resize(1000, 720)
        self._html = to_html(record)
        self._text = to_text(record)
        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.edit_find = QLineEdit(self)
        self.edit_find.setPlaceholderText("Search the report…")
        self.edit_find.returnPressed.connect(lambda: self.find(False))
        bar.addWidget(self.edit_find, 1)
        for text, slot, icon_name in (("Previous", lambda: self.find(True), "prev"), ("Next", lambda: self.find(False),
                                                                                       "next"),
                                      ("Copy all", self.copy_all, "copy"), ("Save…", self.save, "save")):
            b = QPushButton(text, self)
            set_icon(b, icon_name)
            b.clicked.connect(slot)
            bar.addWidget(b)
        layout.addLayout(bar)
        split = QSplitter(Qt.Orientation.Horizontal, self)
        self.nav = QListWidget(split)
        self.view = QTextBrowser(split)
        self.view.setOpenLinks(False)
        self.view.setHtml(self._html)
        self.view.setLineWrapMode(QTextBrowser.LineWrapMode.NoWrap)
        for i, (title, _blocks) in enumerate(report_sections(record), start=1):
            self.nav.addItem(f"{i}. {title}")
        self.nav.currentRowChanged.connect(lambda r: self.view.scrollToAnchor(f"s{r + 1}"))
        split.setStretchFactor(1, 1)
        split.setSizes([230, 770])
        layout.addWidget(split, 1)
        note = QLabel(f"Generated from the stored run {record.run_id} ({record.created_at}); the calculation was "
                      "not repeated.", self)
        set_text_kind(note, "muted")
        note.setWordWrap(True)
        layout.addWidget(note)

    def find(self, backward: bool) -> bool:
        text = self.edit_find.text()
        if not text:
            return False
        flags = QTextDocument.FindFlag.FindBackward if backward else QTextDocument.FindFlag(0)
        found = self.view.find(text, flags)
        if not found:  # wrap around
            cursor = self.view.textCursor()
            cursor.movePosition(cursor.MoveOperation.End if backward else cursor.MoveOperation.Start)
            self.view.setTextCursor(cursor)
            found = self.view.find(text, flags)
        return found

    def copy_all(self) -> None:
        QApplication.clipboard().setText(self._text)

    def save(self, path: str | None = None) -> str | None:
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Save report", f"hmfit_report_{self.record.run_id}.html",
                                                  "HTML (*.html);;Text (*.txt)")
        if not path:
            return None
        content = self._text if str(path).lower().endswith(".txt") else self._html
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(content)
        return path


# --------------------------------------------------------------------------- workspace
class ResultsWorkspace(QWidget):
    """Results | Diagnostics | Console below the plot (API of the former DiagnosticsPanel)."""

    record_changed = Signal(object)

    def __init__(self, parent: QWidget | None = None, *, stability_toggle: bool = True,
                 summary_widget: QWidget | None = None) -> None:
        super().__init__(parent)
        from hmfit_gui_qt.widgets.module_panels import StatusChip

        self.module: str | None = None
        self._project_provider: Callable[[dict], dict] | None = None
        self._result_adapter: Callable[[dict], dict] | None = None
        self._on_save: Callable[[], Any] | None = None
        self._layout = None                      # ModuleLayout, set by decorate_module
        self._pending: dict[str, Any] | None = None
        self.records: list[RunRecord] = []       # every run of the session (completed or not)
        self.current_record: RunRecord | None = None
        self.last_record: RunRecord | None = None  # last calculation completed successfully
        self.stored_record: RunRecord | None = None  # opened from a results workbook
        self._run_started: float | None = None
        self._report_dialogs: list[FullReportDialog] = []
        self._use_fitted: Callable[[RunRecord], Any] | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, SPACE_S, 0, 0)
        outer.setSpacing(0)
        self.lbl_title = QLabel("Results", self)           # kept for compatibility (hidden)
        self.lbl_title.setVisible(False)
        self.tabs = QTabWidget(self)
        self.tabs.setDocumentMode(True)
        # The pages never impose their height on the plot splitter: "Maximize plot" can
        # reduce the workspace to its tab bar (the pages scroll or clip meanwhile).
        self.tabs.setMinimumSize(120, 34)
        outer.addWidget(self.tabs, 1)

        corner = QWidget(self.tabs)
        cl = QHBoxLayout(corner)
        cl.setContentsMargins(0, 0, SPACE_S, 0)
        cl.setSpacing(2)
        self.btn_max_plot = self._tool(corner, "Plot", "chart", "Maximize plot: give the plot the whole area "
                                                               "(click again to restore).", checkable=True)
        self.btn_max_results = self._tool(corner, "Results", "table", "Maximize results (click again to restore).",
                                          checkable=True)
        self.btn_restore_layout = self._tool(corner, "Restore layout", "reset",
                                             "Restore a default layout of this module.")
        for b in (self.btn_max_plot, self.btn_max_results, self.btn_restore_layout):
            cl.addWidget(b)
        self.btn_max_plot.clicked.connect(lambda: self._maximize("plot"))
        self.btn_max_results.clicked.connect(lambda: self._maximize("results"))
        self.btn_restore_layout.clicked.connect(self._restore_layout)
        self.tabs.setCornerWidget(corner, Qt.Corner.TopRightCorner)

        # ---------------- Results
        page = QWidget(self.tabs)
        rl = QVBoxLayout(page)
        rl.setContentsMargins(SPACE_M, SPACE_S, SPACE_M, SPACE_S)
        rl.setSpacing(SPACE_S)
        chips = FlowLayout(spacing=SPACE_M)
        self.outcome_chip = StatusChip("No results yet", page)
        self.source_chip = StatusChip("", page)
        self.source_chip.setVisible(False)
        self.fit_chip = StatusChip("Fit: -", page)
        self.stability_chip = StatusChip("Stability: -", page)
        self.uncertainty_chip = StatusChip("Uncertainty: see notes", page)
        self.uncertainty_chip.setVisible(False)
        for chip in (self.outcome_chip, self.source_chip, self.fit_chip, self.stability_chip, self.uncertainty_chip):
            chip.label.setWordWrap(False)
            chip.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
            chips.addWidget(chip)
        self.fit_chip.setVisible(False)          # the outcome chip says it; kept for compatibility
        self.lbl_fit_status = self.fit_chip.label
        self.lbl_stability_light = self.stability_chip.label
        self.lbl_header = ElidedLabel("", page)
        set_text_kind(self.lbl_header, "muted")
        rl.addWidget(self.lbl_header)
        rl.addLayout(chips)
        self.lbl_message = QLabel("Process Data to fit. The constants and their uncertainties appear here.", page)
        self.lbl_message.setWordWrap(True)
        set_text_kind(self.lbl_message, "muted")
        rl.addWidget(self.lbl_message)
        self.model = ResultTableModel(self)
        self.table = _CopyTableView(page)
        self.table.setModel(self.model)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(True)
        self.table.setMinimumHeight(60)
        self.table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        rl.addWidget(self.table, 3)
        self.lbl_stats = QLabel("", page)
        self.lbl_stats.setWordWrap(True)
        self.lbl_stats.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        rl.addWidget(self.lbl_stats)
        self.lbl_stats_secondary = QLabel("", page)
        self.lbl_stats_secondary.setWordWrap(True)
        set_text_kind(self.lbl_stats_secondary, "muted")
        self.lbl_stats_secondary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        rl.addWidget(self.lbl_stats_secondary)
        self.lbl_warnings = QLabel("", page)
        self.lbl_warnings.setWordWrap(True)
        self.lbl_warnings.setTextFormat(Qt.TextFormat.RichText)
        set_text_kind(self.lbl_warnings, "warning")
        self.lbl_warnings.linkActivated.connect(lambda _l: self.show_tab("diagnostics"))
        self.lbl_warnings.setVisible(False)
        rl.addWidget(self.lbl_warnings)
        self.extra_holder = QVBoxLayout()
        self.extra_holder.setContentsMargins(0, 0, 0, 0)
        rl.addLayout(self.extra_holder, 2)
        actions = FlowLayout(spacing=SPACE_S)
        self.btn_copy_selected = self._button(page, "Copy selected", "copy", "Copy the selected cells "
                                              "(tab separated, full precision; also Ctrl+C).", self.copy_selected)
        self.btn_copy_table = self._button(page, "Copy table", "table", "Copy the whole table with its header "
                                           "(tab separated, full precision).", self.copy_table)
        self.spin_decimals = QSpinBox(page)
        self.spin_decimals.setRange(1, 10)
        self.spin_decimals.setValue(4)
        self.spin_decimals.setPrefix("Decimals: ")
        self.spin_decimals.setToolTip("Decimals shown for log K, log β, pKa and their errors (display only; "
                                      "copies and exports keep full precision).")
        self.spin_decimals.valueChanged.connect(self.model.set_precision)
        self.btn_full_report = self._button(page, "Full report…", "info", "Open the full report of the run shown "
                                            "(from the stored results; nothing is recalculated).", self.open_full_report)
        self.btn_save_results = self._button(page, "Save results…", "save", "Save the report and the reproducible "
                                             "project of this run (XLSX).", self._save)
        self.btn_use_fitted = self._button(page, "Use fitted values as initial estimates", "import",
                                           "Copy the stored fitted parameters into the initial values (the original "
                                           "initial values are used otherwise, for an authentic reproduction).",
                                           lambda: self._use_fitted(self.current_record)
                                           if self._use_fitted and self.current_record else None)
        self.btn_use_fitted.setVisible(False)
        for w in (self.btn_copy_selected, self.btn_copy_table, self.spin_decimals, self.btn_full_report,
                  self.btn_save_results, self.btn_use_fitted):
            actions.addWidget(w)
        rl.addLayout(actions)
        if summary_widget is not None:
            summary_widget.setParent(page)
            self.extra_holder.addWidget(summary_widget, 1)
        # The page scrolls vertically when the area under the plot is short: its parts are
        # never drawn over each other.
        scroll = QScrollArea(self.tabs)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        self.tabs.addTab(scroll, "Results")
        self.results_page = scroll
        self._results_inner = page

        # ---------------- Diagnostics
        dpage = QWidget(self.tabs)
        dl = QVBoxLayout(dpage)
        dl.setContentsMargins(SPACE_M, SPACE_S, SPACE_M, SPACE_S)
        drow = FlowLayout(spacing=SPACE_L)
        self.chk_diag_technical = QCheckBox("Technical details", dpage)
        self.chk_diag_technical.setToolTip("Show technical checks and the numbers behind each check.")
        self.chk_diag_technical.toggled.connect(lambda _v: self._fill_diagnostics(self.current_record))
        self.btn_expand = self._button(dpage, "Expand all", "next", "", lambda: self.tree.expandAll())
        drow.addWidget(self.chk_diag_technical)
        drow.addWidget(self.btn_expand)
        dl.addLayout(drow)
        self.tree = QTreeWidget(dpage)
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(["Check", "Status", "Details"])
        self.tree.setWordWrap(True)
        self.tree.setUniformRowHeights(False)
        self.tree.setAlternatingRowColors(True)
        self.tree.header().setStretchLastSection(True)
        self.tree.header().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.tree.setColumnWidth(0, 300)
        self.tree.setColumnWidth(1, 130)
        dl.addWidget(self.tree, 1)
        self.tabs.addTab(dpage, "Diagnostics")
        self.diagnostics_page = dpage

        # ---------------- Console
        cpage = QWidget(self.tabs)
        cvl = QVBoxLayout(cpage)
        cvl.setContentsMargins(SPACE_M, SPACE_S, SPACE_M, SPACE_S)
        cvl.setSpacing(SPACE_S)
        controls = FlowLayout(spacing=SPACE_L)
        self.chk_autoscroll = QCheckBox("Autoscroll", cpage)
        self.chk_autoscroll.setChecked(True)
        self.chk_timestamps = QCheckBox("Show timestamps", cpage)
        self.chk_timestamps.setChecked(True)
        self.chk_show_progress = QCheckBox("Show progress", cpage)
        self.chk_show_progress.setChecked(True)
        self.chk_show_progress.setToolTip("Show the messages streamed while a calculation runs.")
        self.chk_show_iterations = QCheckBox("Show iterations", cpage)
        self.chk_show_iterations.setChecked(True)
        self.chk_show_iterations.setToolTip("Show the optimizer's iteration lines.")
        self.chk_show_technical = QCheckBox("Technical details", cpage)
        self.chk_show_technical.setChecked(False)
        self.chk_show_technical.setToolTip(
            "Show technical messages (debug lines, internal dimensions, preflight checks). Warnings, errors and "
            "results are always shown; Copy and Save always include everything.")
        self.chk_show_diag = QCheckBox("Stability diagnostics in the report", cpage)
        self.chk_show_diag.setChecked(False)
        self.chk_show_diag.setToolTip("Append the full stability diagnostics to the fit report (next fit).")
        self.chk_show_diag.setVisible(bool(stability_toggle))
        self.btn_copy_log = self._tool(cpage, "Copy", "copy", "Copy the whole log (all messages, regardless of "
                                                              "the filters).")
        self.btn_save_log = self._tool(cpage, "Save…", "save", "Save the whole log to a text file.")
        self.btn_clear_log = self._tool(cpage, "Clear", "clear", "Clear the console. Results, diagnostics and the "
                                                                 "full report of the last run are kept.")
        for w in (self.chk_autoscroll, self.chk_timestamps, self.chk_show_progress, self.chk_show_iterations,
                  self.chk_show_technical, self.chk_show_diag, self.btn_copy_log, self.btn_save_log,
                  self.btn_clear_log):
            controls.addWidget(w)
        cvl.addLayout(controls)
        self.log = LogConsole(cpage)
        self.log.setMinimumHeight(40)
        self.log.set_show_diagnostics(False)
        self.chk_autoscroll.toggled.connect(self.log.set_autoscroll)
        self.chk_timestamps.toggled.connect(self.log.set_show_timestamps)
        self.chk_show_progress.toggled.connect(self.log.set_show_progress)
        self.chk_show_iterations.toggled.connect(self.log.set_show_iterations)
        self.chk_show_technical.toggled.connect(self.log.set_show_diagnostics)
        self.btn_clear_log.clicked.connect(self.log.clear)
        self.btn_copy_log.clicked.connect(self.copy_log)
        self.btn_save_log.clicked.connect(self.save_log)
        cvl.addWidget(self.log, 1)
        self.tabs.addTab(cpage, "Console")
        self.console_page = cpage

        sc = QShortcut(QKeySequence(QKeySequence.StandardKey.Copy), self.table)
        sc.setContext(Qt.ShortcutContext.WidgetShortcut)
        sc.activated.connect(self.copy_selected)
        self._refresh_actions()

    def show_tab(self, name: str) -> None:
        """Switch by page, not by index: a module may insert tabs of its own."""
        page = {"results": self.results_page, "diagnostics": self.diagnostics_page,
                "console": self.console_page}.get(name)
        if page is not None:
            self.tabs.setCurrentWidget(page)

    def set_parameter_table_visible(self, visible: bool) -> None:
        """A module whose own table presents the parameters (Acid–base workspace) hides the
        common one; Copy selected / Copy table still copy the run's parameter rows."""
        self.table.setVisible(bool(visible))
        self.btn_copy_selected.setVisible(bool(visible))

    # ---- small builders ----
    @staticmethod
    def _tool(parent, text, icon_name, tip, *, checkable=False) -> QToolButton:
        b = QToolButton(parent)
        b.setText(text)
        b.setToolTip(tip)
        b.setAutoRaise(True)
        b.setCheckable(checkable)
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        set_icon(b, icon_name)
        return b

    @staticmethod
    def _button(parent, text, icon_name, tip, slot) -> QPushButton:
        b = QPushButton(text, parent)
        b.setToolTip(tip)
        set_icon(b, icon_name)
        if slot is not None:
            b.clicked.connect(slot)
        return b

    # ---- configuration by the module ----
    def configure(self, *, module: str, project_provider: Callable[[dict], dict] | None = None,
                  result_adapter: Callable[[dict], dict] | None = None, on_save: Callable[[], Any] | None = None,
                  extra_widget: QWidget | None = None) -> None:
        """``project_provider(config)`` returns {"project_config", "inputs", "record_config"} at the
        start of a run (a snapshot: later edits of the files or settings do not change it)."""
        self.module = module
        self._project_provider = project_provider
        self._result_adapter = result_adapter
        self._on_save = on_save
        if extra_widget is not None:
            extra_widget.setParent(self._results_inner)
            self.extra_holder.addWidget(extra_widget, 1)
        self._refresh_actions()

    def set_use_fitted_handler(self, handler: Callable[[RunRecord], Any] | None) -> None:
        self._use_fitted = handler

    def set_layout_controller(self, controller) -> None:
        self._layout = controller

    def _maximize(self, target: str) -> None:
        if self._layout is None:
            return
        self._layout.toggle_maximize(target)
        self.btn_max_plot.setChecked(self._layout.maximized == "plot")
        self.btn_max_results.setChecked(self._layout.maximized == "results")

    def _restore_layout(self) -> None:
        if self._layout is None:
            return
        self._layout.restore_default()
        self.btn_max_plot.setChecked(False)
        self.btn_max_results.setChecked(False)

    # ---- log actions ----
    def copy_log(self) -> None:
        QApplication.clipboard().setText(self.log.export_text())

    def save_log(self, path: str | None = None) -> str | None:
        if not path:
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

    # ---- table actions ----
    def copy_selected(self) -> None:
        text = self.model.to_tsv(self.table.selectedIndexes(), header=False)
        if text:
            QApplication.clipboard().setText(text)

    def copy_table(self) -> None:
        QApplication.clipboard().setText(self.model.to_tsv())

    def open_full_report(self) -> FullReportDialog | None:
        record = self.current_record if self.current_record is not None else self.last_record
        if record is None:
            return None
        dialog = FullReportDialog(record, self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._report_dialogs = [d for d in self._report_dialogs if d.isVisible()] + [dialog]
        dialog.show()
        return dialog

    def _save(self) -> None:
        if self._on_save is not None:
            self._on_save()

    # ---- result status (former DiagnosticsPanel API) ----
    def clear_result_status(self) -> None:
        from hmfit_gui_qt.widgets.module_panels import stability_kind  # noqa: F401  (import check)

        self.fit_chip.set_state("neutral", "Fit: -", "")
        self.stability_chip.set_state("neutral", "Stability: -", "")
        self.uncertainty_chip.setVisible(False)
        self.outcome_chip.set_state("neutral", "No results yet", "")
        self.source_chip.setVisible(False)
        self.current_record = None
        self.model.set_rows([], [])
        self.tree.clear()
        self.lbl_header.setText("")
        self.lbl_stats.setText("")
        self.lbl_stats_secondary.setText("")
        self.lbl_warnings.setVisible(False)
        self.lbl_message.setText("Process Data to fit. The constants and their uncertainties appear here.")
        self.lbl_message.setVisible(True)
        self._refresh_actions()

    def reset_records(self) -> None:
        """Forget the runs of this module (Reset Calculation); the layout is not affected."""
        self.records.clear()
        self.last_record = None
        self.stored_record = None
        self.clear_result_status()

    def set_running_status(self, title: str | None = None, summary: list[tuple[str, str]] | None = None, *,
                           config: dict | None = None) -> None:
        self.clear_result_status()
        self.fit_chip.set_state("running", "Fit: running...", "A calculation is running; Cancel stops it.")
        self.outcome_chip.set_state("running", "Running…", "A calculation is running; Cancel stops it.")
        self.lbl_message.setText("Calculation running — progress is shown in the Console.")
        self._run_started = time.monotonic()
        snapshot: dict[str, Any] = {"config": config, "started": _dt.datetime.now(), "title": title}
        if config is not None and self._project_provider is not None:
            try:
                snapshot.update(self._project_provider(config) or {})
            except Exception as exc:  # the fit itself must not be blocked by the snapshot
                snapshot["snapshot_error"] = str(exc)
        self._pending = snapshot
        if title:
            self.log.begin_run(title, summary)
        self.show_tab("console")

    def _elapsed_s(self) -> float | None:
        return None if self._run_started is None else time.monotonic() - self._run_started

    def _elapsed(self) -> str:
        e = self._elapsed_s()
        return "" if e is None else _elapsed_text(e)

    def _make_record(self, result: dict | None, *, status: str, message: str = "") -> RunRecord | None:
        if self.module is None:
            return None
        pending = self._pending or {}
        config = pending.get("record_config") or pending.get("config") or {}
        res = result
        if isinstance(result, dict) and self._result_adapter is not None:
            try:
                res = self._result_adapter(result)
            except Exception:
                res = result
        try:
            rec = build_run_record(self.module, config if isinstance(config, dict) else {}, res, status=status,
                                   elapsed_s=self._elapsed_s(), error_message=message,
                                   fit_number=self.log._run_counter or None, inputs=pending.get("inputs"),
                                   started_at=pending.get("started"))
        except Exception as exc:
            self.log.diagnostic(f"[UI] Run record unavailable: {exc}")
            return None
        rec.project_config = pending.get("project_config")
        if pending.get("snapshot_error"):
            rec.notes.append(f"Reproducibility snapshot unavailable: {pending['snapshot_error']}")
        if isinstance(result, dict) and res is not result:
            rec.extra["core_result_adapted"] = True
        rec.core_result = result
        if self.stored_record is not None:
            rec.extra["recomputed_from"] = self.stored_record.run_id
        self.records.append(rec)
        return rec

    def set_failed_status(self, message: str = "") -> None:
        elapsed = self._elapsed()
        rec = self._make_record(None, status="cancelled" if "cancel" in str(message).lower() else "failed",
                                message=str(message or ""))
        self.clear_result_status()
        self.fit_chip.set_state("error", "Fit: failed", str(message or ""))
        if self._run_started is not None:
            self.log.end_run("failed", "failed" + (f" · {elapsed}" if elapsed else ""))
        self._run_started = None
        self._pending = None
        if rec is not None:
            self.show_record(rec)
        else:
            self.outcome_chip.set_state("error", OUTCOME_FAILED, str(message or ""))
            self.lbl_message.setText(f"The calculation failed: {message}" if message else "The calculation failed.")
            self.show_tab("results")

    def show_result_status(self, result: dict[str, Any] | None,
                           indicator: dict[str, Any] | None = None) -> dict[str, Any]:
        from hmfit_gui_qt.widgets.module_panels import format_stability, stability_kind

        summary = summarize_fit(result)
        tips = [f"- {w}" for w in summary["warnings"]]
        if summary["notes"]:
            tips += ["Uncertainty notes:"] + [f"- {n}" for n in summary["notes"]]
        kind = {"failed": "error", "warnings": "warning"}.get(summary["status"], "finished")
        self.fit_chip.set_state(kind, summary["label"], "\n".join(tips))
        if indicator is None and isinstance(result, dict):
            indicator = result.get("stability_indicator")
        skind = stability_kind(indicator)
        self.stability_chip.set_state(skind, format_stability(indicator),
                                      "Numerical conditioning of the fitted parameters (a diagnostic, "
                                      "not a validation).", icon_name="info" if skind == "finished" else None)
        notes = summary["notes"]
        self.show_tab("results")
        self.uncertainty_chip.setVisible(bool(notes))
        if notes:
            self.uncertainty_chip.set_state("note", "Uncertainty: conditional (see notes)",
                                            "\n".join(f"- {n}" for n in notes))
        if self.module is not None and self._pending is not None:
            status = "completed"
            rec = self._make_record(result if isinstance(result, dict) else None, status=status)
            if rec is not None:
                if rec.ok:
                    self.last_record = rec
                self.show_record(rec)
        return summary

    def finish_run(self, result: dict[str, Any] | None) -> None:
        """Close the run in the log: a short footer (the full report is not repeated)."""
        if self._run_started is None:
            return
        summary = summarize_fit(result)
        elapsed = self._elapsed()
        rec = self.current_record
        parts = [rec.outcome if rec is not None else summary["label"].replace("Fit: ", "", 1)]
        if rec is not None and rec.ok and rec.parameters:
            kind = "generic" if rec.module == "kinetics" else "log"
            items = []
            for p in [p for p in rec.parameters if not p.get("derived")][:8]:
                se = "fixed" if p.get("status") == "Fixed" else (
                    "SE N/A" if p.get("se") is None else f"± {format_number(p['se'], 'se_log' if kind == 'log' else kind)}")
                label = f"{p.get('name')}" + (f" ({p['species']})" if p.get("species") else "")
                items.append(f"{label} = {format_number(p.get('value'), kind)} {se}")
            self.log.result("Results: " + "; ".join(items) + " — details in Results, Diagnostics and Full report.")
        if summary["warnings"]:
            self.log.warning(f"Warnings reported by the fit ({len(summary['warnings'])}):\n"
                             + "\n".join(f"• {w}" for w in summary["warnings"]))
        if summary["notes"]:
            self.log.info("Uncertainty notes:\n" + "\n".join(f"• {n}" for n in summary["notes"]))
        stats = (result or {}).get("statistics") if isinstance(result, dict) else None
        rms = stats.get("RMS") if isinstance(stats, dict) else None
        try:
            if rms is not None:
                parts.append(f"RMS {float(rms):.6g}")
        except Exception:
            pass
        if elapsed:
            parts.append(elapsed)
        if rec is not None:
            parts.append(f"run {rec.run_id}")
        self.log.end_run(summary["status"], " · ".join(parts))
        self._run_started = None
        self._pending = None

    # ---- records ----
    def record_for(self, result: Any) -> RunRecord | None:
        """The record of a core result (identity), or None."""
        for rec in reversed(self.records):
            if getattr(rec, "core_result", None) is result or rec.result is result:
                return rec
        return None

    def show_record(self, record: RunRecord) -> None:
        self.current_record = record
        fixed_tip = ""
        if record.source == "stored":
            self.source_chip.set_state("note", "Stored results", "Results read from a results workbook; Process Data "
                                       "recomputes them.")
            self.source_chip.setVisible(True)
        elif record.extra.get("recomputed_from"):
            self.source_chip.set_state("finished", "Recomputed", f"Recomputed in this session; the stored run was "
                                       f"{record.extra['recomputed_from']}.")
            self.source_chip.setVisible(True)
        else:
            self.source_chip.setVisible(False)
        kind = {OUTCOME_CONVERGED: "finished", OUTCOME_LIMITATIONS: "note", OUTCOME_FAILED: "error",
                OUTCOME_INVALID: "error"}.get(record.outcome, "warning")
        self.outcome_chip.set_state(kind, record.outcome, record.error_message or fixed_tip)
        bits = [f"Fit #{record.fit_number}" if record.fit_number else "", record.technique, record.data_name,
                f"{record.n_observations} observations" if record.n_observations else "",
                f"{record.n_experiments} {'datasets' if record.module == 'kinetics' else 'points'}"
                if record.n_experiments else "", record.optimizer,
                _elapsed_text(record.elapsed_s) if record.elapsed_s is not None else "", record.run_id]
        self.lbl_header.setText(" · ".join(b for b in bits if b))
        ok = record.status == "completed" and record.outcome not in (OUTCOME_FAILED,)
        if not ok:
            last = self.last_record
            text = f"<b>{record.outcome}.</b> " + (record.error_message or "See the Console for details.")
            if last is not None and last is not record:
                text += (f"<br>The results of the last successful run ({last.run_id}) are not shown here; "
                         "Full report still opens them.")
            self.lbl_message.setText(text)
            self.lbl_message.setVisible(True)
            self.model.set_rows([], [])
        else:
            self.lbl_message.setVisible(not record.parameters)
            if not record.parameters:
                self.lbl_message.setText("This calculation has no fitted parameters.")
            self.model.set_rows(columns_for(record.module), record.parameters)
            self.model.set_precision(self.spin_decimals.value())
            self.table.resizeColumnsToContents()
            rows = self.model.rowCount()
            if rows:
                h = (self.table.horizontalHeader().height() + sum(self.table.rowHeight(i) for i in range(min(rows, 6)))
                     + 2 * self.table.frameWidth() + 2)
                self.table.setMinimumHeight(min(h, 200))
        self._fill_stats(record if ok else None)
        self._fill_warnings(record)
        self._fill_diagnostics(record)
        self.btn_use_fitted.setVisible(record.source == "stored" and self._use_fitted is not None)
        self.show_tab("results")
        self._refresh_actions()
        self.record_changed.emit(record)

    def _fill_stats(self, record: RunRecord | None) -> None:
        if record is None:
            self.lbl_stats.setText("")
            self.lbl_stats_secondary.setText("")
            return

        def fmt(s):
            v = s["value"]
            if isinstance(v, str):
                text = v
            elif isinstance(v, (int, float)) and float(v).is_integer() and abs(v) < 1e9:
                text = str(int(v))                       # counts: 58, not 58.000
            else:
                text = format_number(v, "generic", 5)
            unit = f" {s['unit']}" if s.get("unit") else ""
            return f"{s['name']}: {text}{unit}"

        main = [fmt(s) for s in record.statistics if s.get("kind") == "main"]
        sec = [fmt(s) for s in record.statistics if s.get("kind") == "secondary"]
        self.lbl_stats.setText("   ·   ".join(main))
        self.lbl_stats_secondary.setText("   ·   ".join(sec))
        self.lbl_stats.setToolTip("\n".join(f"{s['name']}: {copy_text(s['value'])} {s.get('unit', '')}  "
                                            f"{s.get('description', '')}" for s in record.statistics))

    def _fill_warnings(self, record: RunRecord) -> None:
        items = list(dict.fromkeys(record.warnings))
        flagged = [d for d in record.diagnostics if d["status"] in (FAILED, WARNING) and not d.get("technical")
                   and d["check"] != "Note"]
        lines = [f"⚠ {w}" for w in items[:4]]
        if flagged:
            names = ", ".join(sorted({d["section"] for d in flagged}))
            lines.append(f"Diagnostics: {len(flagged)} check(s) need attention ({names}) — "
                         "<a href='diag'>open Diagnostics</a>")
        notes = [n for n in record.notes if n not in items]
        if notes:
            lines.append("Note: " + notes[0] + (f" (+{len(notes) - 1} more)" if len(notes) > 1 else ""))
        self.lbl_warnings.setText("<br>".join(lines))
        self.lbl_warnings.setVisible(bool(lines))

    def _fill_diagnostics(self, record: RunRecord | None) -> None:
        self.tree.clear()
        if record is None:
            return
        show_tech = self.chk_diag_technical.isChecked()
        order = list(DIAGNOSTIC_SECTIONS)
        sections: dict[str, list[dict]] = {}
        for d in record.diagnostics:
            sections.setdefault(d["section"], []).append(d)
        for i, name in enumerate(order, start=1):
            rows = [d for d in sections.get(name, []) if show_tech or not d.get("technical")]
            if not rows:
                rows = [{"check": name, "status": NOT_ASSESSED, "details": "No check of this kind was reported.",
                         "data": None}]
            worst = max((d["status"] for d in rows), key=lambda s: STATUS_RANK.get(s, 0))
            top = QTreeWidgetItem([f"{i}. {name}", status_text(worst), ""])
            font = top.font(0)
            font.setBold(True)
            top.setFont(0, font)
            self.tree.addTopLevelItem(top)
            for d in rows:
                item = QTreeWidgetItem([d["check"], status_text(d["status"]), d.get("details") or ""])
                item.setToolTip(2, d.get("details") or "")
                top.addChild(item)
                data = d.get("data")
                if show_tech and isinstance(data, dict):
                    for k, v in data.items():
                        if isinstance(v, (dict, list)):
                            v = str(v)[:400]
                        child = QTreeWidgetItem([str(k), "", format_number(v, "generic") if isinstance(v, float)
                                                 else ("—" if v is None else str(v))])
                        item.addChild(child)
            top.setExpanded(worst in (FAILED, WARNING))
        self.tree.resizeColumnToContents(0)

    def _refresh_actions(self) -> None:
        has = self.model.rowCount() > 0
        self.btn_copy_selected.setEnabled(has)
        self.btn_copy_table.setEnabled(has)
        rec = self.current_record or self.last_record
        self.btn_full_report.setEnabled(rec is not None)
        ok = self.last_record is not None and self._on_save is not None
        self.btn_save_results.setEnabled(bool(ok))

    # ---- uncertainty analyses ----
    def attach_error_output(self, output: Any) -> bool:
        """Attach an Errors-tab output to the run it was computed for (by run id)."""
        if not isinstance(output, dict):
            return False
        run_id = output.get("run_id")
        target = next((r for r in reversed(self.records) if r.run_id == run_id), None) if run_id else None
        if target is None:
            return False
        from hmfit_core.reporting.run_record import json_safe

        analysis: dict[str, Any] = {"run_id": run_id, "computed_at": _dt.datetime.now().astimezone()
                                    .isoformat(timespec="seconds")}
        for k, v in output.items():
            if isinstance(v, (str, int, float, bool)) and k not in ("summary",):
                analysis[k] = v
        options = output.get("options") or output.get("settings")
        if isinstance(options, dict):
            for k, v in options.items():
                if isinstance(v, (str, int, float, bool)) or v is None:
                    analysis.setdefault(k, v)
        cols = output.get("results_columns")
        rows = output.get("results_rows")
        if cols and rows is not None:
            analysis["parameters"] = [dict(zip([str(c) for c in cols], json_safe(list(r)))) for r in rows]
        if output.get("corr") is not None:
            analysis["correlation"] = json_safe(output.get("corr"))
        if output.get("cov") is not None:
            analysis["covariance"] = json_safe(output.get("cov"))
        if output.get("summary"):
            analysis["summary"] = str(output.get("summary"))
        frames = output.get("export_frames")
        if isinstance(frames, dict):
            analysis["tables"] = {str(k): json_safe(v) for k, v in frames.items()}
        target.attach_error_analysis(analysis, run_id=run_id)
        self.log.info(f"Uncertainty analysis attached to run {run_id}.")
        if target is self.current_record:
            self._fill_diagnostics(target)
        return True

    # ---- stored results ----
    def show_stored(self, record: RunRecord) -> None:
        record.source = "stored"
        self.stored_record = record
        self.records.append(record)
        self.show_record(record)


__all__ = ["ResultsWorkspace", "ResultTableModel", "FullReportDialog", "columns_for", "status_text",
           "TAB_RESULTS", "TAB_DIAGNOSTICS", "TAB_CONSOLE"]
