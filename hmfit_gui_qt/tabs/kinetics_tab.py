from __future__ import annotations

import copy
from datetime import datetime
import json
from typing import Any, Sequence

import numpy as np

from pathlib import Path

from PySide6.QtCore import QEvent, QItemSelectionModel, QSize, QThread, QTimer, Qt, Slot
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from hmfit_gui_qt.widgets.adaptive_panels import InputSplitter
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QComboBox,
    QStackedWidget,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QInputDialog,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from hmfit.kinetics.data.fit_dataset import KineticsFitDataset
from hmfit.kinetics.fit.objective import GlobalKineticsObjective
from hmfit.kinetics.fit.optimizer import fit_global
from hmfit.kinetics.fit.rate_parameters import (
    _automatic_rate_parameters, _eyring_dataset_warnings,
    _rate_parameter_units, _shared_rate_order_error,
)
from hmfit.kinetics.gui.import_wizard import ImportWizard
from hmfit.kinetics.gui.reporting import (
    build_gui_parameter_rows,
    write_kinetics_results_xlsx,
)
from hmfit.kinetics.mechanism_editor.parser import MechanismParseError, parse_mechanism
from hmfit.kinetics.model.kinetics_model import KineticsModel
from hmfit_gui_qt.plots.kinetics_registry import build_kinetics_registry
from hmfit_gui_qt.plots.kinetics_sources import build_kinetics_plot_sources
from hmfit_gui_qt.plots.plot_controller import PlotController
from hmfit_gui_qt.widgets.kinetics_model_opt_plots import (
    KineticsModelOptPlotsWidget,
    KineticsParamState,
)
from hmfit_gui_qt.style.tables import apply_row_state, row_state, style_table
from hmfit_gui_qt.style.theme import current_tokens, follow_theme, set_text_kind
from hmfit_gui_qt.widgets.layout_utils import setup_left_panel
from hmfit_gui_qt.widgets.mechanism_builder import describe_model, error_line
from hmfit_gui_qt.widgets.module_panels import ActionsBar, DiagnosticsPanel
from hmfit_gui_qt.widgets.results_integration import ResultsWorkspaceMixin
from hmfit_gui_qt.widgets.fit_status import summarize_fit
from hmfit_gui_qt.widgets.mpl_canvas import MplCanvas, NavigationToolbar
from hmfit_gui_qt.widgets.workflow import (
    ATTENTION, BUSY, DONE, IDLE, TODO, WARN, Issue, ReadinessBanner, WorkflowBar, semantic_colors,
)
from hmfit_gui_qt.plots.kinetics_sources import (
    channel_key, dataset_source_text, evaluate_dense_prediction,
)
from hmfit_gui_qt.workers.fit_worker import FitWorker


class KineticsTab(ResultsWorkspaceMixin, QWidget):
    RESULTS_MODULE = "kinetics"
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._datasets: list[KineticsFitDataset] = []
        self._model: KineticsModel | None = None
        self._last_result: dict[str, Any] | None = None
        self._last_config: dict[str, Any] | None = None
        self._plot_controller: PlotController | None = None
        self._worker: FitWorker | None = None
        self._thread: QThread | None = None
        self._param_defaults: KineticsParamState | None = None
        self._is_running = False
        self._in_metadata_update = False
        self._auto_parameter_errors = True
        self._error_condition_threshold = 1.0e12
        # Mechanism text that produced ``self._model`` (None: not validated / failed) and
        # the parse error of the last validation, if any.
        self._validated_mechanism_text: str | None = None
        self._mechanism_error: str = ""
        # The shown result no longer matches the datasets or the mechanism.
        self._result_stale = False
        # Alternative mechanisms explored on the same runs and concentrations. Each entry:
        # name, mechanism text, parameter state and a short summary of its last fit.
        self._hypotheses: list[dict[str, Any]] = [{"name": "Hypothesis 1", "mechanism_text": "",
                                                    "params": None, "fit": None}]
        self._active_hypothesis = 0
        # Display only: the channel shown in the plots ("" = all); never changes the fit.
        self._shown_channel = ""
        # Description of the last validated model (what the engine integrates).
        self._model_description: dict[str, Any] | None = None

        self._build_ui()
        self._plot_controller = PlotController(
            canvas=self.canvas_main,
            log=self.log,
            model_opt_plots=self.model_opt_plots,
            btn_prev=self.btn_plot_prev,
            btn_next=self.btn_plot_next,
            lbl_title=self.lbl_plot_title,
            registry=build_kinetics_registry(),
            build_plot_data=build_kinetics_plot_sources,
            legacy_title_for_key=self._plot_title_for_key,
            legacy_order=[
                "kinetics_concentrations",
                "kinetics_d_fit",
                "kinetics_residuals",
                "kinetics_a_profiles",
            ],
            default_title="Kinetics plots",
            is_running=lambda: self._is_running,
            on_active_changed=self._on_active_plot_changed,
            legend_outside=True,
        )
        self._wire_plot_controls()
        self._reset_plot_state()
        self._clear_fit_summary()
        self.log.info("Ready. Import data, then define the mechanism.")
        self._refresh_hypothesis_combo()
        self._set_running(False)
        self._show_data_preview()

    # ---- UI ----
    _STEPS = [
        ("data", "Data"),
        ("mechanism", "Mechanism"),
        ("conditions", "Concentrations"),
        ("parameters", "Parameters"),
        ("results", "Fit && results"),
    ]
    _PLOT_BUTTONS = [
        ("kinetics_data", "Data"),
        ("kinetics_d_fit", "Data + fit"),
        ("kinetics_residuals", "Residuals"),
        ("kinetics_concentrations", "Concentrations"),
        ("kinetics_a_profiles", "Responses"),
    ]

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Sub-tabs: mechanism, parameters, plot options, errors.
        self.model_opt_plots = KineticsModelOptPlotsWidget(self)
        mop = self.model_opt_plots
        mop.validate_requested.connect(self._on_validate_mechanism)
        mop.y0_table.itemChanged.connect(self._on_metadata_table_changed)
        mop.y0_table.cellChanged.connect(self._on_metadata_table_changed)
        mop.fixed_table.itemChanged.connect(self._on_metadata_table_changed)
        mop.fixed_table.cellChanged.connect(self._on_metadata_table_changed)
        mop.metadata_changed.connect(self._on_metadata_table_changed)
        mop.mechanism_edit.textChanged.connect(self._on_mechanism_text_edited)
        mop.params_table.itemChanged.connect(lambda _item: self._update_fit_state())
        mop.combo_hypothesis.activated.connect(self._on_hypothesis_chosen)
        mop.btn_hypothesis_duplicate.clicked.connect(self._on_duplicate_hypothesis)
        hyp_menu = QMenu(mop.btn_hypothesis_menu)
        self.act_rename_hypothesis = hyp_menu.addAction("Rename...", self._on_rename_hypothesis)
        self.act_remove_hypothesis = hyp_menu.addAction("Remove", self._on_remove_hypothesis)
        hyp_menu.aboutToShow.connect(
            lambda: self.act_remove_hypothesis.setEnabled(len(self._hypotheses) > 1 and not self._is_running))
        mop.btn_hypothesis_menu.setMenu(hyp_menu)

        # ----- Workflow bar: the stages, each one opens the control that completes it -----
        self.workflow = WorkflowBar(self._STEPS, self)
        self.workflow.step_clicked.connect(self._go_to_step)
        outer.addWidget(self.workflow)

        self.banner = ReadinessBanner(self)
        outer.addWidget(self.banner)

        self._main_split = QSplitter(Qt.Orientation.Horizontal, self)
        self._main_split.setChildrenCollapsible(False)
        outer.addWidget(self._main_split, 1)

        # ----- Left panel (scrollable): data card + sub-tabs; actions pinned below -----
        left_scroll = QScrollArea(self._main_split)
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        left_container = QWidget(left_scroll)
        left_scroll.setWidget(left_container)
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(10, 8, 6, 8)
        left_layout.setSpacing(8)

        # Same section as in the other modules (foldable from its title line).
        self._data_group = QGroupBox("Data", left_container)
        data_layout = QVBoxLayout(self._data_group)
        data_layout.setContentsMargins(8, 6, 8, 8)
        data_layout.setSpacing(6)

        head = QHBoxLayout()
        self.btn_import_dataset = QPushButton("Import data...", self._data_group)
        self.btn_import_dataset.setToolTip("Import one or more runs: a file, or one sheet of a workbook (Ctrl+I).")
        self.btn_import_dataset.clicked.connect(self._on_import)
        head.addWidget(self.btn_import_dataset)
        self.btn_dataset_menu = QToolButton(self._data_group)
        self.btn_dataset_menu.setText("⋯")
        self.btn_dataset_menu.setToolTip("More run actions")
        self.btn_dataset_menu.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.btn_dataset_menu.setAutoRaise(True)
        head.addWidget(self.btn_dataset_menu)
        head.addStretch(1)
        data_layout.addLayout(head)

        # Secondary actions: kept as buttons for the existing wiring, offered from a menu.
        self.btn_duplicate = QPushButton("Duplicate", self._data_group)
        self.btn_duplicate.clicked.connect(self._on_duplicate)
        self.btn_delete = QPushButton("Delete", self._data_group)
        self.btn_delete.clicked.connect(self._on_delete)
        self.btn_fit_selected = QPushButton("Fit selected", self._data_group)
        self.btn_fit_selected.clicked.connect(self._on_fit_selected)
        for btn in (self.btn_duplicate, self.btn_delete, self.btn_fit_selected):
            btn.setVisible(False)
        menu = QMenu(self.btn_dataset_menu)
        self.act_rename_dataset = menu.addAction("Rename run...", self._on_rename_dataset)
        self.act_channels = menu.addAction("Channels in the fit...", self._on_choose_fit_channels)
        self.act_edit_dataset = menu.addAction("Edit units and temperature...", self._on_edit_dataset)
        self.act_fit_selected = menu.addAction("Fit selected runs only", self._on_fit_selected)
        menu.addSeparator()
        self.act_duplicate = menu.addAction("Duplicate", self._on_duplicate)
        self.act_delete = menu.addAction("Delete", self._on_delete)
        menu.aboutToShow.connect(self._sync_dataset_menu)
        self.btn_dataset_menu.setMenu(menu)
        self._dataset_menu = menu

        self.lbl_dataset_empty = QLabel(
            "No data yet. Import a file with time in one column and one signal per column "
            "(CSV, TXT, or one sheet of an Excel workbook per run).", self._data_group
        )
        self.lbl_dataset_empty.setWordWrap(True)
        self.lbl_dataset_empty.setProperty("hmfitRole", "hint")
        data_layout.addWidget(self.lbl_dataset_empty)

        self._dataset_list = QListWidget(self._data_group)
        self._dataset_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._dataset_list.itemSelectionChanged.connect(self._on_dataset_selection_changed)
        self._dataset_list.itemDoubleClicked.connect(lambda _item: self._on_rename_dataset())
        self._dataset_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._dataset_list.customContextMenuRequested.connect(
            lambda pos: menu.exec(self._dataset_list.viewport().mapToGlobal(pos))
        )
        self._dataset_list.setToolTip("Double-click a run to rename it.")
        self._dataset_list.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        data_layout.addWidget(self._dataset_list)

        # The run shown below (identity, channels in the fit and on screen, concentrations).
        self.lbl_dataset_single = QLabel("", self._data_group)
        self.lbl_dataset_single.setWordWrap(True)
        self.lbl_dataset_single.setTextFormat(Qt.TextFormat.RichText)
        data_layout.addWidget(self.lbl_dataset_single)
        channels_row = QHBoxLayout()
        channels_row.setSpacing(6)
        self.lbl_channels = QLabel("", self._data_group)
        self.lbl_channels.setWordWrap(True)
        self.lbl_channels.setTextFormat(Qt.TextFormat.RichText)
        channels_row.addWidget(self.lbl_channels, 1)
        self.btn_channels = QPushButton("Change...", self._data_group)
        self.btn_channels.setToolTip("Choose which channels of this run enter the fit (a change of the data fitted).")
        self.btn_channels.clicked.connect(self._on_choose_fit_channels)
        channels_row.addWidget(self.btn_channels, 0, Qt.AlignmentFlag.AlignTop)
        data_layout.addLayout(channels_row)

        # Which species the signals see (NMR integrals and scalar signals: explicit, never assumed)
        species_row = QHBoxLayout()
        species_row.setSpacing(6)
        self.lbl_signal_species = QLabel("", self._data_group)
        self.lbl_signal_species.setWordWrap(True)
        self.lbl_signal_species.setTextFormat(Qt.TextFormat.RichText)
        species_row.addWidget(self.lbl_signal_species, 1)
        self.btn_signal_species = QPushButton("Signal species...", self._data_group)
        self.btn_signal_species.setToolTip("Choose the species that contribute to the signals; the others are silent (contribution 0).")
        self.btn_signal_species.clicked.connect(lambda: self._on_assign_signal_species())
        species_row.addWidget(self.btn_signal_species, 0, Qt.AlignmentFlag.AlignTop)
        data_layout.addLayout(species_row)
        self.lbl_signal_species.setVisible(False)
        self.btn_signal_species.setVisible(False)

        self.lbl_dataset_status = QLabel("", self._data_group)
        self.lbl_dataset_status.setWordWrap(True)
        self.lbl_dataset_status.setVisible(False)
        data_layout.addWidget(self.lbl_dataset_status)

        self.lbl_conditions_title = QLabel("Concentrations", self._data_group)
        self.lbl_conditions_title.setProperty("hmfitRole", "subTitle")
        data_layout.addWidget(self.lbl_conditions_title)
        data_layout.addWidget(mop.conditions_box)

        self._input_split = InputSplitter(self._data_group, mop)
        left_layout.addWidget(self._input_split, 1)
        # The sub-tabs take the size of the page on show, not of the largest page.
        mop.tabs.currentChanged.connect(self._fit_subtab_size)
        self._fit_subtab_size(mop.tabs.currentIndex())

        # Main actions (shared component: same order and states in every module).
        self.actions_bar = ActionsBar(left_container)
        for attr in ("btn_import", "btn_export", "btn_reset", "btn_process", "btn_cancel", "btn_save"):
            setattr(self, attr, getattr(self.actions_bar, attr))
        self.btn_import.clicked.connect(self._on_import_config)
        self.btn_export.clicked.connect(self._on_export_config)
        self.actions_bar.connect_reset(self.reset_tab, self._has_work)
        self.btn_process.clicked.connect(self._on_process_clicked)
        self.btn_cancel.clicked.connect(self._on_cancel_clicked)
        self.btn_save.clicked.connect(self._on_save_results_clicked)
        self.btn_import.setToolTip(
            "Open a saved configuration: hypotheses, parameters, options and the runs with their "
            "sheet, name, channels and concentrations (Ctrl+O). Previous results are cleared.")
        self.btn_export.setToolTip("Save hypotheses, parameters, options and runs to a JSON file.")

        # ----- Right panel: plot (main) + result/console -----
        right_split = QSplitter(Qt.Orientation.Vertical, self._main_split)
        right_split.setChildrenCollapsible(False)
        self._right_split = right_split
        main_plot_panel = QWidget(right_split)
        main_plot_layout = QVBoxLayout(main_plot_panel)
        main_plot_layout.setContentsMargins(6, 6, 6, 0)
        main_plot_layout.setSpacing(2)

        nav = QHBoxLayout()
        nav.setSpacing(2)
        self._plot_buttons: dict[str, QToolButton] = {}
        self._plot_button_group = QButtonGroup(main_plot_panel)
        self._plot_button_group.setExclusive(True)
        for plot_id, label in self._PLOT_BUTTONS:
            b = QToolButton(main_plot_panel)
            b.setText(label)
            b.setCheckable(True)
            b.setObjectName("plotTab")
            b.clicked.connect(lambda _c=False, pid=plot_id: self._show_plot(pid))
            self._plot_button_group.addButton(b)
            self._plot_buttons[plot_id] = b
            nav.addWidget(b)
        # Former page navigation, still driven by the plot controller (hidden: the view
        # buttons above name every page).
        self.btn_plot_prev = QPushButton("Prev", main_plot_panel)
        self.btn_plot_prev.clicked.connect(lambda: self._navigate_plot(-1))
        self.btn_plot_next = QPushButton("Next", main_plot_panel)
        self.btn_plot_next.clicked.connect(lambda: self._navigate_plot(1))
        self.lbl_plot_title = QLabel("Kinetics plots", main_plot_panel)
        for w in (self.btn_plot_prev, self.btn_plot_next, self.lbl_plot_title):
            w.setVisible(False)
        nav.addSpacing(10)
        # Display only: which channel is drawn. The channels in the fit are chosen per run.
        self.lbl_show = QLabel("Show", main_plot_panel)
        self.lbl_show.setToolTip("Channels drawn in the plots. This does not change the data fitted.")
        nav.addWidget(self.lbl_show)
        self.combo_show_channel = QComboBox(main_plot_panel)
        self.combo_show_channel.setToolTip(self.lbl_show.toolTip())
        self.combo_show_channel.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.combo_show_channel.activated.connect(self._on_show_channel_chosen)
        nav.addWidget(self.combo_show_channel)
        nav.addStretch(1)
        self.canvas_main = MplCanvas(main_plot_panel)
        self.plot_toolbar = NavigationToolbar(self.canvas_main, main_plot_panel)
        self.plot_toolbar.setIconSize(QSize(18, 18))
        nav.addWidget(self.plot_toolbar)
        main_plot_layout.addLayout(nav)
        main_plot_layout.addWidget(self.canvas_main, 1)

        # Results | Diagnostics | Console under the plot (shared workspace). The kinetics
        # panel adds what is specific to this module (runs, equivalent solutions, residual
        # inspection) below the common parameter table.
        self.diagnostics = DiagnosticsPanel(right_split)
        for attr in ("chk_autoscroll", "chk_show_diag", "lbl_stability_light", "btn_clear_log", "log"):
            setattr(self, attr, getattr(self.diagnostics, attr))
        self.bottom_tabs = self.diagnostics.tabs
        result_panel = self._build_result_panel()
        self._setup_results_workspace(extra_widget=result_panel)
        # The common table, status and statistics replace these (kept, hidden, for the
        # module's own state and the tests).
        for w in (self.table_fit_summary, self.lbl_result_status, self.lbl_result_stability,
                  self.btn_save_result, self.lbl_result_placeholder):
            w.setVisible(False)
        self._hide_layout_widgets(self._metrics_grid)

        right_split.addWidget(main_plot_panel)
        right_split.addWidget(self.diagnostics)
        right_split.setStretchFactor(0, 3)
        right_split.setStretchFactor(1, 1)
        # The result area grows after a fit and stays small before; once the user drags
        # the divider, their size is kept.
        self._auto_bottom = True
        right_split.splitterMoved.connect(lambda *_a: setattr(self, "_auto_bottom", False))

        self._main_split.addWidget(left_scroll)
        self._main_split.addWidget(right_split)
        self._main_split.setStretchFactor(0, 0)
        self._main_split.setStretchFactor(1, 1)
        setup_left_panel(self, self._main_split, left_scroll, self.actions_bar)
        self._layout_done = False

        shortcuts = (
            ("Ctrl+Return", self._on_fit_shortcut),
            ("Ctrl+Enter", self._on_fit_shortcut),
            ("Ctrl+I", self._on_import),
            ("Ctrl+O", self._on_import_config),
        )
        for seq, slot in shortcuts:
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(slot)

        self._apply_local_style()
        follow_theme(self, self._on_theme_changed)
        self._update_plot_nav()

    def _fit_subtab_size(self, index: int) -> None:
        tabs = self.model_opt_plots.tabs
        for i in range(tabs.count()):
            page = tabs.widget(i)
            policy = QSizePolicy.Policy.Preferred if i == index else QSizePolicy.Policy.Ignored
            page.setSizePolicy(policy, policy)
            page.updateGeometry()
        tabs.updateGeometry()

    def _build_result_panel(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(6)
        self._result_stack = QStackedWidget(page)
        layout.addWidget(self._result_stack, 1)

        self.lbl_result_placeholder = QLabel("", page)
        self.lbl_result_placeholder.setWordWrap(True)
        self.lbl_result_placeholder.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.lbl_result_placeholder.setProperty("hmfitRole", "hint")
        self._result_stack.addWidget(self.lbl_result_placeholder)

        content = QWidget(page)
        c_layout = QVBoxLayout(content)
        c_layout.setContentsMargins(0, 0, 0, 0)
        c_layout.setSpacing(6)

        head = QHBoxLayout()
        self.lbl_result_status = QLabel("", content)
        self.lbl_result_status.setProperty("hmfitRole", "sectionTitle")
        head.addWidget(self.lbl_result_status)
        head.addSpacing(16)
        # Metrics: label and value pairs, values right-aligned in fixed-width cells.
        self.lbl_fit_metrics = QLabel("RMS: -   SSQ: -   nfev: -   stability: -   cond: -", content)
        self.lbl_fit_metrics.setVisible(False)  # plain-text form, kept for logs and tests
        self._metric_labels: dict[str, QLabel] = {}
        metrics = QGridLayout()
        self._metrics_grid = metrics
        metrics.setHorizontalSpacing(6)
        metrics.setVerticalSpacing(0)
        for col, (key, title, tip) in enumerate((
            ("rms", "RMS", "Root mean square of the residuals, in signal units (all runs and channels in the fit)."),
            ("ssq", "SSQ", "Sum of squared residuals."),
            ("nfev", "Evaluations", "Model evaluations used by the optimizer."),
            ("cond", "Condition", "Condition number of the Jacobian; very large values mean poorly determined parameters."),
            ("r1", "Residual r₁", "Lag-1 autocorrelation of the residuals along time; near 0 for random noise."),
        )):
            t = QLabel(title, content)
            t.setProperty("hmfitRole", "metricTitle")
            t.setToolTip(tip)
            v = QLabel("-", content)
            v.setProperty("hmfitRole", "metricValue")
            v.setToolTip(tip)
            v.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            metrics.addWidget(t, 0, col)
            metrics.addWidget(v, 1, col)
            self._metric_labels[key] = v
        head.addLayout(metrics)
        head.addStretch(1)
        # Numerical stability: a diagnostic of its own, kept apart from the fit status.
        self.lbl_result_stability = QLabel("Stability: -", content)
        self.lbl_result_stability.setProperty("hmfitRole", "hint")
        head.addWidget(self.lbl_result_stability)
        c_layout.addLayout(head)

        self.lbl_result_stale = QLabel("", content)
        self.lbl_result_stale.setWordWrap(True)
        set_text_kind(self.lbl_result_stale, "warning")
        self.lbl_result_stale.setVisible(False)
        c_layout.addWidget(self.lbl_result_stale)

        self.lbl_result_runs = QLabel("", content)
        self.lbl_result_runs.setWordWrap(True)
        self.lbl_result_runs.setProperty("hmfitRole", "hint")
        self.lbl_result_runs.setVisible(False)
        c_layout.addWidget(self.lbl_result_runs)

        self.frame_result_warnings = QFrame(content)
        self.frame_result_warnings.setObjectName("resultWarnings")
        w_layout = QVBoxLayout(self.frame_result_warnings)
        w_layout.setContentsMargins(10, 6, 10, 6)
        w_layout.setSpacing(2)
        self.lbl_result_warnings = QLabel("", self.frame_result_warnings)
        self.lbl_result_warnings.setWordWrap(True)
        self.lbl_result_warnings.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_result_warnings.linkActivated.connect(lambda _l: self.diagnostics.show_tab("diagnostics"))
        w_layout.addWidget(self.lbl_result_warnings)
        self.frame_result_warnings.setVisible(False)
        c_layout.addWidget(self.frame_result_warnings)

        self.table_fit_summary = QTableWidget(content)
        self._summary_columns = ["Parameter", "Estimate", "SE", "%err", "CI 2.5", "CI 97.5", "Units"]
        self.table_fit_summary.setColumnCount(len(self._summary_columns))
        self.table_fit_summary.setHorizontalHeaderLabels(
            ["Parameter", "Estimate", "SE", "% error", "95% CI low", "95% CI high", "Units"]
        )
        self.table_fit_summary.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table_fit_summary.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table_fit_summary.setAlternatingRowColors(True)
        self.table_fit_summary.verticalHeader().setVisible(False)
        style_table(self.table_fit_summary, stretch="last")
        header = self.table_fit_summary.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(False)
        self.table_fit_summary.setMinimumHeight(72)
        table_row = QHBoxLayout()
        table_row.setSpacing(10)
        table_row.addWidget(self.table_fit_summary, 3)
        # What an equivalence found by the core means for the table, next to the table.
        self.frame_equivalence = QFrame(content)
        self.frame_equivalence.setObjectName("equivalenceNote")
        eq_layout = QVBoxLayout(self.frame_equivalence)
        eq_layout.setContentsMargins(10, 6, 10, 6)
        self.lbl_equivalence = QLabel("", self.frame_equivalence)
        self.lbl_equivalence.setWordWrap(True)
        self.lbl_equivalence.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_equivalence.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.lbl_equivalence.linkActivated.connect(lambda _l: self.diagnostics.show_tab("diagnostics"))
        eq_layout.addWidget(self.lbl_equivalence)
        eq_layout.addStretch(1)
        self.frame_equivalence.setVisible(False)
        self.frame_equivalence.setMinimumWidth(220)
        self.frame_equivalence.setMaximumWidth(360)
        table_row.addWidget(self.frame_equivalence, 2)
        c_layout.addLayout(table_row, 1)

        actions = QHBoxLayout()
        self.btn_inspect_residuals = QPushButton("Inspect residuals", content)
        self.btn_inspect_residuals.setToolTip("Show the residuals of every channel in the fit against time.")
        self.btn_inspect_residuals.clicked.connect(lambda: self._show_plot("kinetics_residuals"))
        actions.addWidget(self.btn_inspect_residuals)
        self.btn_uncertainty = QPushButton("Uncertainty analysis...", content)
        self.btn_uncertainty.setToolTip("Bootstrap and other error analyses (Errors tab).")
        self.btn_uncertainty.clicked.connect(lambda: self._go_to_tab("Errors"))
        actions.addWidget(self.btn_uncertainty)
        self.btn_save_result = QPushButton("Save results...", content)
        self.btn_save_result.setToolTip("Write parameters, fitted curves, residuals and diagnostics to Excel.")
        self.btn_save_result.clicked.connect(self._on_save_results_clicked)
        actions.addWidget(self.btn_save_result)
        actions.addStretch(1)
        c_layout.addLayout(actions)
        self._result_stack.addWidget(content)
        self._result_stack.currentChanged.connect(self._fit_result_stack_size)
        self._fit_result_stack_size(0)
        return page

    @staticmethod
    def _hide_layout_widgets(layout) -> None:
        for i in range(layout.count()):
            w = layout.itemAt(i).widget()
            if w is not None:
                w.setVisible(False)

    def _fit_result_stack_size(self, index: int) -> None:
        for i in range(self._result_stack.count()):
            policy = QSizePolicy.Policy.Preferred if i == index else QSizePolicy.Policy.Ignored
            self._result_stack.widget(i).setSizePolicy(policy, policy)
        self._result_stack.updateGeometry()

    def _apply_local_style(self) -> None:
        c = semantic_colors(self)
        self._style_colors = c
        style = (
            f"""
QLabel[hmfitRole="sectionTitle"] {{ font-weight: 700; font-size: 11pt; }}
QLabel[hmfitRole="subTitle"] {{ font-weight: 600; color: {c.muted}; margin-top: 4px; }}
QLabel[hmfitRole="hint"] {{ color: {c.muted}; }}
QLabel[hmfitRole="metricTitle"] {{ color: {c.muted}; font-size: 8.5pt; }}
QLabel[hmfitRole="metricValue"] {{ font-weight: 600; min-width: 64px; }}
QFrame#resultWarnings {{ background: {c.warn_bg}; border: 1px solid {c.warn_border}; border-radius: 6px; }}
QFrame#resultWarnings QLabel {{ color: {c.text}; background: transparent; }}
QFrame#equivalenceNote {{ background: {c.info_bg}; border: 1px solid {c.border}; border-radius: 6px; }}
QFrame#equivalenceNote QLabel {{ color: {c.text}; background: transparent; }}
QToolButton#plotTab {{ padding: 4px 10px; border: 1px solid transparent; border-radius: 5px; }}
QToolButton#plotTab:checked {{ border: 1px solid {c.accent}; color: {c.accent}; font-weight: 600; }}
QToolButton#plotTab:disabled {{ color: {c.border}; }}
"""
        )
        if self.styleSheet() != style:
            self.setStyleSheet(style)

    def _on_theme_changed(self, _tokens) -> None:
        previous = getattr(self, "_style_colors", None)
        self._apply_local_style()
        if previous != self._style_colors:
            self._update_fit_state()
            self._refresh_dataset_list()
            if self._last_result is not None:
                self._set_fit_summary(self._last_result)
            self._show_model_interpretation()

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        if not self._layout_done:
            self._layout_done = True
            QTimer.singleShot(0, self, self._initial_layout)

    def _initial_layout(self) -> None:
        self._set_bottom_height(fitted=self._last_result is not None)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        if getattr(self, "_auto_bottom", False):
            self._set_bottom_height(fitted=self._last_result is not None)

    def _set_bottom_height(self, *, fitted: bool) -> None:
        if not getattr(self, "_auto_bottom", True):
            return
        sizes = self._right_split.sizes()
        total = sum(sizes)
        if total <= 0:
            return
        bottom = int(total * 0.42) if fitted else 96
        bottom = max(bottom, 90)
        self._right_split.setSizes([total - bottom, bottom])

    # ---- Plot navigation ----
    def _plot_title_for_key(self, key: str) -> str:
        titles = {
            "kinetics_data": "Experimental data",
            "kinetics_concentrations": "Concentrations C(t)",
            "kinetics_d_fit": "Data and fit",
            "kinetics_residuals": "Residuals",
            "kinetics_a_profiles": "Molar responses",
        }
        return titles.get(str(key), str(key))

    def _wire_plot_controls(self) -> None:
        if self._plot_controller is not None:
            self._plot_controller.wire_controls()

    def _reset_plot_state(self) -> None:
        if self._plot_controller is not None:
            self._plot_controller.reset()
        self._refresh_plot_buttons()

    def _build_plot_state_from_result(self, result: dict[str, Any]) -> None:
        if self._plot_controller is not None:
            self._plot_controller.build_from_result(result)
        self._refresh_plot_buttons()

    def _render_current_plot(self) -> None:
        if self._plot_controller is not None:
            self._plot_controller.render_current_plot()

    def _update_plot_nav(self) -> None:
        if self._plot_controller is not None:
            self._plot_controller.update_plot_nav()

    def _navigate_plot(self, delta: int) -> None:
        if self._plot_controller is not None:
            self._plot_controller.navigate(delta)

    def _show_plot(self, plot_id: str) -> None:
        if self._plot_controller is None:
            return
        if not self._plot_controller.show_plot(plot_id):
            self._on_active_plot_changed(self._plot_controller.active_plot_id())

    def _on_active_plot_changed(self, plot_id: str) -> None:
        btn = self._plot_buttons.get(plot_id) if hasattr(self, "_plot_buttons") else None
        if btn is not None:
            btn.setChecked(True)

    def _refresh_plot_buttons(self) -> None:
        if not hasattr(self, "_plot_buttons"):
            return
        available = set(self._plot_controller.available_plot_ids()) if self._plot_controller else set()
        for plot_id, btn in self._plot_buttons.items():
            btn.setVisible(plot_id in available)
        if self._plot_controller is not None:
            self._on_active_plot_changed(self._plot_controller.active_plot_id())

    def _show_data_preview(self) -> None:
        """Before any fit, the plot shows the imported signals against time."""
        if self._plot_controller is None or self._last_result is not None:
            self._refresh_show_channel_combo()
            return
        if not self._datasets:
            self._reset_plot_state()
            self._refresh_show_channel_combo()
            self.canvas_main.show_message(
                "Import a data file to see the experimental signals here.\n\n"
                "Data: Import data...      Configuration: Import Config"
            )
            return
        self._plot_controller.build_from_result(
            {
                "availablePlots": [{"id": "kinetics_data", "title": "Experimental data"}],
                "datasets": list(self._datasets),
            }
        )
        self._refresh_plot_buttons()
        self._refresh_show_channel_combo()
        self._apply_shown_channel()

    # ---- Channels: shown (display) and in the fit (data) ----
    def _channel_names(self) -> list[str]:
        from hmfit_gui_qt.plots.kinetics_sources import channel_order

        return channel_order(self._datasets)

    def _refresh_show_channel_combo(self) -> None:
        if not hasattr(self, "combo_show_channel"):
            return
        names = self._channel_names()
        if self._shown_channel and self._shown_channel not in names:
            self._shown_channel = ""
        combo = self.combo_show_channel
        combo.blockSignals(True)
        combo.clear()
        combo.addItem(f"All channels ({len(names)})" if names else "All channels", "")
        for name in names:
            combo.addItem(name, name)
        ix = combo.findData(self._shown_channel)
        combo.setCurrentIndex(max(ix, 0))
        combo.blockSignals(False)
        visible = len(names) > 1
        combo.setVisible(visible)
        self.lbl_show.setVisible(visible)

    def _on_show_channel_chosen(self, index: int) -> None:
        self._shown_channel = str(self.combo_show_channel.itemData(index) or "")
        self._apply_shown_channel()
        self._refresh_dataset_card()

    def _apply_shown_channel(self) -> None:
        """Draw every channel, or only the one chosen in Show (a display choice)."""
        if self._plot_controller is None:
            return
        from hmfit_gui_qt.plots.kinetics_sources import series_ids_for_channel

        datasets = self._datasets
        if self._last_result is not None:
            datasets = [ds for ds in (self._last_result.get("datasets") or []) if isinstance(ds, KineticsFitDataset)]
        if self._shown_channel:
            selections = series_ids_for_channel(datasets, self._shown_channel)
        else:
            selections = {"kinetics_x_selected": set(), "kinetics_d_selected": set(), "kinetics_resid_selected": set()}
        self._plot_controller.set_series_selections(selections)
        self._render_current_plot()

    def _channels_text(self, dataset: KineticsFitDataset) -> str:
        """'Fit: 7 of 7 channels (320–500 nm) · Showing: 410 nm' for the run on screen."""
        n_fit = len(list(dataset.channel_labels or [])) or _channel_total(dataset.D)
        total = len(_source_labels(dataset)) or n_fit
        names = [str(c) for c in (dataset.channel_labels or [])]
        if n_fit == 1 and names:
            from hmfit_gui_qt.plots.kinetics_sources import channel_key

            fit = f"Fit: 1 of {total} channel{'s' if total != 1 else ''} · {_html_escape(channel_key(dataset, 0))}"
        else:
            span = _span_text(dataset.x, str(dataset.x_unit or "")) if dataset.x is not None else ""
            fit = f"Fit: {n_fit} of {total} channels" + (f" ({span})" if span else "")
        if self._shown_channel:
            shown = f"Showing: {_html_escape(self._shown_channel)}"
        else:
            shown = "Showing: all"
        if n_fit == 1:
            return f"<b>{fit}</b>"
        return f"<b>{fit}</b> · {shown}"

    def _refresh_signal_species_label(self, dataset) -> None:
        from hmfit.kinetics.observation.signal_assignment import OBS_PER_CHANNEL, observation_mode
        from hmfit_gui_qt.widgets.kinetics_signal_species import assignment_summary, observation_text

        c = semantic_colors(self)
        species = self._dynamic_species()
        if not species:
            self.lbl_signal_species.setText(
                f"<span style='color:{c.muted}'>Observed species: validate the mechanism first.</span>")
            return
        done, total, pending = assignment_summary(dataset, species)
        per_channel = observation_mode(dataset) == OBS_PER_CHANNEL
        if pending and per_channel:
            self.lbl_signal_species.setText(
                f"<b>Signal species: {done} of {total} assigned</b> · "
                f"<span style='color:{c.error}'>Select species… for {_html_escape(', '.join(pending))}</span>")
        elif pending:
            self.lbl_signal_species.setText(
                f"<b>Observed species:</b> <span style='color:{c.error}'>choose at least one</span>")
        elif per_channel:
            self.lbl_signal_species.setText(
                f"<b>Signal species: {total} of {total} assigned</b> · {_html_escape(observation_text(dataset, species))}")
        else:
            self.lbl_signal_species.setText(
                f"<b>Observed species:</b> {_html_escape(observation_text(dataset, species))}")

    def _on_assign_signal_species(self, dataset=None) -> None:
        """The expanded editor of the species the signals of a run see (a change of the model)."""
        from hmfit.kinetics.observation.signal_assignment import observation_mode
        from hmfit_gui_qt.widgets.kinetics_signal_species import SignalSpeciesDialog

        dataset = dataset or self._selected_dataset() or (self._datasets[0] if len(self._datasets) == 1 else None)
        if dataset is None or self._is_running:
            return
        species = self._dynamic_species()
        if not species:
            QMessageBox.information(self, "Signal species", "Validate the mechanism first: its species are the choices.")
            return
        dialog = SignalSpeciesDialog(dataset, species, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        chosen = dialog.observation()
        current = {"observation_mode": observation_mode(dataset),
                   "observed_species": list(dataset.observed_species or []),
                   "signal_assignment": list(dataset.signal_assignment or [])}
        if chosen == current:
            return
        for key, value in chosen.items():
            setattr(dataset, key, value)
        self._clear_fit_results(dataset)
        self._mark_result_stale()
        self.log.info(f"{dataset.name}: observed species updated.")
        self._refresh_dataset_list()
        self._update_fit_state()

    def _on_choose_fit_channels(self) -> None:
        """Choose the channels of a run that enter the fit: a change of the data fitted."""
        dataset = self._selected_dataset() or (self._datasets[0] if len(self._datasets) == 1 else None)
        if dataset is None or self._is_running:
            return
        labels = _source_labels(dataset)
        if not labels:
            QMessageBox.information(self, "Channels in the fit", "This run has no other channels to choose from.")
            return
        current = [int(i) for i in (dataset.channel_indices or range(len(labels)))]
        dialog = _ChannelChooser(dataset, labels, current, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        chosen = dialog.selected_indices()
        if not chosen or chosen == current:
            return
        _apply_channel_selection(dataset, chosen)
        self._clear_fit_results(dataset)
        self._mark_result_stale()
        self.log.info(f"{dataset.name}: the fit now uses {len(chosen)} of {len(labels)} channels.")
        self._refresh_dataset_list()
        if self._last_result is None:
            self._show_data_preview()
        else:
            self._refresh_show_channel_combo()
        self._update_fit_state()

    def _format_summary_number(self, value: Any) -> str:
        try:
            v = float(value)
        except Exception:
            return "-"
        if not np.isfinite(v):
            return "NaN"
        return f"{v:.6g}"

    def _clear_fit_summary(self) -> None:
        self.lbl_fit_metrics.setText("RMS: -   SSQ: -   nfev: -   stability: -   cond: -")
        self.table_fit_summary.setRowCount(0)
        for lbl in self._metric_labels.values():
            lbl.setText("-")
        self.lbl_result_status.setText("")
        self.lbl_result_stability.setText("Stability: -")
        self.lbl_result_stability.setToolTip("")
        self.frame_result_warnings.setVisible(False)
        self.frame_equivalence.setVisible(False)
        self.lbl_result_runs.setVisible(False)
        self.lbl_result_stale.setVisible(False)
        self._result_stack.setCurrentIndex(0)

    def _important_warnings(self, result: dict[str, Any]) -> list[str]:
        """Warnings shown next to the result (the console keeps the full report)."""
        warnings = list(summarize_fit(result)["warnings"])
        # The equivalence is explained next to the parameter table; not repeated here.
        if _equivalent_pairs(result):
            warnings = [w for w in warnings if not str(w).startswith("Two equivalent solutions")]
        # Stability is shown on its own, apart from the fit status.
        warnings = [w for w in warnings if not str(w).lstrip("- ").startswith("Stability")]
        return warnings

    def _equivalence_html(self, result: dict[str, Any], units: dict[str, str]) -> str:
        pairs = _equivalent_pairs(result)
        if not pairs:
            return ""
        parts = []
        for pair in pairs:
            a, b = str(pair.get("a")), str(pair.get("b"))
            va, vb = float(pair.get("value_a", np.nan)), float(pair.get("value_b", np.nan))
            ua, ub = units.get(a, ""), units.get(b, "")
            parts.append(
                f"<b>{_html_escape(a)} ≈ {va:.3g}{(' ' + _html_escape(ua)) if ua else ''}</b> and "
                f"<b>{_html_escape(b)} ≈ {vb:.3g}{(' ' + _html_escape(ub)) if ub else ''}</b> can be exchanged."
            )
        return (
            "<b>Two equivalent solutions.</b> " + " ".join(parts) + "<br>"
            "Both assignments of the constants to the steps reproduce the data with the same quality. "
            "The intervals shown correspond to the assignment presented.<br>"
            "<span>Choose with chemical knowledge, known spectra, NNLS or bounds. "
            "Details in the <a href='console'>Console</a>.</span>"
        )

    def _set_fit_summary(self, result: dict[str, Any]) -> None:
        stats = result.get("statistics") or {}
        diagnostics = result.get("diagnostics") or {}
        stability = result.get("stability_indicator") or {}
        r1 = (diagnostics.get("residual_serial_correlation") or {}).get("r1")

        metrics_text = (
            f"RMS: {self._format_summary_number(stats.get('RMS'))}   "
            f"SSQ: {self._format_summary_number(result.get('ssq'))}   "
            f"nfev: {self._format_summary_number(result.get('nfev'))}   "
            f"stability: {stability.get('label', diagnostics.get('stability_status', '-'))}   "
            f"cond: {self._format_summary_number(result.get('condition_number'))}   "
            f"resid. r1: {self._format_summary_number(r1)}"
        )
        self.lbl_fit_metrics.setText(metrics_text)
        values = {
            "rms": stats.get("RMS"),
            "ssq": result.get("ssq"),
            "nfev": result.get("nfev"),
            "cond": result.get("condition_number"),
            "r1": r1,
        }
        for key, value in values.items():
            text = self._format_summary_number(value)
            if key in ("rms", "ssq", "cond") and text not in ("-", "NaN"):
                text = f"{float(value):.3g}"
            if key == "r1" and text not in ("-", "NaN"):
                text = f"{float(value):+.2f}"
            self._metric_labels[key].setText(text)

        # Fit status: the words of the shared status line ("finished" is never a claim of
        # validity, and never green); numerical stability is shown apart.
        summary = summarize_fit(result)
        warnings = self._important_warnings(result)
        if summary["status"] == "failed":
            status, kind = "✕  Fit failed", "error"
        elif warnings:
            status, kind = f"⚠  Fit finished with {len(warnings)} warning{'s' if len(warnings) != 1 else ''}", "warning"
        else:
            status, kind = "Fit finished", None
        self.lbl_result_status.setText(status)
        set_text_kind(self.lbl_result_status, kind)
        from hmfit_gui_qt.widgets.module_panels import format_stability

        self.lbl_result_stability.setText(format_stability(stability or None))
        self.lbl_result_stability.setToolTip(
            "Numerical conditioning of the fitted parameters: a diagnostic, not a validation. "
            "Details in the Console.")
        if warnings:
            shown = warnings[:3]
            items = "".join(f"<li>{_html_escape(_first_sentence(w))}</li>" for w in shown)
            self.lbl_result_warnings.setToolTip("\n\n".join(warnings))
            more = len(warnings) - len(shown)
            more_text = f"{more} more warning{'s' if more != 1 else ''} and " if more > 0 else ""
            self.lbl_result_warnings.setText(
                f"<ul style='margin-top:0; margin-bottom:2px; margin-left:-24px; -qt-list-indent:1;'>{items}</ul>"
                f"<div>{more_text}full details in the <a href='console'>Console</a>.</div>"
            )
            self.frame_result_warnings.setVisible(True)
        else:
            self.frame_result_warnings.setVisible(False)

        rows = build_gui_parameter_rows(result)
        try:
            units = _rate_parameter_units(result.get("model") or self._model, list(result.get("datasets") or []))
        except Exception:
            units = {}
        self.table_fit_summary.setRowCount(len(rows))
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        for i, row in enumerate(rows):
            for j, col in enumerate(self._summary_columns):
                if col == "Parameter":
                    text, align = str(row.get(col, "")), left
                elif col == "Units":
                    text, align = str(units.get(str(row.get("Parameter", "")), "")), left
                else:
                    text, align = self._format_summary_number(row.get(col)), right
                    if col == "%err" and text not in ("-", "NaN"):
                        text = f"{float(row.get(col)):.2g}"
                item = QTableWidgetItem(text)
                item.setTextAlignment(align)
                self.table_fit_summary.setItem(i, j, item)
        errors = result.get("parameter_errors") or {}
        fixed_mask = result.get("fixed_mask")
        if fixed_mask is None and isinstance(errors, dict):
            fixed_mask = errors.get("fixed")
        for i in range(len(rows)):
            apply_row_state(self.table_fit_summary, i, row_state(i, fixed_mask=fixed_mask))

        equivalence = self._equivalence_html(result, units)
        self.lbl_equivalence.setText(equivalence)
        self.frame_equivalence.setVisible(bool(equivalence))

        runs = [ds for ds in (result.get("datasets") or []) if isinstance(ds, KineticsFitDataset)]
        if len(runs) > 1:
            parts = []
            for ds in runs:
                rms = _run_rms(ds)
                parts.append(f"{ds.name}: {rms:.3g}" if rms is not None else f"{ds.name}: -")
            self.lbl_result_runs.setText("RMS by run · " + " · ".join(parts))
            self.lbl_result_runs.setVisible(True)
        else:
            self.lbl_result_runs.setVisible(False)
        self._refresh_stale_note()
        self._result_stack.setCurrentIndex(1)

    def _refresh_stale_note(self) -> None:
        if self._last_result is None:
            self.lbl_result_stale.setVisible(False)
            return
        reasons = []
        if self._mechanism_is_stale() or self._result_stale:
            if self._mechanism_is_stale():
                reasons.append("the mechanism was edited")
            else:
                reasons.append("the data, channels or mechanism changed")
        if reasons:
            self.lbl_result_stale.setText(
                "⚠  Out of date: " + "; ".join(reasons) + " after this fit. Validate and fit again; "
                "the values below belong to the previous version.")
        self.lbl_result_stale.setVisible(bool(reasons))

    # ---- Dataset management ----
    def _on_import(self) -> None:
        if self._is_running:
            return
        wizard = ImportWizard(
            self,
            dynamic_species=self._dynamic_species(),
            fixed_species=self._fixed_species(),
        )
        if wizard.exec() != QDialog.DialogCode.Accepted:
            return
        self._add_datasets(wizard.datasets)

    def _add_datasets(self, datasets: Sequence[KineticsFitDataset]) -> None:
        datasets = list(datasets or [])
        if not datasets:
            return
        for ds in datasets:
            ds.name = self._unique_name(str(ds.name or "run"))
            self._remember_conditions(ds)
            self._fill_new_species(ds)
        self._datasets.extend(datasets)
        self._mark_result_stale()
        self._refresh_dataset_list()
        self._dataset_list.clearSelection()
        self._dataset_list.setCurrentRow(len(self._datasets) - 1)
        for ds in datasets:
            self.log.info(f"Imported {ds.name} ({dataset_source_text(ds)}): {_dataset_shape_text(ds)}; "
                          f"{len(list(ds.channel_labels or []))} of {len(_source_labels(ds)) or '?'} channels in the fit.")
        self._show_data_preview()
        self._update_fit_state()

    def _unique_name(self, name: str, *, ignore: KineticsFitDataset | None = None) -> str:
        taken = {ds.name for ds in self._datasets if ds is not ignore}
        if name not in taken:
            return name
        n = 2
        while f"{name} ({n})" in taken:
            n += 1
        return f"{name} ({n})"

    def _on_duplicate(self) -> None:
        dataset = self._selected_dataset()
        if dataset is None:
            return
        cloned = copy.deepcopy(dataset)
        cloned.name = self._unique_name(f"{dataset.name} (copy)")
        self._clear_fit_results(cloned)
        self._datasets.append(cloned)
        self._mark_result_stale()
        self._refresh_dataset_list()
        self._dataset_list.clearSelection()
        self._dataset_list.setCurrentRow(len(self._datasets) - 1)
        self._show_data_preview()
        self._update_fit_state()

    def _on_delete(self) -> None:
        indices = self._selected_indices()
        if not indices:
            return
        names = [self._datasets[i].name for i in indices if 0 <= i < len(self._datasets)]
        if names:
            answer = QMessageBox.question(
                self,
                "Delete runs",
                "Remove " + ", ".join(str(n) for n in names) + " from this analysis?\n"
                "The data files are not touched.",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        for idx in reversed(indices):
            del self._datasets[idx]
        self._mark_result_stale()
        self._refresh_dataset_list()
        if self._datasets:
            self._dataset_list.setCurrentRow(min(indices[0], len(self._datasets) - 1))
        self._show_data_preview()
        self._update_fit_state()

    def _sync_dataset_menu(self) -> None:
        has_sel = bool(self._selected_datasets())
        current = self._selected_dataset() is not None
        idle = not self._is_running
        self.act_rename_dataset.setEnabled(current and idle)
        self.act_channels.setEnabled(current and idle and bool(_source_labels(self._selected_dataset())))
        self.act_edit_dataset.setEnabled(current and idle)
        self.act_duplicate.setEnabled(has_sel and idle)
        self.act_delete.setEnabled(has_sel and idle)
        self.act_fit_selected.setVisible(len(self._datasets) > 1)
        self.act_fit_selected.setEnabled(self.btn_fit_selected.isEnabled())

    def _on_rename_dataset(self) -> None:
        dataset = self._selected_dataset()
        if dataset is None or self._is_running:
            return
        name, ok = QInputDialog.getText(
            self, "Rename run",
            f"Name of this run in the lists, plots, results and exports\n(source: {dataset_source_text(dataset)})",
            text=str(dataset.name or ""),
        )
        name = " ".join(str(name or "").split())
        if not ok or not name or name == dataset.name:
            return
        self.rename_dataset(dataset, name)

    def rename_dataset(self, dataset: KineticsFitDataset, name: str) -> None:
        old = dataset.name
        dataset.name = self._unique_name(name, ignore=dataset)
        self.log.info(f"Run renamed: {old} → {dataset.name} ({dataset_source_text(dataset)}).")
        self._refresh_dataset_list()
        if self._last_result is None:
            self._show_data_preview()
        else:
            # Same data: the plots and the result tables follow the new name at once.
            self._render_current_plot()
        self._update_fit_state()

    def _on_edit_dataset(self) -> None:
        dataset = self._selected_dataset()
        if dataset is None:
            return
        from hmfit.kinetics.gui.dataset_editor import DatasetEditorDialog

        self._sync_selected_metadata_from_tables()
        dialog = DatasetEditorDialog(
            copy.deepcopy(dataset),
            dynamic_species=self._dynamic_species(),
            fixed_species=self._fixed_species(),
            parent=self,
        )
        dialog.setWindowTitle(f"Run: {dataset.name}")
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        updated = dialog.dataset
        old_name = dataset.name
        for attr in ("temperature", "time_unit", "concentration_unit", "x_unit", "signal_unit"):
            setattr(dataset, attr, getattr(updated, attr))
        if updated.name and updated.name != old_name:
            dataset.name = self._unique_name(str(updated.name), ignore=dataset)
        if self._dynamic_species() or self._fixed_species():
            dataset.y0 = dict(updated.y0) if updated.y0 is not None else None
            dataset.fixed_conc = dict(updated.fixed_conc) if updated.fixed_conc is not None else {}
            self._remember_conditions(dataset)
        self._refresh_dataset_list()
        self._load_dataset_metadata(dataset)
        if self._last_result is None:
            self._show_data_preview()
        self._update_fit_state()

    def _mark_result_stale(self) -> None:
        if self._last_result is not None:
            self._result_stale = True

    def _on_dataset_selection_changed(self) -> None:
        selected = self._selected_datasets()
        if selected:
            self._load_dataset_metadata(selected[0])
            self.model_opt_plots.y0_table.setEnabled(True)
            self.model_opt_plots.fixed_table.setEnabled(True)
        else:
            self.model_opt_plots.y0_table.setEnabled(False)
            self.model_opt_plots.fixed_table.setEnabled(False)
        self._refresh_dataset_card()
        self._update_fit_state()

    def _refresh_dataset_list(self) -> None:
        selected_indices = self._selected_indices()
        current_row = self._dataset_list.currentRow()
        self._dataset_list.blockSignals(True)
        self._dataset_list.clear()
        c = semantic_colors(self)
        for dataset in self._datasets:
            item = QListWidgetItem(dataset.name or "Run")
            item.setData(Qt.ItemDataRole.UserRole, dataset)
            n_fit = len(list(dataset.channel_labels or [])) or _channel_total(dataset.D)
            total = len(_source_labels(dataset)) or n_fit
            item.setText(f"{dataset.name or 'Run'}   ·   {dataset_source_text(dataset)}   ·   "
                         f"{_n_times(dataset)} × {n_fit}/{total}")
            tip = (f"Name: {dataset.name}\nSource: {dataset_source_text(dataset)}\n"
                   f"{_dataset_shape_text(dataset)}\nFit: {n_fit} of {total} channels\n")
            if self._dataset_needs_conditions(dataset):
                item.setForeground(QColor(c.error))
                item.setToolTip(tip + "Initial concentrations are missing: enter them under Concentrations.")
            else:
                item.setToolTip(tip + _dataset_concentration_summary(dataset))
            self._dataset_list.addItem(item)
        self._dataset_list.blockSignals(False)
        for idx in selected_indices:
            if 0 <= idx < self._dataset_list.count():
                self._dataset_list.item(idx).setSelected(True)
        if 0 <= current_row < self._dataset_list.count():
            # Rebuilding the list dropped the current row: the run shown in the
            # concentration table and used by Duplicate / Rename.
            self._dataset_list.blockSignals(True)
            self._dataset_list.setCurrentRow(current_row, QItemSelectionModel.SelectionFlag.NoUpdate)
            self._dataset_list.blockSignals(False)
        if len(self._datasets) == 1 and not self._selected_indices():
            self._dataset_list.blockSignals(True)
            self._dataset_list.setCurrentRow(0)
            self._dataset_list.blockSignals(False)
            self._load_dataset_metadata(self._datasets[0])
        self._refresh_dataset_card()
        self._recalculate_automatic_params()

    def _recalculate_automatic_params(self) -> None:
        if self._model is None or not self._datasets:
            return
        table = self.model_opt_plots.params_table
        values = {table.item(i, 0).text(): table.item(i, 1) for i in range(table.rowCount())}
        current = {name: float(item.text()) for name, item in values.items()
                   if item.data(Qt.ItemDataRole.UserRole) == "user" and _is_float(item.text())}
        proposals = _automatic_rate_parameters(self._model, self._datasets, current)
        units = _rate_parameter_units(self._model, self._datasets)
        table.blockSignals(True)
        try:
            for row in range(table.rowCount()):
                name = table.item(row, 0).text()
                item = QTableWidgetItem(units.get(name, ""))
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                table.setItem(row, 6, item)
            for name, value in proposals.items():
                item = values.get(name)
                if item is not None and item.data(Qt.ItemDataRole.UserRole) != "user":
                    item.setText(format(value, ".17g"))
        finally:
            table.blockSignals(False)

    def _selected_indices(self) -> list[int]:
        return [idx.row() for idx in self._dataset_list.selectionModel().selectedRows()]

    def _selected_dataset(self) -> KineticsFitDataset | None:
        row = self._dataset_list.currentRow()
        if row < 0 or row >= len(self._datasets):
            return None
        return self._datasets[row]

    def _selected_datasets(self) -> list[KineticsFitDataset]:
        indices = self._selected_indices()
        return [self._datasets[idx] for idx in indices if 0 <= idx < len(self._datasets)]

    # ---- Model ----
    def _validation_failed(self, raw_text: str, message: str) -> None:
        self._mechanism_error = message
        self._validated_mechanism_text = raw_text
        self._model = None
        self._model_description = None
        self._show_model_interpretation()
        self._update_fit_state()

    def _on_validate_mechanism(self) -> None:
        raw_text = self.model_opt_plots.mechanism_text()
        text = raw_text.strip()
        if not text:
            self._mechanism_error = ""
            self._validated_mechanism_text = None
            self._model = None
            self._model_description = None
            self._show_model_interpretation()
            self._go_to_mechanism()
            self._update_fit_state()
            return
        try:
            ast = parse_mechanism(text)
        except MechanismParseError as exc:
            self._validation_failed(raw_text, str(exc))
            return
        if not ast.reactions:
            self._validation_failed(raw_text, "Add at least one reaction (for example 'A -> B ; k1').")
            return
        try:
            model = KineticsModel(ast)
        except (ValueError, KeyError) as exc:
            self._validation_failed(raw_text, str(exc))
            return
        order_error = _shared_rate_order_error(model)
        if order_error:
            self._validation_failed(raw_text, order_error)
            return
        if self._model is not None and self._validated_mechanism_text != raw_text:
            self._mark_result_stale()
        previous_species = set(self._dynamic_species()) | set(self._fixed_species())
        self._mechanism_error = ""
        self._validated_mechanism_text = raw_text
        self._model = model
        params = _extract_param_names(ast)
        temp = ast.temp_models
        log_names = {r.k_name for r in model.reactions if r.k_name not in temp}
        log_names.update(t.params.get("A") for t in temp.values() if t.kind == "arrhenius")
        self.model_opt_plots.set_params(params, log_names)
        temp_linear = {v for t in temp.values() for k, v in t.params.items() if k in ("Ea", "dH", "dS")}
        for row, name in enumerate(params):
            item = self.model_opt_plots.params_table.item(row, 2)
            if name in temp_linear and item.data(Qt.ItemDataRole.UserRole) != "user":
                self.model_opt_plots.params_table.blockSignals(True)
                item.setText("")
                self.model_opt_plots.params_table.blockSignals(False)
        self._in_metadata_update = True
        try:
            self.model_opt_plots.set_species_tables(
                self._dynamic_species(), self._fixed_species()
            )
        finally:
            self._in_metadata_update = False
        # Runs that already have concentrations keep them; species new to this mechanism
        # start at 0 in those runs (said in the log), so a variant can be fitted on the
        # same runs and conditions.
        added = [sp for sp in self._dynamic_species() + self._fixed_species() if sp not in previous_species]
        filled = [ds.name for ds in self._datasets if self._fill_new_species(ds)]
        if filled and added and previous_species:
            self.log.info(
                f"New species {', '.join(added)}: initial concentration 0 in {', '.join(filled)} "
                "(change it under Concentrations if needed).")
        current = self._selected_dataset()
        if current is not None:
            self._load_dataset_metadata(current)
        self._recalculate_automatic_params()
        self._param_defaults = self.model_opt_plots.get_params_state()
        self._model_description = self._describe_current_model()
        self._show_model_interpretation()
        self._store_active_hypothesis()
        self._refresh_dataset_list()
        self._update_fit_state()
        # Bring "what HM fit will integrate" into view after a successful validation.
        interp = self.model_opt_plots.mechanism_builder.interpretation
        QTimer.singleShot(60, interp, lambda w=interp: _scroll_into_view(w))

    def _describe_current_model(self) -> dict[str, Any] | None:
        if self._model is None:
            return None
        try:
            units = _rate_parameter_units(self._model, self._datasets) if self._datasets else {}
        except Exception:
            units = {}
        if not self._datasets:
            units = {k: "units follow the data" for k in units}
        try:
            return describe_model(self._model, units)
        except Exception:
            return None

    def _show_model_interpretation(self) -> None:
        builder = self.model_opt_plots.mechanism_builder
        if self._model is not None:
            self._model_description = self._describe_current_model()
        builder.set_interpretation(self._model_description, stale=self._mechanism_is_stale())

    # ---- Fit ----
    def _on_process_clicked(self) -> None:
        self._run_fit(self._datasets, title="Fit")

    def _on_fit_selected(self) -> None:
        selected = self._selected_datasets()
        if not selected:
            QMessageBox.warning(self, "Fit selected", "Select one or more datasets.")
            return
        self._run_fit(selected, title="Fit selected")

    def _run_fit(self, datasets: Sequence[KineticsFitDataset], *, title: str) -> None:
        if self._worker is not None:
            QMessageBox.warning(self, "Busy", "A fit is already running. Cancel it first.")
            return
        issues = self._readiness_issues(datasets)
        if issues:
            # Name what is missing and take the user to the control that completes it.
            self.banner.show_issue(issues[0], remaining=len(issues) - 1)
            issues[0].action()
            return
        if self._model is None:
            QMessageBox.warning(self, title, "Validate a mechanism first.")
            return
        if not datasets:
            QMessageBox.warning(self, title, "No datasets loaded.")
            return
        self._sync_selected_metadata_from_tables()
        if not self._datasets_complete(datasets):
            QMessageBox.warning(
                self, title, "Some datasets are incomplete (missing y0/fixed)."
            )
            return

        try:
            config = self._collect_fit_config(datasets)
        except ValueError as exc:
            QMessageBox.warning(self, title, str(exc))
            return

        self._last_config = config
        self._last_result = None
        self._result_stale = False
        self._clear_fit_summary()
        self.model_opt_plots.set_errors_context(None)
        hypothesis = self._hypotheses[self._active_hypothesis]["name"]
        self._fit_datasets_snapshot = list(datasets)
        self.diagnostics.set_running_status(f"Kinetics · {hypothesis}", self._run_summary(config), config=config)
        self.lbl_result_placeholder.setText(
            f"Fitting {len(datasets)} dataset{'s' if len(datasets) != 1 else ''}... "
            "Progress messages appear in the Console."
        )
        self._show_data_preview()

        self._worker = FitWorker(_run_kinetics_fit, config=config, parent=self)
        self._thread = self._worker.thread()
        self._thread.finished.connect(self._on_fit_thread_finished, Qt.ConnectionType.QueuedConnection)
        self._worker.progress.connect(self._on_worker_progress, Qt.ConnectionType.QueuedConnection)
        self._worker.result.connect(self._on_fit_result, Qt.ConnectionType.QueuedConnection)
        self._worker.error.connect(self._on_fit_error, Qt.ConnectionType.QueuedConnection)
        self._worker.finished.connect(self._on_fit_finished, Qt.ConnectionType.QueuedConnection)
        self._set_running(True)
        self._worker.start()

    def _collect_fit_config(self, datasets: Sequence[KineticsFitDataset]) -> dict[str, Any]:
        if self._model is None:
            raise ValueError("Validate a mechanism first.")

        from hmfit.kinetics.data.units import validate_dataset_units
        validate_dataset_units(list(datasets))
        _eyring_dataset_warnings(self._model, datasets)
        params0, bounds, param_names, log_params, fixed_mask = self._read_params_from_table()
        method = str(self.model_opt_plots.combo_algorithm.currentData() or "trust-region")
        backend = str(self.model_opt_plots.combo_backend.currentData() or "scipy")
        nnls = self.model_opt_plots.chk_nnls.isChecked()
        # the seeds are fixed here, before the run, and stored with its configuration
        from hmfit_core.optimization.multistart_seeds import resolve_multistart_seeds

        ms = resolve_multistart_seeds(*self.model_opt_plots.get_multi_start())
        config = {
            "model": self._model,
            "datasets": list(datasets),
            "params0": params0,
            "bounds": bounds,
            "param_names": param_names,
            "log_params": list(log_params),
            "fixed_mask": list(fixed_mask),
            "method": method,
            "backend": backend,
            "nnls": nnls,
            "multi_start_runs": ms["runs"],
            "multi_start_seeds": ms["seeds"],
            "multi_start_seed_source": ms["seed_source"],
            "show_stability_diagnostics": self.chk_show_diag.isChecked(),
            "auto_parameter_errors": bool(self._auto_parameter_errors),
            "error_condition_threshold": float(self._error_condition_threshold),
        }
        return config

    def _read_params_from_table(
        self,
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray], list[str], set[str], list[bool]]:
        state = self.model_opt_plots.get_params_state()
        param_names = list(state.param_names)
        if not param_names:
            raise ValueError("No parameters defined.")

        from hmfit_gui_qt.widgets.param_validation import parameter_issues, raise_if_issues

        # The core rejects these too (NaN, inverted bounds, initial value outside the
        # bounds); report every row at once from the typed text, naming parameter and field.
        validate = getattr(self.model_opt_plots, "validate_parameter_table", None)
        issues: list[str] = list(validate()) if callable(validate) else []
        if not issues:
            for name, value, bounds, fixed in zip(state.param_names, state.values, state.bounds, state.fixed_mask, strict=True):
                issues += parameter_issues(str(name), value, bounds[0], bounds[1], fixed=bool(fixed), require_inside=True)
        raise_if_issues(issues)

        values = []
        lower = []
        upper = []
        log_params: set[str] = set()
        fixed_flags: list[bool] = []
        for name, value, bounds, fixed, log_flag in zip(
            state.param_names,
            state.values,
            state.bounds,
            state.fixed_mask,
            state.log_mask,
            strict=True,
        ):
            min_val, max_val = bounds
            if fixed:
                min_val = value
                max_val = value
            if min_val is not None and max_val is not None and min_val > max_val:
                raise ValueError(f"Min > Max for parameter '{name}'.")

            opt_value = float(value)
            opt_min = float(min_val) if min_val is not None else -np.inf
            opt_max = float(max_val) if max_val is not None else np.inf
            if log_flag:
                if value <= 0:
                    raise ValueError(f"Parameter '{name}' must be > 0 for log10.")
                if min_val is not None and min_val < 0:
                    raise ValueError(f"Min for '{name}' must be >= 0 for log10.")
                if max_val is not None and max_val <= 0:
                    raise ValueError(f"Max for '{name}' must be > 0 for log10.")
                opt_value = float(np.log10(value))
                opt_min = float(np.log10(min_val)) if min_val is not None and min_val > 0 else -np.inf
                opt_max = float(np.log10(max_val)) if max_val is not None else np.inf
                log_params.add(name)

            values.append(opt_value)
            lower.append(opt_min)
            upper.append(opt_max)
            fixed_flags.append(bool(fixed))

        params0 = np.array(values, dtype=float)
        bounds = (np.array(lower, dtype=float), np.array(upper, dtype=float))
        return params0, bounds, param_names, log_params, fixed_flags

    def _on_cancel_clicked(self) -> None:
        if self._worker is None:
            return
        self._worker.request_cancel()
        self.log.info("Cancel requested…")

    @Slot(str)
    def _on_worker_progress(self, msg: str) -> None:
        self.log.progress(str(msg))

    def _on_fit_result(self, result: object) -> None:
        if not isinstance(result, dict):
            return
        self._last_result = result

        fit_results = result.get("fit_results") or []
        datasets = result.get("datasets") or []
        for dataset, fit_info in zip(datasets, fit_results, strict=False):
            dataset.fit_C = fit_info.get("C")
            dataset.fit_A = fit_info.get("A")
            dataset.fit_D_hat = fit_info.get("D_hat")
            dataset.fit_residuals = fit_info.get("residuals")
            # The fitted curve between the measured times: the model's own prediction,
            # accepted only when it reproduces the fit at the measured times.
            dataset.fit_dense = evaluate_dense_prediction(
                result.get("model") or self._model, dataset, dict(result.get("params") or {}))

        self._result_stale = False
        self._set_fit_summary(result)
        self._build_plot_state_from_result(result)
        self._refresh_show_channel_combo()
        if self._plot_controller is not None:
            self._plot_controller.show_plot("kinetics_d_fit")
        self._apply_shown_channel()
        self.diagnostics.show_tab("results")
        self._set_bottom_height(fitted=True)

        self.diagnostics.show_result_status(result)
        # The full report is in Results / Full report; the Console keeps the chronology.
        self.diagnostics.finish_run(result)
        self._remember_fit_summary(result)

        self._update_errors_context_from_result(result)
        self._update_fit_state()

    @Slot(str)
    def _on_fit_error(self, message: str) -> None:
        self._clear_fit_summary()
        self.log.error(f"ERROR: {message}")
        self._last_result = None
        self.model_opt_plots.set_errors_context(None)
        self.diagnostics.set_failed_status(str(message))
        self.lbl_result_placeholder.setText(
            f"<b>The fit stopped with an error.</b><br>{_html_escape(str(message))}<br>"
            "Details are in the Console."
        )
        QMessageBox.critical(self, "Fit error", str(message))

    def _on_fit_finished(self) -> None:
        self._set_running(False)

    def _on_fit_thread_finished(self) -> None:
        self._worker = None
        self._thread = None

    # ---- Errors ----
    def _update_errors_context_from_result(self, result: dict[str, Any]) -> None:
        param_names = list(result.get("param_names") or [])
        params = result.get("params") or {}
        k_hat = np.array([float(params.get(name, 0.0)) for name in param_names], dtype=float)
        residuals_raw = result.get("residuals")
        residuals = np.asarray(
            residuals_raw if residuals_raw is not None else [], dtype=float
        ).ravel()
        jac = result.get("jac")
        jac_arr = None
        if jac is not None:
            jac_arr = np.asarray(jac, dtype=float)
        covariance = result.get("covariance")
        sigma2 = result.get("sigma2")
        dof = result.get("dof")
        if dof is not None and dof <= 0:
            sigma2 = None
        elif sigma2 is None and residuals.size and dof is not None and dof > 0:
            sigma2 = float(np.sum(residuals**2) / float(dof))

        datasets = result.get("datasets") or []
        d_obs = [ds.D for ds in datasets if isinstance(ds, KineticsFitDataset)]
        d_hat = [ds.fit_D_hat for ds in datasets if isinstance(ds, KineticsFitDataset)]

        errors_ctx = {
            "param_names": param_names,
            "k_hat": k_hat,
            "residuals": residuals,
            "jac": jac_arr,
            "covariance": covariance,
            "sigma2": sigma2,
            "D_obs": d_obs,
            "D_hat": d_hat,
            "log_params": list(result.get("log_params") or []),
            "refit_fn": result.get("refit_fn"),
            "fixed_mask": list(result.get("fixed_mask") or []),
            "n_linear": None if result.get("n_linear") is None else int(result.get("n_linear")),
            "dof": result.get("dof"),
            "fit_warnings": [
                str(w)
                for key in ("convergence_warnings", "residual_warnings")
                for w in ((result.get("diagnostics") or {}).get(key) or [])
            ],
        }
        self.model_opt_plots.set_errors_context(errors_ctx, auto_compute=False)

    # ---- Import/Export config ----
    def _collect_config(self, base_dir: str | None = None) -> dict[str, Any]:
        state = self.model_opt_plots.get_params_state()
        params = {}
        for name, value, bounds, fixed, log_flag in zip(
            state.param_names,
            state.values,
            state.bounds,
            state.fixed_mask,
            state.log_mask,
            strict=True,
        ):
            params[name] = {
                "value": value,
                "min": bounds[0],
                "max": bounds[1],
                "fixed": fixed,
                "log": log_flag,
            }
        runs, seeds = self.model_opt_plots.get_multi_start()
        config = {
            "mechanism_text": self.model_opt_plots.mechanism_text(),
            "params": params,
            "algorithm": str(self.model_opt_plots.combo_algorithm.currentData() or "trust-region"),
            "backend": str(self.model_opt_plots.combo_backend.currentData() or "scipy"),
            "nnls": self.model_opt_plots.chk_nnls.isChecked(),
            "multi_start_runs": runs,
            "multi_start_seeds": seeds,
            "y0": self.model_opt_plots.get_y0_values(),
            "fixed_conc": self.model_opt_plots.get_fixed_conc_values(),
            "show_stability_diagnostics": self.chk_show_diag.isChecked(),
            "auto_parameter_errors": bool(self._auto_parameter_errors),
            "error_condition_threshold": float(self._error_condition_threshold),
        }
        if self._datasets:
            # A complete configuration: reopening it restores the runs as well (file and
            # sheet by relative path, name, channels in the fit, concentrations), so the
            # fit can start right away.
            self._sync_selected_metadata_from_tables()
            config["datasets"] = [_dataset_to_config(ds, base_dir) for ds in self._datasets]
        self._store_active_hypothesis()
        config["hypotheses"] = [
            {"name": h["name"], "mechanism_text": h["mechanism_text"],
             "params": _params_state_to_config(h.get("params"))}
            for h in self._hypotheses
        ]
        config["active_hypothesis"] = int(self._active_hypothesis)
        return config

    def _on_export_config(self) -> None:
        default_name = (
            f"{self._datasets[0].name}_kinetics.json" if self._datasets else "kinetics_config.json"
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "Save configuration", default_name, "JSON (*.json)"
        )
        if not path:
            return
        self.save_config_to(path)

    def save_config_to(self, path: str) -> bool:
        try:
            config = self._collect_config(base_dir=str(Path(path).resolve().parent))
        except Exception as exc:
            QMessageBox.warning(self, "Config error", str(exc))
            return False
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2, ensure_ascii=True)
            self.log.info(f"Configuration saved to {path}")
            return True
        except Exception as exc:
            QMessageBox.critical(self, "Export error", str(exc))
            return False

    def _on_import_config(self) -> None:
        if self._is_running:
            return
        path = self._ask_config_or_results_path("Open configuration or HM Fit results")
        if not path:
            return
        if str(path).lower().endswith((".xlsx", ".xlsm")):
            self._import_config_or_results(path)
            return
        self.open_config(path)

    def open_config(self, path: str) -> bool:
        try:
            with open(path, "r", encoding="utf-8") as f:
                config = json.load(f)
        except Exception as exc:
            QMessageBox.critical(self, "Import error", str(exc))
            return False
        try:
            self._apply_config(config, base_dir=str(Path(path).resolve().parent))
            self.log.info(f"Configuration opened from {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Config error", str(exc))
            return False
        return True

    def _clear_results(self) -> None:
        """Remove every result of the previous calculation from the screen."""
        for dataset in self._datasets:
            self._clear_fit_results(dataset)
        self._last_result = None
        self._result_stale = False
        self._clear_fit_summary()
        self._reset_plot_state()
        self.canvas_main.clear()
        self.diagnostics.clear_result_status()
        self.model_opt_plots.set_errors_context(None)

    def _apply_config(self, config: dict[str, Any], base_dir: str | None = None) -> None:
        backend = str(config.get("backend") or "").strip().lower()
        if backend not in ("", "scipy"):
            raise ValueError(f"Kinetics backend {backend!r} is unsupported; choose SciPy explicitly to migrate this configuration.")
        self._clear_results()
        hypotheses = [h for h in (config.get("hypotheses") or []) if isinstance(h, dict)]
        if hypotheses:
            self._hypotheses = [
                {"name": str(h.get("name") or f"Hypothesis {i + 1}"),
                 "mechanism_text": str(h.get("mechanism_text") or ""),
                 "params": _params_state_from_config(h.get("params")), "fit": None}
                for i, h in enumerate(hypotheses)
            ]
            try:
                self._active_hypothesis = min(max(int(config.get("active_hypothesis") or 0), 0), len(self._hypotheses) - 1)
            except (TypeError, ValueError):
                self._active_hypothesis = 0
        else:
            self._hypotheses = [{"name": "Hypothesis 1", "mechanism_text": "", "params": None, "fit": None}]
            self._active_hypothesis = 0
        mech_text = str(config.get("mechanism_text") or "")
        if hypotheses:
            mech_text = self._hypotheses[self._active_hypothesis]["mechanism_text"] or mech_text
        self._refresh_hypothesis_combo()
        if mech_text:
            self.model_opt_plots.set_mechanism_text(mech_text)
            self._on_validate_mechanism()

        entries = config.get("datasets")
        if isinstance(entries, list) and entries:
            loaded: list[KineticsFitDataset] = []
            problems: list[str] = []
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                try:
                    ds = _dataset_from_config(entry, base_dir, locate=self._locate_missing_file)
                except Exception as exc:
                    problems.append(f"{entry.get('name') or 'dataset'}: {exc}")
                    continue
                if ds is not None:
                    loaded.append(ds)
            if problems:
                QMessageBox.warning(
                    self, "Datasets not loaded",
                    "Some datasets of this configuration could not be loaded:\n\n" + "\n".join(problems),
                )
                for msg in problems:
                    self.log.warning(msg)
            if loaded:
                if self._datasets:
                    self.log.info(
                        f"Configuration replaces the {len(self._datasets)} run(s) that were loaded."
                    )
                self._datasets = []
                self._last_result = None
                self._clear_fit_summary()
                self._add_datasets(loaded)
                self._dataset_list.clearSelection()
                self._dataset_list.setCurrentRow(0)

        params_raw = config.get("params") or {}
        if isinstance(params_raw, dict) and params_raw:
            names = list(params_raw.keys())
            values = []
            bounds = []
            fixed_mask = []
            log_mask = []
            for name in names:
                entry = params_raw.get(name) or {}
                values.append(float(entry.get("value", 1.0)))
                bounds.append((entry.get("min"), entry.get("max")))
                fixed_mask.append(bool(entry.get("fixed", False)))
                log_mask.append(bool(entry.get("log", False)))
            state = KineticsParamState(
                param_names=names,
                values=values,
                bounds=bounds,
                fixed_mask=fixed_mask,
                log_mask=log_mask,
            )
            self.model_opt_plots.set_params_state(state)

        algo = str(config.get("algorithm") or "").strip().lower()
        # Legacy projects: "least_squares", "trust-region" and "multistart" all ran the
        # same bounded trust-region method; "multistart" additionally forced 10 starts.
        legacy_multistart = algo == "multistart"
        ix = self.model_opt_plots.combo_algorithm.findData("trust-region")
        if ix >= 0:
            self.model_opt_plots.combo_algorithm.setCurrentIndex(ix)

        backend = str(config.get("backend") or "")
        if backend:
            ix = self.model_opt_plots.combo_backend.findData(backend.strip().lower())
            if ix >= 0:
                self.model_opt_plots.combo_backend.setCurrentIndex(ix)

        self.model_opt_plots.chk_nnls.setChecked(bool(config.get("nnls", False)))
        if "show_stability_diagnostics" in config:
            self.chk_show_diag.setChecked(bool(config.get("show_stability_diagnostics")))
        if "auto_parameter_errors" in config:
            self._auto_parameter_errors = bool(config.get("auto_parameter_errors"))
        if "error_condition_threshold" in config:
            try:
                self._error_condition_threshold = float(config.get("error_condition_threshold"))
            except Exception:
                self._error_condition_threshold = 1.0e12

        runs = config.get("multi_start_runs")
        seeds = config.get("multi_start_seeds")
        if legacy_multistart and not seeds and int(runs or 1) <= 1:
            runs = 10
        self.model_opt_plots.set_multi_start(runs, seeds)

        y0 = config.get("y0") if isinstance(config.get("y0"), dict) else None
        fixed = config.get("fixed_conc") if isinstance(config.get("fixed_conc"), dict) else None
        has_dataset_entries = isinstance(entries, list) and bool(entries)
        if not has_dataset_entries:
            # Older configurations keep one set of concentrations at the top level.
            if y0 is not None:
                self.model_opt_plots.set_y0_values(y0)
            if fixed is not None:
                self.model_opt_plots.set_fixed_conc_values(fixed)
            if (y0 is not None or fixed is not None) and self._datasets:
                self._sync_selected_metadata_from_tables()
                self._refresh_dataset_list()
        self._update_fit_state()

    def _locate_missing_file(self, name: str, tried: list[str]) -> str | None:
        answer = QMessageBox.question(
            self,
            "Data file not found",
            f"The data file '{name}' was not found at:\n" + "\n".join(tried) + "\n\nLocate it now?",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return None
        path, _ = QFileDialog.getOpenFileName(
            self, f"Locate {name}", "", "Data Files (*.csv *.tsv *.txt *.xlsx *.xls);;All Files (*)"
        )
        return path or None

    # ---- Reset / Save ----
    def _run_summary(self, config: dict) -> list[tuple[str, str]]:
        from hmfit_gui_qt.widgets.module_panels import summary_items

        return summary_items(config, [
            ("runs", lambda c: ", ".join(str(getattr(d, "name", "")) for d in (c.get("datasets") or [])) or None),
            ("observed species", _observed_summary),
            ("parameters", lambda c: ", ".join(str(n) for n in (c.get("param_names") or [])) or None),
            ("method", lambda c: " · ".join(str(x) for x in (c.get("method"), c.get("backend")) if x)),
            ("NNLS", "nnls"),
            ("multi-start", lambda c: c.get("multi_start_runs") or None),
        ])

    def _has_work(self) -> bool:
        """Data, model or results that Reset Calculation would discard."""
        return bool(
            bool(self._datasets) or self._model is not None
            or bool(self.model_opt_plots.mechanism_text().strip()) or self._last_result is not None
            or len(self._hypotheses) > 1
        )

    def reset_tab(self) -> None:
        """Return the module to its initial state, as Reset Calculation does in every module."""
        if self._worker is not None:
            QMessageBox.warning(self, "Busy", "Cancel the running fit before resetting.")
            return
        self._datasets.clear()
        self._refresh_dataset_list()
        self._model = None
        self._model_description = None
        self._validated_mechanism_text = None
        self._mechanism_error = ""
        self._param_defaults = None
        self._last_result = None
        self._last_config = None
        self._result_stale = False
        self._shown_channel = ""
        self._hypotheses = [{"name": "Hypothesis 1", "mechanism_text": "", "params": None, "fit": None}]
        self._active_hypothesis = 0
        self._refresh_hypothesis_combo()
        self.model_opt_plots.set_mechanism_text("")
        self.model_opt_plots.set_summary_text("")
        self.model_opt_plots.set_species_tables([], [])
        self.model_opt_plots.set_params([])
        self.model_opt_plots.set_multi_start(1, None)
        self.model_opt_plots.chk_nnls.setChecked(False)
        self.chk_show_diag.setChecked(False)
        self._clear_fit_summary()
        self._reset_plot_state()
        self.canvas_main.clear()
        self.diagnostics.reset_records()
        self.model_opt_plots.set_errors_context(None)
        self._show_model_interpretation()
        self.log.clear()
        self.log.info("Ready. Import data, then define the mechanism.")
        self._show_data_preview()
        self._set_bottom_height(fitted=False)
        self._update_fit_state()

    def _on_save_results_clicked(self) -> None:
        if not self._last_result:
            QMessageBox.information(self, "Save results", "Run a fit first.")
            return
        path, _ = self._ask_results_save_path()
        if not path:
            return
        try:
            kwargs = self._results_export_kwargs()
            kwargs.pop("inputs", None)
            info = write_kinetics_results_xlsx(
                path,
                result=self._last_result,
                config=self._last_config,
                **kwargs,
            )
            self._report_saved(path, info)
        except Exception as exc:
            QMessageBox.critical(self, "Save error", str(exc))

    # ---- Results workspace: reproducible snapshot / stored results ----
    def _results_project_snapshot(self, runtime_config: dict[str, Any]) -> dict[str, Any]:
        """The module configuration with the fitted runs' data inline (no external file
        is needed to repeat the fit) and only the runs of this fit."""
        config = self._collect_config(base_dir=None)
        fitted = list(getattr(self, "_fit_datasets_snapshot", None) or self._datasets)
        entries = []
        for ds in fitted:
            entry = _dataset_to_config(ds, None)
            entry.pop("source", None)
            entry["data"] = {
                "t": np.asarray(ds.t, dtype=float).tolist(),
                "D": np.asarray(ds.D, dtype=float).tolist() if ds.D is not None else None,
                "x": np.asarray(ds.x, dtype=float).tolist() if ds.x is not None else None,
                "channel_labels": [str(c) for c in (ds.channel_labels or [])],
            }
            if getattr(ds, "source_path", None):
                entry["original_source_name"] = Path(str(ds.source_path)).name
            entries.append(entry)
        config["datasets"] = entries
        for key in ("multi_start_runs", "multi_start_seeds", "multi_start_seed_source"):
            if (runtime_config or {}).get(key) is not None:       # the seeds of this run, generated ones too
                config[key] = runtime_config[key]
        from hmfit_core.reporting.project import strip_local_paths

        config = strip_local_paths(config)
        return {"project_config": config, "inputs": {"files": [], "missing": []}, "record_config": config}

    def load_config(self, config: dict[str, Any]) -> None:
        """Restore a module configuration (used to open a stored HM Fit project)."""
        if self._is_running:
            raise RuntimeError("Cancel the running fit before opening a project.")
        self._apply_config(config, base_dir=None)

    def _initial_values_config(self, config: dict[str, Any], record) -> dict[str, Any]:
        import copy as _copy

        cfg = _copy.deepcopy(config)
        fitted = {str(p.get("name")): p.get("value") for p in record.parameters if p.get("value") is not None}
        blocks = [cfg.get("params") or {}]
        hyps = cfg.get("hypotheses") or []
        try:
            blocks.append((hyps[int(cfg.get("active_hypothesis") or 0)] or {}).get("params") or {})
        except (IndexError, TypeError, ValueError):
            pass
        changed = 0
        for block in blocks:
            for name, spec in block.items():
                if name in fitted and isinstance(spec, dict) and not spec.get("fixed"):
                    spec["value"] = float(fitted[name])
                    changed += 1
        if not changed:
            raise ValueError("The stored parameters do not match the parameters of this configuration.")
        return cfg

    # ---- Helpers ----
    def _set_running(self, running: bool) -> None:
        self._is_running = bool(running)
        mop = self.model_opt_plots
        self.btn_import_dataset.setEnabled(not running)
        self.btn_duplicate.setEnabled(not running)
        self.btn_delete.setEnabled(not running)
        self.btn_fit_selected.setEnabled(not running)
        self.btn_dataset_menu.setEnabled(not running)
        self.btn_channels.setEnabled(not running)
        mop.tabs.setEnabled(not running)
        mop.conditions_box.setEnabled(not running)
        for btn in self._plot_buttons.values():
            btn.setEnabled(not running)
        self.btn_inspect_residuals.setEnabled(not running)
        self.btn_uncertainty.setEnabled(not running)
        self._update_plot_nav()
        self._update_fit_state()

    # ---- Readiness: what is still missing before a fit ----
    def _dataset_needs_conditions(self, dataset: KineticsFitDataset) -> bool:
        """True when a validated model has no usable concentrations for ``dataset``."""
        if self._model is None:
            return False
        if not self._dataset_is_complete(dataset):
            return True
        values = [float(v) for v in (dataset.y0 or {}).values()]
        values += [float(v) for v in (dataset.fixed_conc or {}).values()]
        # All zero: every concentration stays zero and the data cannot be fitted.
        return not any(np.isfinite(v) and v > 0 for v in values)

    def _mechanism_is_stale(self) -> bool:
        return self.model_opt_plots.mechanism_text() != (self._validated_mechanism_text or "")

    def _readiness_issues(
        self, datasets: Sequence[KineticsFitDataset] | None = None
    ) -> list[Issue]:
        datasets = list(datasets) if datasets is not None else list(self._datasets)
        issues: list[Issue] = []
        if not self._datasets:
            issues.append(Issue("data", "import a data file (time and one signal per column).",
                                "Import data...", self._on_import))
        text = self.model_opt_plots.mechanism_text().strip()
        if not text:
            issues.append(Issue("mechanism", "write the reaction mechanism or start from an example.",
                                "Go to mechanism", self._go_to_mechanism))
        elif self._mechanism_is_stale():
            issues.append(Issue("mechanism", "the mechanism has not been validated since it was edited.",
                                "Validate now", self._on_validate_mechanism))
        elif self._mechanism_error or self._model is None:
            message = self._mechanism_error or "the mechanism could not be validated."
            issues.append(Issue("mechanism", _first_line(message), "Fix mechanism", self._go_to_mechanism))
        if self._model is not None and not self._mechanism_is_stale():
            missing = [ds for ds in datasets if self._dataset_needs_conditions(ds)]
            if missing:
                first = missing[0]
                idx = next((i for i, ds in enumerate(self._datasets) if ds is first), 0)
                species = ", ".join(self._dynamic_species()) or "the species"
                who = f"{first.name}" + (f" and {len(missing) - 1} more" if len(missing) > 1 else "")
                issues.append(Issue(
                    "conditions",
                    f"enter the initial concentrations ({species}) for {who}.",
                    "Enter concentrations",
                    lambda i=idx: self._go_to_conditions(i),
                ))
            param_issues = self.model_opt_plots.validate_parameter_table()
            if param_issues:
                name = _issue_parameter_name(param_issues[0], self.model_opt_plots.get_params_state().param_names)
                issues.append(Issue(
                    "parameters", _first_line(param_issues[0]), "Go to parameters",
                    lambda n=name: self._go_to_parameter(n),
                ))
        if self._model is not None and not self._mechanism_is_stale():
            from hmfit_gui_qt.widgets.kinetics_signal_species import assignment_summary

            for ds in datasets:
                _done, _total, pending = assignment_summary(ds, self._dynamic_species())
                if pending:
                    issues.append(Issue(
                        "signals",
                        f"assign the species of the NMR integrals of {ds.name}: {', '.join(pending)}."
                        if getattr(ds, "technique", "") == "nmr_integrals" else
                        f"choose the species observed by the signals of {ds.name}: {', '.join(pending)}.",
                        "Assign species...",
                        lambda d=ds: self._on_assign_signal_species(d),
                    ))
        if len(datasets) > 1:
            from hmfit.kinetics.data.units import validate_dataset_units

            try:
                validate_dataset_units(datasets)
            except ValueError as exc:
                issues.append(Issue("data", str(exc), "Edit units...", self._on_edit_dataset))
        return issues

    def _update_fit_state(self) -> None:
        if not hasattr(self, "workflow"):
            return
        issues = self._readiness_issues()
        ready = not issues
        result = self._last_result if isinstance(self._last_result, dict) else None
        self.actions_bar.update_states(
            running=self._is_running,
            can_process=ready,
            process_hint=("To fit: " + issues[0].message) if issues else "",
            has_result=result is not None,
            result_ok=bool(result and result.get("success", True)),
        )
        if ready and not self._is_running:
            self.btn_process.setToolTip("Fit the model to every run (Ctrl+Enter).")
        self.btn_save_result.setEnabled(self.btn_save.isEnabled())
        selected = self._selected_datasets()
        fit_selected_enabled = (
            bool(selected) and not self._readiness_issues(selected) and self._model is not None
        )
        self.btn_fit_selected.setEnabled(fit_selected_enabled and not self._is_running)
        if self._is_running:
            self.banner.show_issue(None)
        else:
            self.banner.show_issue(issues[0] if issues else None, remaining=len(issues) - 1)

        # The former status line keeps its text (logs, tests); the banner shows it now.
        if not self._datasets:
            self.lbl_dataset_status.setText("Import datasets to start.")
        elif not self._datasets_complete():
            self.lbl_dataset_status.setText(
                "Missing y0 or fixed concentrations for some datasets. "
                "Edit y0/fixed in the Model tab."
            )
        else:
            self.lbl_dataset_status.setText("")

        steps = {issue.step for issue in issues}
        wf = self.workflow
        # 1. Data
        if not self._datasets:
            wf.set_step("data", ATTENTION if "data" in steps else TODO, "Import a file")
        elif "data" in steps:
            wf.set_step("data", ATTENTION, "Check units")
        elif len(self._datasets) == 1:
            ds = self._datasets[0]
            wf.set_step("data", DONE, f"{ds.name} · {_dataset_shape_text(ds, short=True)}")
        else:
            wf.set_step("data", DONE, f"{len(self._datasets)} datasets")
        # 2. Mechanism
        text = self.model_opt_plots.mechanism_text().strip()
        if not text:
            wf.set_step("mechanism", TODO, "Write or pick an example")
        elif self._mechanism_is_stale():
            wf.set_step("mechanism", ATTENTION, "Not validated")
        elif self._model is None:
            wf.set_step("mechanism", ATTENTION, "Error")
        else:
            n_sp = len(self._model.dynamic_species)
            n_rx = len(getattr(self._model, "reactions", []) or [])
            wf.set_step("mechanism", DONE, f"{n_sp} species · {n_rx} step{'s' if n_rx != 1 else ''}")
        # 3. Concentrations
        if self._model is None or self._mechanism_is_stale() or not self._datasets:
            wf.set_step("conditions", IDLE, "After data + mechanism")
        elif "conditions" in steps:
            wf.set_step("conditions", ATTENTION, "Missing")
        else:
            wf.set_step("conditions", DONE, "Entered")
        # 4. Parameters
        if self._model is None or self._mechanism_is_stale():
            wf.set_step("parameters", IDLE, "After mechanism")
        elif "parameters" in steps:
            wf.set_step("parameters", ATTENTION, "Check values")
        else:
            state = self.model_opt_plots.get_params_state()
            n_free = sum(1 for f in state.fixed_mask if not f)
            wf.set_step("parameters", DONE, f"{n_free} to estimate")
        # 5. Fit & results
        if self._is_running:
            wf.set_step("results", BUSY, "Fitting...")
        elif self._last_result is not None:
            res = self._last_result
            warn = bool(self._important_warnings(res)) or not bool(res.get("success", True))
            rms = (res.get("statistics") or {}).get("RMS")
            rms_text = f"RMS {float(rms):.3g}" if rms is not None and np.isfinite(float(rms)) else "Done"
            if self._result_stale or self._mechanism_is_stale():
                wf.set_step("results", WARN, "Out of date: fit again")
            else:
                wf.set_step("results", WARN if warn else DONE, rms_text + (" · warnings" if warn else ""))
        elif ready:
            wf.set_step("results", TODO, "Ready: Process Data")
        else:
            wf.set_step("results", IDLE, "Not fitted")

        if self._last_result is None and not self._is_running:
            if ready:
                self.lbl_result_placeholder.setText(
                    "Everything needed is in place. Press <b>Process Data</b> (Ctrl+Enter); parameters, "
                    "quality metrics and warnings will appear here."
                )
            elif self.lbl_result_placeholder.text().startswith("<b>The fit stopped"):
                pass
            else:
                self.lbl_result_placeholder.setText(
                    "No fit yet. The bar above names what is still missing; each stage can be "
                    "opened directly from it."
                )
        self._refresh_dataset_card()
        self._refresh_mechanism_state_label()
        self._refresh_stale_note()

    # ---- Navigation to the control that completes a stage ----
    def _go_to_step(self, key: str) -> None:
        if key == "data":
            if not self._datasets:
                self._on_import()
            else:
                self._left_scroll.ensureWidgetVisible(self._data_group)
                self._flash(self._data_group)
        elif key == "mechanism":
            self._go_to_mechanism()
        elif key == "conditions":
            missing = [i for i, ds in enumerate(self._datasets) if self._dataset_needs_conditions(ds)]
            self._go_to_conditions(missing[0] if missing else max(0, self._dataset_list.currentRow()))
        elif key == "parameters":
            self._go_to_tab("Parameters")
        elif key == "results":
            if self._last_result is None and self.btn_process.isEnabled():
                self._on_process_clicked()
                return
            self.diagnostics.show_tab("results")
            if self._last_result is not None:
                self._show_plot("kinetics_d_fit")

    def _go_to_tab(self, title: str) -> None:
        tabs = self.model_opt_plots.tabs
        for i in range(tabs.count()):
            if tabs.tabText(i) == title:
                tabs.setCurrentIndex(i)
                self._left_scroll.ensureWidgetVisible(tabs)
                return

    def _go_to_mechanism(self) -> None:
        self._go_to_tab("Mechanism")
        builder = self.model_opt_plots.mechanism_builder
        line = error_line(self._mechanism_error) if self._mechanism_error and not self._mechanism_is_stale() else None
        if line is not None:
            builder.go_to_line(line)
            self._flash(builder.text_edit)
        elif not builder.text().strip():
            builder.btn_create.setFocus()
            self._flash(builder.btn_create)
        elif builder.view() == "table":
            builder.table.setFocus()
            self._flash(builder.table)
        else:
            builder.text_edit.setFocus()
            self._flash(builder.text_edit)

    def _go_to_conditions(self, index: int = 0) -> None:
        if 0 <= index < len(self._datasets):
            if self._dataset_list.currentRow() != index or len(self._selected_indices()) != 1:
                self._dataset_list.clearSelection()
                self._dataset_list.setCurrentRow(index)
        table = self.model_opt_plots.y0_table
        if table.rowCount() == 0 and self.model_opt_plots.fixed_table.rowCount() > 0:
            table = self.model_opt_plots.fixed_table
        self._left_scroll.ensureWidgetVisible(self.model_opt_plots.conditions_box)
        spin = table.cellWidget(0, 1) if table.rowCount() else None
        if spin is not None:
            spin.setFocus()
            if hasattr(spin, "selectAll"):
                spin.selectAll()
        self._flash(table)

    def _go_to_parameter(self, name: str | None) -> None:
        self._go_to_tab("Parameters")
        table = self.model_opt_plots.params_table
        for row in range(table.rowCount()):
            item = table.item(row, 0)
            if item is not None and item.text() == name:
                table.setCurrentCell(row, 1)
                table.setFocus()
                break
        self._flash(table)

    def _flash(self, widget: QWidget) -> None:
        """Briefly outline the control the user was sent to."""
        c = semantic_colors(self)
        name = widget.objectName() or f"hmfitFlash{id(widget)}"
        widget.setObjectName(name)
        previous = widget.styleSheet()
        widget.setStyleSheet(previous + f"\n#{name} {{ border: 2px solid {c.accent}; border-radius: 4px; }}")
        QTimer.singleShot(1400, widget, lambda w=widget, p=previous: _restore_style(w, p))

    def _on_fit_shortcut(self) -> None:
        builder = self.model_opt_plots.mechanism_builder
        focus = QApplication.focusWidget()
        in_editor = focus is not None and (
            focus is builder.text_edit or focus is builder.table or builder.table.isAncestorOf(focus))
        if in_editor and self._mechanism_is_stale():
            self._on_validate_mechanism()
            return
        if self._is_running:
            return
        issues = self._readiness_issues()
        if issues:
            issues[0].action()
            return
        self._on_process_clicked()

    def _on_mechanism_text_edited(self) -> None:
        self._hypotheses[self._active_hypothesis]["mechanism_text"] = self.model_opt_plots.mechanism_text()
        self.model_opt_plots.mechanism_builder.set_interpretation(
            self._model_description, stale=self._mechanism_is_stale())
        self._update_fit_state()

    def _refresh_mechanism_state_label(self) -> None:
        builder = self.model_opt_plots.mechanism_builder
        if not builder.text().strip():
            builder.set_state(None, "")
        elif self._mechanism_is_stale():
            note = " The last result is out of date." if self._last_result is not None else ""
            builder.set_state("warning", "Edited: press <b>Validate</b> to use this version." + note)
        elif self._mechanism_error:
            message = _html_escape(_first_line(self._mechanism_error))
            line = error_line(self._mechanism_error)
            link = f" <a href='line:{line}'>Show line {line}</a>" if line is not None else ""
            builder.set_state("error", f"✕  {message}{link}")
            builder.highlight_error(self._mechanism_error)
        else:
            n_sp = len(self._model.dynamic_species) if self._model is not None else 0
            n_k = len(self.model_opt_plots.get_params_state().param_names)
            builder.set_state(None, f"✓  Validated: {n_sp} species, {n_k} constant{'s' if n_k != 1 else ''}. "
                                    "Check below what will be integrated.")

    def _refresh_dataset_card(self) -> None:
        n = len(self._datasets)
        self.lbl_dataset_empty.setVisible(n == 0)
        self._dataset_list.setVisible(n > 1)
        c = semantic_colors(self)
        current = self._selected_dataset() or (self._datasets[0] if n == 1 else None)
        shown = current is not None
        self.lbl_dataset_single.setVisible(shown)
        self.lbl_channels.setVisible(shown)
        self.btn_channels.setVisible(shown and bool(_source_labels(current)))
        self.lbl_signal_species.setVisible(shown)
        self.btn_signal_species.setVisible(shown)
        if shown:
            self._refresh_signal_species_label(current)
        if shown:
            ds = current
            name = f"<b>{_html_escape(ds.name or 'Run')}</b>" if n == 1 else f"<b>{_html_escape(ds.name or 'Run')}</b>"
            self.lbl_dataset_single.setText(
                f"{name}<span style='color:{c.muted}'>  ·  {_html_escape(dataset_source_text(ds))}</span><br>"
                f"<span style='color:{c.muted}'>{_html_escape(_times_text(ds))}</span>"
            )
            self.lbl_dataset_single.setToolTip(
                f"{ds.source_path or ''}\nRename: ⋯ › Rename run (or double-click it in the list).")
            self.lbl_channels.setText(self._channels_text(ds))
            self.lbl_channels.setToolTip(
                "Fit: the channels whose data enter the fit (Change... to choose them).\n"
                "Showing: the channels drawn (the Show list above the plot); a display choice only.")
        if n > 1:
            rows = min(n, 4)
            h = self._dataset_list.sizeHintForRow(0) if self._dataset_list.count() else 22
            self._dataset_list.setFixedHeight(rows * max(h, 20) + 2 * self._dataset_list.frameWidth() + 2)
        has_species = bool(self._dynamic_species() or self._fixed_species())
        self.lbl_conditions_title.setVisible(n > 0)
        self.model_opt_plots.conditions_box.setVisible(n > 0)
        if current is not None and n > 1:
            self.lbl_conditions_title.setText(f"Concentrations · {current.name}")
        else:
            self.lbl_conditions_title.setText("Concentrations")
        if n > 0 and not has_species:
            self.model_opt_plots.lbl_conditions_hint.setText(
                "The species to enter appear after the mechanism is validated."
            )
        self.model_opt_plots.set_concentration_unit(
            getattr(current, "concentration_unit", "") if current is not None else ""
        )

    def _clear_fit_results(self, dataset: KineticsFitDataset) -> None:
        dataset.fit_C = None
        dataset.fit_A = None
        dataset.fit_D_hat = None
        dataset.fit_residuals = None
        dataset.fit_dense = None

    # ---- Concentrations kept per run across hypotheses ----
    @staticmethod
    def _remember_conditions(dataset: KineticsFitDataset) -> None:
        memory = dict(getattr(dataset, "gui_conditions", None) or {})
        memory.update({str(k): float(v) for k, v in dict(dataset.y0 or {}).items()})
        memory.update({str(k): float(v) for k, v in dict(dataset.fixed_conc or {}).items()})
        dataset.gui_conditions = memory

    def _fill_new_species(self, dataset: KineticsFitDataset) -> bool:
        """Give the run a value for every species of the current mechanism.

        Values entered before (also under another hypothesis) are reused; species new to
        the mechanism start at 0 - only in runs that already have concentrations. Returns
        True when a species was set to 0.
        """
        dynamic, fixed = self._dynamic_species(), self._fixed_species()
        if not dynamic and not fixed:
            return False
        memory = dict(getattr(dataset, "gui_conditions", None) or {})
        has_values = bool(memory) or bool(dataset.y0) or bool(dataset.fixed_conc)
        if not has_values:
            return False
        filled = False
        y0, const = {}, {}
        for sp in dynamic:
            if sp in memory:
                y0[sp] = memory[sp]
            elif dataset.y0 and sp in dataset.y0:
                y0[sp] = float(dataset.y0[sp])
            else:
                y0[sp] = 0.0
                filled = True
        for sp in fixed:
            if sp in memory:
                const[sp] = memory[sp]
            elif dataset.fixed_conc and sp in dataset.fixed_conc:
                const[sp] = float(dataset.fixed_conc[sp])
            else:
                const[sp] = 0.0
                filled = True
        dataset.y0 = y0
        dataset.fixed_conc = const
        self._remember_conditions(dataset)
        return filled

    # ---- Hypotheses: alternative mechanisms on the same runs and conditions ----
    def _store_active_hypothesis(self) -> None:
        hyp = self._hypotheses[self._active_hypothesis]
        hyp["mechanism_text"] = self.model_opt_plots.mechanism_text()
        if self.model_opt_plots.params_table.rowCount():
            hyp["params"] = self.model_opt_plots.get_params_state()

    def _refresh_hypothesis_combo(self) -> None:
        combo = self.model_opt_plots.combo_hypothesis
        combo.blockSignals(True)
        combo.clear()
        for hyp in self._hypotheses:
            fit = hyp.get("fit")
            label = hyp["name"]
            if fit and fit.get("rms") is not None:
                label += f"   (RMS {fit['rms']:.3g}, {fit['n_free']} constants)"
            combo.addItem(label)
        combo.setCurrentIndex(self._active_hypothesis)
        combo.blockSignals(False)
        self.model_opt_plots.btn_hypothesis_menu.setEnabled(True)

    def _remember_fit_summary(self, result: dict[str, Any]) -> None:
        stats = result.get("statistics") or {}
        try:
            rms = float(stats.get("RMS"))
        except (TypeError, ValueError):
            rms = None
        fixed = list(result.get("fixed_mask") or [])
        names = list(result.get("param_names") or [])
        n_free = sum(1 for i in range(len(names)) if not (i < len(fixed) and fixed[i]))
        self._hypotheses[self._active_hypothesis]["fit"] = {
            "rms": rms, "ssq": result.get("ssq"), "n_free": n_free,
            "runs": [getattr(ds, "name", "") for ds in (result.get("datasets") or [])],
        }
        self._refresh_hypothesis_combo()

    def _switch_hypothesis(self, index: int, *, store: bool = True) -> None:
        if not 0 <= index < len(self._hypotheses) or (store and index == self._active_hypothesis):
            self._refresh_hypothesis_combo()
            return
        if store:
            self._store_active_hypothesis()
        self._active_hypothesis = index
        hyp = self._hypotheses[index]
        saved_params = hyp.get("params")
        # Runs and their concentrations are shared; the result belongs to the other mechanism.
        self._clear_results()
        self.model_opt_plots.set_mechanism_text(hyp["mechanism_text"])
        self._validated_mechanism_text = None
        self._model = None
        if hyp["mechanism_text"].strip():
            self._on_validate_mechanism()
            if saved_params is not None and self._model is not None:
                self.model_opt_plots.set_params_state(saved_params)
                hyp["params"] = saved_params
        else:
            self._model_description = None
            self._show_model_interpretation()
        self._refresh_hypothesis_combo()
        self.log.info(f"Hypothesis: {hyp['name']}. Runs and concentrations are unchanged.")
        self._show_data_preview()
        self._set_bottom_height(fitted=False)
        self._update_fit_state()

    def _on_hypothesis_chosen(self, index: int) -> None:
        if self._is_running:
            self._refresh_hypothesis_combo()
            return
        self._switch_hypothesis(index)

    def duplicate_hypothesis(self, name: str | None = None) -> int:
        self._store_active_hypothesis()
        source = self._hypotheses[self._active_hypothesis]
        existing = {h["name"] for h in self._hypotheses}
        name = name or f"Hypothesis {len(self._hypotheses) + 1}"
        while name in existing:
            name += "'"
        self._hypotheses.append({
            "name": name, "mechanism_text": source["mechanism_text"],
            "params": source.get("params"), "fit": None,
        })
        self.log.info(f"{name}: copy of {source['name']}; same runs and concentrations.")
        self._switch_hypothesis(len(self._hypotheses) - 1)
        return self._active_hypothesis

    def _on_duplicate_hypothesis(self) -> None:
        if self._is_running:
            return
        self.duplicate_hypothesis()
        self._go_to_mechanism()

    def _on_rename_hypothesis(self) -> None:
        hyp = self._hypotheses[self._active_hypothesis]
        name, ok = QInputDialog.getText(self, "Rename hypothesis", "Name", text=hyp["name"])
        name = " ".join(str(name or "").split())
        if ok and name:
            hyp["name"] = name
            self._refresh_hypothesis_combo()

    def _on_remove_hypothesis(self) -> None:
        if len(self._hypotheses) <= 1 or self._is_running:
            return
        hyp = self._hypotheses[self._active_hypothesis]
        answer = QMessageBox.question(self, "Remove hypothesis",
                                      f"Remove '{hyp['name']}'? Its mechanism and estimates are discarded; "
                                      "the runs are not touched.")
        if answer != QMessageBox.StandardButton.Yes:
            return
        del self._hypotheses[self._active_hypothesis]
        self._switch_hypothesis(max(0, self._active_hypothesis - 1), store=False)

    def _dataset_is_complete(self, dataset: KineticsFitDataset) -> bool:
        dynamic = set(self._dynamic_species())
        fixed = set(self._fixed_species())
        if dataset.D is None:
            return False
        if dynamic:
            if dataset.y0 is None:
                return False
            if any(species not in dataset.y0 for species in dynamic):
                return False
        if fixed:
            if dataset.fixed_conc is None:
                return False
            if any(species not in dataset.fixed_conc for species in fixed):
                return False
        return True

    def _datasets_complete(
        self, datasets: Sequence[KineticsFitDataset] | None = None
    ) -> bool:
        datasets = list(datasets) if datasets is not None else self._datasets
        return all(self._dataset_is_complete(dataset) for dataset in datasets)

    def _dynamic_species(self) -> list[str]:
        if self._model is None:
            return []
        return list(self._model.dynamic_species)

    def _fixed_species(self) -> list[str]:
        if self._model is None:
            return []
        return list(self._model.fixed_species)

    def _load_dataset_metadata(self, dataset: KineticsFitDataset) -> None:
        self._in_metadata_update = True
        try:
            self.model_opt_plots.set_y0_values(dataset.y0 or {})
            self.model_opt_plots.set_fixed_conc_values(dataset.fixed_conc or {})
        finally:
            self._in_metadata_update = False

    def _sync_selected_metadata_from_tables(self) -> None:
        if self._in_metadata_update:
            return
        datasets = self._datasets
        if not datasets:
            return
        y0_values = self.model_opt_plots.get_y0_values()
        fixed_values = self.model_opt_plots.get_fixed_conc_values()
        # The tables show the selected dataset: write them to the selected dataset(s) only.
        # Writing them to every dataset (previous behaviour) replaced the per-dataset
        # concentrations of a global fit by those of whichever dataset was displayed, at the
        # moment Process was pressed. Datasets that have no values yet are still filled, so
        # one edit is enough when all datasets share the same concentrations.
        selected = self._selected_datasets()
        current = self._selected_dataset()
        if not selected and current is not None:
            selected = [current]
        selected_ids = {id(ds) for ds in selected}
        for dataset in datasets:
            if id(dataset) in selected_ids or not self._dataset_is_complete(dataset):
                dataset.y0 = dict(y0_values)
                dataset.fixed_conc = dict(fixed_values)
                self._remember_conditions(dataset)

    def _on_metadata_table_changed(self, _item: object | None = None) -> None:
        if self._in_metadata_update:
            return
        self._sync_selected_metadata_from_tables()
        self._refresh_dataset_list()
        self._update_fit_state()


def _html_escape(text: str) -> str:
    import html

    return html.escape(str(text), quote=False)


def _first_sentence(text: str, limit: int = 115) -> str:
    text = " ".join(str(text or "").split())
    cut = text.find(". ")
    if 0 < cut < limit:
        return text[: cut + 1]
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _first_line(text: str) -> str:
    return str(text or "").strip().splitlines()[0] if str(text or "").strip() else ""


def _restore_style(widget: QWidget, style: str) -> None:
    try:
        widget.setStyleSheet(style)
    except RuntimeError:  # widget deleted meanwhile
        pass


def _issue_parameter_name(message: str, names: Sequence[str]) -> str | None:
    for name in sorted(names, key=len, reverse=True):
        if f"'{name}'" in message or f"{name}:" in message or message.startswith(name):
            return name
    for name in sorted(names, key=len, reverse=True):
        if name in message:
            return name
    return None


def _span_text(values, unit: str = "") -> str:
    try:
        arr = np.asarray(values, dtype=float).ravel()
        arr = arr[np.isfinite(arr)]
    except Exception:
        return ""
    if arr.size == 0:
        return ""
    unit = f" {unit}" if unit else ""
    return f"{arr.min():.4g}–{arr.max():.4g}{unit}"


def _dataset_shape_text(dataset, *, short: bool = False) -> str:
    """'40 times (0–600 s) × 6 channels (320–520 nm)' for the data card and the log."""
    D = getattr(dataset, "D", None)
    n_t = int(np.asarray(dataset.t).size) if getattr(dataset, "t", None) is not None else 0
    n_ch = int(np.asarray(D).shape[1]) if D is not None and np.asarray(D).ndim == 2 else (1 if D is not None else 0)
    if short:
        return f"{n_t} × {n_ch}"
    t_span = _span_text(dataset.t, str(getattr(dataset, "time_unit", "") or ""))
    x_span = _span_text(dataset.x, str(getattr(dataset, "x_unit", "") or "")) if getattr(dataset, "x", None) is not None else ""
    times = f"{n_t} times" + (f" ({t_span})" if t_span else "")
    chans = f"{n_ch} channel{'s' if n_ch != 1 else ''}" + (f" ({x_span})" if x_span else "")
    return f"{times} × {chans}"


_DATASET_META = ("name", "technique", "time_unit", "concentration_unit", "x_unit", "signal_unit")
_LOADER_FIELDS = (
    ("kind", "loader_kind"), ("delimiter", "loader_delimiter"), ("header", "loader_header"),
    ("transpose", "loader_transpose"), ("time_col", "loader_time_col"), ("sheet", "loader_sheet"),
    ("conc_sheet", "loader_conc_sheet"), ("shift_sheet", "loader_shift_sheet"),
)


def _float_dict(values) -> dict[str, float]:
    return {str(k): float(v) for k, v in dict(values or {}).items()}


def _dataset_to_config(dataset: KineticsFitDataset, base_dir: str | None) -> dict[str, Any]:
    entry: dict[str, Any] = {attr: getattr(dataset, attr, "") for attr in _DATASET_META}
    temperature = getattr(dataset, "temperature", None)
    if isinstance(temperature, (int, float)):
        entry["temperature"] = float(temperature)
    entry["y0"] = _float_dict(dataset.y0) if isinstance(dataset.y0, dict) else None
    entry["fixed_conc"] = _float_dict(dataset.fixed_conc)
    entry["channel_indices"] = [int(i) for i in (dataset.channel_indices or [])]
    entry["channel_parents"] = [str(p) for p in (dataset.channel_parents or [])]
    # the species the signals see: always written, so that a replay does not rely on a default
    from hmfit.kinetics.observation.signal_assignment import OBS_PER_CHANNEL, observation_mode

    entry["observation_mode"] = observation_mode(dataset)
    entry["observed_species"] = [str(v) for v in (dataset.observed_species or [])]
    if entry["observation_mode"] == OBS_PER_CHANNEL:
        # species of each fitted signal (None = still unassigned)
        entry["signal_assignment"] = [None if a is None else dict(a) for a in (dataset.signal_assignment or [])]
    entry["efa_enabled"] = bool(dataset.efa_enabled)
    entry["efa_eigen"] = int(dataset.efa_eigen)
    memory = getattr(dataset, "gui_conditions", None)
    if memory:
        # Concentrations of species used by other hypotheses of the same analysis.
        entry["conditions_memory"] = _float_dict(memory)
    source = str(dataset.source_path or "")
    if source and Path(source).is_file() and dataset.channel_indices:
        absolute = str(Path(source).resolve())
        relative = absolute
        if base_dir:
            import os

            try:
                relative = os.path.relpath(absolute, base_dir)
            except ValueError:  # another drive on Windows
                relative = absolute
        entry["source"] = {"path": relative, "absolute_path": absolute}
        for key, attr in _LOADER_FIELDS:
            entry["source"][key] = getattr(dataset, attr, None)
    else:
        entry["data"] = {
            "t": np.asarray(dataset.t, dtype=float).tolist(),
            "D": np.asarray(dataset.D, dtype=float).tolist() if dataset.D is not None else None,
            "x": np.asarray(dataset.x, dtype=float).tolist() if dataset.x is not None else None,
            "channel_labels": [str(c) for c in (dataset.channel_labels or [])],
        }
    return entry


def _observation_from_config(entry: dict[str, Any]) -> dict[str, Any]:
    """Observation fields of a saved run. A file without the mode predates it: the data type
    decides, as it did then (every species for spectra; per integral for NMR integrals)."""
    return {
        "observation_mode": str(entry.get("observation_mode") or ""),
        "observed_species": [str(v) for v in (entry.get("observed_species") or [])],
        "signal_assignment": [None if a is None else dict(a) for a in (entry.get("signal_assignment") or [])],
    }


def _dataset_from_config(entry: dict[str, Any], base_dir: str | None, *, locate=None) -> KineticsFitDataset | None:
    meta = {attr: entry[attr] for attr in _DATASET_META if attr in entry and entry[attr] is not None}
    y0 = _float_dict(entry["y0"]) if isinstance(entry.get("y0"), dict) else None
    fixed = _float_dict(entry.get("fixed_conc"))
    kwargs: dict[str, Any] = {}
    if isinstance(entry.get("temperature"), (int, float)):
        kwargs["temperature"] = float(entry["temperature"])
    if isinstance(entry.get("data"), dict):
        data = entry["data"]
        D = np.asarray(data.get("D"), dtype=float)
        x = data.get("x")
        ds = KineticsFitDataset(
            t=np.asarray(data.get("t"), dtype=float), y0=y0, fixed_conc=fixed, D=D,
            x=np.asarray(x, dtype=float) if x is not None else None,
            channel_labels=list(data.get("channel_labels") or []),
            channel_indices=list(range(D.shape[1] if D.ndim == 2 else 1)), **meta, **kwargs,
            **_observation_from_config(entry),
        )
        _restore_conditions_memory(ds, entry)
        return ds
    source = entry.get("source")
    if not isinstance(source, dict):
        raise ValueError("no data file and no inline data.")
    candidates: list[str] = []
    rel = str(source.get("path") or "")
    if rel and base_dir and not Path(rel).is_absolute():
        candidates.append(str(Path(base_dir) / rel))
    if rel:
        candidates.append(rel)
    if source.get("absolute_path"):
        candidates.append(str(source["absolute_path"]))
    path = next((c for c in candidates if Path(c).is_file()), None)
    if path is None and locate is not None:
        path = locate(Path(rel or str(source.get("absolute_path") or "data")).name, candidates)
    if path is None:
        raise ValueError(f"data file not found ({Path(rel).name or rel}).")

    from hmfit.kinetics.data.loaders import load_matrix_file, load_xlsx
    from hmfit.kinetics.gui.import_wizard import load_shift_axis

    kind = str(source.get("kind") or ("xlsx" if Path(path).suffix.lower() in {".xlsx", ".xls"} else "matrix"))
    header = bool(source.get("header", True))
    transpose = bool(source.get("transpose", False))
    time_col = source.get("time_col", 0)
    if kind == "xlsx":
        t, D, x, labels = load_xlsx(path, sheet=source.get("sheet") or "data", transpose=transpose,
                                    time_col=time_col, header=header)
    else:
        t, D, x, labels = load_matrix_file(path, delimiter=source.get("delimiter"), transpose=transpose,
                                           time_col=time_col, header=header)
    if entry.get("technique") == "nmr_full" and source.get("shift_sheet"):
        shift = load_shift_axis(path, str(source.get("shift_sheet")), len(labels))
        if shift is not None:
            x = shift
    indices = [int(i) for i in (entry.get("channel_indices") or range(len(labels)))]
    if any(i < 0 or i >= len(labels) for i in indices):
        raise ValueError(f"channel indices out of range for {Path(path).name}.")
    ds = KineticsFitDataset(
        t=t, y0=y0, fixed_conc=fixed, D=np.asarray(D)[:, indices],
        x=x[indices] if x is not None else None,
        channel_labels=[labels[i] for i in indices],
        source_path=str(path), channel_indices=indices,
        channel_parents=[str(p) for p in (entry.get("channel_parents") or [])],
        **_observation_from_config(entry),
        efa_enabled=bool(entry.get("efa_enabled", False)), efa_eigen=int(entry.get("efa_eigen", 0) or 0),
        **{f"loader_{k}": source.get(k) for k in ("kind", "delimiter", "sheet", "conc_sheet", "shift_sheet")},
        loader_header=header, loader_transpose=transpose, loader_time_col=time_col,
        **meta, **kwargs,
    )
    ds.gui_source = {"D": np.asarray(D), "x": x, "labels": [str(lbl) for lbl in labels]}
    _restore_conditions_memory(ds, entry)
    return ds


def _scroll_into_view(widget: QWidget) -> None:
    """Scroll every scroll area that contains ``widget`` so that it is visible."""
    from PySide6.QtWidgets import QScrollArea

    if widget is None or not widget.isVisible():
        return
    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, QScrollArea) and parent.widget() is not None:
            # The whole widget, not its text cursor (what ensureWidgetVisible would use).
            top = widget.mapTo(parent.widget(), widget.rect().topLeft())
            half = widget.height() // 2
            parent.ensureVisible(top.x(), top.y() + half, 0, half + 8)
        parent = parent.parentWidget()


def _equivalent_pairs(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Exchangeable constant pairs found by the fit (kept in result['diagnostics'])."""
    raw = (result.get("diagnostics") or {}).get("equivalent_solutions") or result.get("equivalent_solutions") or []
    return [p for p in raw if isinstance(p, dict)]


def _restore_conditions_memory(dataset: KineticsFitDataset, entry: dict[str, Any]) -> None:
    memory = entry.get("conditions_memory")
    values = _float_dict(memory) if isinstance(memory, dict) else {}
    values.update(_float_dict(dataset.y0) if isinstance(dataset.y0, dict) else {})
    values.update(_float_dict(dataset.fixed_conc))
    if values:
        dataset.gui_conditions = values


def _channel_total(D) -> int:
    if D is None:
        return 0
    arr = np.asarray(D)
    return int(arr.shape[1]) if arr.ndim == 2 else 1


def _source_labels(dataset) -> list[str]:
    """Every channel of the run's source (file or sheet), whether in the fit or not."""
    source = getattr(dataset, "gui_source", None) if dataset is not None else None
    if isinstance(source, dict):
        return list(source.get("labels") or [])
    return []


def _apply_channel_selection(dataset: KineticsFitDataset, indices: Sequence[int]) -> None:
    """Fit ``indices`` of the run's source channels (the data fitted change)."""
    source = getattr(dataset, "gui_source", None)
    if not isinstance(source, dict):
        raise ValueError("The source channels of this run are not available.")
    indices = [int(i) for i in indices]
    D_all = np.asarray(source["D"], dtype=float)
    x_all = source.get("x")
    labels = list(source.get("labels") or [])
    # an integral keeps its species when the selection changes; a new one starts unassigned
    previous = dict(zip([str(c) for c in (dataset.channel_labels or [])], list(dataset.signal_assignment or [])))
    dataset.D = D_all[:, indices]
    dataset.x = np.asarray(x_all)[indices] if x_all is not None else None
    dataset.channel_labels = [labels[i] for i in indices]
    dataset.channel_indices = indices
    from hmfit.kinetics.observation.signal_assignment import OBS_PER_CHANNEL, observation_mode

    if observation_mode(dataset) == OBS_PER_CHANNEL:
        dataset.signal_assignment = [previous.get(str(label)) for label in dataset.channel_labels]


def _n_times(dataset) -> int:
    return int(np.asarray(dataset.t).size) if getattr(dataset, "t", None) is not None else 0


def _times_text(dataset) -> str:
    span = _span_text(dataset.t, str(getattr(dataset, "time_unit", "") or ""))
    return f"{_n_times(dataset)} times" + (f" ({span})" if span else "")


def _run_rms(dataset) -> float | None:
    resid = getattr(dataset, "fit_residuals", None)
    if resid is None:
        return None
    arr = np.asarray(resid, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.sqrt(np.mean(arr ** 2))) if arr.size else None


def _params_state_to_config(state) -> dict[str, Any] | None:
    if state is None:
        return None
    return {
        name: {"value": value, "min": bounds[0], "max": bounds[1], "fixed": bool(fixed), "log": bool(log_flag)}
        for name, value, bounds, fixed, log_flag in zip(
            state.param_names, state.values, state.bounds, state.fixed_mask, state.log_mask, strict=True)
    }


def _params_state_from_config(raw) -> KineticsParamState | None:
    if not isinstance(raw, dict) or not raw:
        return None
    names = list(raw.keys())
    entries = [raw.get(n) or {} for n in names]
    return KineticsParamState(
        param_names=names,
        values=[float(e.get("value", 1.0)) for e in entries],
        bounds=[(e.get("min"), e.get("max")) for e in entries],
        fixed_mask=[bool(e.get("fixed", False)) for e in entries],
        log_mask=[bool(e.get("log", False)) for e in entries],
    )


class _ChannelChooser(QDialog):
    """Channels of one run that enter the fit (the plots' Show list only changes the view)."""

    def __init__(self, dataset: KineticsFitDataset, labels: Sequence[str], current: Sequence[int],
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        from PySide6.QtWidgets import QDialogButtonBox

        self.setWindowTitle(f"Channels in the fit · {dataset.name}")
        layout = QVBoxLayout(self)
        intro = QLabel(
            f"<b>{_html_escape(dataset.name)}</b> · {_html_escape(dataset_source_text(dataset))}<br>"
            "Checked channels enter the fit. Changing them changes the data fitted: the current "
            "result becomes out of date. To only look at one channel, use <i>Show</i> above the plot.",
            self)
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.list = QListWidget(self)
        unit = str(dataset.x_unit or "").strip()
        for i, label in enumerate(labels):
            text = f"{label} {unit}".strip() if _is_float(str(label)) else str(label)
            item = QListWidgetItem(text, self.list)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if i in set(current) else Qt.CheckState.Unchecked)
        layout.addWidget(self.list)
        row = QHBoxLayout()
        for text, state in (("All", True), ("None", False)):
            btn = QPushButton(text, self)
            btn.clicked.connect(lambda _c=False, st=state: self._set_all(st))
            row.addWidget(btn)
        row.addStretch(1)
        layout.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Use in the fit")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _set_all(self, state: bool) -> None:
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(Qt.CheckState.Checked if state else Qt.CheckState.Unchecked)

    def selected_indices(self) -> list[int]:
        return [i for i in range(self.list.count()) if self.list.item(i).checkState() == Qt.CheckState.Checked]

    def set_selected(self, indices: Sequence[int]) -> None:
        wanted = set(int(i) for i in indices)
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(Qt.CheckState.Checked if i in wanted else Qt.CheckState.Unchecked)

    def _accept(self) -> None:
        if not self.selected_indices():
            QMessageBox.warning(self, "Channels in the fit", "Choose at least one channel.")
            return
        self.accept()


def _dataset_concentration_summary(dataset) -> str:
    """'y0: A=0.001, B=0.002 | fixed: H2O=55.5' for tooltips and the fit log."""
    parts = []
    y0 = getattr(dataset, "y0", None)
    if isinstance(y0, dict) and y0:
        parts.append("y0: " + ", ".join(f"{k}={float(v):.6g}" for k, v in y0.items()))
    fixed = getattr(dataset, "fixed_conc", None)
    if isinstance(fixed, dict) and fixed:
        parts.append("fixed: " + ", ".join(f"{k}={float(v):.6g}" for k, v in fixed.items()))
    return " | ".join(parts)


def _is_float(text: str) -> bool:
    try:
        return bool(np.isfinite(float(text)))
    except (ValueError, TypeError):
        return False


def _extract_param_names(ast) -> list[str]:
    params = set()
    for reaction in ast.reactions:
        params.add(reaction.k_forward)
        if reaction.k_reverse:
            params.add(reaction.k_reverse)

    for k_name, temp_model in ast.temp_models.items():
        if k_name in params:
            params.remove(k_name)
        params.update(temp_model.params.values())

    return sorted(params)


def _randomize_params(
    x0: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    rng: np.random.Generator,
    fixed_mask: Sequence[bool] | None = None,
    log_mask: Sequence[bool] | None = None,
) -> np.ndarray:
    """Random multi-start point inside the bounds (see ``randomize_start``)."""
    from hmfit.kinetics.fit.optimizer import randomize_start

    return randomize_start(x0, bounds, rng, fixed_mask=fixed_mask, log_mask=log_mask)


def _build_parameter_error_summary(
    *,
    params: dict[str, float],
    param_names: Sequence[str],
    covariance: Any,
    condition_number: float | None,
    log_params: set[str],
    fixed_mask: Sequence[bool] | None,
    condition_threshold: float = 1.0e12,
    dof: int | None = None,
) -> tuple[dict[str, Any], list[str]]:
    names = list(param_names)
    n_params = len(names)
    estimate = np.asarray([float(params.get(name, np.nan)) for name in names], dtype=float)
    se = np.full(n_params, np.nan, dtype=float)
    perc_err = np.full(n_params, np.nan, dtype=float)
    ci_low = np.full(n_params, np.nan, dtype=float)
    ci_high = np.full(n_params, np.nan, dtype=float)
    fixed = [
        bool(fixed_mask[idx]) if fixed_mask is not None and idx < len(fixed_mask) else False
        for idx in range(n_params)
    ]
    scale = ["log10" if name in log_params else "linear" for name in names]

    warnings: list[str] = []
    loose = np.zeros(n_params, dtype=bool)
    cov = None
    if covariance is None:
        warnings.append("Parameter error analysis unavailable: covariance matrix is missing.")
    else:
        try:
            cov_candidate = np.asarray(covariance, dtype=float)
            if cov_candidate.shape != (n_params, n_params):
                warnings.append(
                    "Parameter error analysis unavailable: covariance shape mismatch."
                )
            else:
                cov = cov_candidate
        except Exception:
            warnings.append("Parameter error analysis unavailable: covariance is invalid.")

    cond_value: float | None = None
    if condition_number is not None:
        try:
            cond_value = float(condition_number)
        except Exception:
            cond_value = None
    unreliable = False
    if cond_value is None or not np.isfinite(cond_value):
        unreliable = True
        warnings.append(
            "Parameter errors set to NaN due to singular/invalid conditioning."
        )
    elif cond_value > float(condition_threshold):
        unreliable = True
        warnings.append(
            "Parameter errors set to NaN due to ill-conditioned system "
            f"(cond={cond_value:.2e}, threshold={float(condition_threshold):.2e})."
        )

    if cov is not None and not unreliable:
        diag = np.diag(cov)
        valid = np.isfinite(diag) & (diag >= 0.0)
        if not np.all(valid):
            warnings.append(
                "Some parameter variances are invalid; affected uncertainties were exported as NaN."
            )
        se[valid] = np.sqrt(diag[valid])
        from hmfit_core.utils.errors import not_located_log10

        with np.errstate(all="ignore"):
            se_log_all = np.where([n in log_params for n in names], se / (np.log(10.0) * np.abs(estimate)), np.nan)
        loose, loose_notes = not_located_log10(se_log_all, dof, names=names, exclude=fixed)
        se[loose] = np.nan
        warnings.extend(loose_notes)
        perc_err = np.divide(
            100.0 * se,
            np.abs(estimate),
            out=np.full(n_params, np.nan, dtype=float),
            where=np.abs(estimate) > 0.0,
        )
        from hmfit_core.utils.errors import t_quantile

        q = t_quantile(dof, 0.975)
        ci_low = estimate - (q * se)
        ci_high = estimate + (q * se)
        # Parameters optimised in log10 space: the linearised interval is symmetric in
        # log10(k), i.e. multiplicative (asymmetric) in k and never negative.
        for idx, name in enumerate(names):
            if name in log_params and estimate[idx] > 0 and np.isfinite(se[idx]):
                se_log = se[idx] / (np.log(10.0) * estimate[idx])
                ci_low[idx] = estimate[idx] * 10.0 ** (-q * se_log)
                ci_high[idx] = estimate[idx] * 10.0 ** (q * se_log)

    status = []
    for idx, is_fixed in enumerate(fixed):
        if loose[idx]:
            status.append("not located by the data")
            continue
        if is_fixed:
            # zero by definition: the value was imposed, not estimated
            se[idx] = 0.0
            perc_err[idx] = 0.0
            ci_low[idx] = estimate[idx]
            ci_high[idx] = estimate[idx]
            status.append("fixed (not estimated)")
        elif not np.isfinite(se[idx]):
            status.append("not identifiable / unavailable")
        else:
            status.append("estimated")
    if any(not f and not loose[i] and not np.isfinite(se[i]) for i, f in enumerate(fixed)) and cov is not None and not unreliable:
        warnings.append(
            "Some free parameters are not identifiable from these data (rank-deficient "
            "Jacobian); their uncertainty is reported as NaN, not as zero."
        )

    unique_warnings = list(dict.fromkeys(str(msg) for msg in warnings if str(msg).strip()))
    summary = {
        "parameter": names,
        "estimate": estimate.tolist(),
        "se": se.tolist(),
        "perc_err": perc_err.tolist(),
        "ci_low": ci_low.tolist(),
        "ci_high": ci_high.tolist(),
        "fixed": fixed,
        "status": status,
        "scale": scale,
        "ci_level": 0.95,
    }
    return summary, unique_warnings


def _observed_summary(config: dict[str, Any]) -> str | None:
    from hmfit_gui_qt.widgets.kinetics_signal_species import observation_text

    species = list(getattr(config.get("model"), "dynamic_species", None) or [])
    try:
        texts = [observation_text(ds, species) for ds in config.get("datasets") or []] if species else []
    except ValueError:
        return None
    return "; ".join(dict.fromkeys(texts)) or None


def _signal_assignment_record(datasets, species: list[str], fit_results=None) -> list[dict[str, Any]]:
    """The observation model of every run, as fitted: observed and silent species, the entry of
    each signal and its coefficients."""
    from hmfit.kinetics.observation.signal_assignment import observation_record

    out = []
    for pos, ds in enumerate(datasets):
        technique = str(getattr(ds, "technique", "") or "")
        rec = {"dataset": str(ds.name), "technique": technique, **observation_record(ds, species)}
        rows = rec["signals"]
        if technique == "nmr_full" and rec["mode"] == "all":
            # bilinear full-spectrum model; a parent stored by older versions is a label only
            parents = [str(p) for p in (getattr(ds, "channel_parents", None) or []) if str(p)]
            rec["observation_model"] = FULL_NMR_MODEL_TEXT + (
                f" Stored channel parents ({', '.join(sorted(set(parents)))}) are labels only and "
                "are not used by the fit." if parents else "")
        fit = fit_results[pos] if fit_results else None
        A = None if not isinstance(fit, dict) or fit.get("A") is None else np.asarray(fit["A"], dtype=float)
        if A is not None and rows:
            # fitted response factors of the assigned species; a negative one is not physical for an
            # NMR integral (reported, never forced: no NNLS unless the user chose it)
            negative = []
            for j, row in enumerate(rows):
                coef = {sp: float(A[species.index(sp), j]) for sp in row["species"] if sp in species}
                row["coefficients"] = coef
                bad = [sp for sp, v in coef.items() if v < 0]
                if bad:
                    negative.append(f"{row['signal']}: {', '.join(bad)}")
            if technique == "nmr_integrals":
                rec["negative_responses"] = negative
        out.append(rec)
    return out


FULL_NMR_MODEL_TEXT = (
    "Full NMR spectra: D(t, ppm) = sum_i c_i(t) A_i(ppm) over every species (as for UV-Vis spectra): slow "
    "exchange, each species contributes its own spectrum, any species may contribute at any ppm point; "
    "no parent per point and no baseline are applied.")


def _run_kinetics_fit(
    config: dict[str, Any],
    *,
    progress_cb=None,
    cancel=None,
) -> dict[str, Any]:
    from hmfit_core.api import FitCancelled
    from hmfit_core.utils.errors import build_identifiability_report

    backend = str(config.get("backend") or "scipy").strip().lower()
    if backend != "scipy":
        raise ValueError(f"Kinetics backend {backend!r} is unsupported; use SciPy explicitly.")

    model = config["model"]
    order_error = _shared_rate_order_error(model)
    if order_error:
        raise ValueError(order_error)
    datasets = list(config["datasets"] or [])
    from hmfit.kinetics.data.units import validate_dataset_units
    unit_warnings = validate_dataset_units(datasets) + _eyring_dataset_warnings(config["model"], datasets)
    unit_warnings = list(dict.fromkeys(unit_warnings))
    if progress_cb is not None:
        for warning in unit_warnings:
            progress_cb("WARNING: " + warning)
    params0 = np.asarray(config["params0"], dtype=float)
    bounds = config["bounds"]
    param_names = list(config["param_names"] or [])
    log_params = set(config.get("log_params") or [])
    fixed_mask = list(config.get("fixed_mask") or [])
    method = str(config.get("method") or "trust-region")
    nnls = bool(config.get("nnls", False))
    show_stability_diagnostics = bool(config.get("show_stability_diagnostics", False))
    auto_parameter_errors = bool(config.get("auto_parameter_errors", True))
    condition_threshold = float(config.get("error_condition_threshold", 1.0e12))
    runs = int(config.get("multi_start_runs") or 1)
    seeds = config.get("multi_start_seeds")
    from hmfit_core.optimization.multistart_seeds import (
        data_scale, multistart_record, record_selection, resolve_multistart_seeds, select_run)

    ms_info = resolve_multistart_seeds(max(1, runs), list(seeds) if isinstance(seeds, (list, tuple)) and seeds else None)
    if config.get("multi_start_seed_source") == "generated":
        ms_info.update(seed_source="generated", seeds_requested=None)

    # Bounded trust-region reflective is the only algorithm the kinetics tab runs; legacy
    # method names ("least_squares", "multistart") map to it (they always did).
    ls_method = "trf"

    objective = GlobalKineticsObjective(
        model,
        datasets,
        param_names=param_names,
        nnls=nnls,
        log_params=log_params,
    )

    def _run_once(x0: np.ndarray) -> dict[str, Any]:
        result = fit_global(
            objective,
            x0,
            bounds=bounds,
            method=ls_method,
            fixed_mask=fixed_mask,
            max_nfev=300,
        )
        payload = {
            "params": result.params,
            "ssq": result.ssq,
            "nfev": result.nfev,
            "njev": result.njev,
            "jac": result.result.jac if result.result is not None else None,
            "residuals": result.result.fun if result.result is not None else None,
            "errors": result.errors,
            "covariance": result.covariance,
            "correlations": result.correlations,
            "condition_number": result.condition_number,
            "raw_result": result.result,
            "convergence_notes": list(getattr(result.result, "convergence_notes", ()) or ()),
        }
        return payload

    best_payload = None
    total_runs = int(ms_info["runs"])
    payloads: dict[int, dict[str, Any]] = {}
    nfev_total = 0
    njev_total = 0
    run_seeds: list[int] = list(ms_info["seeds"])

    log_mask = [name in log_params for name in param_names]
    failed_starts: list[str] = []
    for run_idx in range(total_runs):
        if cancel is not None and cancel():
            raise FitCancelled("Fit cancelled.")
        rng = np.random.default_rng(run_seeds[run_idx])
        x0 = params0 if run_idx == 0 else _randomize_params(params0, bounds, rng, fixed_mask, log_mask)
        if progress_cb is not None:
            progress_cb(f"Run {run_idx + 1}/{total_runs}...")
        if run_idx == 0:
            payload = _run_once(x0)
        else:
            # A random start that cannot be integrated or fitted is discarded and counted;
            # it must not abort the starts that work (the user's own start always raises).
            try:
                payload = _run_once(x0)
            except FitCancelled:
                raise
            except Exception as exc:
                failed_starts.append(f"run {run_idx + 1}: {exc}")
                continue
        try:
            nfev_total += int(payload.get("nfev") or 0)
        except Exception:
            pass
        try:
            njev_total += int(payload.get("njev") or 0)
        except Exception:
            pass
        payloads[run_idx] = payload

    # chosen over all the runs (the lowest index among those equivalent to the minimum), so the
    # reported parameters do not flip between equivalent minima
    n_data = max(1, sum(int(np.isfinite(np.asarray(ds.D, dtype=float)).sum()) for ds in datasets if ds.D is not None))
    selection = select_run(
        {i: (np.sqrt(p["ssq"] / n_data) if p["ssq"] is not None and p["ssq"] >= 0 else np.nan,
             (p.get("raw_result").x if p.get("raw_result") is not None else list(p["params"].values())))
         for i, p in payloads.items()},
        scale=data_scale(np.concatenate([np.asarray(ds.D, dtype=float).ravel() for ds in datasets if ds.D is not None]
                                        or [np.zeros(1)])))
    best_payload = payloads.get(selection["index"])
    multistart = record_selection(multistart_record(ms_info), selection)

    if best_payload is None:
        raise RuntimeError("Fit failed.")

    params = best_payload["params"]
    fit_results = []
    for dataset in datasets:
        C, A, D_hat = objective.predict_dataset(params, dataset)
        residuals = dataset.D - D_hat if dataset.D is not None else None
        fit_results.append(
            {
                "C": C,
                "A": A,
                "D_hat": D_hat,
                "residuals": residuals,
            }
        )

    residuals_raw = best_payload.get("residuals")
    residuals = np.asarray(
        residuals_raw if residuals_raw is not None else [], dtype=float
    ).ravel()
    jac = best_payload.get("jac")
    jac_arr = np.asarray(jac, dtype=float) if jac is not None else None
    raw_best = best_payload.get("raw_result")
    sigma2 = getattr(raw_best, "sigma2", None)
    n_linear_fit = getattr(raw_best, "n_linear", None)            # None: could not be counted
    free_cols = np.asarray(
        [i for i in range(len(param_names)) if not (i < len(fixed_mask) and fixed_mask[i])], dtype=int
    )

    stability_indicator = None
    stability_diag = None
    if jac_arr is not None and jac_arr.size and free_cols.size:
        cov = best_payload.get("covariance")
        if cov is not None:
            jac_lin = jac_arr
            if log_params:
                scale = np.ones(len(param_names), dtype=float)
                for idx, name in enumerate(param_names):
                    if name in log_params:
                        val = float(params.get(name, 0.0))
                        scale[idx] = np.log(10.0) * max(val, 1e-300)
                jac_lin = jac_arr / scale[None, :]
            jac_lin = jac_lin[:, free_cols]
            jtj = jac_lin.T @ jac_lin
            cov_free = np.asarray(cov, dtype=float)[np.ix_(free_cols, free_cols)]
            report = build_identifiability_report(
                jtj, cov_free, [param_names[i] for i in free_cols]
            )
            stability_indicator = report.get("stability_indicator")
            stability_diag = report

    stats = {}
    rms_val = None
    if residuals.size:
        rms_val = float(np.sqrt(np.mean(residuals**2)))
    if rms_val is not None:
        stats["RMS"] = rms_val

    if auto_parameter_errors:
        parameter_errors, parameter_error_warnings = _build_parameter_error_summary(
            params=params,
            param_names=param_names,
            covariance=best_payload.get("covariance"),
            condition_number=best_payload.get("condition_number"),
            log_params=log_params,
            fixed_mask=fixed_mask,
            condition_threshold=condition_threshold,
            dof=getattr(raw_best, "dof", None),
        )
    else:
        parameter_errors, parameter_error_warnings = _build_parameter_error_summary(
            params=params,
            param_names=param_names,
            covariance=None,
            condition_number=None,
            log_params=log_params,
            fixed_mask=fixed_mask,
            condition_threshold=condition_threshold,
            dof=getattr(raw_best, "dof", None),
        )
        parameter_error_warnings = [
            "Parameter error analysis disabled by config (auto_parameter_errors=False)."
        ]

    convergence_warnings = [str(n) for n in (best_payload.get("convergence_notes") or [])]
    equivalent_solutions: list[dict[str, Any]] = []
    equivalence_warnings: list[str] = []
    if not convergence_warnings:
        from hmfit.kinetics.fit.optimizer import exchange_equivalence_notes, exchange_equivalent_parameters

        x_best = np.asarray(
            [np.log10(max(float(params[n]), 1e-300)) if n in log_params else float(params[n]) for n in param_names],
            dtype=float,
        )
        equivalent_solutions = exchange_equivalent_parameters(
            objective, x_best, param_names, fixed_mask=fixed_mask, bounds=bounds,
            ssq=float(best_payload["ssq"]),
        )
        equivalence_warnings = exchange_equivalence_notes(equivalent_solutions)
    multistart_warnings: list[str] = []
    if failed_starts:
        multistart_warnings.append(
            f"Multi-start: {len(failed_starts)} of {total_runs} starting points failed and were "
            f"discarded (first: {failed_starts[0]})."
        )
    # Serial correlation of the residuals along time: the symptom of an inadequate mechanism
    # or correlated noise, under which every reported uncertainty is too small.
    from hmfit_core.utils.residual_diagnostics import lag1_autocorrelation, serial_correlation_note

    residual_blocks = [
        np.asarray(info["residuals"], dtype=float)
        for info in fit_results
        if info.get("residuals") is not None
    ]
    try:
        serial_diag = lag1_autocorrelation(residual_blocks) if residual_blocks else None
    except Exception:
        serial_diag = None
    serial_note = serial_correlation_note(serial_diag or {}, "time")
    residual_warnings = [serial_note] if serial_note else []
    diagnostics_warnings = (
        unit_warnings + convergence_warnings + equivalence_warnings
        + multistart_warnings + residual_warnings + list(parameter_error_warnings)
    )
    if stability_diag:
        status = str(stability_diag.get("status") or "")
        summary = str(stability_diag.get("diag_summary") or "").strip()
        if status in {"warn", "critical"} and summary:
            diagnostics_warnings.append(summary)
    diagnostics_warnings = list(
        dict.fromkeys(msg for msg in diagnostics_warnings if str(msg).strip())
    )

    diagnostics = {
        "warnings": diagnostics_warnings,
        "stability_status": stability_diag.get("status") if stability_diag else None,
        "diag_summary": stability_diag.get("diag_summary") if stability_diag else None,
        "diag_full": stability_diag.get("diag_full") if stability_diag else None,
        "condition_number": best_payload.get("condition_number"),
        "method_requested": method,
        "method_used": ls_method,
        "convergence_warnings": list(convergence_warnings),
        "equivalent_solutions": list(equivalent_solutions),
        "residual_serial_correlation": dict(serial_diag) if serial_diag else None,
        "residual_warnings": list(residual_warnings),
        "multi_start_failed": list(failed_starts),
        "backend": backend,
        "nnls": nnls,
        "weighted_fit": any(
            isinstance(dataset, KineticsFitDataset)
            and (dataset.weights is not None or dataset.sigma is not None)
            for dataset in datasets
        ),
    }
    raw_result = best_payload.get("raw_result")
    if raw_result is not None:
        diagnostics["optimizer_success"] = bool(getattr(raw_result, "success", True))
        diagnostics["optimizer_status"] = getattr(raw_result, "status", None)
        diagnostics["optimizer_message"] = str(getattr(raw_result, "message", "") or "")

    results_lines = [
        "Fit complete." if not convergence_warnings else
        ">>> FIT NOT RELIABLE: the optimiser did not reach a minimum (see the warnings below).",
        f"SSQ: {best_payload['ssq']:.6g}",
        f"nfev: {best_payload['nfev']}",
    ]
    parameter_units = _rate_parameter_units(model, datasets)
    for name, value in params.items():
        units = parameter_units.get(name, "")
        results_lines.append(f"{name} = {value:.6g}" + (f" {units}" if units else ""))
    conc_lines = [
        f"  {getattr(ds, 'name', None) or 'dataset'}: {_dataset_concentration_summary(ds)}"
        for ds in datasets
        if _dataset_concentration_summary(ds)
    ]
    if conc_lines:
        results_lines.append("Concentrations used:")
        results_lines.extend(conc_lines)
    for rec in _signal_assignment_record(datasets, list(model.dynamic_species), fit_results):
        results_lines.append(
            f"Observed species of {rec['dataset']}: {', '.join(rec['observed_species'])}"
            + (f"; silent (contribution fixed at 0): {', '.join(rec['silent_species'])}" if rec["silent_species"]
               else "") + "; no baseline.")
        if not rec["signals"]:
            continue
        results_lines.append(
            f"{'NMR integrals' if rec['technique'] == 'nmr_integrals' else 'Signals'} of {rec['dataset']}:")
        results_lines.extend(f"  {row['signal']}: {row['description']} [{', '.join(row['species_ids'])}]"
                             for row in rec["signals"])
    if stability_diag:
        status = str(stability_diag.get("status") or "")
        summary = str(stability_diag.get("diag_summary") or "")
        if status == "critical":
            results_lines.append(
                f">>> CRITICAL WARNING: Ill-conditioned system ({summary}). "
                "Parameters might not be identifiable."
            )
        elif status == "warn":
            results_lines.append(
                f">>> WARNING: Poor conditioning ({summary}). "
                "High correlations might be present."
            )
        if show_stability_diagnostics:
            full = str(stability_diag.get("diag_full") or "")
            if full:
                results_lines.append("")
                results_lines.append(full)
    if diagnostics_warnings:
        results_lines.append("")
        results_lines.append("Diagnostics warnings:")
        for warning in diagnostics_warnings:
            results_lines.append(f"- {warning}")

    def refit_fn(data_star, theta0, max_iter=None, tol=None):
        # max_iter / tol None: the main fit's settings (max_nfev = 300, SciPy's default
        # tolerances). Custom: max_nfev = max_iter, ftol = xtol = gtol = tol.
        lsq_limits = {"max_nfev": 300 if max_iter is None else int(max_iter)}
        if tol is not None:
            lsq_limits.update(ftol=float(tol), xtol=float(tol), gtol=float(tol))
        settings = dict(lsq_limits, optimizer=ls_method,
                        source="main-fit settings" if max_iter is None and tol is None else "custom")
        data_list = data_star if isinstance(data_star, (list, tuple)) else [data_star]
        if len(data_list) != len(datasets):
            return theta0, False, {"error": "Bootstrap data length mismatch."}

        datasets_star = []
        for dataset, d_star in zip(datasets, data_list, strict=True):
            ds = copy.deepcopy(dataset)
            ds.D = np.asarray(d_star, dtype=float)
            ds.fit_C = None
            ds.fit_A = None
            ds.fit_D_hat = None
            ds.fit_residuals = None
            datasets_star.append(ds)

        obj_star = GlobalKineticsObjective(
            model,
            datasets_star,
            param_names=param_names,
            nnls=nnls,
            log_params=log_params,
        )

        theta0 = np.asarray(theta0, dtype=float).ravel()
        x0_opt = []
        for name, val in zip(param_names, theta0, strict=True):
            if name in log_params:
                x0_opt.append(np.log10(max(val, 1e-300)))
            else:
                x0_opt.append(val)
        x0_opt = np.asarray(x0_opt, dtype=float)

        best = None
        best_ssq = np.inf
        run_total = max(1, runs)
        for run_idx in range(run_total):
            rng = np.random.default_rng(run_seeds[run_idx])
            x0 = x0_opt if run_idx == 0 else _randomize_params(x0_opt, bounds, rng, fixed_mask, log_mask)
            try:
                res = fit_global(
                    obj_star,
                    x0,
                    bounds=bounds,
                    method=ls_method,
                    fixed_mask=fixed_mask,
                    **lsq_limits,
                )
            except Exception as exc:
                if run_total == 1:
                    return theta0, False, {"error": str(exc)}
                continue
            if not bool(getattr(res.result, "success", True)) or int(getattr(res.result, "status", 1)) <= 0:
                # not converged (max_nfev reached): an unconverged replicate stays near
                # theta_hat and would make the bootstrap interval too narrow.
                if run_total == 1:
                    return theta0, False, {"error": f"Refit did not converge: {getattr(res.result, 'message', '')}"}
                continue
            if res.ssq < best_ssq:
                best_ssq = res.ssq
                best = res

        if best is None:
            return theta0, False, {"error": "Refit failed."}

        theta_star = np.array([best.params[name] for name in param_names], dtype=float)
        info = {
            "optimizer_used": ls_method,
            "optimizer_requested": ls_method,
            "fallback_used": bool(run_total > 1),
            "refit_settings": settings,
        }
        return theta_star, True, info

    return {
        "success": True,
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "availablePlots": [
            {"id": "kinetics_d_fit", "title": "Data and fit"},
            {"id": "kinetics_residuals", "title": "Residuals"},
            {"id": "kinetics_concentrations", "title": "Concentrations C(t)"},
            {"id": "kinetics_a_profiles", "title": "Molar responses"},
            {"id": "kinetics_data", "title": "Experimental data"},
        ],
        "model": model,
        "params": params,
        "ssq": best_payload["ssq"],
        "cost": float(best_payload["ssq"]) / 2.0,
        "nfev": best_payload["nfev"],
        "njev": best_payload["njev"],
        "nfev_total": nfev_total,
        "njev_total": njev_total,
        "multi_start_runs": total_runs,
        "multi_start_seeds": run_seeds,
        "multistart": multistart,
        "optimizer_method": ls_method,
        "optimizer_requested": method,
        "optimizer_backend": backend,
        "param_names": param_names,
        "log_params": list(log_params),
        "dynamic_species": list(model.dynamic_species),
        "errors": best_payload.get("errors"),
        "parameter_errors": parameter_errors,
        "jac": jac_arr,
        "residuals": residuals,
        "covariance": best_payload.get("covariance"),
        "correlations": best_payload.get("correlations"),
        "condition_number": best_payload.get("condition_number"),
        "sigma2": sigma2,
        "dof": getattr(raw_best, "dof", None),
        "n_linear": n_linear_fit,
        "fixed_mask": list(fixed_mask),
        "fit_results": fit_results,
        "datasets": datasets,
        # which species each run and signal sees, as fitted (Sp ids, mode, ratios, coefficients)
        "signal_assignments": _signal_assignment_record(datasets, list(model.dynamic_species), fit_results),
        "stability_indicator": stability_indicator,
        "diagnostics": diagnostics,
        "statistics": stats,
        "results_text": "\n".join(results_lines),
        "refit_fn": refit_fn,
    }
