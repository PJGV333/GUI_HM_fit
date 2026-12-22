from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from PySide6.QtCore import QItemSelectionModel, QSignalBlocker, Qt, Signal
from hmfit_gui_qt.widgets.adaptive_panels import (
    ChoiceRow, CurrentPageStack, EquationsEditorDialog, MatrixTable, ParameterTable, expand_tool_button,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QAbstractItemView,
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
    QRadioButton,
    QHeaderView,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from hmfit_gui_qt.widgets.error_analysis_widget import ErrorAnalysisWidget, limitations_first
from hmfit_gui_qt.widgets.equation_editor import EquationEditorWidget
from hmfit_gui_qt.workers.errors_worker import ErrorsWorker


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


def _first_match(items: Iterable[str], patterns: list[str]) -> str:
    import re

    compiled = [re.compile(p, flags=re.IGNORECASE) for p in patterns]
    for item in items:
        for rx in compiled:
            if rx.search(str(item)):
                return str(item)
    return ""


_GUEST_NONE_SENTINEL = "__NONE__"


def resolve_receptor_guest(
    selected_columns: list[str],
    *,
    receptor_preference: str = "",
    guest_preference: str = "",
) -> tuple[str, str]:
    """
    Port of legacy auto-mapping logic.

    - If receptor/guest are explicitly selected and present in selected_columns, keep them.
    - Otherwise, guess by regex patterns, then fall back to first/second selected column.
    - Ensure receptor != guest when possible.
    """
    selected = [str(c) for c in (selected_columns or []) if str(c).strip()]

    receptor = str(receptor_preference or "").strip()
    guest = str(guest_preference or "").strip()
    force_no_guest = guest == _GUEST_NONE_SENTINEL
    if force_no_guest:
        guest = ""

    if receptor and receptor not in selected:
        receptor = ""
    if guest and guest not in selected:
        guest = ""

    receptor_patterns = [
        r"^h$",
        r"^host$",
        r"^host_",
        r"_host$",
        r"^receptor$",
        r"^receptor_",
        r"_receptor$",
        r"^ligand$",
        r"^ligand_",
        r"_ligand$",
        r"^p$",
        r"^prot$",
        r"^protein$",
        r"^x1$",
    ]
    guest_patterns = [
        r"^g$",
        r"^guest$",
        r"^guest_",
        r"_guest$",
        r"^titrant$",
        r"^titrant_",
        r"_titrant$",
        r"^metal$",
        r"^metal_",
        r"_metal$",
        r"^q$",
        r"^x2$",
        r"^x\\d+$",
    ]

    if not receptor:
        receptor = _first_match(selected, receptor_patterns)
    if not guest and not force_no_guest:
        guest = _first_match(selected, guest_patterns)

    if not receptor and len(selected) >= 1:
        receptor = selected[0]
    if not guest and not force_no_guest and len(selected) >= 2:
        guest = selected[1]

    if receptor and guest and receptor == guest:
        alt = next((c for c in selected if c != receptor), "")
        guest = alt or guest

    return receptor, guest


def _spectro_robust_options(ctx, k_hat, fixed_mask):
    """Robust starts of a Spectroscopy refit: the fit's bounds, fixed constants and the
    concentration-guided start (when it can be computed; it is only an extra start)."""
    from hmfit_core.processors.spectroscopy_processor import _build_bounds_list

    k_hat = np.asarray(k_hat, dtype=float).ravel()
    bounds = _build_bounds_list(list(ctx.get("bounds") or []))
    guided = None
    try:
        from hmfit_core.optimization import search as S
        from hmfit_core.utils.solver_param_transform import coerce_param_transform

        modelo = np.asarray(ctx.get("modelo_solver"), dtype=float)
        transform = coerce_param_transform(ctx.get("solver_param_transform"),
                                           expected_rows=max(abs(int(modelo.shape[1] - modelo.shape[0])), 0))
        g = S.guided_parameters(modelo, np.asarray(ctx.get("C_T"), dtype=float),
                                model_settings=str(ctx.get("solver_model_settings") or ctx.get("model_settings")
                                                   or "Free"),
                                transform=transform, n_params=k_hat.size)
        g = np.asarray(g, dtype=float).ravel()
        guided = g if g.size == k_hat.size and np.all(np.isfinite(g)) else None
    except Exception:
        guided = None
    return {"bounds": bounds[: k_hat.size], "fixed_mask": np.asarray(fixed_mask, bool).tolist(),
            "guided_start": guided}


@dataclass(frozen=True)

class ModelOptPlotsState:
    n_components: int
    n_species: int
    modelo: list[list[float]]
    non_abs_species: list[int]
    algorithm: str
    model_settings: str
    optimizer: str
    initial_k: list[float]
    bounds: list[tuple[float | None, float | None]]
    fixed_mask: list[bool]
    receptor_label: str
    guest_label: str
    optimization_strategy: str = "local"
    strategy_options: dict | None = None


#: optimizers offered in the ordinary menu (powell stays the default)
OPTIMIZERS = (
    "powell",
    "trf",
    "nelder-mead",
    "trust-constr",
    "l-bfgs-b",
    "tnc",
    "cobyla",
    "differential_evolution",
    "dual_annealing",
    "global_local",
)
#: kept for historical projects only: shown (marked legacy) when a project names them
LEGACY_OPTIMIZERS = ("cg", "bfgs", "slsqp", "basinhopping")
OPTIMIZER_TOOLTIPS = {
    "trf": "Bounded trust-region-reflective least squares (SciPy) with the analytic "
           "variable-projection Jacobian of HM Fit's residual.",
    "powell": "Derivative-free bounded Powell (SciPy); historical default.",
}
#: (label, value) of the optimization strategies; Auto is experimental and never the default
STRATEGY_ITEMS = (
    ("Local refinement", "local"),
    ("Multi-start", "multistart"),
    ("Global search", "global"),
    ("Profile search (one free constant)", "profile"),
    ("Auto (Experimental)", "auto"),
)


class ComponentAssignmentWidget(QGroupBox):
    """Equation component -> concentration column, when the names do not settle it.

    Inline (never a modal dialog while typing). Nothing is applied until *Apply assignment*;
    until then the previous valid model stays and Process Data is refused."""

    confirmed = Signal(dict)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Component assignment", parent)
        lay = QVBoxLayout(self)
        self.lbl_message = QLabel("", self)
        self.lbl_message.setWordWrap(True)
        lay.addWidget(self.lbl_message)
        self._form = QFormLayout()
        lay.addLayout(self._form)
        self.btn_apply = QPushButton("Apply assignment", self)
        self.btn_apply.clicked.connect(self._on_apply)
        lay.addWidget(self.btn_apply, 0, Qt.AlignmentFlag.AlignLeft)
        self.combos: dict[str, QComboBox] = {}
        self._issue: str | None = None
        self._can_assign = False

    def pending_issue(self) -> str | None:
        return self._issue

    def clear(self) -> None:
        self._issue = None
        self.combos = {}
        while self._form.rowCount():
            self._form.removeRow(0)
        self.hide()

    def ask(self, equation_names: list[str], columns: list[str], match) -> None:
        self.clear()
        self._issue = match.message() or "Assign each equation component to a concentration column."
        self.lbl_message.setText(self._issue)
        self._can_assign = len(equation_names) == len(columns) and bool(columns) and match.status != "incompatible"
        if self._can_assign:
            for name in equation_names:
                combo = QComboBox(self)
                combo.addItem("— choose —", "")
                for c in columns:
                    combo.addItem(c, c)
                target = match.mapping.get(name)
                if target is not None:
                    combo.setCurrentIndex(combo.findData(target))
                self._form.addRow(f"{name}  →", combo)
                self.combos[name] = combo
        self.btn_apply.setVisible(self._can_assign)
        self.show()

    def current_mapping(self) -> dict[str, str]:
        return {name: str(combo.currentData() or "") for name, combo in self.combos.items()}

    def _on_apply(self) -> None:
        mapping = self.current_mapping()
        values = list(mapping.values())
        if not all(values) or len(set(values)) != len(values):
            self.lbl_message.setText("Each equation component needs a different concentration column.")
            return
        self.confirmed.emit(mapping)


class ModelOptPlotsWidget(QWidget):
    """
    Shared (Spectroscopy + NMR) controls matching the legacy workflow:
    - Sub-tabs: Model / Optimization / Plots
    - Model tab: stoichiometry matrix (default) and optional equation editor
    - Optimization: algorithm/model_settings/optimizer + K table (Value/Min/Max/Fixed)
    - Plots: receptor/guest mapping + plot controls (currently UI-only)
    """

    model_defined = Signal(int, int)  # n_components, n_species
    component_assignment_confirmed = Signal(dict)   # {equation component: concentration column}
    suggest_requested = Signal()      # "Suggest initial values" (handled by the technique tab)

    def __init__(self, parent: QWidget | None = None, *, enable_equation_editor: bool = False) -> None:
        super().__init__(parent)
        self._in_table_update = False
        self._param_row_count_override: int | None = None
        self._available_conc_columns: list[str] = []
        self._errors_context: dict[str, Any] | None = None
        self._errors_last_output: dict[str, Any] | None = None
        self._errors_worker: ErrorsWorker | None = None
        self.errors_panel: ErrorAnalysisWidget | None = None
        self._enable_equation_editor = bool(enable_equation_editor)
        self.equation_editor: EquationEditorWidget | None = None
        self._build_ui()

    # ---- UI ----
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.tabs = QTabWidget(self)
        outer.addWidget(self.tabs, 1)

        # --- Model tab ---
        model_tab = QWidget(self.tabs)
        self.tabs.addTab(model_tab, "Model")
        model_layout = QVBoxLayout(model_tab)

        if self._enable_equation_editor:
            self.radio_mode_matrix = QRadioButton("Stoichiometric matrix", model_tab)
            self.radio_mode_equations = QRadioButton("Equation editor", model_tab)
            # Explicit group: Qt's automatic exclusivity only covers buttons with the same
            # parent; the group keeps the two modes exclusive whatever their container.
            self._model_mode_group = QButtonGroup(self)
            self._model_mode_group.setExclusive(True)
            self._model_mode_group.addButton(self.radio_mode_matrix, self.MODE_IDS["matrix"])
            self._model_mode_group.addButton(self.radio_mode_equations, self.MODE_IDS["equations"])
            self.radio_mode_matrix.setChecked(True)
            # only the activation of the new mode updates the UI (not the release of the old one)
            self._model_mode_group.idToggled.connect(
                lambda _id, checked: self._sync_model_mode_ui() if checked else None)
            # Title on its own line; both options aligned on one row, or one per line when the
            # panel is narrow. Its height is part of its minimum (nothing below is squeezed).
            self.model_mode_row = ChoiceRow("Model definition",
                                            [self.radio_mode_matrix, self.radio_mode_equations], model_tab)
            model_layout.addWidget(self.model_mode_row)
        else:
            self.radio_mode_matrix = None
            self.radio_mode_equations = None
            self._model_mode_group = None
        self._applied_equations: tuple[str, list] | None = None
        # equation component -> concentration column: confirmed by the user (or restored), and
        # the one used for the current matrix (also exact name matches)
        self.equation_component_mapping: dict[str, str] = {}
        self.effective_component_mapping: dict[str, str] = {}
        self._pending_solver_inputs: dict | None = None
        self.component_assignment = None

        self.model_definition_stack = CurrentPageStack(model_tab)
        model_layout.addWidget(self.model_definition_stack, 1)

        matrix_page = QWidget(self.model_definition_stack)
        matrix_layout = QVBoxLayout(matrix_page)
        matrix_layout.setContentsMargins(0, 0, 0, 0)

        self.btn_define_model = QPushButton("Define Model Dimensions", matrix_page)
        self.btn_define_model.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.btn_define_model.clicked.connect(self._on_define_model_clicked)
        matrix_layout.addWidget(self.btn_define_model)

        dims_grid = QGridLayout()
        dims_grid.setColumnStretch(2, 1)     # labels and fields aligned; the fields keep their natural size
        self.spin_n_components = QSpinBox(matrix_page)
        self.spin_n_components.setRange(0, 999)
        self.spin_n_components.setValue(0)
        self.spin_n_species = QSpinBox(matrix_page)
        self.spin_n_species.setRange(0, 999)
        self.spin_n_species.setValue(0)
        for spin in (self.spin_n_components, self.spin_n_species):
            spin.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
            spin.setMinimumWidth(spin.fontMetrics().horizontalAdvance("0000") + spin.sizeHint().width())
        dims_grid.addWidget(QLabel("Number of Components"), 0, 0)
        dims_grid.addWidget(self.spin_n_components, 0, 1)
        lbl_n_species = QLabel("Number of additional species", matrix_page)
        lbl_n_species.setToolTip("Species formed from the components (complexes), besides the free components: "
                                 "the matrix has Components + additional species rows.")
        self.spin_n_species.setToolTip(lbl_n_species.toolTip())
        dims_grid.addWidget(lbl_n_species, 1, 0)
        dims_grid.addWidget(self.spin_n_species, 1, 1)
        matrix_layout.addLayout(dims_grid)

        self.lbl_species_selection = QLabel(self.SPECIES_SELECTION_LABELS["spectroscopy"], matrix_page)
        self.lbl_species_selection.setWordWrap(True)
        species_row = QHBoxLayout()
        species_row.addWidget(self.lbl_species_selection, 1)
        matrix_layout.addLayout(species_row)

        # Height follows the rows (whole rows, header and scroll bars included); columns
        # share the width. The minimum lives in the scrollable input column, not the window.
        self.model_table = MatrixTable(matrix_page)
        self.model_table.setColumnCount(0)
        self.model_table.setRowCount(0)
        self.model_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.model_table.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        self.model_table.setAlternatingRowColors(True)
        self.btn_expand_matrix = self.model_table.expand_button("Edit stoichiometric matrix",
                                                                self.lbl_species_selection)
        species_row.addWidget(self.btn_expand_matrix, 0, Qt.AlignmentFlag.AlignBottom)
        matrix_layout.addWidget(self.model_table, 1)
        self.model_definition_stack.addWidget(matrix_page)

        if self._enable_equation_editor:
            equations_page = QWidget(self.model_definition_stack)
            equations_layout = QVBoxLayout(equations_page)
            equations_layout.setContentsMargins(0, 0, 0, 0)
            equations_hint = QLabel(
                "Define the model with equations. "
                "The matrix is updated when the model is validated.",
                equations_page,
            )
            equations_hint.setWordWrap(True)
            hint_row = QHBoxLayout()
            hint_row.addWidget(equations_hint, 1)
            equations_layout.addLayout(hint_row)
            self.equation_editor = EquationEditorWidget(equations_page)
            self.btn_expand_equations = expand_tool_button(
                equations_page, "Edit the equations in a larger window", "Expand equation editor",
                self._open_equations_dialog)
            hint_row.addWidget(self.btn_expand_equations, 0, Qt.AlignmentFlag.AlignBottom)
            equations_layout.addWidget(self.equation_editor, 1)
            self.component_assignment = ComponentAssignmentWidget(equations_page)
            self.component_assignment.confirmed.connect(self._on_component_assignment_applied)
            self.component_assignment.hide()
            equations_layout.addWidget(self.component_assignment)
            self.model_definition_stack.addWidget(equations_page)

        self._sync_model_mode_ui()

        # --- Optimization tab ---
        opt_tab = QWidget(self.tabs)
        self.tabs.addTab(opt_tab, "Optimization")
        opt_layout = QVBoxLayout(opt_tab)

        opt_form = QFormLayout()
        # Concentration solver: an implementation detail, kept under "Advanced options".
        self.combo_algorithm = QComboBox(opt_tab)
        self.combo_algorithm.addItems(["Newton-Raphson", "Levenberg-Marquardt"])
        self.combo_algorithm.setToolTip(
            "Solver of the mass balances. Newton-Raphson (default) and Levenberg-Marquardt share the same "
            "core and give the same concentrations; the choice is kept for historical projects.")

        self.combo_model_settings = QComboBox(opt_tab)
        self.combo_model_settings.addItems(["Free", "Step by step", "Non-cooperative"])
        self.combo_model_settings.currentIndexChanged.connect(self._on_model_settings_changed)
        opt_form.addRow("Model settings", self.combo_model_settings)

        self.combo_optimizer = QComboBox(opt_tab)
        self.combo_optimizer.addItems(list(OPTIMIZERS))
        for name, tip in OPTIMIZER_TOOLTIPS.items():
            ix = self.combo_optimizer.findText(name)
            if ix >= 0:
                self.combo_optimizer.setItemData(ix, tip, Qt.ItemDataRole.ToolTipRole)
        opt_form.addRow("Optimizer", self.combo_optimizer)

        self.combo_strategy = QComboBox(opt_tab)
        for label, value in STRATEGY_ITEMS:
            self.combo_strategy.addItem(label, value)
        self.combo_strategy.setToolTip(
            "How starts are explored around the chosen optimizer. No strategy changes the model, "
            "fixed constants, bounds or estimator; every decision is written to the log and the report.")
        self.combo_strategy.currentIndexChanged.connect(self._sync_strategy_ui)
        opt_form.addRow("Optimization strategy", self.combo_strategy)

        self.strategy_advanced = QGroupBox("Strategy settings", opt_tab)
        adv = QFormLayout(self.strategy_advanced)
        self.combo_start_kind = QComboBox(self.strategy_advanced)
        self.combo_start_kind.addItem("Guided + perturbations (validated)", "guided")
        self.combo_start_kind.addItem("Sobol over the bounds", "sobol")
        self.combo_start_kind.setToolTip(
            "Guided: the equilibrium-scale suggestion and perturbations of +-1 log unit around it "
            "(the validated configuration). Sobol: quasi-random starts over the bounds (random when a "
            "bound is infinite). The user's start is always refined as well.")
        adv.addRow("Starts", self.combo_start_kind)
        self.spin_strategy_starts = QSpinBox(self.strategy_advanced)
        self.spin_strategy_starts.setRange(2, 500)
        self.spin_strategy_starts.setValue(5)
        self.spin_strategy_starts.setToolTip("Number of starts besides the user's start (default 5).")
        adv.addRow("Number of starts", self.spin_strategy_starts)
        self.edit_profile_step = QLineEdit("0.5", self.strategy_advanced)
        self.edit_profile_step.setToolTip("Grid step in log units; every sampled local minimum is refined.")
        adv.addRow("Profile step (log units)", self.edit_profile_step)
        self.spin_strategy_seed = QSpinBox(self.strategy_advanced)
        self.spin_strategy_seed.setRange(0, 2_147_483_647)
        self.spin_strategy_seed.setToolTip("Seed of the strategy's starts (recorded in the report).")
        adv.addRow("Seed", self.spin_strategy_seed)
        self.lbl_strategy_note = QLabel("", self.strategy_advanced)
        self.lbl_strategy_note.setWordWrap(True)
        adv.addRow(self.lbl_strategy_note)
        opt_form.addRow(self.strategy_advanced)

        self.chk_multistart = QCheckBox("Multi-start", opt_tab)
        self.edit_multistart = QLineEdit(opt_tab)
        self.edit_multistart.setPlaceholderText("runs (10), seed range (1-10), seeds (3, 7, 11) or seed 7")
        self.edit_multistart.setEnabled(False)
        self.chk_multistart.toggled.connect(self.edit_multistart.setEnabled)
        multi_widget = QWidget(opt_tab)
        multi_layout = QHBoxLayout(multi_widget)
        multi_layout.setContentsMargins(0, 0, 0, 0)
        multi_layout.addWidget(self.chk_multistart)
        multi_layout.addWidget(self.edit_multistart, 1)
        opt_form.addRow(multi_widget)
        self._multi_widget = multi_widget
        self._opt_form = opt_form
        opt_layout.addLayout(opt_form)

        self.btn_advanced = QToolButton(opt_tab)
        self.btn_advanced.setText("Advanced options")
        self.btn_advanced.setCheckable(True)
        self.btn_advanced.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn_advanced.setArrowType(Qt.ArrowType.RightArrow)
        self.btn_advanced.setAutoRaise(True)
        self.btn_advanced.toggled.connect(self._set_advanced_visible)
        opt_layout.addWidget(self.btn_advanced)
        self.advanced_group = QGroupBox(opt_tab)
        adv_form = QFormLayout(self.advanced_group)
        adv_form.addRow("Concentration solver", self.combo_algorithm)
        opt_layout.addWidget(self.advanced_group)
        self.advanced_group.setVisible(False)
        self._sync_strategy_ui()

        params_header = QHBoxLayout()
        params_label = QLabel("Parameters (Initial Estimates)")
        params_label.setWordWrap(True)
        params_header.addWidget(params_label, 1)
        self.btn_suggest = QPushButton("Suggest initial values", opt_tab)
        self.btn_suggest.setToolTip(
            "Compute a guided starting point from the model and the total concentrations (no fit is run). "
            "The values are shown for review before they replace the table; fixed constants and bounds "
            "are respected.")
        self.btn_suggest.clicked.connect(self.suggest_requested.emit)
        self.btn_suggest.setVisible(False)
        params_header.addWidget(self.btn_suggest, 0)
        opt_layout.addLayout(params_header)

        self.params_table = ParameterTable(opt_tab)
        params_header.addWidget(self.params_table.expand_button("binding"))
        self.params_table.setColumnCount(5)
        self.params_table.setHorizontalHeaderLabels(["Parameter", "Value", "Min", "Max", "Fixed"])
        self.params_table.configure_columns()
        self.params_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.params_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.params_table.setAlternatingRowColors(True)
        self.params_table.itemChanged.connect(self._on_params_item_changed)
        opt_layout.addWidget(self.params_table, 1)

        # --- Plots tab ---
        plots_tab = QWidget(self.tabs)
        self.tabs.addTab(plots_tab, "Plots")
        plots_layout = QVBoxLayout(plots_tab)

        roles_group = QGroupBox("Roles", plots_tab)
        self.roles_group = roles_group
        roles_form = QFormLayout(roles_group)
        self.combo_receptor = QComboBox(roles_group)
        self.combo_guest = QComboBox(roles_group)
        roles_form.addRow("Receptor or Ligand", self.combo_receptor)
        roles_form.addRow("Guest, Metal or Titrant", self.combo_guest)
        plots_layout.addWidget(roles_group)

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
        self.btn_export_png = QPushButton("Export PNG", plots_tab)
        self.btn_export_png.setEnabled(False)
        self.btn_export_png.setToolTip("TODO: Port Plotly export to Qt.")
        self.btn_export_csv = QPushButton("Export CSV", plots_tab)
        self.btn_export_csv.setEnabled(False)
        self.btn_export_csv.setToolTip("TODO: Port Plotly export to Qt.")
        export_row.addWidget(self.btn_export_png)
        export_row.addWidget(self.btn_export_csv)
        export_row.addStretch(1)
        plots_layout.addLayout(export_row)
        plots_layout.addStretch(1)

        # --- Errors tab ---
        errors_tab = QWidget(self.tabs)
        self.tabs.addTab(errors_tab, "Errors")
        self._build_errors_tab(errors_tab)

        self._reset_roles_ui()

    def _build_errors_tab(self, parent: QWidget) -> None:
        layout = QVBoxLayout(parent)
        self.errors_panel = ErrorAnalysisWidget(self._compute_errors_payload, parent)
        layout.addWidget(self.errors_panel)

    # ---- Roles (Plots tab) ----
    def _reset_roles_ui(self) -> None:
        self.combo_receptor.blockSignals(True)
        self.combo_guest.blockSignals(True)
        self.combo_receptor.clear()
        self.combo_guest.clear()
        self.combo_receptor.addItem("Auto", "")
        self.combo_guest.addItem("Auto", "")
        self.combo_guest.addItem("None (self-association)", _GUEST_NONE_SENTINEL)
        self.combo_receptor.blockSignals(False)
        self.combo_guest.blockSignals(False)

    # ---- Errors tab ----
    def set_errors_context(self, context: dict[str, Any] | None, *, auto_compute: bool = False) -> None:
        self._errors_context = context
        if self.errors_panel is not None:
            unsupported = bool(context and context.get("technique") == "nmr" and context.get("weights_mode") != "unit")
            self.errors_panel.set_errors_context(context, auto_compute=auto_compute and not unsupported)
            if unsupported:
                self.errors_panel.text_error_summary.setPlainText(
                    "IRLS or unknown-weight NMR Errors are unavailable: this calculation "
                    "does not reproduce the fitted weighting procedure."
                )
                self.errors_panel.lbl_error_status.setText("Errors unavailable for these weights.")
                self.errors_panel.btn_error_compute.setEnabled(False)

    def _on_error_method_changed(self) -> None:
        method = str(self.combo_error_method.currentData() or "")
        is_bootstrap = method.startswith("bootstrap")
        is_onestep = method == "bootstrap_onestep"
        is_full_refit = method == "bootstrap_full_refit_audit"
        self.spin_error_b.setEnabled(is_bootstrap)
        self.combo_error_wild.setEnabled(is_bootstrap)
        self.spin_error_lambda.setEnabled(is_onestep)
        self.lbl_error_max_iter.setVisible(is_full_refit)
        self.spin_error_max_iter.setVisible(is_full_refit)
        self.lbl_error_tol.setVisible(is_full_refit)
        self.spin_error_tol.setVisible(is_full_refit)
        self.lbl_error_fail_policy.setVisible(is_full_refit)
        self.combo_error_fail_policy.setVisible(is_full_refit)
        self.spin_error_max_iter.setEnabled(is_full_refit)
        self.spin_error_tol.setEnabled(is_full_refit)
        self.combo_error_fail_policy.setEnabled(is_full_refit)
        self.lbl_error_audit_warning.setVisible(is_full_refit)

        # Default B depending on method (keep user's value if it differs).
        if is_full_refit and self.spin_error_b.value() in (300, 500):
            self.spin_error_b.setValue(50)
        if is_onestep and self.spin_error_b.value() in (50, 500):
            self.spin_error_b.setValue(300)
        if (not is_onestep) and (not is_full_refit) and self.spin_error_b.value() in (50, 300):
            self.spin_error_b.setValue(500)

    def _apply_errors_ci_visibility(self) -> None:
        show = bool(self.chk_error_ci_16_84.isChecked())
        self.table_error_results.setColumnHidden(5, not show)
        self.table_error_results.setColumnHidden(6, not show)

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

    def _build_solver(
        self,
        algorithm: str,
        C_T,
        modelo,
        nas,
        model_settings: str,
        *,
        solver_param_transform=None,
        solver_model_settings: str | None = None,
    ):
        from hmfit_core.solvers import NewtonRaphson, LevenbergMarquardt
        from hmfit_core.utils.solver_param_transform import (
            SolverParamTransformWrapper,
            coerce_param_transform,
        )

        algo = str(algorithm or "Newton-Raphson")
        effective_model_settings = str(solver_model_settings or model_settings or "Free")
        if algo == "Newton-Raphson":
            solver = NewtonRaphson(C_T, modelo, nas, effective_model_settings)
        elif algo == "Levenberg-Marquardt":
            solver = LevenbergMarquardt(C_T, modelo, nas, effective_model_settings)
        else:
            raise ValueError(f"Unknown algorithm: {algo}")

        expected_rows = None
        try:
            model_arr = np.asarray(modelo, dtype=float)
            if model_arr.ndim == 2:
                expected_rows = max(abs(int(model_arr.shape[1] - model_arr.shape[0])), 0)
        except Exception:
            expected_rows = None
        transform = coerce_param_transform(solver_param_transform, expected_rows=expected_rows)
        if transform is None:
            return solver
        return SolverParamTransformWrapper(solver=solver, transform=transform)

    def _collect_errors_options(self) -> dict[str, Any]:
        method = str(self.combo_error_method.currentData() or "analytic")
        seed = self._parse_error_seed()
        wild = str(self.combo_error_wild.currentData() or "rademacher")
        lam = float(self.spin_error_lambda.value())
        B = int(self.spin_error_b.value())
        include_16_84 = bool(self.chk_error_ci_16_84.isChecked())
        max_iter = int(self.spin_error_max_iter.value())
        tol = float(self.spin_error_tol.value())
        fail_policy = str(self.combo_error_fail_policy.currentData() or "skip")
        return {
            "method": method,
            "seed": seed,
            "wild": wild,
            "lam": lam,
            "B": B,
            "include_16_84": include_16_84,
            "max_iter": max_iter,
            "tol": tol,
            "fail_policy": fail_policy,
        }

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
        self._start_errors_worker(payload)

    def _start_errors_worker(self, payload: dict[str, Any]) -> None:
        self._errors_last_output = None
        self.btn_error_export.setEnabled(False)
        self._set_errors_busy(True, payload.get("options") or {})
        self._errors_worker = ErrorsWorker(self._compute_errors_payload, payload=payload, parent=self)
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
        ctx = payload.get("ctx") or {}
        options = payload.get("options") or {}
        return self._compute_errors_from_context(
            ctx,
            options=options,
            progress_cb=progress_cb,
            cancel_cb=cancel_cb,
        )

    def _set_errors_busy(self, running: bool, options: dict[str, Any]) -> None:
        controls = [
            self.combo_error_method,
            self.spin_error_b,
            self.edit_error_seed,
            self.combo_error_wild,
            self.spin_error_lambda,
            self.spin_error_max_iter,
            self.spin_error_tol,
            self.combo_error_fail_policy,
            self.chk_error_ci_16_84,
            self.chk_error_show_corr,
        ]
        for widget in controls:
            widget.setEnabled(not running)
        self.btn_error_compute.setEnabled(not running)
        self.btn_error_cancel.setEnabled(running)
        self.progress_error.setVisible(running)
        self.lbl_error_status.setVisible(running)
        if running:
            self._configure_errors_progress(options)
            self.lbl_error_status.setText("Computing errors...")
        else:
            self.lbl_error_status.setText("")
            self.progress_error.setVisible(False)

    def _configure_errors_progress(self, options: dict[str, Any]) -> None:
        method = str(options.get("method") or "")
        if method == "bootstrap_full_refit_audit":
            total = int(options.get("B") or 0)
            total = max(total, 1)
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
        self.text_error_summary.setPlainText("Cancelled by user.")
        self.lbl_error_status.setText("Cancelled.")

    def _on_error_worker_finished(self) -> None:
        self._set_errors_busy(False, {})

    def _on_error_thread_finished(self) -> None:
        self._errors_worker = None

    def _compute_errors_from_context(
        self,
        ctx: dict[str, Any],
        *,
        options: dict[str, Any] | None = None,
        progress_cb=None,
        cancel_cb=None,
    ) -> dict[str, Any]:
        from hmfit_core.utils.errors import (
            bootstrap_full_refit,
            bootstrap_linearized_wild,
            bootstrap_one_step_nmr,
            bootstrap_one_step_spectro,
            compute_errors_nmr_varpro,
            compute_errors_spectro_varpro,
            make_wild_data_star_fn,
            percent_error_log10K,
            t_quantile,
        )

        opts = dict(options or {})
        method = str(opts.get("method") or "analytic")
        seed = opts.get("seed")
        wild = str(opts.get("wild") or "rademacher")
        lam = float(opts.get("lam", 1e-3) or 1e-3)
        B = int(opts.get("B", 500) or 500)
        include_16_84 = bool(opts.get("include_16_84", False))
        # None: each refit optimizer's validated defaults (custom limits only on request)
        max_iter = None if opts.get("max_iter") is None else int(opts["max_iter"])
        tol = None if opts.get("tol") is None else float(opts["tol"])
        fail_policy = str(opts.get("fail_policy") or "skip")
        wild_block = str(opts.get("wild_block") or "row")
        strategy = str(opts.get("bootstrap_strategy") or "standard")
        execution = {"policy": str(opts.get("execution_policy") or "auto"), "workers": opts.get("workers")}
        confirm_cb = opts.get("confirm_cb")

        technique = str(ctx.get("technique") or "")
        if technique == "nmr" and ctx.get("weights_mode") != "unit":
            raise ValueError(
                "IRLS or unknown-weight NMR Errors are unavailable: this calculation "
                "does not reproduce the fitted weighting procedure."
            )
        k_hat_raw = ctx.get("k_hat")
        k_hat = np.asarray(k_hat_raw if k_hat_raw is not None else [], dtype=float).ravel()
        if k_hat.size == 0:
            raise ValueError("Missing fitted parameters.")

        C_T_raw = ctx.get("C_T")
        C_T = np.asarray(C_T_raw if C_T_raw is not None else [], dtype=float)
        if C_T.size == 0:
            raise ValueError("Missing concentration matrix (C_T).")

        modelo_raw = ctx.get("modelo_solver")
        modelo = np.asarray(modelo_raw if modelo_raw is not None else [], dtype=float)
        nas_raw = ctx.get("non_abs_species")
        nas = list(nas_raw) if nas_raw is not None else []
        group_map_raw = ctx.get("abs_group_map")
        group_map = None
        if group_map_raw is not None:
            group_map_arr = np.asarray(group_map_raw, dtype=float)
            if group_map_arr.size > 0:
                group_map = group_map_arr
        algorithm = str(ctx.get("algorithm") or "Newton-Raphson")
        model_settings = str(ctx.get("model_settings") or "Free")
        solver_model_settings = str(ctx.get("solver_model_settings") or model_settings)
        solver_param_transform = ctx.get("solver_param_transform")
        param_names_raw = ctx.get("param_names")
        param_names = (
            list(param_names_raw)
            if param_names_raw is not None
            else [f"K{i+1}" for i in range(k_hat.size)]
        )
        fixed_mask_raw = ctx.get("fixed_mask")
        fixed_mask = np.zeros(k_hat.size, dtype=bool)
        if fixed_mask_raw is not None:
            fm = np.asarray(fixed_mask_raw, dtype=bool).ravel()
            # An empty / mismatched mask means "nothing fixed" (it used to make every
            # parameter look fixed and silently return SE = 0).
            if fm.size == k_hat.size:
                fixed_mask = fm
        stoich_raw = ctx.get("stoichiometry_map")
        stoichiometry = None
        if stoich_raw is not None:
            try:
                stoichiometry = np.asarray(stoich_raw, dtype=float)
                if stoichiometry.size == 0:
                    stoichiometry = None
            except Exception:
                stoichiometry = None

        res = self._build_solver(
            algorithm,
            C_T,
            modelo,
            nas,
            model_settings,
            solver_param_transform=solver_param_transform,
            solver_model_settings=solver_model_settings,
        )

        base_metrics = None
        samples = None
        ci_16 = None
        ci_84 = None
        corr = None
        n_success = None
        n_fail = None
        boot_summary = None
        n_fallback = None
        fallback_methods = None
        efa_ctx = ctx.get("efa_context") if technique == "spectro" else None
        efa_rank_low = False

        if technique == "spectro":
            Y_raw = ctx.get("Y")
            Y = np.asarray(Y_raw if Y_raw is not None else [], dtype=float)
            if Y.size == 0:
                raise ValueError("Missing spectra matrix (Y).")
            weights_raw = ctx.get("weights")
            weights = None
            if weights_raw is not None:
                weights_arr = np.asarray(weights_raw, dtype=float)
                if weights_arr.size > 0:
                    weights = weights_arr
            base_metrics = compute_errors_spectro_varpro(
                k_hat,
                res,
                Y,
                modelo,
                nas,
                rcond=1e-10,
                use_projector=True,
                param_names=param_names,
                weights=weights,
                group_map=group_map,
                param_transform=solver_param_transform,
                fixed_mask=fixed_mask,
                experimental=efa_ctx,
            )
            efa_rank_low = bool(base_metrics["rank_insufficient"])
            if efa_rank_low and method == "bootstrap_full_refit_audit":
                raise ValueError(
                    "This bootstrap is not available: EFA keeps fewer singular values than independently absorbing "
                    "species, and the chemical signal that was removed would be resampled as if it were noise. "
                    "Keep more singular values, or switch EFA off, and run the fit again.")
            if efa_ctx is not None:
                base_metrics["RMS"] = base_metrics["RMS_noise"]      # experimental spectra, as in Results

            if method == "bootstrap_linear":
                free_idx = np.where(~fixed_mask)[0]
                if free_idx.size == 0:
                    samples = np.tile(k_hat, (B, 1))
                else:
                    boot = bootstrap_linearized_wild(
                        k_hat[free_idx],
                        np.asarray(base_metrics["J"], dtype=float)[free_idx, :],
                        base_metrics["r_noise"],
                        B,
                        seed=seed,
                        wild=wild,
                        rcond=1e-10,
                        ridge=0.0,
                        groups=(
                            np.repeat(np.arange(Y.shape[1]), Y.shape[0])
                            if wild_block == "row"
                            else None
                        ),
                        n_linear=int(base_metrics.get("n_linear", 0) or 0),
                        J_noise=np.asarray(base_metrics["J_noise"], dtype=float)[free_idx, :],
                    )
                    samples = np.tile(k_hat, (B, 1))
                    samples[:, free_idx] = boot["samples"]
                    if efa_rank_low:
                        samples[:, free_idx] = np.nan
            elif method == "bootstrap_onestep":
                boot = bootstrap_one_step_spectro(
                    k_hat,
                    res,
                    Y,
                    modelo,
                    nas,
                    B,
                    seed=seed,
                    wild=wild,
                    lam=lam,
                    rcond=1e-10,
                    use_projector=True,
                    weights=weights,
                    group_map=group_map,
                    param_transform=solver_param_transform,
                    wild_block=wild_block,
                    fixed_mask=fixed_mask,
                    experimental=efa_ctx,
                )
                samples = boot["samples"]
            elif method == "bootstrap_full_refit_audit":
                y_fit_hat_raw = ctx.get("y_fit_hat")
                y_fit_hat = np.asarray(y_fit_hat_raw if y_fit_hat_raw is not None else [], dtype=float)
                if y_fit_hat.size == 0:
                    raise ValueError("Missing fitted spectra (y_fit) for full refit.")
                if y_fit_hat.shape != Y.shape:
                    raise ValueError(
                        f"y_fit shape {y_fit_hat.shape} does not match Y {Y.shape}."
                    )
                # Y is (n_lambda x n_points): titration points live on axis 1.
                fitted0, observed0 = y_fit_hat, Y
                if efa_ctx is not None:   # new experimental spectra; the refit repeats SVD and baseline
                    from hmfit_core.utils.svd_reconstruction import simulated_origin

                    fitted0, observed0 = simulated_origin(efa_ctx, y_fit_hat)
                make_data_star_fn = make_wild_data_star_fn(
                    fitted0,
                    observed0,
                    point_axis=1,
                    block=wild_block,
                    n_params_total=int(np.count_nonzero(~fixed_mask))
                    + int(base_metrics.get("n_linear", 0) or 0),
                    kind_default=wild,
                )

                if ctx.get("refit_core") == "spectroscopy":
                    # same refit as the tab's, as a picklable object (worker processes)
                    from hmfit_core.processors.spectroscopy_refit import SpectroscopyRefit

                    refit_fn = SpectroscopyRefit(ctx)
                else:
                    refit_fn = ctx.get("refit_from_data")
                if not callable(refit_fn):
                    raise ValueError("Missing refit function for full refit.")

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
                    strategy=strategy,
                    strategy_options=_spectro_robust_options(ctx, k_hat, fixed_mask) if strategy == "robust" else None,
                    execution=execution,
                    confirm_cb=confirm_cb,
                )
                samples = boot_summary["samples"]
                n_success = boot_summary["n_success"]
                n_fail = boot_summary["n_fail"]
                corr = boot_summary["corr"]
                n_fallback = boot_summary.get("n_fallback")
                fallback_methods = boot_summary.get("fallback_methods")
        elif technique == "nmr":
            dq_raw = ctx.get("dq")
            dq_fit_raw = ctx.get("dq_fit")
            dq = np.asarray(dq_raw if dq_raw is not None else [], dtype=float)
            dq_fit = np.asarray(dq_fit_raw if dq_fit_raw is not None else [], dtype=float)
            if dq.size == 0:
                raise ValueError("Missing NMR data matrix (dq).")
            if dq_fit.size == 0:
                raise ValueError("Missing NMR fit matrix (dq_fit).")

            column_names_raw = ctx.get("column_names")
            signal_names_raw = ctx.get("signal_names")
            column_names = list(column_names_raw) if column_names_raw is not None else []
            signal_names = list(signal_names_raw) if signal_names_raw is not None else []
            if not signal_names:
                raise ValueError("Missing signal names for NMR errors.")

            if stoichiometry is None or stoichiometry.ndim != 2:
                raise ValueError("This NMR result has no explicit per-signal stoichiometry map; "
                                 "reassign the signals and run the fit again to compute errors.")
            D_cols = ctx.get("D_cols")
            if D_cols is None:
                # unused with an explicit map (denominator C @ S_j); marks the finite points
                finite_rows = np.isfinite(np.asarray(C_T, dtype=float)).all(axis=1)
                D_cols = np.where(finite_rows[:, None], 1.0, np.nan) * np.ones((1, dq.shape[1]))

            mask = ctx.get("mask")
            if mask is None:
                # The linear solver applies its own per-signal denominator test.
                # With a stoichiometry map that denominator is C @ S_j, not the
                # guessed parent column D_cols; zero parent can still be valid.
                mask = np.isfinite(dq) & np.isfinite(D_cols)

            base_metrics = compute_errors_nmr_varpro(
                k_hat,
                res,
                dq,
                D_cols,
                modelo,
                nas,
                stoichiometry=stoichiometry,
                mask=mask,
                fixed_mask=fixed_mask,
                rcond=1e-10,
                rcond_cov=1e-10,
                ridge=1e-8,
                ridge_cov=0.0,
                use_projector=True,
                param_names=param_names,
            )

            if method == "bootstrap_linear":
                free_idx = np.where(~fixed_mask)[0]
                if free_idx.size == 0:
                    samples = np.tile(k_hat, (B, 1))
                else:
                    boot = bootstrap_linearized_wild(
                        k_hat[free_idx],
                        np.asarray(base_metrics["J"], dtype=float)[free_idx, :],
                        base_metrics["r"],
                        B,
                        seed=seed,
                        wild=wild,
                        rcond=1e-10,
                        ridge=0.0,
                        groups=(base_metrics.get("row_index") if wild_block == "row" else None),
                        n_linear=int(base_metrics.get("n_linear", 0) or 0),
                    )
                    samples = np.tile(k_hat, (B, 1))
                    samples[:, free_idx] = boot["samples"]
            elif method == "bootstrap_onestep":
                boot = bootstrap_one_step_nmr(
                    k_hat,
                    res,
                    dq,
                    dq_fit,
                    D_cols,
                    modelo,
                    nas,
                    B,
                    stoichiometry=stoichiometry,
                    seed=seed,
                    wild=wild,
                    lam=lam,
                    rcond=1e-10,
                    use_projector=True,
                    mask=mask,
                    fixed_mask=fixed_mask,
                    rcond_cov=1e-10,
                    ridge=1e-8,
                    ridge_cov=0.0,
                    wild_block=wild_block,
                )
                samples = boot["samples"]
            elif method == "bootstrap_full_refit_audit":
                dq_fit = np.asarray(dq_fit, dtype=float)
                if dq_fit.shape != dq.shape:
                    raise ValueError(
                        f"dq_fit shape {dq_fit.shape} does not match dq {dq.shape}."
                    )

                mask_full = np.asarray(mask, dtype=bool)
                mask_full &= np.isfinite(dq_fit)
                make_data_star_fn = make_wild_data_star_fn(
                    dq_fit,
                    dq,
                    point_axis=0,
                    block=wild_block,
                    n_params_total=int(np.count_nonzero(~fixed_mask))
                    + int(base_metrics.get("n_linear", 0) or 0),
                    mask=mask_full,
                    kind_default=wild,
                )

                if ctx.get("refit_core") == "nmr":
                    from hmfit_core.processors.nmr_refit import NMRRefit

                    refit_fn = NMRRefit(ctx)
                else:
                    refit_fn = ctx.get("refit_from_data")
                if not callable(refit_fn):
                    raise ValueError("Missing refit function for full refit.")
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
                    strategy=strategy,
                    # same robust starts as Spectroscopy: bounds, fixed constants, guided start
                    strategy_options=_spectro_robust_options(ctx, k_hat, fixed_mask) if strategy == "robust" else None,
                    execution=execution,
                    confirm_cb=confirm_cb,
                )
                samples = boot_summary["samples"]
                n_success = boot_summary["n_success"]
                n_fail = boot_summary["n_fail"]
                corr = boot_summary["corr"]
        else:
            raise ValueError("Unknown technique for errors.")

        if base_metrics is None:
            raise ValueError("Base metrics unavailable.")

        if method == "analytic":
            se_raw = base_metrics.get("SE_log10K")
            perc_raw = base_metrics.get("percK")
            se_log10 = np.asarray(se_raw if se_raw is not None else [], dtype=float).ravel()
            perc_err = np.asarray(perc_raw if perc_raw is not None else [], dtype=float).ravel()
            # Student-t quantiles with the residual dof (z=1.96 is too narrow for
            # small titrations).
            dof_ci = base_metrics.get("dof")
            z95 = t_quantile(dof_ci, 0.975)
            z68 = t_quantile(dof_ci, 0.8413447460685429)
            median = k_hat.copy()
            ci_2p5 = k_hat - z95 * se_log10
            ci_97p5 = k_hat + z95 * se_log10
            if include_16_84:
                ci_16 = k_hat - z68 * se_log10
                ci_84 = k_hat + z68 * se_log10

            corr = self._corr_from_cov(base_metrics, k_hat.size)
        elif method == "bootstrap_full_refit_audit":
            if samples is None or samples.size == 0:
                detail = ""
                if boot_summary is not None:
                    n_fail = boot_summary.get("n_fail")
                    fail_info = boot_summary.get("fail_info") or []
                    if n_fail is not None:
                        detail = f" All {int(n_fail)} replicates failed."
                    if fail_info:
                        last_info = fail_info[-1]
                        last_err = (
                            last_info.get("error")
                            if isinstance(last_info, dict)
                            else str(last_info)
                        )
                        if last_err:
                            detail = f"{detail} Last error: {last_err}"
                raise ValueError(f"Bootstrap samples are empty.{detail}")
            if boot_summary is not None and boot_summary.get("median") is not None:
                median = np.asarray(boot_summary["median"], dtype=float)
                ci_2p5 = np.asarray(boot_summary["p2_5"], dtype=float)
                ci_97p5 = np.asarray(boot_summary["p97_5"], dtype=float)
                if include_16_84:
                    ci_16 = (
                        np.asarray(boot_summary["p16"], dtype=float)
                        if boot_summary.get("p16") is not None
                        else np.percentile(samples, 16.0, axis=0)
                    )
                    ci_84 = (
                        np.asarray(boot_summary["p84"], dtype=float)
                        if boot_summary.get("p84") is not None
                        else np.percentile(samples, 84.0, axis=0)
                    )
            else:
                median = np.median(samples, axis=0)
                ci_2p5 = np.percentile(samples, 2.5, axis=0)
                ci_97p5 = np.percentile(samples, 97.5, axis=0)
                if include_16_84:
                    ci_16 = np.percentile(samples, 16.0, axis=0)
                    ci_84 = np.percentile(samples, 84.0, axis=0)
            ddof = 1 if samples.shape[0] > 1 else 0
            se_log10 = np.std(samples, axis=0, ddof=ddof)
            perc_err, _, _ = percent_error_log10K(median, se_log10)
        else:
            if samples is None or samples.size == 0:
                detail = ""
                if boot_summary is not None:
                    n_fail = boot_summary.get("n_fail")
                    fail_info = boot_summary.get("fail_info") or []
                    if n_fail is not None:
                        detail = f" All {int(n_fail)} replicates failed."
                    if fail_info:
                        last_info = fail_info[-1]
                        last_err = (
                            last_info.get("error")
                            if isinstance(last_info, dict)
                            else str(last_info)
                        )
                        if last_err:
                            detail = f"{detail} Last error: {last_err}"
                raise ValueError(f"Bootstrap samples are empty.{detail}")
            median = np.median(samples, axis=0)
            ci_2p5 = np.percentile(samples, 2.5, axis=0)
            ci_97p5 = np.percentile(samples, 97.5, axis=0)
            if include_16_84:
                ci_16 = np.percentile(samples, 16.0, axis=0)
                ci_84 = np.percentile(samples, 84.0, axis=0)
            ddof = 1 if samples.shape[0] > 1 else 0
            se_log10 = np.std(samples, axis=0, ddof=ddof)
            perc_err, _, _ = percent_error_log10K(median, se_log10)
            corr = self._corr_from_samples(samples)

        summary = self._build_errors_summary(
            method=method,
            B=B,
            seed=seed,
            wild=wild,
            lam=lam,
            metrics=base_metrics,
            max_iter=max_iter,
            tol=tol,
            fail_policy=fail_policy,
            n_success=n_success,
            n_fail=n_fail,
            n_fallback=n_fallback,
            fallback_methods=fallback_methods,
        )
        extra_lines = []
        resampling = {}
        if base_metrics.get("n_linear") is not None:
            extra_lines.append(
                f"n_obs={int(base_metrics.get('nobs') or 0)}, linear params (VarPro)={int(base_metrics.get('n_linear') or 0)}"
            )
        if method != "analytic":
            from hmfit_core.utils.errors import describe_resampling

            if technique == "spectro":
                n_points = int(np.asarray(ctx.get("Y")).shape[1]) if np.asarray(ctx.get("Y")).ndim == 2 else 0
                groups = np.repeat(np.arange(n_points), np.asarray(ctx.get("Y")).shape[0])
            else:
                _dq = np.asarray(ctx.get("dq"), dtype=float)
                n_points = int(np.count_nonzero(np.any(np.isfinite(_dq), axis=1))) if _dq.ndim == 2 else 0
                groups = base_metrics.get("row_index")
            _free = np.where(~fixed_mask)[0]
            _J = base_metrics.get("J_noise") if efa_ctx is not None else base_metrics.get("J")
            resampling = describe_resampling(
                block=wild_block, n_units=n_points if wild_block == "row" else int(base_metrics.get("nobs") or 0),
                J=None if _J is None or not _free.size else np.asarray(_J, dtype=float)[_free, :], groups=groups,
                n_params_free=int(_free.size))
            extra_lines.append(resampling["text"])
            extra_lines.extend(f"NOTE: {_note}" for _note in resampling["notes"])
        # correlated residuals: the same check as in Diagnostics, next to the numbers it affects
        from hmfit_core.utils.residual_diagnostics import titration_residual_checks

        _checks = titration_residual_checks("spectroscopy" if technique == "spectro" else "nmr", {
            "Y": ctx.get("Y"), "Y_experimental": None if efa_ctx is None else np.asarray(efa_ctx["Y_exp"]).tolist(),
            "yfit": ctx.get("y_fit_hat"), "Chemical_Shifts": ctx.get("dq"),
            "Calculated_Chemical_Shifts": ctx.get("dq_fit")})
        if _checks.get("serial_note"):
            extra_lines.append(f"WARNING: {_checks['serial_note']}")
        if _checks.get("channel_note") and (method == "analytic" or wild_block != "row"):
            extra_lines.append(f"WARNING: {_checks['channel_note']}")
        if efa_ctx is not None:
            from hmfit_core.utils.svd_reconstruction import BOOTSTRAP_NOTE

            extra_lines.append("EFA: RMS, s2 and dof refer to the experimental spectra, not to the reconstructed ones")
            if method in ("bootstrap_onestep", "bootstrap_full_refit_audit"):
                extra_lines.append(BOOTSTRAP_NOTE.format(rank=efa_ctx["rank"], last=(
                    "takes one step" if method == "bootstrap_onestep" else "refits the constants")))
        if method == "analytic":
            extra_lines.append(f"CI from Student-t (dof={base_metrics.get('dof')})")
        for _note in base_metrics.get("notes") or []:
            extra_lines.append(f"WARNING: {_note}")
        if technique == "spectro" and method != "bootstrap_full_refit_audit":
            from hmfit_core.processors.spectroscopy_processor import absorptivity_constraint_report

            _rep = absorptivity_constraint_report(
                base_metrics.get("A"),
                eps_solver_mode=str(ctx.get("eps_solver_mode") or "soft_penalty"),
                delta_mode=str(ctx.get("delta_mode") or "off"),
                alpha_smooth=float(ctx.get("alpha_smooth") or 0.0),
            )
            if _rep["note"]:
                extra_lines.append(f"WARNING: {_rep['note']}")
        if boot_summary is not None:
            if "n_requested" in boot_summary:
                reasons = ", ".join(f"{k} {v}" for k, v in sorted((boot_summary.get("discard_reasons") or {}).items()))
                extra_lines.append(
                    f"Replicates: requested {boot_summary['n_requested']}, executed {boot_summary['n_executed']}, "
                    f"optimizer converged {boot_summary['n_converged']}, valid {boot_summary['n_valid']}, "
                    f"discarded {boot_summary['n_discarded']} ({100 * boot_summary['failure_fraction']:.1f}%"
                    + (f": {reasons}" if reasons else "") + "); "
                    f"optimizer used {boot_summary.get('optimizers_used') or {}}; seed {boot_summary.get('seed')}")
                extra_lines.append(f"Refit: {boot_summary.get('refit_strategy')}")
            for note in boot_summary.get("quality_notes") or []:
                extra_lines.append(f"WARNING: {note}")
        if extra_lines:
            summary = summary + "\n" + "\n".join(extra_lines)

        from hmfit_core.utils.errors import enforce_uncertainty_convention, parameter_status_codes

        # a constant the linearized analysis does not locate stays without uncertainty in the
        # methods built on that linearization; a full refit has its own (percentile) interval
        loose = np.asarray(base_metrics.get("not_located") if base_metrics.get("not_located") is not None
                           else np.zeros(k_hat.size, bool), dtype=bool).ravel()
        if loose.size != k_hat.size or method.startswith("bootstrap_full_refit"):
            loose = np.zeros(k_hat.size, dtype=bool)
        nonid_base = np.asarray(base_metrics.get("nonidentifiable") if base_metrics.get("nonidentifiable") is not None
                                else np.zeros(k_hat.size, bool), dtype=bool).ravel()
        # One convention for every method: fixed -> SE 0; non-identifiable or dof <= 0
        # -> NaN SE/intervals; any correlation involving them -> NaN.
        se_log10, ci_2p5, ci_97p5, corr, (ci_16, ci_84), conv_notes = enforce_uncertainty_convention(
            k_hat,
            se_log10,
            ci_2p5,
            ci_97p5,
            corr,
            fixed_mask=fixed_mask,
            nonidentifiable=(nonid_base | loose) if nonid_base.size == k_hat.size else base_metrics.get("nonidentifiable"),
            dof=base_metrics.get("dof"),
            extra_ci=(ci_16, ci_84),
        )
        bound_raw = ctx.get("active_bound_mask")
        bound_mask = np.asarray(bound_raw if bound_raw is not None else [], dtype=bool).ravel()
        if bound_mask.size != k_hat.size:
            bound_mask = np.zeros(k_hat.size, dtype=bool)
        bound_mask &= ~fixed_mask
        if np.any(bound_mask):
            se_log10 = np.asarray(se_log10, dtype=float).copy()
            se_log10[bound_mask] = np.nan
            for interval in (ci_2p5, ci_97p5, ci_16, ci_84):
                if interval is not None and np.asarray(interval).size == k_hat.size:
                    interval[bound_mask] = np.nan
            if corr is not None and np.asarray(corr).shape == (k_hat.size, k_hat.size):
                corr = np.asarray(corr, dtype=float).copy()
                corr[bound_mask, :] = np.nan
                corr[:, bound_mask] = np.nan
            summary += "\nWARNING: parameter at a bound; SE not valid: " + ", ".join(
                param_names[i] for i in np.flatnonzero(bound_mask))
        perc_err = np.asarray(perc_err, dtype=float).reshape(-1)
        if perc_err.size == se_log10.size:
            perc_err = np.where(np.isnan(se_log10), np.nan, np.where(se_log10 == 0.0, 0.0, perc_err))
        for _note in conv_notes:
            if _note not in summary:
                summary = summary + "\nWARNING: " + _note

        rms_val = base_metrics.get("RMS")
        if rms_val is None:
            rms_val = base_metrics.get("rms")
        s2_val = base_metrics.get("s2")
        if s2_val is None:
            s2_val = base_metrics.get("covfit")
        dof_val = base_metrics.get("dof")

        return {
            "param_names": param_names,
            "k_hat": k_hat,
            "median": median,
            "ci_2p5": ci_2p5,
            "ci_97p5": ci_97p5,
            "ci_16": ci_16,
            "ci_84": ci_84,
            "se_log10": se_log10,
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
            "bootstrap_accounting": None if boot_summary is None or "n_requested" not in boot_summary else {
                k: boot_summary.get(k) for k in (
                    "n_requested", "n_executed", "n_converged", "n_valid", "n_discarded", "discard_reasons",
                    "failure_fraction", "n_valid_unconverged", "optimizers_requested", "optimizers_used",
                    "seed", "seed_policy", "wild", "refit_strategy", "failure_side_test", "replicates")},
            **{k: resampling.get(k) for k in ("resample_by", "n_resampling_units", "n_effective_units")},
            "bootstrap_strategy": None if boot_summary is None else boot_summary.get("strategy"),
            "rms": rms_val,
            "s2": s2_val,
            "dof": dof_val,
            "param_status": [
                "bound" if bound_mask[i] else code
                for i, code in enumerate(parameter_status_codes(
                    se_log10, fixed_mask=fixed_mask,
                    nonidentifiable=base_metrics.get("nonidentifiable"), dof=dof_val, not_located=loose,
                    efa_rank=efa_rank_low,
                ))
            ],
        }

    def _corr_from_cov(self, metrics: dict[str, Any], p_total: int) -> np.ndarray:
        """Correlation from the analytic covariance; undefined entries (fixed or
        non-identifiable parameters) are NaN, never 0 or 1."""
        from hmfit_core.utils.errors import correlation_from_covariance

        cov_full = np.full((p_total, p_total), np.nan, dtype=float)
        if "Cov_log10K" in metrics:
            cov_full = np.asarray(metrics["Cov_log10K"], dtype=float)
        elif "Cov_log10K_free" in metrics:
            cov_free = np.asarray(metrics.get("Cov_log10K_free") if metrics.get("Cov_log10K_free") is not None else [], dtype=float)
            free_idx = metrics.get("free_idx")
            if free_idx is None:
                fixed = np.asarray(metrics.get("fixed_mask") if metrics.get("fixed_mask") is not None else np.zeros(p_total, bool), dtype=bool)
                free_idx = np.where(~fixed)[0]
            free_idx = np.asarray(free_idx, dtype=int).reshape(-1)
            cov_full = np.zeros((p_total, p_total), dtype=float)
            if cov_free.size and cov_free.shape == (free_idx.size, free_idx.size):
                cov_full[np.ix_(free_idx, free_idx)] = cov_free
        return correlation_from_covariance(cov_full, metrics.get("nonidentifiable"))

    def _corr_from_samples(self, samples: np.ndarray) -> np.ndarray:
        """Sample correlation; constant (fixed) or non-finite (non-identifiable) columns
        give NaN correlations instead of 0/1."""
        from hmfit_core.utils.errors import sample_correlation

        return sample_correlation(samples)

    def _build_errors_summary(
        self,
        *,
        method: str,
        B: int,
        seed: int | None,
        wild: str,
        lam: float,
        metrics: dict[str, Any],
        max_iter: int | None = None,
        tol: float | None = None,
        fail_policy: str | None = None,
        n_success: int | None = None,
        n_fail: int | None = None,
        n_fallback: int | None = None,
        fallback_methods: list[str] | None = None,
    ) -> str:
        method_labels = {
            "analytic": "Analytical (VarPro covariance)",
            "bootstrap_linear": "Bootstrap (linearized + wild)",
            "bootstrap_onestep": "Bootstrap (one-step LM)",
            "bootstrap_full_refit_audit": "Bootstrap (full refit, audit)",
        }
        lines = [f"Method: {method_labels.get(method, method)}"]
        if method != "analytic":
            seed_txt = "random" if seed is None else str(seed)
            if method == "bootstrap_full_refit_audit":
                lines.append("method=full_refit_audit")
                lines.append(f"B={B}, seed={seed_txt}, wild_type={wild}")
                if max_iter is None and tol is None:
                    lines.append("Refit limits: the optimizer's validated defaults")
                else:
                    lines.append(f"Refit limits (custom): max_iter={max_iter}, tol={tol}")
                if fail_policy:
                    lines.append(f"fail_policy={fail_policy}")
                if n_success is not None and n_fail is not None:
                    lines.append(f"n_success={int(n_success)}, n_fail={int(n_fail)}")
                if n_fallback:
                    methods = ", ".join(fallback_methods or [])
                    suffix = f" [{methods}]" if methods else ""
                    lines.append(f"fallback_used={int(n_fallback)}{suffix}")
            else:
                lines.append(f"B={B}, seed={seed_txt}, wild={wild}, lambda={lam:g}")

        rms = metrics.get("RMS")
        if rms is None:
            rms = metrics.get("rms")
        s2 = metrics.get("s2")
        if s2 is None:
            s2 = metrics.get("covfit")
        dof = metrics.get("dof")
        if rms is not None:
            lines.append(f"RMS={float(rms):.6g}")
        if s2 is not None:
            lines.append(f"s2={float(s2):.6g}")
        if dof is not None:
            lines.append(f"dof={int(dof)}")

        diag = metrics.get("stability_diag") or {}
        if isinstance(diag, dict) and diag:
            status = diag.get("status")
            summary = diag.get("diag_summary")
            if status in ("warn", "critical") and summary:
                lines.append(f"Note: {summary}")

        return "\n".join(lines)

    def _apply_errors_output(self, output: dict[str, Any]) -> None:
        param_names_raw = output.get("param_names")
        k_hat_raw = output.get("k_hat")
        median_raw = output.get("median")
        ci_2p5_raw = output.get("ci_2p5")
        ci_97p5_raw = output.get("ci_97p5")
        param_names = list(param_names_raw) if param_names_raw is not None else []
        k_hat = np.asarray(k_hat_raw if k_hat_raw is not None else [], dtype=float)
        median = np.asarray(median_raw if median_raw is not None else [], dtype=float)
        ci_2p5 = np.asarray(ci_2p5_raw if ci_2p5_raw is not None else [], dtype=float)
        ci_97p5 = np.asarray(ci_97p5_raw if ci_97p5_raw is not None else [], dtype=float)
        ci_16 = output.get("ci_16")
        ci_84 = output.get("ci_84")
        se_log10_raw = output.get("se_log10")
        perc_err_raw = output.get("perc_err")
        se_log10 = np.asarray(se_log10_raw if se_log10_raw is not None else [], dtype=float)
        perc_err = np.asarray(perc_err_raw if perc_err_raw is not None else [], dtype=float)
        corr = output.get("corr")

        self.table_error_results.setRowCount(len(param_names))
        for row, name in enumerate(param_names):
            self._set_error_cell(row, 0, str(name), align_left=True)
            self._set_error_cell(row, 1, self._fmt_num(k_hat, row))
            self._set_error_cell(row, 2, self._fmt_num(median, row))
            self._set_error_cell(row, 3, self._fmt_num(ci_2p5, row))
            self._set_error_cell(row, 4, self._fmt_num(ci_97p5, row))
            self._set_error_cell(row, 5, self._fmt_num(ci_16, row))
            self._set_error_cell(row, 6, self._fmt_num(ci_84, row))
            self._set_error_cell(row, 7, self._fmt_num(se_log10, row))
            self._set_error_cell(row, 8, self._fmt_num(perc_err, row))

        if corr is not None and self.chk_error_show_corr.isChecked():
            self._populate_corr_table(np.asarray(corr, dtype=float), param_names)
        else:
            self._clear_corr_table()

        self.text_error_summary.setPlainText(limitations_first(output.get("summary")))

        self._errors_last_output = output
        self.btn_error_export.setEnabled(True)

    def _set_error_cell(self, row: int, col: int, text: str, *, align_left: bool = False) -> None:
        item = QTableWidgetItem(text)
        if align_left:
            item.setTextAlignment(int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter))
        else:
            item.setTextAlignment(int(Qt.AlignmentFlag.AlignCenter))
        self.table_error_results.setItem(row, col, item)

    def _fmt_num(self, arr, idx: int) -> str:
        if arr is None:
            return ""
        try:
            val = float(np.asarray(arr).ravel()[idx])
        except Exception:
            return ""
        if not np.isfinite(val):
            return ""
        return f"{val:.6g}"

    def _populate_corr_table(self, corr: np.ndarray, param_names: list[str]) -> None:
        if corr.size == 0:
            self._clear_corr_table()
            return
        p = corr.shape[0]
        self.table_error_corr.setRowCount(p)
        self.table_error_corr.setColumnCount(p)
        self.table_error_corr.setHorizontalHeaderLabels(param_names)
        self.table_error_corr.setVerticalHeaderLabels(param_names)
        self.table_error_corr.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for i in range(p):
            for j in range(p):
                val = corr[i, j]
                txt = "" if not np.isfinite(val) else f"{val:.3f}"
                item = QTableWidgetItem(txt)
                item.setTextAlignment(int(Qt.AlignmentFlag.AlignCenter))
                self.table_error_corr.setItem(i, j, item)

    def _clear_corr_table(self) -> None:
        self.table_error_corr.clear()
        self.table_error_corr.setRowCount(0)
        self.table_error_corr.setColumnCount(0)

    def _clear_errors_tables(self) -> None:
        self.table_error_results.setRowCount(0)
        self._clear_corr_table()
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
        try:
            import pandas as pd

            output = self._errors_last_output
            param_names_raw = output.get("param_names")
            param_names = list(param_names_raw) if param_names_raw is not None else []
            df = pd.DataFrame(
                {
                    "Parameter": param_names,
                    "Estimate log10K": output.get("k_hat"),
                    "Median": output.get("median"),
                    "CI 2.5": output.get("ci_2p5"),
                    "CI 97.5": output.get("ci_97p5"),
                    "CI 16": output.get("ci_16"),
                    "CI 84": output.get("ci_84"),
                    "SE(log10K)": output.get("se_log10"),
                    "%err(K)": output.get("perc_err"),
                }
            )
            method_raw = str(output.get("method") or "")
            method_tag = "full_refit_audit" if method_raw == "bootstrap_full_refit_audit" else method_raw
            lam_val = output.get("lam") if method_raw == "bootstrap_onestep" else None
            wild_val = output.get("wild") if method_raw != "analytic" else None
            seed_raw = output.get("seed") if method_raw != "analytic" else None
            seed_val = "random" if seed_raw is None and method_raw != "analytic" else seed_raw
            b_val = output.get("B") if method_raw != "analytic" else None
            max_iter_val = output.get("max_iter") if method_raw == "bootstrap_full_refit_audit" else None
            tol_val = output.get("tol") if method_raw == "bootstrap_full_refit_audit" else None
            n_success_val = output.get("n_success") if method_raw == "bootstrap_full_refit_audit" else None
            n_fail_val = output.get("n_fail") if method_raw == "bootstrap_full_refit_audit" else None

            meta_rows = [
                ("method", method_tag),
                ("B", b_val),
                ("seed", seed_val),
                ("wild_type", wild_val),
                ("lambda", lam_val),
                ("max_iter", max_iter_val),
                ("tol", tol_val),
                ("dof", output.get("dof")),
                ("RMS", output.get("rms")),
                ("s2", output.get("s2")),
                ("n_success", n_success_val),
                ("n_fail", n_fail_val),
            ]
            acc = output.get("bootstrap_accounting") or {}
            for key in ("n_requested", "n_executed", "n_converged", "n_valid", "n_discarded", "failure_fraction",
                        "n_valid_unconverged", "discard_reasons", "optimizers_requested", "optimizers_used",
                        "refit_strategy", "seed_policy"):
                if key in acc:
                    val = acc[key]
                    meta_rows.append((key, val if isinstance(val, (int, float, str)) or val is None else str(val)))
            df_meta = pd.DataFrame(meta_rows, columns=["Key", "Value"])
            df_reps = pd.DataFrame([{k: (str(v) if isinstance(v, list) else v) for k, v in rec.items()}
                                    for rec in (acc.get("replicates") or [])])

            corr = output.get("corr")
            if corr is None:
                df_corr = pd.DataFrame({"Correlation": ["Not available (n<2)"]})
            else:
                df_corr = pd.DataFrame(corr, index=param_names, columns=param_names)

            with pd.ExcelWriter(path) as writer:
                df.to_excel(writer, sheet_name="Results", index=False)
                df_corr.to_excel(writer, sheet_name="Correlation")
                df_meta.to_excel(writer, sheet_name="Meta", index=False)
                if not df_reps.empty:
                    df_reps.to_excel(writer, sheet_name="Replicates", index=False)
        except Exception as exc:
            QMessageBox.critical(self, "Export error", str(exc))
            return

    def set_available_conc_columns(self, selected_columns: list[str]) -> None:
        self._available_conc_columns = [str(c) for c in (selected_columns or []) if str(c).strip()]
        if self.equation_editor is not None:
            self.equation_editor.set_component_names(self._available_conc_columns)
        prev_receptor = str(self.combo_receptor.currentData() or "")
        prev_guest = str(self.combo_guest.currentData() or "")

        self.combo_receptor.blockSignals(True)
        self.combo_guest.blockSignals(True)
        self.combo_receptor.clear()
        self.combo_guest.clear()
        self.combo_receptor.addItem("Auto", "")
        self.combo_guest.addItem("Auto", "")
        self.combo_guest.addItem("None (self-association)", _GUEST_NONE_SENTINEL)
        for col in self._available_conc_columns:
            self.combo_receptor.addItem(col, col)
            self.combo_guest.addItem(col, col)
        self.combo_receptor.blockSignals(False)
        self.combo_guest.blockSignals(False)

        def _restore(combo: QComboBox, value: str) -> None:
            ix = combo.findData(value)
            if ix >= 0:
                combo.setCurrentIndex(ix)

        _restore(self.combo_receptor, prev_receptor)
        _restore(self.combo_guest, prev_guest)

    def resolve_roles(self) -> tuple[str, str]:
        receptor_pref = str(self.combo_receptor.currentData() or "").strip()
        guest_pref = str(self.combo_guest.currentData() or "").strip()
        return resolve_receptor_guest(
            list(self._available_conc_columns),
            receptor_preference=receptor_pref,
            guest_preference=guest_pref,
        )

    def set_guest_none(self) -> None:
        ix = self.combo_guest.findData(_GUEST_NONE_SENTINEL)
        if ix >= 0:
            self.combo_guest.setCurrentIndex(ix)

    # ---- Model tab ----
    MODE_IDS = {"matrix": 0, "equations": 1}
    # What selecting rows of the matrix means (non_abs_species; same semantics in both techniques)
    SPECIES_SELECTION_LABELS = {
        "spectroscopy": "Select non-absorbent species",
        "nmr": "Select species that do not contribute to the observed shifts (no limiting shift fitted)",
    }

    def set_technique(self, technique: str) -> None:
        """Wording of technique-specific labels (the controls and their meaning are unchanged)."""
        self.lbl_species_selection.setText(self.SPECIES_SELECTION_LABELS.get(technique,
                                           self.SPECIES_SELECTION_LABELS["spectroscopy"]))

    def model_definition_mode(self) -> str:
        """The active model definition: "matrix" or "equations" (single source of truth)."""
        group = getattr(self, "_model_mode_group", None)
        if not self._enable_equation_editor or group is None:
            return "matrix"
        return "equations" if group.checkedId() == self.MODE_IDS["equations"] else "matrix"

    def _sync_model_mode_ui(self) -> None:
        if not self._enable_equation_editor:
            self.model_definition_stack.setCurrentIndex(0)
            return
        show_equations = self.model_definition_mode() == "equations"
        self.model_definition_stack.setCurrentIndex(1 if show_equations else 0)
        self._sync_param_row_count_from_model()

    def set_model_definition_mode(self, mode: str) -> None:
        if not self._enable_equation_editor:
            self.model_definition_stack.setCurrentIndex(0)
            return

        mode_norm = str(mode or "").strip().lower()
        use_equations = mode_norm in {"equations", "equation", "editor", "text", "texto"}
        button = self.radio_mode_equations if use_equations else self.radio_mode_matrix
        with QSignalBlocker(self._model_mode_group):
            button.setChecked(True)          # the exclusive group releases the other mode
        self._sync_model_mode_ui()

    def note_equations_applied(self) -> None:
        """Called by the module after the parsed equations were written into the matrix."""
        if self.equation_editor is None:
            return
        self._applied_equations = (self.equation_editor._last_normalized_text, self.get_modelo())

    def model_definition_issue(self) -> str | None:
        """Why Process Data must not run with the current model definition (None if it can).

        In Equation editor mode the calculation uses the stoichiometric matrix that the
        last successful parse of the equations wrote; that matrix must still correspond to
        the equations on screen. Nothing is converted or accepted implicitly."""
        if self.model_definition_mode() != "equations" or self.equation_editor is None:
            return None
        ed = self.equation_editor
        text = ed.get_text()
        if not text:
            return ("Model definition: the Equation editor is empty. Enter the equations, or select "
                    "Stoichiometric matrix to use the matrix.")
        pending = self.component_assignment.pending_issue() if self.component_assignment else None
        if pending:
            return f"Model definition: component assignment required. {pending}"
        from hmfit_gui_qt.widgets.equation_editor import normalize_equilibria_text

        norm = normalize_equilibria_text(ed.editor.toPlainText())
        if ed._last_solver_inputs is None or norm != ed._last_normalized_text:
            return ("Model definition: the equations on screen have not been parsed successfully yet "
                    f"({ed.lbl_status.text()}). Correct them, or select Stoichiometric matrix.")
        applied = self._applied_equations
        if applied is None or applied[0] != norm or applied[1] != self.get_modelo():
            return ("Model definition: the stoichiometric matrix no longer corresponds to the equations on "
                    "screen (edited or not applied). Edit the equations again to re-apply them, or select "
                    "Stoichiometric matrix to use the matrix as shown there.")
        return None

    def resolve_equation_components(self, solver_inputs: dict, columns: list[str]) -> dict | None:
        """The parsed equations in the order of the concentration columns, or None while the
        correspondence of their components with the columns is not settled (the panel asks;
        the current matrix is kept)."""
        from hmfit_core.utils.component_mapping import (
            column_order, match_components, permute_solver_inputs, solver_component_names)

        names = solver_component_names(solver_inputs)
        columns = [str(c) for c in columns]
        match = match_components(names, columns, self.equation_component_mapping or None)
        if not match.resolved:
            self._pending_solver_inputs = solver_inputs
            self.show_component_assignment(names, columns, match)
            return None
        self._pending_solver_inputs = None
        self.show_component_assignment(None)
        self.equation_component_mapping = dict(match.mapping) if match.status == "explicit" else \
            self.equation_component_mapping
        self.effective_component_mapping = dict(match.mapping)
        return permute_solver_inputs(solver_inputs, column_order(names, columns, match.mapping))

    def _on_component_assignment_applied(self, mapping: dict) -> None:
        self.equation_component_mapping = dict(mapping)
        self.component_assignment_confirmed.emit(dict(mapping))

    def pending_solver_inputs(self) -> dict | None:
        return self._pending_solver_inputs

    def show_component_assignment(self, equation_names: list[str] | None = None,
                                  columns: list[str] | None = None, match=None) -> None:
        """Ask for the assignment of the equation components to the concentration columns
        (``match`` not resolved), or hide the panel (``match`` None or resolved)."""
        if self.equation_editor is None:
            return
        if match is None or match.resolved:
            self.component_assignment.clear()
            return
        self.component_assignment.ask(list(equation_names or []), list(columns or []), match)

    def raise_if_model_definition_issue(self) -> None:
        issue = self.model_definition_issue()
        if issue:
            raise ValueError(issue)

    def _open_equations_dialog(self) -> None:
        if self.equation_editor is None:
            return
        dialog = EquationsEditorDialog(self.equation_editor.editor, self.equation_editor.lbl_status.text())
        dialog.exec()
        dialog.deleteLater()

    def _on_define_model_clicked(self) -> None:
        n_components = int(self.spin_n_components.value())
        n_species = int(self.spin_n_species.value())
        if n_components <= 0 or n_species <= 0:
            QMessageBox.warning(self, "Invalid model", "Enter the number of components and of additional species (>0).")
            return
        self.set_model_dimensions(n_components, n_species)
        self.model_defined.emit(n_components, n_species)

    def set_model_dimensions(self, n_components: int, n_species: int) -> None:
        n_components = max(0, int(n_components))
        n_species = max(0, int(n_species))

        self.spin_n_components.blockSignals(True)
        self.spin_n_species.blockSignals(True)
        self.spin_n_components.setValue(n_components)
        self.spin_n_species.setValue(n_species)
        self.spin_n_components.blockSignals(False)
        self.spin_n_species.blockSignals(False)

        total_rows = n_components + n_species
        self.model_table.clear()
        self.model_table.setRowCount(total_rows)
        self.model_table.setColumnCount(n_components)
        self.model_table.setHorizontalHeaderLabels([f"C{i+1}" for i in range(n_components)])
        self.model_table.setVerticalHeaderLabels([f"sp{i+1}" for i in range(total_rows)])

        for row in range(total_rows):
            for col in range(n_components):
                if row < n_components:
                    value = "1.0" if col == row else "0.0"
                else:
                    value = "0"
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.model_table.setItem(row, col, item)

        self.model_table.balance_columns()
        self._sync_param_row_count_from_model()

    def get_modelo(self) -> list[list[float]]:
        rows = self.model_table.rowCount()
        cols = self.model_table.columnCount()
        data: list[list[float]] = []
        for r in range(rows):
            row_vals: list[float] = []
            for c in range(cols):
                item = self.model_table.item(r, c)
                row_vals.append(_coerce_float(item.text() if item is not None else "", default=0.0))
            data.append(row_vals)
        return data

    def set_modelo(self, modelo: list[list[float]]) -> None:
        rows = self.model_table.rowCount()
        cols = self.model_table.columnCount()
        for r in range(min(rows, len(modelo))):
            row_data = modelo[r] or []
            for c in range(min(cols, len(row_data))):
                item = self.model_table.item(r, c)
                if item is None:
                    item = QTableWidgetItem("")
                    self.model_table.setItem(r, c, item)
                item.setText(str(_coerce_float(row_data[c], default=0.0)))

    def get_non_abs_species(self) -> list[int]:
        rows = sorted({idx.row() for idx in self.model_table.selectionModel().selectedRows()})
        return [int(r) for r in rows]

    def set_non_abs_species(self, indices: list[int]) -> None:
        selection = self.model_table.selectionModel()
        if selection is None:
            return
        selection.clearSelection()
        wanted = {int(x) for x in (indices or []) if int(x) >= 0}
        for row in sorted(wanted):
            if row < 0 or row >= self.model_table.rowCount():
                continue
            # Add to selection (do not replace previous rows).
            idx = self.model_table.model().index(row, 0)
            selection.select(idx, QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)

    # ---- Optimization tab ----
    def _n_constants(self) -> int:
        if self._param_row_count_override is not None:
            use_override = True
            if self._enable_equation_editor and self.radio_mode_equations is not None:
                use_override = self.model_definition_mode() == "equations"
            if use_override:
                return max(0, int(self._param_row_count_override))
        n_species = int(self.spin_n_species.value())
        if n_species <= 0:
            return 0
        if self.combo_model_settings.currentText() == "Non-cooperative":
            return 1
        return n_species

    def set_param_row_count_override(self, n: int | None) -> None:
        self._param_row_count_override = None if n is None else max(0, int(n))
        self._sync_param_row_count_from_model()

    @staticmethod
    def _normalized_parameter_payload(
        n_params: int,
        *,
        initial_k: list[float] | None = None,
        bounds: list[list[float | None] | tuple[float | None, float | None] | dict[str, Any]] | None = None,
        fixed_mask: list[bool] | None = None,
    ) -> tuple[list[float], list[tuple[float | None, float | None]], list[bool]]:
        n_params = max(0, int(n_params))
        values_in = list(initial_k or [])
        bounds_in = list(bounds or [])
        fixed_in = list(fixed_mask or [])

        values_out = [1.0] * n_params
        bounds_out: list[tuple[float | None, float | None]] = [(None, None)] * n_params
        fixed_out = [False] * n_params

        for row in range(min(n_params, len(values_in))):
            values_out[row] = _coerce_float(values_in[row], default=1.0)

        for row in range(min(n_params, len(bounds_in))):
            b = bounds_in[row]
            if isinstance(b, dict):
                b_min = _coerce_float_or_none(b.get("min"))
                b_max = _coerce_float_or_none(b.get("max"))
            else:
                b_min = _coerce_float_or_none(b[0] if len(b) >= 1 else None)  # type: ignore[index]
                b_max = _coerce_float_or_none(b[1] if len(b) >= 2 else None)  # type: ignore[index]
            bounds_out[row] = (b_min, b_max)

        for row in range(min(n_params, len(fixed_in))):
            fixed_out[row] = bool(fixed_in[row])

        return values_out, bounds_out, fixed_out

    def hard_reset_optimization_parameters(
        self,
        n_params: int,
        *,
        model_settings: str | None = None,
        initial_k: list[float] | None = None,
        bounds: list[list[float | None] | tuple[float | None, float | None] | dict[str, Any]] | None = None,
        fixed_mask: list[bool] | None = None,
    ) -> None:
        values_out, bounds_out, fixed_out = self._normalized_parameter_payload(
            n_params,
            initial_k=initial_k,
            bounds=bounds,
            fixed_mask=fixed_mask,
        )
        self._in_table_update = True
        try:
            self.params_table.clearContents()
            self.params_table.setRowCount(0)
        finally:
            self._in_table_update = False
        self._set_param_row_count(int(n_params))
        self.set_optimization(
            model_settings=model_settings,
            initial_k=values_out,
            bounds=bounds_out,
            fixed_mask=fixed_out,
        )

    def _sync_param_row_count_from_model(self) -> None:
        if not hasattr(self, "params_table"):
            return
        self._set_param_row_count(self._n_constants())

    def _on_model_settings_changed(self) -> None:
        if not hasattr(self, "params_table"):
            return
        first = self._read_param_row(0) if self.params_table.rowCount() > 0 else None
        self._set_param_row_count(self._n_constants())
        if first is not None and self.params_table.rowCount() > 0:
            self._write_param_row(0, first)

    def _set_param_row_count(self, n: int) -> None:
        n = max(0, int(n))
        self._in_table_update = True
        try:
            current = self.params_table.rowCount()
            if current == n:
                return
            if current < n:
                for _ in range(n - current):
                    self._append_param_row()
            else:
                for row in range(current - 1, n - 1, -1):
                    self.params_table.removeRow(row)
        finally:
            self._in_table_update = False

        # Renumber
        for row in range(self.params_table.rowCount()):
            it = self.params_table.item(row, 0)
            if it is not None:
                it.setText(f"K{row + 1}")

        self.params_table.configure_columns()

    def _append_param_row(self) -> None:
        row = self.params_table.rowCount()
        self.params_table.insertRow(row)

        name_item = QTableWidgetItem(f"K{row + 1}")
        name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self.params_table.setItem(row, 0, name_item)

        for col in (1, 2, 3):
            item = QTableWidgetItem("")
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.params_table.setItem(row, col, item)

        fixed_item = QTableWidgetItem("")
        fixed_item.setFlags(
            (fixed_item.flags() | Qt.ItemFlag.ItemIsUserCheckable) & ~Qt.ItemFlag.ItemIsEditable
        )
        fixed_item.setCheckState(Qt.CheckState.Unchecked)
        fixed_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.params_table.setItem(row, 4, fixed_item)

    def _on_params_item_changed(self, item: QTableWidgetItem) -> None:
        if self._in_table_update:
            return
        if item is None:
            return
        row = int(item.row())
        col = int(item.column())
        if row < 0 or row >= self.params_table.rowCount():
            return

        fixed_item = self.params_table.item(row, 4)
        is_fixed = fixed_item is not None and fixed_item.checkState() == Qt.CheckState.Checked

        if col in (1, 4):  # Value changed or Fixed toggled
            value_item = self.params_table.item(row, 1)
            val = _coerce_float_or_none(value_item.text() if value_item is not None else "")

            if is_fixed and val is not None:
                self._in_table_update = True
                try:
                    min_item = self.params_table.item(row, 2)
                    max_item = self.params_table.item(row, 3)
                    if min_item is None:
                        min_item = QTableWidgetItem("")
                        self.params_table.setItem(row, 2, min_item)
                    if max_item is None:
                        max_item = QTableWidgetItem("")
                        self.params_table.setItem(row, 3, max_item)
                    min_item.setText(str(val))
                    max_item.setText(str(val))
                finally:
                    self._in_table_update = False

            # Disable / enable bounds editing based on Fixed checkbox
            for bounds_col in (2, 3):
                bounds_item = self.params_table.item(row, bounds_col)
                if bounds_item is None:
                    continue
                flags = bounds_item.flags()
                if is_fixed:
                    bounds_item.setFlags(flags & ~Qt.ItemFlag.ItemIsEditable)
                else:
                    bounds_item.setFlags(flags | Qt.ItemFlag.ItemIsEditable)

    def _read_param_row(self, row: int) -> dict[str, Any]:
        def txt(c: int) -> str:
            it = self.params_table.item(row, c)
            return str(it.text() if it is not None else "")

        fixed_it = self.params_table.item(row, 4)
        fixed = fixed_it is not None and fixed_it.checkState() == Qt.CheckState.Checked
        return {"value": txt(1), "min": txt(2), "max": txt(3), "fixed": fixed}

    def _write_param_row(self, row: int, data: dict[str, Any]) -> None:
        self._in_table_update = True
        try:
            for col, key in ((1, "value"), (2, "min"), (3, "max")):
                it = self.params_table.item(row, col)
                if it is None:
                    it = QTableWidgetItem("")
                    self.params_table.setItem(row, col, it)
                it.setText(str(data.get(key, "")))

            fixed_it = self.params_table.item(row, 4)
            if fixed_it is not None:
                fixed_it.setCheckState(Qt.CheckState.Checked if data.get("fixed") else Qt.CheckState.Unchecked)
        finally:
            self._in_table_update = False

        # Trigger fixed semantics
        fixed_it = self.params_table.item(row, 4)
        if fixed_it is not None:
            self._on_params_item_changed(fixed_it)

    def validate_parameter_table(self) -> None:
        """Raise ValueError with readable, per-parameter messages for invalid entries
        (non-numeric or NaN values/bounds, lower bound > upper bound)."""
        from hmfit_gui_qt.widgets.param_validation import parameter_issues, raise_if_issues

        issues: list[str] = []
        for row in range(self.params_table.rowCount()):
            texts = [
                self.params_table.item(row, col).text() if self.params_table.item(row, col) is not None else ""
                for col in range(4)
            ]
            fixed_item = self.params_table.item(row, 4)
            fixed = fixed_item is not None and fixed_item.checkState() == Qt.CheckState.Checked
            name = texts[0].strip() or f"K{row + 1}"
            issues += parameter_issues(name, texts[1], texts[2], texts[3], fixed=fixed)
        raise_if_issues(issues)

    def get_optimization(self) -> tuple[list[float], list[tuple[float | None, float | None]], list[bool]]:
        initial_k: list[float] = []
        bounds: list[tuple[float | None, float | None]] = []
        fixed_mask: list[bool] = []

        n = self.params_table.rowCount()
        for row in range(n):
            value_item = self.params_table.item(row, 1)
            min_item = self.params_table.item(row, 2)
            max_item = self.params_table.item(row, 3)
            fixed_item = self.params_table.item(row, 4)

            val = _coerce_float_or_none(value_item.text() if value_item is not None else "")
            if val is None:
                val = 1.0  # matches legacy behavior
            initial_k.append(float(val))

            min_v = _coerce_float_or_none(min_item.text() if min_item is not None else "")
            max_v = _coerce_float_or_none(max_item.text() if max_item is not None else "")

            fixed = fixed_item is not None and fixed_item.checkState() == Qt.CheckState.Checked
            fixed_mask.append(bool(fixed))

            if fixed:
                min_v = float(val)
                max_v = float(val)
            bounds.append((min_v, max_v))

        return initial_k, bounds, fixed_mask

    def set_optimization(
        self,
        *,
        algorithm: str | None = None,
        model_settings: str | None = None,
        optimizer: str | None = None,
        initial_k: list[float] | None = None,
        bounds: list[list[float | None] | tuple[float | None, float | None] | dict[str, Any]] | None = None,
        fixed_mask: list[bool] | None = None,
    ) -> None:
        if algorithm:
            ix = self.combo_algorithm.findText(str(algorithm))
            if ix >= 0:
                self.combo_algorithm.setCurrentIndex(ix)
        if model_settings:
            ix = self.combo_model_settings.findText(str(model_settings))
            if ix >= 0:
                self.combo_model_settings.setCurrentIndex(ix)
        if algorithm and self.combo_algorithm.currentText() != "Newton-Raphson":
            # a project that chose a non-default concentration solver keeps it, visibly
            self.btn_advanced.setChecked(True)
        if optimizer:
            ix = self.combo_optimizer.findText(str(optimizer))
            if ix < 0 and str(optimizer).strip().lower() in LEGACY_OPTIMIZERS:
                # historical project: keep its optimizer, visibly marked, never replace it silently
                self.combo_optimizer.addItem(str(optimizer).strip().lower())
                ix = self.combo_optimizer.count() - 1
                self.combo_optimizer.setItemData(
                    ix, "Legacy optimizer kept for a historical project; not recommended "
                        "(see docs/OPTIMIZER_SELECTION_GUIDE.md).", Qt.ItemDataRole.ToolTipRole)
            if ix >= 0:
                self.combo_optimizer.setCurrentIndex(ix)

        if initial_k is None and bounds is None and fixed_mask is None:
            return

        n = self.params_table.rowCount()
        initial_k = list(initial_k or [])
        fixed_mask = list(fixed_mask or [])
        bounds = list(bounds or [])

        self._in_table_update = True
        try:
            for row in range(n):
                value_text = ""
                if row < len(initial_k):
                    value_text = str(_coerce_float(initial_k[row], default=1.0))
                it = self.params_table.item(row, 1)
                if it is None:
                    it = QTableWidgetItem("")
                    self.params_table.setItem(row, 1, it)
                it.setText(value_text)

                b_min = None
                b_max = None
                if row < len(bounds):
                    b = bounds[row]
                    if isinstance(b, dict):
                        b_min = b.get("min")
                        b_max = b.get("max")
                    else:
                        b_min = b[0] if len(b) >= 1 else None  # type: ignore[index]
                        b_max = b[1] if len(b) >= 2 else None  # type: ignore[index]

                for col, val in ((2, b_min), (3, b_max)):
                    it = self.params_table.item(row, col)
                    if it is None:
                        it = QTableWidgetItem("")
                        self.params_table.setItem(row, col, it)
                    it.setText("" if val is None else str(val))

                it = self.params_table.item(row, 4)
                if it is not None:
                    checked = row < len(fixed_mask) and bool(fixed_mask[row])
                    it.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        finally:
            self._in_table_update = False

        # Apply fixed semantics to all rows
        for row in range(n):
            it = self.params_table.item(row, 4)
            if it is not None:
                self._on_params_item_changed(it)

    def _set_advanced_visible(self, visible: bool) -> None:
        self.advanced_group.setVisible(bool(visible))
        self.btn_advanced.setArrowType(Qt.ArrowType.DownArrow if visible else Qt.ArrowType.RightArrow)

    def set_suggest_available(self, available: bool) -> None:
        """Techniques with a validated guided start offer "Suggest initial values"."""
        self.btn_suggest.setVisible(bool(available))

    def set_suggest_busy(self, busy: bool) -> None:
        self.btn_suggest.setEnabled(not busy)
        self.btn_suggest.setText("Suggesting..." if busy else "Suggest initial values")

    # ---- Optimization strategy ----
    def _sync_strategy_ui(self) -> None:
        value = str(self.combo_strategy.currentData() or "local")
        self.strategy_advanced.setVisible(value != "local")
        form = self.strategy_advanced.layout()
        form.setRowVisible(self.combo_start_kind, value == "multistart")
        form.setRowVisible(self.spin_strategy_starts, value == "multistart")
        form.setRowVisible(self.edit_profile_step, value == "profile")
        form.setRowVisible(self.spin_strategy_seed, value in ("multistart", "global", "auto"))
        notes = {
            "multistart": "The user's start and the chosen starts are refined; the best feasible point "
                          "is kept and distinct minima are reported.",
            "global": "Differential evolution over the bounds (all must be finite), then a local refinement.",
            "profile": "Exactly one free constant with finite bounds: the whole interval is scanned and "
                       "every sampled minimum refined. A finite scan is evidence, not a proof.",
            "auto": "Experimental: profile search for one free constant; otherwise guided + user starts, "
                    "then multi-start/global only if they disagree or a check fails. Never changes the "
                    "model, fixed constants, bounds or estimator.",
        }
        self.lbl_strategy_note.setText(notes.get(value, ""))
        # the historical random multi-start belongs to local refinement only
        self._multi_widget.setVisible(value == "local")

    def get_strategy(self) -> tuple[str, dict]:
        value = str(self.combo_strategy.currentData() or "local")
        opts: dict[str, Any] = {}
        if value == "multistart":
            opts["start_kind"] = str(self.combo_start_kind.currentData() or "guided")
            opts["n_starts"] = int(self.spin_strategy_starts.value())
        if value == "profile":
            try:
                h = float(self.edit_profile_step.text())
                if h > 0:
                    opts["profile_h"] = h
            except ValueError:
                pass
        if value in ("multistart", "global", "auto"):
            opts["seed"] = int(self.spin_strategy_seed.value())
        return value, opts

    def set_strategy(self, strategy: str | None, options: dict | None = None) -> None:
        value = str(strategy or "local").strip().lower()
        ix = self.combo_strategy.findData(value)
        if ix < 0:
            raise ValueError(f"Unknown optimization strategy {strategy!r}.")
        self.combo_strategy.setCurrentIndex(ix)
        options = dict(options or {})
        kind = str(options.get("start_kind") or "guided").strip().lower()
        kix = self.combo_start_kind.findData(kind)
        if kix < 0:
            raise ValueError(f"Unknown multi-start start kind {kind!r}.")
        self.combo_start_kind.setCurrentIndex(kix)
        self.spin_strategy_starts.setValue(int(options.get("n_starts") or 5))
        self.edit_profile_step.setText(str(options.get("profile_h", 0.5)))
        self.spin_strategy_seed.setValue(int(options.get("seed") or 0))
        self._sync_strategy_ui()

    def set_strategy_available(self, available: bool) -> None:
        """Techniques whose processor has no strategy layer keep local refinement only."""
        if not available:
            self.combo_strategy.setCurrentIndex(0)
        self._opt_form.setRowVisible(self.combo_strategy, bool(available))
        self._sync_strategy_ui()

    def get_multi_start(self) -> tuple[int, list[int] | None]:
        """(runs, seeds) of the Multi-start field: ``N`` (N runs, seeds generated and recorded
        when the run starts), ``a-b`` or ``s1, s2, …`` (those seeds, one run each). Text that
        is none of these raises ValueError naming it: it is never replaced by a default."""
        if not self.chk_multistart.isChecked():
            return 1, None
        from hmfit_core.optimization.multistart_seeds import parse_multistart_text

        return parse_multistart_text(self.edit_multistart.text())

    def set_multi_start(self, runs: int | None, seeds: list[int] | None = None) -> None:
        """Show a stored configuration: its seeds exactly (a range, or the list), else its
        number of runs. Values that are not valid stay visible as text, so that Process Data
        names them instead of the field silently changing them."""
        from hmfit_core.optimization.multistart_seeds import format_multistart_text

        if seeds:
            try:
                text = format_multistart_text(len(list(seeds)), [int(s) for s in seeds])
            except (TypeError, ValueError):
                text = ", ".join(str(s) for s in seeds)
            self.chk_multistart.setChecked(True)
            self.edit_multistart.setText(text)
            return
        try:
            runs_val = int(runs) if runs is not None else 1
        except (TypeError, ValueError):
            self.chk_multistart.setChecked(True)
            self.edit_multistart.setText(str(runs))
            return
        if runs_val > 1:
            self.chk_multistart.setChecked(True)
            self.edit_multistart.setText(str(runs_val))
        else:
            self.chk_multistart.setChecked(False)
            self.edit_multistart.clear()

    # ---- Export / Import ----
    def collect_state(self) -> ModelOptPlotsState:
        initial_k, bounds, fixed_mask = self.get_optimization()
        receptor_label, guest_label = self.resolve_roles()
        return ModelOptPlotsState(
            n_components=int(self.spin_n_components.value()),
            n_species=int(self.spin_n_species.value()),
            modelo=self.get_modelo(),
            non_abs_species=self.get_non_abs_species(),
            algorithm=str(self.combo_algorithm.currentText()),
            model_settings=str(self.combo_model_settings.currentText()),
            optimizer=str(self.combo_optimizer.currentText()),
            optimization_strategy=self.get_strategy()[0],
            strategy_options=self.get_strategy()[1],
            initial_k=initial_k,
            bounds=bounds,
            fixed_mask=fixed_mask,
            receptor_label=receptor_label,
            guest_label=guest_label,
        )

    def apply_state(self, state: ModelOptPlotsState) -> None:
        self.set_model_dimensions(state.n_components, state.n_species)
        self.set_modelo(state.modelo)
        self.set_non_abs_species(state.non_abs_species)
        self.set_optimization(
            algorithm=state.algorithm,
            model_settings=state.model_settings,
            optimizer=state.optimizer,
            initial_k=state.initial_k,
            bounds=state.bounds,
            fixed_mask=state.fixed_mask,
        )
        self.set_strategy(getattr(state, "optimization_strategy", "local"), getattr(state, "strategy_options", None))

        # Restore roles if possible
        self.set_available_conc_columns(self._available_conc_columns)
        needs_guest = True
        try:
            modelo = np.array(state.modelo, dtype=float).T
            if modelo.ndim == 2 and modelo.size:
                if modelo.shape[0] >= 2:
                    needs_guest = bool(np.any(np.abs(modelo[1, :]) > 0))
                elif modelo.shape[0] == 1:
                    needs_guest = False
        except Exception:
            needs_guest = True

        for combo, raw in ((self.combo_receptor, state.receptor_label), (self.combo_guest, state.guest_label)):
            if combo is self.combo_guest and not str(raw or "").strip() and not needs_guest:
                raw = _GUEST_NONE_SENTINEL
            ix = combo.findData(raw)
            if ix >= 0:
                combo.setCurrentIndex(ix)

    def reset(self) -> None:
        self._param_row_count_override = None
        self.spin_n_components.setValue(0)
        self.spin_n_species.setValue(0)
        self.model_table.clear()
        self.model_table.setRowCount(0)
        self.model_table.setColumnCount(0)
        self.set_model_definition_mode("matrix")
        if self.equation_editor is not None:
            self.equation_editor.set_text("")
            self.component_assignment.clear()
        self.equation_component_mapping = {}
        self.effective_component_mapping = {}
        self._pending_solver_inputs = None

        self.combo_algorithm.setCurrentIndex(0)
        self.combo_model_settings.setCurrentIndex(0)
        self.combo_optimizer.setCurrentIndex(0)
        self.set_strategy("local")
        self.btn_advanced.setChecked(False)
        self.params_table.setRowCount(0)
        self.chk_multistart.setChecked(False)
        self.edit_multistart.clear()

        self._available_conc_columns = []
        self._reset_roles_ui()
        self.set_errors_context(None)
