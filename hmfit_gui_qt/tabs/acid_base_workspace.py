"""Acid–base · pKa and speciation workspace.

Four ways in from the start page:

* **Fit a potentiometric titration**: import volume added and measured pH (or pH*, or a
  potential in mV), confirm units and conditions, define the protonation equilibria (by hand
  or from an example), choose what to fit, and read the result: titration with model,
  residuals, pKa with uncertainty and the species distribution.
* **Determine pKa by UV-Vis** or **by NMR**: absorbance spectra or chemical shifts measured at
  known pH (or pD). The pH of each sample is an input; the pKa are shared by every wavelength or
  resonance included in the fit, each with its own limiting responses. The Spectroscopy and NMR
  tabs hand their open data over ("Determine pKa with these data").
* **Simulate distribution with known pKa**: enter the constants and read the species
  distribution immediately; no file and no optimizer.

All chemistry is computed by the validated core (``hmfit_core``); the fit runs through
``run_acid_base_fit`` with the configuration built by :class:`AcidBaseProject`. The classic
acid-base editor stays available for what the workspace does not cover yet (several
components, custom species, joint fits).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, QThread, QTimer, Slot
from hmfit_gui_qt.widgets.adaptive_panels import ParameterTable
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from hmfit_gui_qt.acid_base import chemistry as chem
from hmfit_gui_qt.acid_base import known_ph as kp
from hmfit_gui_qt.acid_base import plots as abplots
from hmfit_gui_qt.acid_base.project import (
    AcidBaseProject,
    Calibration,
    Chemistry,
    ConstantsRecord,
    Titration,
    fitted_record,
    from_legacy_config,
)
from hmfit_gui_qt.style.theme import current_tokens, follow_theme, set_role, set_text_kind
from hmfit_gui_qt.widgets.known_ph_data import KnownPHDataPanel
from hmfit_gui_qt.widgets.layout_utils import setup_left_panel
from hmfit_gui_qt.widgets.module_panels import ActionsBar, DiagnosticsPanel
from hmfit_gui_qt.widgets.results_integration import ResultsWorkspaceMixin
from hmfit_gui_qt.widgets.mpl_canvas import MplCanvas, NavigationToolbar
from hmfit_gui_qt.widgets.workflow import (
    ATTENTION,
    BUSY,
    DONE,
    IDLE,
    TODO,
    WARN,
    Issue,
    ReadinessBanner,
    WorkflowBar,
    semantic_colors,
)

TITRATION_STEPS = [("data", "Data"), ("conditions", "Conditions"), ("chemistry", "Equilibria"),
                   ("parameters", "Parameters"), ("results", "Results")]
SIMULATION_STEPS = [("chemistry", "Equilibria"), ("conditions", "pH range"), ("results", "Distribution")]
KNOWN_PH_STEPS = [("data", "Data and signals"), ("chemistry", "Equilibria"), ("parameters", "Parameters"),
                  ("results", "Fit and results")]
KNOWN_MODES = (kp.UVVIS, kp.NMR)
TITRANTS = [("base", "Strong base (e.g. NaOH)"), ("acid", "Strong acid (e.g. HCl)")]
RESPONSES = [("pH", "pH"), ("pH*", "pH*"), ("mV", "E (mV)")]


def _spin(lo: float, hi: float, value: float, decimals: int, step: float, suffix: str = "") -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    s.setKeyboardTracking(False)
    s.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    if suffix:
        s.setSuffix(" " + suffix)
    return s


def _sci_edit(value: float) -> QLineEdit:
    e = QLineEdit(f"{value:g}")
    e.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    e.setMaximumWidth(130)
    return e


def _float_or_none(text: str) -> float | None:
    try:
        v = float(str(text).strip().replace(",", "."))
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _decimals(se: float | None) -> int:
    """Enough decimals to show a value and its interval at the precision of its SE."""
    if se is None or not math.isfinite(se) or se <= 0:
        return 4
    return int(min(8, max(4, 2 - math.floor(math.log10(se)))))


def _esc(text: Any) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class AcidBaseWorkspace(ResultsWorkspaceMixin, QWidget):
    RESULTS_MODULE = "acid_base"
    """The 'Acid–base · pKa & speciation' module."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.project = AcidBaseProject()
        self._df: pd.DataFrame | None = None
        self._sheets: list[str] = []
        self._last_result: dict[str, Any] | None = None
        self._result_stale = False
        self._worker = None
        self._thread: QThread | None = None
        self._is_running = False
        self._syncing = False
        self._view = "data"
        self._classic = None
        self._redraw_timer = QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.setInterval(80)
        self._redraw_timer.timeout.connect(self._redraw)
        self._build_ui()
        self.reset_tab()
        follow_theme(self, self._on_theme)

    # =================================================================== UI
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget(self)
        outer.addWidget(self.stack)
        self.stack.addWidget(self._build_start_page())
        self.stack.addWidget(self._build_work_page())

    # ---- start page ------------------------------------------------------------------
    def _build_start_page(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(48, 36, 48, 28)
        lay.setSpacing(14)
        title = QLabel("Acid–base · pKa and speciation", page)
        f = title.font()
        f.setPointSizeF(f.pointSizeF() * 1.6)
        f.setBold(True)
        title.setFont(f)
        lay.addWidget(title)
        intro = QLabel("Determine acidity constants from your measurements, or draw the species distribution "
                       "of an acid whose pKa you already know. Choose what you have:", page)
        intro.setWordWrap(True)
        set_text_kind(intro, "muted")
        lay.addWidget(intro)
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(14)
        self.btn_start_titration = self._start_card(
            grid, (0, 0), page, "Fit a potentiometric titration",
            "I have the volume of titrant added and the measured pH (or potential in mV).",
            "Start with a titration", lambda: self.start("titration"))
        self.btn_start_uvvis = self._start_card(
            grid, (0, 1), page, "Determine pKa by UV-Vis",
            "I have absorbance spectra measured at different pH.",
            "Start with UV-Vis spectra", lambda: self.start(kp.UVVIS))
        self.btn_start_nmr = self._start_card(
            grid, (1, 0), page, "Determine pKa by NMR",
            "I have chemical shifts measured at different pH (or pD).",
            "Start with NMR shifts", lambda: self.start(kp.NMR))
        self.btn_start_simulation = self._start_card(
            grid, (1, 1), page, "Simulate distribution with known pKa",
            "I know the pKa and want the fraction of every species against pH. No data and no fit.",
            "Start a simulation", lambda: self.start("simulation"))
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)
        more = QHBoxLayout()
        self.btn_start_open = QPushButton("Open project…", page)
        self.btn_start_open.clicked.connect(self._on_open_project)
        more.addWidget(self.btn_start_open)
        more.addStretch(1)
        lay.addLayout(more)
        self.lbl_classic = QLabel(
            "Advanced and multicomponent analyses (several analytes or components, custom species, "
            "components at fixed concentration): <a href='classic'>classic acid-base editor</a>.", page)
        self.lbl_classic.setWordWrap(True)
        self.lbl_classic.linkActivated.connect(lambda _l: self.open_classic_editor())
        set_text_kind(self.lbl_classic, "muted")
        lay.addWidget(self.lbl_classic)
        lay.addStretch(1)
        return page

    def _start_card(self, grid: QGridLayout, cell: tuple[int, int], parent: QWidget, title: str, text: str,
                    button: str, action) -> QPushButton:
        card = QFrame(parent)
        card.setObjectName("startCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(8)
        t = QLabel(title, card)
        f = t.font()
        f.setPointSizeF(f.pointSizeF() * 1.2)
        f.setBold(True)
        t.setFont(f)
        lay.addWidget(t)
        d = QLabel(text, card)
        d.setWordWrap(True)
        lay.addWidget(d, 1)
        btn = QPushButton(button, card)
        set_role(btn, "primary")
        btn.setMinimumHeight(34)
        btn.clicked.connect(action)
        lay.addWidget(btn, 0, Qt.AlignmentFlag.AlignLeft)
        grid.addWidget(card, *cell)
        return btn

    # ---- work page -------------------------------------------------------------------
    def _build_work_page(self) -> QWidget:
        page = QWidget(self)
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self._steps_holder = QStackedWidget(page)
        self.workflow_titration = WorkflowBar(TITRATION_STEPS, page)
        self.workflow_simulation = WorkflowBar(SIMULATION_STEPS, page)
        self.workflow_known = WorkflowBar(KNOWN_PH_STEPS, page)
        for bar in (self.workflow_titration, self.workflow_simulation, self.workflow_known):
            bar.step_clicked.connect(self._go_to_step)
            home = QToolButton(bar)
            home.setText("Start page")
            home.setAutoRaise(True)
            home.setToolTip("Back to the starting choices (the current project stays open).")
            home.clicked.connect(lambda: self.stack.setCurrentIndex(0))
            bar.add_trailing_widget(home)
            self._steps_holder.addWidget(bar)
        self._steps_holder.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        outer.addWidget(self._steps_holder)
        self.banner = ReadinessBanner(page)
        outer.addWidget(self.banner)

        self._main_split = QSplitter(Qt.Orientation.Horizontal, page)
        outer.addWidget(self._main_split, 1)
        left_scroll = QScrollArea(self._main_split)
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)  # large fonts: never cut
        left = QWidget(left_scroll)
        left_scroll.setWidget(left)
        ll = QVBoxLayout(left)
        ll.setContentsMargins(8, 8, 8, 8)
        ll.setSpacing(8)
        self.lbl_mode = QLabel("", left)
        set_text_kind(self.lbl_mode, "muted")
        self.lbl_mode.setWordWrap(True)
        ll.addWidget(self.lbl_mode)
        self._build_data_group(left, ll)
        self.known_panel = KnownPHDataPanel(left)
        self.known_panel.changed.connect(self._on_known_changed)
        self.known_panel.potentiometry_requested.connect(self.open_in_potentiometry)
        ll.addWidget(self.known_panel)
        self.sections = QTabWidget(left)
        self.sections.addTab(self._build_conditions_page(), "Conditions")
        self.sections.addTab(self._build_chemistry_page(), "Equilibria")
        self.sections.addTab(self._build_parameters_page(), "Parameters")
        ll.addWidget(self.sections, 1)

        self.actions_bar = ActionsBar(page)
        for attr in ("btn_import", "btn_export", "btn_reset", "btn_process", "btn_cancel", "btn_save"):
            setattr(self, attr, getattr(self.actions_bar, attr))
        self.btn_import.setText("Open project")
        self.btn_import.setToolTip("Open a saved acid-base project (JSON). A classic acid-base configuration also opens.")
        self.btn_export.setText("Save project")
        self.btn_export.setToolTip("Save data, conditions, equilibria and the fitted constants (JSON).")
        self.btn_import.clicked.connect(self._on_open_project)
        self.btn_export.clicked.connect(self._on_save_project)
        self.btn_process.clicked.connect(self._on_process)
        self.btn_cancel.clicked.connect(self._on_cancel)
        self.btn_save.clicked.connect(self._on_save_results)
        self.actions_bar.connect_reset(self.reset_tab, self._has_work)

        right = QSplitter(Qt.Orientation.Vertical, self._main_split)
        plot_panel = QWidget(right)
        pl = QVBoxLayout(plot_panel)
        pl.setContentsMargins(6, 6, 6, 0)
        nav = QHBoxLayout()
        self._view_group = QButtonGroup(self)
        self._view_buttons: dict[str, QToolButton] = {}
        for key, text in (("data", "Data"), ("spectra", "Spectra"), ("fit", "Fit"), ("residuals", "Residuals"),
                          ("species", "Species vs pH"), ("species_volume", "Species vs volume")):
            b = QToolButton(plot_panel)
            b.setText(text)
            b.setCheckable(True)
            b.setAutoRaise(True)
            b.setObjectName("plotView")
            b.clicked.connect(lambda _c=False, k=key: self.show_view(k))
            self._view_group.addButton(b)
            self._view_buttons[key] = b
            nav.addWidget(b)
        nav.addStretch(1)
        self.lbl_shown = QLabel("Signal shown", plot_panel)
        nav.addWidget(self.lbl_shown)
        self.combo_shown = QComboBox(plot_panel)
        self.combo_shown.setToolTip("The wavelength or resonance drawn. Changing it keeps the fit; the signals "
                                    "included in the fit are chosen in Data and signals.")
        self.combo_shown.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.combo_shown.activated.connect(lambda _i: self.known_panel.set_shown(int(self.combo_shown.currentData())))
        nav.addWidget(self.combo_shown)
        self.btn_export_png = QToolButton(plot_panel)
        self.btn_export_png.setText("Export PNG…")
        self.btn_export_png.setToolTip("Save this plot for publication (white background, 300 dpi).")
        self.btn_export_png.clicked.connect(self._on_export_png)
        self.canvas_main = MplCanvas(plot_panel)
        self.toolbar = NavigationToolbar(self.canvas_main, plot_panel)
        nav.addWidget(self.toolbar)
        nav.addWidget(self.btn_export_png)
        pl.addLayout(nav)
        pl.addWidget(self.canvas_main, 1)
        # Results | Signals | Diagnostics | Console (shared workspace). The pKa table of
        # this module (pKa₁ = first deprotonation, values entered when nothing is fitted)
        # is the parameter table here; the workspace adds status, statistics, checks,
        # full report and the reproducible workbook.
        self.diagnostics = DiagnosticsPanel(right, stability_toggle=False)
        self.log = self.diagnostics.log
        self.bottom_tabs = self.diagnostics.tabs
        self._setup_results_workspace(extra_widget=self._build_result_panel(),
                                      result_adapter=self._relabelled_result)
        self.diagnostics.set_parameter_table_visible(False)
        self.diagnostics.set_use_fitted_handler(None)  # "Use fitted pKa as starting values" is in the panel
        self.bottom_tabs.insertTab(1, self._build_signals_panel(), "Signals")
        right.addWidget(plot_panel)
        right.addWidget(self.diagnostics)
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 2)
        self._right_split = right
        self._main_split.addWidget(left_scroll)
        self._main_split.addWidget(right)
        self._main_split.setStretchFactor(0, 0)
        self._main_split.setStretchFactor(1, 1)
        setup_left_panel(self, self._main_split, left_scroll, self.actions_bar)
        self._apply_local_style()
        return page

    # ---- data ------------------------------------------------------------------------
    def _build_data_group(self, parent: QWidget, layout: QVBoxLayout) -> None:
        g = QGroupBox("Data", parent)
        self._data_group = g
        v = QVBoxLayout(g)
        v.setContentsMargins(8, 6, 8, 8)
        v.setSpacing(6)
        row = QHBoxLayout()
        self.btn_import_data = QPushButton("Import data…", g)
        self.btn_import_data.setToolTip("A CSV, TXT or Excel table with the volume added and the measured pH or potential.")
        self.btn_import_data.clicked.connect(self._on_import_data)
        row.addWidget(self.btn_import_data)
        self.combo_sheet = QComboBox(g)
        self.combo_sheet.setToolTip("Sheet of the workbook")
        self.combo_sheet.activated.connect(lambda _i: self._on_sheet_chosen())
        row.addWidget(self.combo_sheet)
        row.addStretch(1)
        v.addLayout(row)
        self.lbl_source = QLabel("No data yet.", g)
        self.lbl_source.setWordWrap(True)
        set_text_kind(self.lbl_source, "muted")
        v.addWidget(self.lbl_source)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.addWidget(QLabel("Volume added", g), 0, 0)
        self.combo_volume_col = QComboBox(g)
        self.combo_volume_col.setToolTip("Column with the volume of titrant added at each point.")
        grid.addWidget(self.combo_volume_col, 0, 1)
        self.combo_volume_unit = QComboBox(g)
        for unit in ("mL", "µL", "L"):
            self.combo_volume_unit.addItem(unit, unit)
        self.combo_volume_unit.setToolTip("Unit of that column; the core works in mL.")
        grid.addWidget(self.combo_volume_unit, 0, 2)
        grid.addWidget(QLabel("Measured response", g), 1, 0)
        self.combo_response_col = QComboBox(g)
        self.combo_response_col.setToolTip("Column with the response measured after each addition.")
        grid.addWidget(self.combo_response_col, 1, 1)
        self.combo_response_kind = QComboBox(g)
        for key, text in RESPONSES:
            self.combo_response_kind.addItem(text, key)
        self.combo_response_kind.setToolTip(
            "pH: read from a calibrated pH meter. pH*: read in a mixed or non-aqueous solvent with an "
            "electrode calibrated in water (the constants are then apparent). E (mV): raw electrode "
            "potential; the Conditions tab says how it is converted.")
        grid.addWidget(self.combo_response_kind, 1, 2)
        for combo in (self.combo_volume_unit, self.combo_response_kind):
            combo.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            combo.setMinimumContentsLength(6)
        for combo in (self.combo_volume_col, self.combo_response_col):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(8)
            combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        grid.setColumnStretch(1, 1)
        v.addLayout(grid)
        self.lbl_data_summary = QLabel("", g)
        self.lbl_data_summary.setWordWrap(True)
        v.addWidget(self.lbl_data_summary)
        for combo in (self.combo_volume_col, self.combo_response_col):
            combo.activated.connect(lambda _i: self._on_columns_chosen())
        for combo in (self.combo_volume_unit, self.combo_response_kind):
            combo.activated.connect(lambda _i: self._on_edited("data"))
        layout.addWidget(g)

    # ---- conditions ------------------------------------------------------------------
    def _build_conditions_page(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(8, 8, 8, 8)
        self.conditions_stack = QStackedWidget(page)
        v.addWidget(self.conditions_stack)
        v.addStretch(1)

        tit = QWidget()
        tv = QVBoxLayout(tit)
        tv.setContentsMargins(0, 0, 0, 0)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        self.spin_v0 = _spin(0.001, 1.0e5, 20.0, 3, 1.0, "mL")
        self.spin_v0.setToolTip("Volume of the sample in the cell before any titrant is added.")
        form.addRow("Sample volume V₀", self.spin_v0)
        self.edit_conc = _sci_edit(1.0e-3)
        self.edit_conc.setToolTip("Total concentration of the analyte in the sample (all its forms), in mol/L.")
        self.lbl_conc = QLabel("Analyte total concentration (M)")
        form.addRow(self.lbl_conc, self.edit_conc)
        self.edit_strong_acid = _sci_edit(0.0)
        self.edit_strong_acid.setToolTip(
            "Strong acid (e.g. HCl) added to the sample before titrating, in mol/L of the sample; 0 "
            "if none. Its anion enters the charge balance as a spectator.")
        form.addRow("Strong acid added to the sample (M)", self.edit_strong_acid)
        self.combo_titrant = QComboBox()
        for key, text in TITRANTS:
            self.combo_titrant.addItem(text, key)
        form.addRow("Titrant", self.combo_titrant)
        self.edit_titrant_conc = _sci_edit(0.1)
        self.edit_titrant_conc.setToolTip("Concentration of the titrant, in mol/L.")
        form.addRow("Titrant concentration (M)", self.edit_titrant_conc)
        self.spin_temp = _spin(-20.0, 150.0, 25.0, 1, 1.0, "°C")
        form.addRow("Temperature", self.spin_temp)
        self.spin_pkw = _spin(5.0, 25.0, 14.0, 3, 0.01)
        self.spin_pkw.setToolTip("Ionic product of the medium, pKw = −log Kw (14.00 for water at 25 °C).")
        form.addRow("pKw of the medium", self.spin_pkw)
        tv.addLayout(form)
        self.group_calibration = QGroupBox("Electrode: from potential to pH", tit)
        cg = QVBoxLayout(self.group_calibration)
        self.lbl_calibration = QLabel(
            "HM fit relates the potential to pH with the Nernst form <b>E = E₀ + s·pH</b> and fits "
            "the potentials (residuals in mV). Enter E₀ and s from a calibration, or fit them "
            "together with the pKa.", self.group_calibration)
        self.lbl_calibration.setWordWrap(True)
        cg.addWidget(self.lbl_calibration)
        self.radio_cal_fixed = QRadioButton("Use the calibration below (E₀ and s fixed)", self.group_calibration)
        self.radio_cal_fit = QRadioButton("Fit E₀ and s with the pKa (starting from the values below)", self.group_calibration)
        self.radio_cal_fixed.setChecked(True)
        cg.addWidget(self.radio_cal_fixed)
        cg.addWidget(self.radio_cal_fit)
        cf = QFormLayout()
        self.edit_e0 = QLineEdit()
        self.edit_e0.setPlaceholderText("e.g. 400")
        self.edit_e0.setMaximumWidth(130)
        cf.addRow("E₀ (mV)", self.edit_e0)
        srow = QHBoxLayout()
        self.edit_slope = QLineEdit("-59.16")
        self.edit_slope.setMaximumWidth(130)
        srow.addWidget(self.edit_slope)
        self.btn_nernst = QPushButton("Nernstian at T")
        self.btn_nernst.setToolTip("−(RT·ln 10)/F at the temperature above (−59.16 mV at 25 °C).")
        self.btn_nernst.clicked.connect(self._set_nernst_slope)
        srow.addWidget(self.btn_nernst)
        srow.addStretch(1)
        cf.addRow("s (mV per pH)", srow)
        cg.addLayout(cf)
        self.lbl_calibration_check = QLabel("", self.group_calibration)
        self.lbl_calibration_check.setWordWrap(True)
        set_text_kind(self.lbl_calibration_check, "muted")
        cg.addWidget(self.lbl_calibration_check)
        tv.addWidget(self.group_calibration)
        self.lbl_phstar = QLabel(
            "pH* readings are used as measured. The constants obtained are apparent values for that "
            "medium; set its pKw above.", tit)
        self.lbl_phstar.setWordWrap(True)
        set_text_kind(self.lbl_phstar, "muted")
        tv.addWidget(self.lbl_phstar)
        self.conditions_stack.addWidget(tit)

        sim = QWidget()
        sf = QFormLayout(sim)
        sf.setContentsMargins(0, 0, 0, 0)
        self.spin_ph_min = _spin(-2.0, 16.0, 0.0, 2, 0.5)
        self.spin_ph_max = _spin(-2.0, 16.0, 14.0, 2, 0.5)
        sf.addRow("pH from", self.spin_ph_min)
        sf.addRow("pH to", self.spin_ph_max)
        note = QLabel("Fractions do not depend on the total concentration of the analyte (they are "
                      "ratios at a given pH), so none is needed here.")
        note.setWordWrap(True)
        set_text_kind(note, "muted")
        sf.addRow(note)
        self.conditions_stack.addWidget(sim)

        for w in (self.spin_v0, self.spin_temp, self.spin_pkw, self.spin_ph_min, self.spin_ph_max):
            w.valueChanged.connect(lambda _v: self._on_edited("conditions"))
        for e in (self.edit_conc, self.edit_strong_acid, self.edit_titrant_conc, self.edit_e0, self.edit_slope):
            e.editingFinished.connect(lambda: self._on_edited("conditions"))
        self.combo_titrant.activated.connect(lambda _i: self._on_edited("conditions"))
        self.radio_cal_fixed.toggled.connect(lambda _c: self._on_edited("conditions"))
        return page

    # ---- chemistry -------------------------------------------------------------------
    def _build_chemistry_page(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(6)
        top = QHBoxLayout()
        self.btn_template = QToolButton(page)
        self.btn_template.setText("Start from an example")
        self.btn_template.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        from PySide6.QtWidgets import QMenu

        menu = QMenu(self.btn_template)
        for t in chem.TEMPLATES:
            menu.addAction(f"{t.label}   ({t.note})", lambda k=t.key: self.use_template(k))
        self.btn_template.setMenu(menu)
        top.addWidget(self.btn_template)
        top.addStretch(1)
        v.addLayout(top)
        grid = QGridLayout()
        grid.addWidget(QLabel("Fully deprotonated form"), 0, 0)
        self.edit_name = QLineEdit("L")
        self.edit_name.setMaximumWidth(70)
        self.edit_name.setToolTip("Symbol of the form without exchangeable protons (L, A, B...).")
        grid.addWidget(self.edit_name, 0, 1)
        grid.addWidget(QLabel("charge"), 0, 2)
        self.spin_charge = QSpinBox()
        self.spin_charge.setRange(-6, 6)
        self.spin_charge.setValue(-2)
        self.spin_charge.setToolTip("Charge of that form; the others follow (+1 per proton).")
        grid.addWidget(self.spin_charge, 0, 3)
        grid.addWidget(QLabel("Exchangeable protons"), 1, 0)
        self.spin_protons = QSpinBox()
        self.spin_protons.setRange(1, 6)
        self.spin_protons.setValue(2)
        grid.addWidget(self.spin_protons, 1, 1)
        self.lbl_species = QLabel("")
        grid.addWidget(self.lbl_species, 1, 2, 1, 3)
        grid.setColumnStretch(4, 1)
        v.addLayout(grid)
        self.table_eq = QTableWidget(0, 3, page)
        self.table_eq.setHorizontalHeaderLabels(["Constant · reaction", "pKa", "Technical (core)"])
        self.table_eq.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table_eq.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        hh = self.table_eq.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table_eq.horizontalHeaderItem(2).setToolTip(
            "HM fit core identifier of this constant and the cumulative protonation constant it is computed from.")
        self.table_eq.verticalHeader().setVisible(False)
        self.table_eq.setEditTriggers(QAbstractItemView.EditTrigger.AllEditTriggers)
        self.table_eq.itemChanged.connect(self._on_eq_item_changed)
        v.addWidget(self.table_eq)
        self.lbl_order = QLabel("")
        self.lbl_order.setWordWrap(True)
        v.addWidget(self.lbl_order)
        self.lbl_check = QLabel("")
        self.lbl_check.setWordWrap(True)
        set_text_kind(self.lbl_check, "muted")
        v.addWidget(self.lbl_check)
        self.lbl_convention = QLabel(
            "pKa₁ is the first deprotonation of the fully protonated form, pKa₂ the second, and so on, so "
            "pKa normally increase down the table. They are macroscopic constants: the model distinguishes "
            "protonation states, not sites, so each pKa belongs to a protonation step. Technical detail: the "
            "HM fit core stores cumulative constants (L + n H⁺ ⇌ HₙL, log βₙ) and numbers its pKa from L "
            "upward; the last column gives that identifier.")
        self.lbl_convention.setWordWrap(True)
        set_text_kind(self.lbl_convention, "muted")
        v.addWidget(self.lbl_convention)
        v.addStretch(1)
        self.edit_name.editingFinished.connect(lambda: self._on_chemistry_shape_changed())
        self.spin_charge.valueChanged.connect(lambda _v: self._on_chemistry_shape_changed())
        self.spin_protons.valueChanged.connect(lambda _v: self._on_chemistry_shape_changed())
        return page

    # ---- parameters ------------------------------------------------------------------
    def _build_parameters_page(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(8, 8, 8, 8)
        intro = QLabel("Choose what the fit adjusts. Everything else is used exactly as entered.")
        intro.setWordWrap(True)
        set_text_kind(intro, "muted")
        heading = QHBoxLayout()
        heading.addWidget(intro, 1)
        v.addLayout(heading)
        self.table_params = ParameterTable(0, 5, page)
        heading.addWidget(self.table_params.expand_button("acid"))
        self.table_params.setHorizontalHeaderLabels(["Fit", "Parameter", "Starting value", "Min", "Max"])
        hh = self.table_params.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table_params.verticalHeader().setVisible(False)
        self.table_params.itemChanged.connect(self._on_param_item_changed)
        v.addWidget(self.table_params)
        self.lbl_param_note = QLabel("")
        self.lbl_param_note.setWordWrap(True)
        set_text_kind(self.lbl_param_note, "muted")
        v.addWidget(self.lbl_param_note)
        v.addStretch(1)
        return page

    # ---- result ----------------------------------------------------------------------
    def _build_result_panel(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(8, 6, 8, 6)
        v.setSpacing(4)
        head = QHBoxLayout()
        self.lbl_result_status = QLabel("")
        f = self.lbl_result_status.font()
        f.setBold(True)
        self.lbl_result_status.setFont(f)
        head.addWidget(self.lbl_result_status)
        self.lbl_metrics = QLabel("")
        head.addWidget(self.lbl_metrics, 1)
        v.addLayout(head)
        self.lbl_source_constants = QLabel("")
        self.lbl_source_constants.setWordWrap(True)
        v.addWidget(self.lbl_source_constants)
        self.table_result = QTableWidget(0, 6, page)
        self.table_result.setHorizontalHeaderLabels(["Constant · equilibrium", "pKa", "± SE (1σ)", "95 % interval", "Technical (core, from log β)"])
        hh = self.table_result.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table_result.verticalHeader().setVisible(False)
        self.table_result.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        v.addWidget(self.table_result, 1)
        self.lbl_result_notes = QLabel("")
        self.lbl_result_notes.setWordWrap(True)
        v.addWidget(self.lbl_result_notes)
        row = QHBoxLayout()
        self.lbl_read = QLabel("Fractions at pH")
        row.addWidget(self.lbl_read)
        self.spin_read_ph = _spin(-2.0, 16.0, 7.0, 2, 0.1)
        self.spin_read_ph.valueChanged.connect(lambda _v: self._refresh_readout())
        row.addWidget(self.spin_read_ph)
        self.lbl_readout = QLabel("")
        row.addWidget(self.lbl_readout, 1)
        self.btn_use_fitted = QPushButton("Use fitted pKa as starting values")
        self.btn_use_fitted.setToolTip("Copy the fitted pKa into the Equilibria table (for a new fit or a simulation).")
        self.btn_use_fitted.clicked.connect(self._on_use_fitted)
        row.addWidget(self.btn_use_fitted)
        v.addLayout(row)
        return page

    def _build_signals_panel(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(8, 6, 8, 6)
        v.setSpacing(4)
        self.lbl_signals_head = QLabel("")
        self.lbl_signals_head.setWordWrap(True)
        v.addWidget(self.lbl_signals_head)
        self.table_signals = QTableWidget(0, 3, page)
        self.table_signals.verticalHeader().setVisible(False)
        self.table_signals.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table_signals.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table_signals.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table_signals.cellClicked.connect(self._on_signal_row_clicked)
        v.addWidget(self.table_signals, 1)
        return page

    def _apply_local_style(self) -> None:
        t = current_tokens()
        self.setStyleSheet(
            f"QFrame#startCard {{ border: 1px solid {t.border}; border-radius: 10px; background: {t.base}; }}"
            f"QToolButton#plotView {{ padding: 3px 9px; border: 1px solid transparent; border-radius: 4px; }}"
            f"QToolButton#plotView:checked {{ border: 1px solid {t.accent}; color: {t.accent}; font-weight: 600; }}"
        )

    def _on_theme(self, _tokens=None) -> None:
        self._apply_local_style()
        self._refresh_all()

    # =================================================================== modes
    def start(self, mode: str, *, keep_project: bool = False) -> None:
        if not keep_project:
            self.project = AcidBaseProject(mode=mode)
            if mode in ("simulation", *KNOWN_MODES):
                self.project.chemistry = Chemistry.from_template("diprotic")
            self._df = None
            self._sheets = []
            self._last_result = None
            self._result_stale = False
            self.diagnostics.clear_result_status()
        self.project.mode = mode
        self._push_project_to_ui()
        self.stack.setCurrentIndex(1)
        if mode == "simulation":
            self.sections.setCurrentIndex(1)
            self.show_view("species")
        else:
            self.show_view("data")
        if mode in KNOWN_MODES:
            t = kp.TEXT[mode]
            self.log.info(f"{t.name}: import a table of {t.signal.lower()} at known pH (one row per sample), "
                          f"or hand the data over from the {t.name if mode == kp.NMR else 'Spectroscopy'} tab.")
        else:
            self.log.info("Simulation: enter the pKa; the distribution follows." if mode == "simulation"
                          else "Titration: import the data (volume added and pH or potential).")

    def _is_sim(self) -> bool:
        return self.project.mode == "simulation"

    def _is_known(self) -> bool:
        return self.project.mode in KNOWN_MODES

    def _known(self):
        return self.project.known_ph() if self._is_known() else None

    # =================================================================== UV-Vis / NMR entry points
    def open_known_ph_data(self, technique: str, df: pd.DataFrame, *, source_path: str = "", sheet: str = "",
                           roles: dict[str, str] | None = None, fit_labels: list[str] | None = None,
                           origin_module: str = "", scale: str | None = None, missing_ph: bool = False,
                           pairing: dict | None = None, **_extra) -> None:
        """'Determine pKa with these data': start a UV-Vis or NMR analysis with a table handed over
        by another module (file, sheet, signals and their selection already known)."""
        self.start(technique)
        self.known_panel.load_dataframe(df, source_path=source_path, sheet=sheet, roles=roles,
                                        fit_labels=fit_labels, origin_module=origin_module, scale=scale,
                                        pairing=pairing)
        m = self._known()
        self._go_to_step("data")
        if m is not None and m.pairing:
            (self.log.warning if m.pairing_pending else self.log.info)(f"Pairing of the conditions: {m.pairing}")
        if m is not None and m.pairing_pending:
            self._go_to_step("data")
            QTimer.singleShot(0, self, self.known_panel.focus_samples)
            return
        if m is not None:
            self.log.info(f"Data from the {origin_module or 'other'} tab: {m.n_samples} samples with {m.scale}, "
                          f"{m.n_channels} {kp.TEXT[technique].channels} ({sum(m.fit_channels)} included in the fit).")
        if missing_ph or (m is not None and not m.n_samples):
            self.log.warning("The pH of the samples was not found with the data: type it in Samples, or assign "
                             "the column that holds it.")
            self._go_to_step("data")
            QTimer.singleShot(0, self, self.known_panel.focus_samples)

    def load_known_ph_file(self, technique: str, path: str, sheet: str | None = None) -> bool:
        if self.project.mode != technique:
            self.start(technique)
        ok = self.known_panel.load_file(path, sheet)
        if ok:
            self._go_to_step("data")
        return ok

    def open_in_potentiometry(self, path: str, sheet: str = "") -> None:
        """The UV-Vis/NMR file is a titration: open it, unchanged, as a potentiometric titration."""
        self.start("titration")
        if self.load_data_file(path, sheet or None):
            self.log.info(f"{Path(path).name} opened as a potentiometric titration.")

    def _on_known_changed(self, kind: str) -> None:
        if kind == "data":
            m = self.known_panel.measurement
            p = self.project
            if m is not None and not any(x is m for x in p.known_ph_measurements):
                p.known_ph_measurements = [x for x in p.known_ph_measurements if x.technique != m.technique] + [m]
                p.name = m.name or p.name
            self._rebuild_param_table()
        self._fill_shown_combo()
        if kind == "shown":
            self._refresh_signals_table()
            self._redraw_timer.start()
            return
        self._refresh_all()

    def _fill_shown_combo(self) -> None:
        m = self._known()
        combo = self.combo_shown
        combo.blockSignals(True)
        combo.clear()
        if m is not None:
            for j in kp.channel_order(m.channel_labels, m.channel_values):
                mark = "" if m.fit_channels[j] else "  (not in the fit)"
                combo.addItem(m.channel_labels[j] + mark, j)
            combo.setCurrentIndex(max(0, combo.findData(m.shown_channel)))
        combo.blockSignals(False)
        visible = m is not None and m.n_channels > 0
        combo.setVisible(visible)
        self.lbl_shown.setVisible(visible)

    def _apply_mode_visibility(self) -> None:
        sim = self._is_sim()
        known = self._is_known()
        self._steps_holder.setCurrentIndex(1 if sim else 2 if known else 0)
        self._data_group.setVisible(not sim and not known)
        self.known_panel.setVisible(known)
        self.sections.setTabVisible(0, not known)
        self.sections.setTabVisible(2, not sim)
        self.sections.setTabText(0, "pH range" if sim else "Conditions")
        self.conditions_stack.setCurrentIndex(1 if sim else 0)
        for key in ("data", "fit", "residuals"):
            self._view_buttons[key].setVisible(not sim)
        self._view_buttons["species_volume"].setVisible(not sim and not known)
        self._view_buttons["spectra"].setVisible(self.project.mode == kp.UVVIS)
        if known:
            t = kp.TEXT[self.project.mode]
            self.lbl_mode.setText(f"{t.name} at known pH · fit of pKa shared by the {t.channels} included")
        else:
            self.lbl_mode.setText("Simulation with known pKa · no data, no fit" if sim
                                  else "Potentiometric titration · fit of pKa")
        self.btn_use_fitted.setVisible(not sim)
        self.table_eq.horizontalHeaderItem(1).setText("pKa" if sim else "pKa (start)")
        self.bottom_tabs.setTabVisible(1, known)
        self.lbl_shown.setVisible(known)
        self.combo_shown.setVisible(known)

    # =================================================================== project <-> UI
    def _push_project_to_ui(self) -> None:
        p = self.project
        self._syncing = True
        try:
            c = p.chemistry
            self.edit_name.setText(c.name)
            self.spin_charge.setValue(int(c.base_charge))
            self.spin_protons.setValue(max(1, c.n_protons))
            self.spin_temp.setValue(p.medium.temperature_c)
            self.spin_pkw.setValue(p.medium.pkw)
            self.spin_ph_min.setValue(p.simulation.pH_min)
            self.spin_ph_max.setValue(p.simulation.pH_max)
            t = p.titrations[0] if p.titrations else Titration()
            self.spin_v0.setValue(t.initial_volume_mL)
            self.edit_conc.setText(f"{t.analyte_concentration_M:g}")
            self.edit_strong_acid.setText(f"{t.strong_acid_added_M:g}")
            self.combo_titrant.setCurrentIndex(max(0, self.combo_titrant.findData(t.titrant_type)))
            self.edit_titrant_conc.setText(f"{t.titrant_concentration_M:g}")
            self.combo_volume_unit.setCurrentIndex(max(0, self.combo_volume_unit.findData(t.volume_unit)))
            self.combo_response_kind.setCurrentIndex(max(0, self.combo_response_kind.findData(t.response_kind)))
            self.radio_cal_fit.setChecked(t.calibration.mode == "fit")
            self.radio_cal_fixed.setChecked(t.calibration.mode != "fit")
            self.edit_e0.setText("" if t.calibration.e0_mV is None else f"{t.calibration.e0_mV:g}")
            slope = t.calibration.slope_mV
            if slope is None:   # Nernstian at the project temperature until the user enters one
                slope = round(chem.nernst_slope_mV(p.medium.temperature_k), 2)
            self.edit_slope.setText(f"{slope:g}")
            self._fill_column_combos()
        finally:
            self._syncing = False
        if self._is_known():
            self.known_panel.attach(self._known(), self.project.mode)
            self._fill_shown_combo()
        self._apply_mode_visibility()
        self._rebuild_eq_table()
        self._rebuild_param_table()
        self._refresh_all()

    def _read_ui_into_project(self) -> None:
        p = self.project
        c = p.chemistry
        c.name = self.edit_name.text().strip() or "L"
        c.base_charge = int(self.spin_charge.value())
        p.medium.temperature_c = float(self.spin_temp.value())
        p.medium.pkw = float(self.spin_pkw.value())
        p.simulation.pH_min = float(self.spin_ph_min.value())
        p.simulation.pH_max = float(self.spin_ph_max.value())
        if not p.titrations:
            return
        t = p.titrations[0]
        t.initial_volume_mL = float(self.spin_v0.value())
        t.analyte_concentration_M = _float_or_none(self.edit_conc.text()) or 0.0
        t.strong_acid_added_M = _float_or_none(self.edit_strong_acid.text()) or 0.0
        t.titrant_type = str(self.combo_titrant.currentData() or "base")
        t.titrant_concentration_M = _float_or_none(self.edit_titrant_conc.text()) or 0.0
        t.volume_unit = str(self.combo_volume_unit.currentData() or "mL")
        t.response_kind = str(self.combo_response_kind.currentData() or "pH")
        t.calibration = Calibration(mode="fit" if self.radio_cal_fit.isChecked() else "fixed",
                                    e0_mV=_float_or_none(self.edit_e0.text()),
                                    slope_mV=_float_or_none(self.edit_slope.text()))

    def _on_edited(self, where: str) -> None:
        if self._syncing:
            return
        self._read_ui_into_project()
        if where in ("data", "conditions", "chemistry", "parameters") and self._last_result is not None:
            if not self._result_stale:
                self.log.info("Inputs changed after the fit: the result is out of date until the next fit.")
            self._result_stale = True
        if where == "data":
            self._update_data_summary()
        if where in ("conditions", "data"):
            self._rebuild_param_table()
        self._refresh_all()

    # =================================================================== data
    def _on_import_data(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import titration data", "", "Tables (*.csv *.txt *.xlsx *.xls);;All files (*)")
        if path:
            self.load_data_file(path)

    def load_data_file(self, path: str, sheet: str | None = None, *, volume_column: str = "",
                       response_column: str = "") -> bool:
        """Read a table and propose its volume and response columns (by name)."""
        try:
            sheets: list[str] = []
            if Path(path).suffix.lower() in {".xlsx", ".xls"}:
                sheets = [str(s) for s in pd.ExcelFile(path).sheet_names]
                sheet = sheet if sheet in sheets else (sheets[0] if sheets else None)
            from hmfit_core.run_acid_base import _read_table

            df = _read_table(path, sheet if sheets else None)
        except Exception as exc:
            QMessageBox.warning(self, "Import data", f"Could not read {Path(path).name}:\n{exc}")
            return False
        self._df = df
        self._sheets = sheets
        if not self.project.titrations:
            self.project.titrations.append(Titration())
        t = self.project.titrations[0]
        t.source_path = str(path)
        t.source_sheet = str(sheet or "")
        t.name = Path(path).stem + (f" · {sheet}" if sheets and len(sheets) > 1 else "")
        from hmfit_gui_qt.tabs.acid_base_tab import (
            _guess_volume_unit_from_name,
            _signal_column_score,
            _volume_column_score,
        )

        cols = [str(c) for c in df.columns]
        vol = volume_column if volume_column in cols else max(cols, key=_volume_column_score, default="")
        if vol and _volume_column_score(vol) <= 0:
            vol = cols[0] if cols else ""
        scored = [(c, *_signal_column_score(c)) for c in cols if c != vol]
        resp = response_column if response_column in cols else ""
        kind = None
        if not resp and scored:
            best = max(scored, key=lambda item: item[1])
            resp, kind = (best[0], best[2]) if best[1] > 0 else (scored[0][0], None)
        t.volume_column, t.response_column = vol, resp
        unit = _guess_volume_unit_from_name(vol)
        if unit:
            t.volume_unit = unit
        if kind:
            t.response_kind = kind
        self._extract_columns()
        self.log.info(f"Data: {Path(path).name}{' › ' + sheet if sheet and sheets else ''} — volume «{vol}» "
                      f"({t.volume_unit}), response «{resp}» ({t.response_kind}). Check them in Data.")
        self._syncing = True
        self.combo_volume_unit.setCurrentIndex(max(0, self.combo_volume_unit.findData(t.volume_unit)))
        self.combo_response_kind.setCurrentIndex(max(0, self.combo_response_kind.findData(t.response_kind)))
        self._syncing = False
        self._fill_column_combos()
        if self._last_result is not None:
            self._result_stale = True
        self._update_data_summary()
        self._rebuild_param_table()
        self._refresh_all()
        self.show_view("data")
        return True

    def _fill_column_combos(self) -> None:
        cols = [str(c) for c in self._df.columns] if self._df is not None else []
        t = self.project.titrations[0] if self.project.titrations else None
        self._syncing, was = True, self._syncing
        try:
            for combo, current in ((self.combo_volume_col, t.volume_column if t else ""),
                                   (self.combo_response_col, t.response_column if t else "")):
                combo.clear()
                for c in cols:
                    combo.addItem(c, c)
                if current and combo.findData(current) < 0:
                    combo.addItem(current, current)
                combo.setCurrentIndex(max(0, combo.findData(current)))
            self.combo_sheet.clear()
            for s in self._sheets:
                self.combo_sheet.addItem(s, s)
            self.combo_sheet.setVisible(len(self._sheets) > 1)
            if t and t.source_sheet:
                self.combo_sheet.setCurrentIndex(max(0, self.combo_sheet.findData(t.source_sheet)))
        finally:
            self._syncing = was

    def _on_sheet_chosen(self) -> None:
        t = self.project.titrations[0] if self.project.titrations else None
        if t is None or not t.source_path:
            return
        self.load_data_file(t.source_path, str(self.combo_sheet.currentData() or ""))

    def _on_columns_chosen(self) -> None:
        if self._syncing or not self.project.titrations:
            return
        t = self.project.titrations[0]
        t.volume_column = str(self.combo_volume_col.currentData() or "")
        t.response_column = str(self.combo_response_col.currentData() or "")
        from hmfit_gui_qt.tabs.acid_base_tab import _signal_column_score

        _score, kind = _signal_column_score(t.response_column)
        if kind:
            t.response_kind = kind
            self._syncing = True
            self.combo_response_kind.setCurrentIndex(max(0, self.combo_response_kind.findData(kind)))
            self._syncing = False
        self._extract_columns()
        self._on_edited("data")

    def _extract_columns(self) -> None:
        t = self.project.titrations[0]
        if self._df is None or not t.volume_column or not t.response_column:
            return
        v = pd.to_numeric(self._df[t.volume_column], errors="coerce").to_numpy(float)
        y = pd.to_numeric(self._df[t.response_column], errors="coerce").to_numpy(float)
        ok = np.isfinite(v) & np.isfinite(y)
        t.volumes = v[ok].tolist()
        t.response = y[ok].tolist()
        t.included = [True] * int(ok.sum())
        self._dropped_rows = int((~ok).sum())

    def _update_data_summary(self) -> None:
        t = self.project.titrations[0] if self.project.titrations else None
        c = semantic_colors(self)
        if t is None or not t.n_points:
            self.lbl_source.setText("No data yet. Import a table with the volume added and the measured pH or potential.")
            self.lbl_data_summary.setText("")
            return
        src = Path(t.source_path).name if t.source_path else "data in the project"
        if t.source_sheet:
            src += f" › {t.source_sheet}"
        self.lbl_source.setText(f"<b>{_esc(t.name)}</b> · {_esc(src)}")
        v = np.asarray(t.volumes_mL)
        y = np.asarray(t.response)
        unit = "mV" if t.response_kind == "mV" else t.response_kind
        dropped = getattr(self, "_dropped_rows", 0)
        extra = f" · {dropped} non-numeric rows skipped" if dropped else ""
        same = t.volume_column and t.volume_column == t.response_column
        warn = f"<br><span style='color:{c.error}'>Volume and response are the same column.</span>" if same else ""
        mono = "" if np.all(np.diff(v) >= 0) else f"<br><span style='color:{c.warn}'>Volumes are not in increasing order.</span>"
        self.lbl_data_summary.setText(
            f"{t.n_points} points · {v.min():.4g}–{v.max():.4g} mL"
            f"{' (converted from ' + t.volume_unit + ')' if t.volume_unit != 'mL' else ''} · "
            f"{unit} {y.min():.4g}–{y.max():.4g}{extra}{warn}{mono}")

    # =================================================================== chemistry
    def use_template(self, key: str) -> None:
        self.project.chemistry = Chemistry.from_template(key)
        t = chem.template(key)
        self._syncing = True
        self.edit_name.setText(t.name)
        self.spin_charge.setValue(t.base_charge)
        self.spin_protons.setValue(len(t.pka_steps))
        self._syncing = False
        self.log.info(f"Equilibria from the example “{t.label}”: {t.note}. Values are editable.")
        self._rebuild_eq_table()
        self._on_edited("chemistry")
        self._rebuild_param_table()
        self.sections.setCurrentIndex(1)

    def _on_chemistry_shape_changed(self) -> None:
        if self._syncing:
            return
        c = self.project.chemistry
        c.name = self.edit_name.text().strip() or "L"
        c.base_charge = int(self.spin_charge.value())
        if self.spin_protons.value() != c.n_protons:
            c.set_protons(self.spin_protons.value())
        c.template = "custom"
        self._rebuild_eq_table()
        self._rebuild_param_table()
        self._on_edited("chemistry")

    def _rebuild_eq_table(self) -> None:
        c = self.project.chemistry
        c.normalise()
        rows = chem.constant_rows(c.name, c.base_charge, c.pka_steps)
        tb = self.table_eq
        tb.blockSignals(True)
        tb.setRowCount(len(rows))
        for i, r in enumerate(rows):
            cells = [f"{r.label} · {r.reaction}", f"{r.pka:.4g}", f"core {r.core_name} = {r.relation}"]
            for j, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if j != 1:
                    item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                else:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    item.setToolTip(f"Type {r.label}, the pKa of {r.reaction}.")
                if j == 0:
                    item.setToolTip(f"{r.label}: protonation step {r.step} ({r.reaction})")
                if j == 2:
                    item.setToolTip(f"{r.label} is the core's {r.core_name} = log β{r.core_index + 1} − log β{r.core_index}"
                                    f" (the core numbers from L upward).\nCumulative: "
                                    f"{r.cumulative_reaction}, {r.log_beta_name} = {r.log_beta:.4g}")
                tb.setItem(i, j, item)
        tb.blockSignals(False)
        h = tb.horizontalHeader().height() + sum(tb.rowHeight(i) for i in range(tb.rowCount())) + 4
        tb.setFixedHeight(max(h, 60))
        labels = chem.species_labels(c.name, c.base_charge, c.n_protons)
        self.lbl_species.setText("Species: " + ", ".join(reversed(labels)))
        self._refresh_chemistry_checks()

    def _on_eq_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != 1:
            return
        value = _float_or_none(item.text())
        c = self.project.chemistry
        row = item.row()
        if value is None or not -5 <= value <= 25:
            self.log.warning(f"{chem.step_label(row + 1)}: “{item.text()}” is not a number between −5 and 25; kept "
                             f"{c.pka_steps[row]:g}.")
            self.table_eq.blockSignals(True)
            item.setText(f"{c.pka_steps[row]:.4g}")
            self.table_eq.blockSignals(False)
            return
        c.pka_steps[row] = value
        c.template = "custom"
        self._rebuild_eq_table()
        self._rebuild_param_table()
        self._on_edited("chemistry")

    def _refresh_chemistry_checks(self) -> None:
        c = self.project.chemistry
        col = semantic_colors(self)
        warn = chem.order_warning(c.pka_steps)
        self.lbl_order.setText(f"<span style='color:{col.warn}'>⚠ {_esc(warn)}</span>" if warn else "")
        self.lbl_order.setVisible(bool(warn))
        checks = chem.half_point_check(c.name, c.base_charge, c.pka_steps)
        lines = []
        for h in checks:
            fr = ", ".join(f"{_esc(sp)} {100 * f:.2f} %" for sp, f in zip(h.species, h.fractions))
            pair = f"{_esc(h.species[h.acid])} = {_esc(h.species[h.base])}" if h.pair_equal else "pair not equal ⚠"
            lines.append(f"pH = {h.label} = {h.pH:.2f}: {fr} (sum {100 * sum(h.fractions):.2f} %; {pair})")
        self.lbl_check.setText(
            "Check, fractions of the total analyte computed by the core from log β:<br>" + "<br>".join(lines) +
            "<br>At pH = pKa the two forms of that step are equal; they are 50 % each only when the other "
            "species are negligible (pKa well apart).")

    # =================================================================== parameters
    def _param_rows(self) -> list[tuple[str, str, str, bool, str, str, bool]]:
        """(key, label, start, fit, min, max, editable bounds)."""
        c = self.project.chemistry
        t = self.project.titrations[0] if self.project.titrations else Titration()
        rows = []
        for r, fit, b in zip(chem.constant_rows(c.name, c.base_charge, c.pka_steps), c.fit_steps, c.bounds_steps):
            rows.append((f"pka:{r.step - 1}", f"{r.label} · {r.reaction}", f"{r.pka:.4g}", bool(fit), f"{b[0]:g}", f"{b[1]:g}", True))
        if self._is_known():
            return rows
        rows.append(("conc", "Analyte total concentration (M)", f"{t.analyte_concentration_M:g}", t.fit_analyte_concentration, "", "", False))
        rows.append(("titrant", "Titrant concentration (M)", f"{t.titrant_concentration_M:g}", t.fit_titrant_concentration, "", "", False))
        rows.append(("offset", "Volume offset (mL)", f"{t.volume_offset_mL:g}", t.fit_volume_offset, "", "", False))
        rows.append(("pkw", "pKw of the medium", f"{self.project.medium.pkw:.3f}", t.fit_pkw, "", "", False))
        if t.response_kind == "mV":
            rows.append(("electrode", "Electrode E₀ and s (Conditions)", "as entered", t.calibration.mode == "fit", "", "", False))
        return rows

    def _rebuild_param_table(self) -> None:
        tb = self.table_params
        rows = self._param_rows()
        tb.blockSignals(True)
        tb.setRowCount(len(rows))
        for i, (key, label, start, fit, lo, hi, bounds) in enumerate(rows):
            chk = QTableWidgetItem("")
            chk.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            chk.setCheckState(Qt.CheckState.Checked if fit else Qt.CheckState.Unchecked)
            chk.setData(Qt.ItemDataRole.UserRole, key)
            tb.setItem(i, 0, chk)
            for j, text in ((1, label), (2, start), (3, lo), (4, hi)):
                item = QTableWidgetItem(text)
                editable = bounds and j in (3, 4)
                flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                if editable:
                    flags |= Qt.ItemFlag.ItemIsEditable
                item.setFlags(flags)
                if j >= 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if j == 2 and key.startswith("pka"):
                    item.setToolTip("Edit it in the Equilibria tab.")
                tb.setItem(i, j, item)
        tb.blockSignals(False)
        tb.updateGeometry()
        t = self.project.titrations[0] if self.project.titrations else None
        notes = []
        if self._is_known():
            self.lbl_param_note.setText(self._shared_text())
            return
        if t is not None and t.fit_pkw and (t.fit_analyte_concentration or t.fit_titrant_concentration or t.fit_volume_offset):
            notes.append("pKw fitted with concentrations or the volume offset: these are usually strongly correlated.")
        if t is not None and t.fit_analyte_concentration and t.fit_titrant_concentration:
            notes.append("Both concentrations fitted: a titration fixes only their ratio well.")
        self.lbl_param_note.setText(" ".join(notes))

    def _on_param_item_changed(self, item: QTableWidgetItem) -> None:
        key = str(self.table_params.item(item.row(), 0).data(Qt.ItemDataRole.UserRole) or "")
        p = self.project
        t = p.titrations[0] if p.titrations else None
        if item.column() == 0:
            on = item.checkState() == Qt.CheckState.Checked
            if key.startswith("pka:"):
                p.chemistry.fit_steps[int(key[4:])] = on
            elif t is not None:
                if key == "conc":
                    t.fit_analyte_concentration = on
                elif key == "titrant":
                    t.fit_titrant_concentration = on
                elif key == "offset":
                    t.fit_volume_offset = on
                elif key == "pkw":
                    t.fit_pkw = on
                elif key == "electrode":
                    t.calibration.mode = "fit" if on else "fixed"
                    self._syncing = True
                    self.radio_cal_fit.setChecked(on)
                    self.radio_cal_fixed.setChecked(not on)
                    self._syncing = False
        elif item.column() in (3, 4) and key.startswith("pka:"):
            idx = int(key[4:])
            value = _float_or_none(item.text())
            if value is not None:
                p.chemistry.bounds_steps[idx][item.column() - 3] = value
        if self._last_result is not None:
            self._result_stale = True
        QTimer.singleShot(0, self, self._rebuild_param_table)
        self._refresh_all()

    def _shared_text(self) -> str:
        """What the signals share and what each signal has of its own."""
        m = self._known()
        c = self.project.chemistry
        t = kp.TEXT[self.project.mode]
        species = ", ".join(reversed(chem.species_labels(c.name, c.base_charge, c.n_protons)))
        shared = ", ".join(f"{r.label} ({r.reaction})" for r in chem.constant_rows(c.name, c.base_charge, c.pka_steps))
        n_fit = sum(m.fit_channels) if m is not None else 0
        what = "absorbance" if self.project.mode == kp.UVVIS else "chemical shift"
        return (f"<b>Shared by the {n_fit} {t.channels} included:</b> {shared}.<br>"
                f"<b>Particular to each {t.channel}:</b> the {what} of each species ({species}) at that "
                f"{t.channel}: {c.n_protons + 1} × {n_fit} = {(c.n_protons + 1) * n_fit} values. They are not "
                f"starting values: the core solves them exactly (linear least squares) at every step of the "
                f"fit, and the Signals tab lists them after the fit.")

    def _set_nernst_slope(self) -> None:
        self.edit_slope.setText(f"{chem.nernst_slope_mV(self.spin_temp.value() + 273.15):.2f}")
        self._on_edited("conditions")

    # =================================================================== readiness
    def _issues(self) -> list[Issue]:
        p = self.project
        issues: list[Issue] = []
        c = p.chemistry
        if not c.name or not all(math.isfinite(v) for v in c.pka_steps):
            issues.append(Issue("chemistry", "define the equilibria.", "Go to equilibria", lambda: self._go_to_step("chemistry")))
        if self._is_sim():
            if p.simulation.pH_min >= p.simulation.pH_max:
                issues.append(Issue("conditions", "the pH range must go from a lower to a higher value.",
                                    "Set pH range", lambda: self._go_to_step("conditions")))
            return issues
        if self._is_known():
            return self._known_issues(issues)
        t = p.titrations[0] if p.titrations else None
        if t is None or not t.n_points:
            issues.insert(0, Issue("data", "import the titration: volume added and measured pH or potential.",
                                   "Import data…", self._on_import_data))
            return issues
        if t.volume_column and t.volume_column == t.response_column:
            issues.insert(0, Issue("data", "volume and response are the same column.", "Choose columns",
                                   lambda: self._go_to_step("data")))
        if t.n_points < c.n_protons + 3:
            issues.append(Issue("data", f"{t.n_points} points are too few for {c.n_protons} pKa.", "Import data…", self._on_import_data))
        if t.initial_volume_mL <= 0 or t.analyte_concentration_M <= 0 or t.titrant_concentration_M <= 0:
            issues.append(Issue("conditions", "enter V₀ and the analyte and titrant concentrations (all > 0).",
                                "Enter conditions", lambda: self._go_to_step("conditions")))
        if t.response_kind == "mV":
            if t.calibration.e0_mV is None:
                issues.append(Issue("conditions", "potential data: enter the electrode E₀ (or a starting value to fit it).",
                                    "Electrode calibration", self._go_to_calibration))
            if t.calibration.slope_mV is None:
                issues.append(Issue("conditions", "potential data: enter the electrode slope s (Nernstian: −59.16 mV at 25 °C).",
                                    "Electrode calibration", self._go_to_calibration))
        n_fit = sum(c.fit_steps) + sum([t.fit_analyte_concentration, t.fit_titrant_concentration, t.fit_volume_offset,
                                        t.fit_pkw, t.response_kind == "mV" and t.calibration.mode == "fit"])
        if n_fit == 0:
            issues.append(Issue("parameters", "choose at least one parameter to fit.", "Choose parameters",
                                lambda: self._go_to_step("parameters")))
        for (lo, hi), v, fit in zip(c.bounds_steps, c.pka_steps, c.fit_steps):
            if fit and not lo < v < hi:
                issues.append(Issue("parameters", f"pKa start {v:g} is outside its bounds [{lo:g}, {hi:g}].",
                                    "Choose parameters", lambda: self._go_to_step("parameters")))
                break
        return issues

    def _known_issues(self, issues: list[Issue]) -> list[Issue]:
        m = self._known()
        c = self.project.chemistry
        t = kp.TEXT[self.project.mode]
        panel = self.known_panel
        det = panel.detection
        if m is None:
            issues.insert(0, Issue("data", f"import the {t.signal.lower()} measured at known pH.", "Import data…",
                                   panel._on_import))
            return issues
        if m.sample_concentrations:
            from hmfit_core.acid_base_samples import SampleConcentrationError, resolve

            try:
                resolve(m.sample_concentrations_for(c.name), [c.name], m.n_samples)
            except SampleConcentrationError as exc:
                issues.append(Issue("data", f"concentrations of the samples: {exc}", "Concentrations…",
                                    panel._on_concentrations))
        if det is not None and det.looks_like_titration:
            issues.insert(0, Issue("data", f"this file has a volume and pH but no {t.signal.lower()}: it looks like "
                                           f"a potentiometric titration.", "Open in Potentiometry",
                                   lambda: self.open_in_potentiometry(m.source_path, m.source_sheet)))
            return issues
        if det is not None and det.problems and det.layout == kp.SAMPLES_IN_ROWS and not any(
                "pH or pD" in pr for pr in det.problems):
            issues.insert(0, Issue("data", det.problems[0], "Correct the assignment",
                                   lambda: (self._go_to_step("data"), panel.focus_assignment())))
            return issues
        if m.pairing_pending:
            issues.insert(0, Issue("data", panel.pairing_issue(),
                                   "Check the pairing", lambda: (self._go_to_step("data"), panel.focus_pairing())))
            return issues
        missing = panel._rows.get("missing_ph", 0) if panel._rows else 0
        if not m.n_samples or missing:
            n = missing or "the"
            issues.insert(0, Issue("data", f"enter the {m.scale} of {n} samples (or assign the column that has it).",
                                   f"Enter {m.scale}", lambda: (self._go_to_step("data"), panel.focus_samples())))
            if not m.n_samples:
                return issues
        if not m.n_channels:
            issues.insert(0, Issue("data", f"no {t.channel} to fit: assign at least one signal column.",
                                   "Correct the assignment", lambda: (self._go_to_step("data"), panel.focus_assignment())))
            return issues
        if not any(m.fit_channels):
            issues.append(Issue("data", f"include at least one {t.channel} in the fit.", "Choose signals",
                                lambda: self._go_to_step("data")))
        n_used = sum(m.included)
        if n_used < c.n_protons + 3:
            issues.append(Issue("data", f"{n_used} samples are too few for {c.n_protons} pKa (at least "
                                        f"{c.n_protons + 3}).", "Choose samples", lambda: self._go_to_step("data")))
        if sum(c.fit_steps) == 0:
            issues.append(Issue("parameters", "choose at least one pKa to fit.", "Choose parameters",
                                lambda: self._go_to_step("parameters")))
        for (lo, hi), v, fit in zip(c.bounds_steps, c.pka_steps, c.fit_steps):
            if fit and not lo < v < hi:
                issues.append(Issue("parameters", f"pKa start {v:g} is outside its bounds [{lo:g}, {hi:g}].",
                                    "Choose parameters", lambda: self._go_to_step("parameters")))
                break
        return issues

    def _go_to_step(self, key: str) -> None:
        self.stack.setCurrentIndex(1)
        if key == "data" and self._is_known():
            self._left_scroll.verticalScrollBar().setValue(0)
            self.show_view("data")
            return
        if key == "data":
            self._data_group.setVisible(True)
            inner = getattr(self._data_group, "_collapse_inner", None)
            if inner is not None and inner.isHidden():
                self._data_group._collapse_button.click()
            self._left_scroll.ensureWidgetVisible(self._data_group)
            self.show_view("data")
        elif key == "conditions":
            self.sections.setCurrentIndex(0)
        elif key == "chemistry":
            self.sections.setCurrentIndex(1)
        elif key == "parameters":
            self.sections.setCurrentIndex(2)
        elif key == "results":
            self.diagnostics.show_tab("results")
            self.show_view("species" if self._is_sim() else ("fit" if self._last_result else "data"))
        if key in ("conditions", "chemistry", "parameters"):
            self._left_scroll.ensureWidgetVisible(self.sections)

    def _go_to_calibration(self) -> None:
        self._go_to_step("conditions")
        QTimer.singleShot(0, self, lambda: (self._left_scroll.ensureWidgetVisible(self.edit_slope, 8, 24),
                                      self.edit_e0.setFocus()))

    # =================================================================== refresh
    def _refresh_all(self) -> None:
        m = self._known() if self._is_known() else None
        self._view_buttons["species"].setText(f"Species vs {m.scale if m is not None else 'pH'}")
        if self._is_known():
            rec = self._saved_fit()
            stale = bool(rec is not None and rec.fingerprint and rec.fingerprint != self.project.fit_fingerprint())
            if stale and not self._result_stale:
                self.log.info("Data, signals included or equilibria changed after the fit: the result is out of "
                              "date until the next fit. (Changing the signal shown or the view keeps it.)")
            self._result_stale = stale
        issues = self._issues()
        ready = not issues
        prefix = "To simulate:" if self._is_sim() else "To fit:"
        self.banner.show_issue(issues[0] if issues else None, remaining=len(issues) - 1, prefix=prefix)
        has_result = self._last_result is not None or self._saved_fit() is not None
        self.actions_bar.update_states(
            running=self._is_running, can_process=ready,
            process_hint=(prefix + " " + issues[0].message) if issues else "",
            has_result=self._last_result is not None,
            result_ok=bool(self._last_result and self._last_result.get("success", True)),
        )
        sim = self._is_sim()
        for b in (self.btn_process, self.btn_cancel, self.btn_save):
            b.setVisible(not sim)   # the distribution follows every edit: nothing to run
        self._refresh_steps(issues, has_result)
        self._refresh_signals_table()
        p = self.project
        t = p.titrations[0] if p.titrations else None
        mv = t is not None and t.response_kind == "mV"
        self.group_calibration.setVisible(mv and not self._is_sim())
        self.lbl_phstar.setVisible(t is not None and t.response_kind == "pH*" and not self._is_sim())
        if mv:
            self._refresh_calibration_check(t)
        self._refresh_result_panel()
        self._redraw_timer.start()

    def _refresh_calibration_check(self, t: Titration) -> None:
        cal = t.calibration
        y = np.asarray(t.response, float)
        if cal.e0_mV is None or cal.slope_mV in (None, 0) or not y.size:
            self.lbl_calibration_check.setText("")
            return
        ph = (y - cal.e0_mV) / cal.slope_mV
        self.lbl_calibration_check.setText(
            f"With these values the measured potentials ({y.min():.1f} to {y.max():.1f} mV) correspond to "
            f"pH {ph.min():.2f}–{ph.max():.2f}." + (" E₀ and s will be fitted from here." if cal.mode == "fit" else ""))

    def _refresh_steps(self, issues: list[Issue], has_result: bool) -> None:
        steps = {i.step for i in issues}
        if self._is_known():
            wf = self.workflow_known
            m = self._known()
            t = kp.TEXT[self.project.mode]
            if m is None or not m.n_samples:
                wf.set_step("data", ATTENTION if "data" in steps else TODO, "Import a file")
            else:
                wf.set_step("data", ATTENTION if "data" in steps else DONE,
                            f"{sum(m.included)} sample{'' if sum(m.included) == 1 else 's'} · {sum(m.fit_channels)} of "
                            f"{m.n_channels} {t.channels}")
            have = m is not None and m.n_samples > 0
            wf.set_step("chemistry", ATTENTION if "chemistry" in steps else DONE,
                        f"{self.project.chemistry.n_protons} pKa · {self._species_short()}")
            wf.set_step("parameters", ATTENTION if "parameters" in steps else (DONE if have else IDLE),
                        f"{sum(self.project.chemistry.fit_steps)} pKa to fit" if have else "After data")
            rec = self._saved_fit()
            if self._is_running:
                wf.set_step("results", BUSY, "Fitting…")
            elif rec is not None:
                status = "Out of date: fit again" if self._result_stale else (
                    f"RMS {rec.rms:.3g} {rec.rms_unit}" if rec.rms is not None else "Fitted")
                wf.set_step("results", WARN if self._result_stale or rec.stability in ("critical", "warn") else DONE,
                            status)
            else:
                wf.set_step("results", TODO if not issues else IDLE, "Ready: Process Data" if not issues else "Not fitted")
            return
        if self._is_sim():
            wf = self.workflow_simulation
            c = self.project.chemistry
            wf.set_step("chemistry", ATTENTION if "chemistry" in steps else DONE, f"{c.n_protons} pKa · {self._species_short()}")
            wf.set_step("conditions", ATTENTION if "conditions" in steps else DONE,
                        f"pH {self.project.simulation.pH_min:g}–{self.project.simulation.pH_max:g}")
            wf.set_step("results", TODO if issues else DONE, "From constants entered" if not issues else "—")
            return
        wf = self.workflow_titration
        t = self.project.titrations[0] if self.project.titrations else None
        if t is None or not t.n_points:
            wf.set_step("data", ATTENTION if "data" in steps else TODO, "Import a file")
        else:
            wf.set_step("data", ATTENTION if "data" in steps else DONE, f"{t.n_points} points · {t.response_kind}")
        has_data = t is not None and t.n_points > 0
        for key, done_text in (("conditions", "Entered"), ("chemistry", f"{self.project.chemistry.n_protons} pKa"),
                               ("parameters", f"{self._n_fit()} to fit")):
            if key in steps:
                wf.set_step(key, ATTENTION, "Missing")
            else:
                wf.set_step(key, DONE if has_data or key == "chemistry" else IDLE, done_text if has_data or key == "chemistry" else "After data")
        if self._is_running:
            wf.set_step("results", BUSY, "Fitting…")
        elif self._last_result is not None:
            rec = self.project.constants
            stale = self._result_stale
            status = "Out of date: fit again" if stale else f"RMS {rec.rms:.3g} {rec.rms_unit}" if rec and rec.rms is not None else "Fitted"
            wf.set_step("results", WARN if stale or (rec and rec.stability in ("critical", "warn")) else DONE, status)
        elif self._saved_fit() is not None:
            wf.set_step("results", WARN if self._result_stale else DONE, "Saved fit" + (" · out of date" if self._result_stale else ""))
        else:
            wf.set_step("results", TODO if not issues else IDLE, "Ready: Process Data" if not issues else "Not fitted")

    def _n_fit(self) -> int:
        if self._is_known():
            return sum(self.project.chemistry.fit_steps)
        t = self.project.titrations[0] if self.project.titrations else Titration()
        return sum(self.project.chemistry.fit_steps) + sum([t.fit_analyte_concentration, t.fit_titrant_concentration,
                                                            t.fit_volume_offset, t.fit_pkw,
                                                            t.response_kind == "mV" and t.calibration.mode == "fit"])

    def _species_short(self) -> str:
        c = self.project.chemistry
        return " ⇌ ".join(reversed(chem.species_labels(c.name, c.base_charge, c.n_protons)))

    def _saved_fit(self) -> ConstantsRecord | None:
        rec = self.project.constants
        return rec if rec is not None and rec.origin == "fitted" else None

    # =================================================================== results
    def _record_in_use(self) -> ConstantsRecord:
        if not self._is_sim():
            fitted = self._saved_fit()
            if fitted is not None and len(fitted.pka_steps) == self.project.chemistry.n_protons:
                return fitted
        c = self.project.chemistry
        return ConstantsRecord(origin="entered", pka_steps=list(c.pka_steps), se_steps=[None] * c.n_protons)

    def _source_text(self, rec: ConstantsRecord) -> str:
        if rec.origin == "fitted":
            return f"fitted to {rec.fitted_from}" if rec.fitted_from else "fitted"
        return "pKa entered (known)" if self._is_sim() else "pKa entered (starting values, not fitted)"

    def _refresh_result_panel(self) -> None:
        rec = self._record_in_use()
        c = self.project.chemistry
        col = semantic_colors(self)
        fitted = rec.origin == "fitted"
        if self._is_sim():
            self.lbl_result_status.setText("Distribution from constants entered")
            self.lbl_metrics.setText("No data and no fit: the curves follow from the pKa alone.")
        elif self._is_running:
            self.lbl_result_status.setText("Fitting…")
            self.lbl_metrics.setText("")
        elif fitted:
            stale = "  ·  out of date (inputs changed)" if self._result_stale else ""
            mark = "⚠" if self._result_stale or rec.stability in ("critical", "warn") else "✓"
            self.lbl_result_status.setText(f"{mark} Fit{' (saved)' if self._last_result is None else ''}{stale}")
            n = f" · N = {rec.n_points}" if rec.n_points else ""
            dof = f" · dof = {rec.dof}" if rec.dof is not None else ""
            stab = f" · stability: {rec.stability}" if rec.stability else ""
            self.lbl_metrics.setText(f"RMS {rec.rms:.3g} {rec.rms_unit}{n}{dof}{stab}" if rec.rms is not None else "")
        else:
            self.lbl_result_status.setText("Not fitted yet")
            self.lbl_metrics.setText("The table shows the values entered; Process Data fits them.")
        origin_color = col.accent if fitted else col.muted
        self.lbl_source_constants.setText(
            f"<span style='color:{origin_color}'><b>Constants in the plots:</b> {_esc(rec.describe())}</span>")
        rows = chem.constant_rows(c.name, c.base_charge, rec.pka_steps)
        tb = self.table_result
        tb.setColumnCount(5)
        tb.setRowCount(len(rows))
        for i, r in enumerate(rows):
            se = rec.se_steps[i] if i < len(rec.se_steps) else None
            ci = rec.ci95_steps[i] if i < len(rec.ci95_steps) else None
            fixed = fitted and i < len(c.fit_steps) and not c.fit_steps[i]
            dec = _decimals(se if fitted and not fixed else None)
            if not fitted:
                se_text, ci_text = "—", "—"
            elif fixed:
                se_text, ci_text = "fixed", "—"
            elif se is None:
                se_text, ci_text = "not estimable", "—"
            else:
                se_text = f"{se:.2g}"
                lo, hi = ci if ci else (r.pka - 1.96 * se, r.pka + 1.96 * se)
                ci_text = f"{lo:.{dec}f} – {hi:.{dec}f}"
            for j, text in enumerate([f"{r.label} · {r.reaction}", f"{r.pka:.{dec}f}" if math.isfinite(r.pka) else "—",
                                      se_text, ci_text, f"core {r.core_name} = {r.relation}"]):
                item = QTableWidgetItem(text)
                if j == 4:
                    item.setToolTip(f"{r.label} = core {r.core_name} = {r.relation}\n{r.cumulative_reaction}: "
                                    f"{r.log_beta_name} = {r.log_beta:.{dec}f}")
                if j == 3 and ci:
                    item.setToolTip(f"95 % interval from the core: {ci[0]!r} – {ci[1]!r}")
                if j in (1, 2, 3):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                tb.setItem(i, j, item)
        notes = []
        if fitted and rec.other_parameters:
            nice = {"analyte_concentration": "analyte concentration (M)", "titrant_concentration": "titrant concentration (M)",
                    "volume_offset": "volume offset (mL)", "electrode_e0": "E₀ (mV)", "electrode_slope": "s (mV/pH)", "pKw": "pKw"}
            notes.append("Also fitted: " + ", ".join(f"{nice.get(k, k)} = {v:.5g}" for k, v in rec.other_parameters.items()))
        m = self._known()
        if m is not None:
            t = kp.TEXT[self.project.mode]
            scale = {"pD": "pD scale (D₂O): pKa on the same scale, not converted. ",
                     "pH*": "pH* scale: apparent pKa, not corrected. "}.get(m.scale, "")
            shared = ""
            if fitted and rec.fitted_signals:
                names = ", ".join(rec.fitted_signals[:6]) + (f" … ({len(rec.fitted_signals)} in all)"
                                                              if len(rec.fitted_signals) > 6 else "")
                shared = (f"Shared by the {len(rec.fitted_signals)} {t.channels} fitted ({names}); each one's "
                          f"responses and residuals: Signals tab.")
            if scale or shared:
                notes.append(scale + shared)
        if fitted and any(s is None for s, f in zip(rec.se_steps, c.fit_steps) if f):
            notes.append("“Not estimable”: the data do not determine that constant on its own (see Console, "
                         "stability). Typically its pKa lies outside the pH range covered.")
        if self._last_result is not None:
            for w in (self._last_result.get("warnings") or [])[:3]:
                notes.append("⚠ " + _esc(w))
        self.lbl_result_notes.setText("<br>".join(notes))
        self.lbl_result_notes.setVisible(bool(notes))
        self.btn_use_fitted.setEnabled(fitted and not self._is_sim())
        km = self._known()
        scale = km.scale if km is not None else "pH"
        self.lbl_read.setText(f"Fractions at {scale}")
        self.table_result.horizontalHeaderItem(1).setText("pKa" if scale == "pH" else f"pKa ({scale} scale)")
        h = self.table_result.horizontalHeader().height() + sum(
            self.table_result.rowHeight(i) for i in range(self.table_result.rowCount())) + 4
        self.table_result.setMinimumHeight(min(h, 150))
        self._refresh_readout()

    def _refresh_readout(self) -> None:
        rec = self._record_in_use()
        c = self.project.chemistry
        if not rec.pka_steps or not all(math.isfinite(v) for v in rec.pka_steps):
            self.lbl_readout.setText("")
            return
        from hmfit_core.acid_base import distribution_fractions_from_pH, pka_to_log_beta

        frac = distribution_fractions_from_pH(np.asarray([self.spin_read_ph.value()]),
                                              pka_to_log_beta(chem.steps_to_core(rec.pka_steps)))[0]
        labels = chem.species_labels(c.name, c.base_charge, c.n_protons)
        self.lbl_readout.setText("  ".join(f"{lab} {f:.3f}" for lab, f in reversed(list(zip(labels, frac)))))

    def _on_use_fitted(self) -> None:
        rec = self._saved_fit()
        if rec is None:
            return
        self.project.chemistry.pka_steps = [round(v, 4) for v in rec.pka_steps]
        self._rebuild_eq_table()
        self._rebuild_param_table()
        self.log.info("Fitted pKa copied to the Equilibria table as starting values.")
        self._refresh_all()

    # =================================================================== plots
    def show_view(self, key: str) -> None:
        if key not in self._view_buttons or not self._view_buttons[key].isVisibleTo(self) and self.isVisible():
            key = "species" if self._is_sim() else "data"
        self._view = key
        self._view_buttons[key].setChecked(True)
        self._redraw()

    def _titration_view(self) -> abplots.TitrationView | None:
        t = self.project.titrations[0] if self.project.titrations else None
        if t is None or not t.n_points:
            return None
        v = np.asarray(t.volumes_mL, float)
        y = np.asarray(t.response, float)
        view = abplots.TitrationView(volumes=v, observed=y, unit=t.response_kind,
                                     included=np.asarray(t.included, bool) if len(t.included) == v.size else None,
                                     name=t.name)
        rec = self._saved_fit()
        if rec is not None:
            calc = None
            if self._last_result is not None:
                ds = (self._last_result.get("errors_context") or {}).get("dataset") or {}
                if ds.get("pH_calculated") is not None:
                    calc = (np.asarray(ds.get("volume_mL"), float), np.asarray(ds["pH_calculated"], float))
            curve = abplots.model_curve(self.project, 0, rec, check_x=calc[0] if calc else None,
                                        check_y=calc[1] if calc else None)
            other = rec.other_parameters
            e0 = other.get("electrode_e0", t.calibration.e0_mV)
            slope = other.get("electrode_slope", t.calibration.slope_mV)
            if curve is not None:
                view.model_x = curve[0]
                view.model_y = abplots.to_response(curve[1], t.response_kind, e0, slope)
                grid = curve[0]
                model_at = view.model_y[np.searchsorted(grid, v)]
                view.residuals = y - model_at
            elif calc is not None:
                view.model_x = calc[0]
                view.model_y = abplots.to_response(calc[1], t.response_kind, e0, slope)
            view.model_label = "Model (saved fit)" if self._last_result is None else "Fit"
        return view

    def _redraw(self) -> None:
        if self.stack.currentIndex() != 1:
            return
        fig = self.canvas_main.figure
        tokens = current_tokens()
        self.canvas_main._message = None
        try:
            self._draw_view(fig, tokens)
        except Exception as exc:  # a plot must never take the module down
            self.canvas_main.show_message(f"Plot unavailable: {exc}")
            return
        self.canvas_main.draw_idle()

    # ---- UV-Vis / NMR -------------------------------------------------------------------
    def _known_prediction(self) -> dict[str, Any] | None:
        """Core predictions with the constants in use: limiting responses solved on the samples
        used (as in the fit), values at every sample and curves on a fine grid."""
        m = self._known()
        rec = self._saved_fit()
        if m is None or rec is None or not m.n_samples or not m.n_channels:
            return None
        if not rec.pka_steps or not all(math.isfinite(v) for v in rec.pka_steps):
            return None
        key = (self.project.fit_fingerprint(), tuple(rec.pka_steps))
        cache = getattr(self, "_pred_cache", None)
        if cache is not None and cache[0] == key:
            return cache[1]
        c = self.project.chemistry
        pH = np.asarray(m.pH, float)
        Y = np.asarray(m.signal, float).reshape(pH.size, -1)
        used = np.asarray(m.included, bool)
        factor = np.ones(pH.size)                    # concentration x path of every sample (UV-Vis)
        extra: dict[str, Any] = {}
        if m.sample_concentrations and self.project.mode == kp.UVVIS:
            from hmfit_core.acid_base_samples import resolve

            conc = resolve(m.sample_concentrations_for(c.name), [c.name], pH.size)
            if conc["totals"] is not None:
                extra["totals"] = conc["totals"][used, 0]
                factor = factor * conc["totals"][:, 0]
            if conc["path"] is not None:
                extra["path_length"] = conc["path"][used]
                factor = factor * conc["path"]
        out = kp.predict(self.project.mode, pH[used], Y[used], rec.pka_steps, name=c.name, base_charge=c.base_charge,
                         **extra)
        from hmfit_core.acid_base import distribution_fractions_from_pH

        F_all = distribution_fractions_from_pH(pH, kp.core_log_beta(rec.pka_steps))
        out["calculated_all"] = factor[:, None] * (F_all @ out["coefficients"])
        out["residuals_all"] = Y - out["calculated_all"]
        self._pred_cache = (key, out)
        return out

    def _signal_view(self, *, with_model: bool) -> abplots.SignalView | None:
        m = self._known()
        if m is None or not m.n_samples or not m.n_channels:
            return None
        t = kp.TEXT[self.project.mode]
        j = m.shown_channel
        pH = np.asarray(m.pH, float)
        Y = np.asarray(m.signal, float).reshape(pH.size, -1)
        view = abplots.SignalView(pH=pH, observed=Y[:, j], label=m.channel_labels[j], y_label=t.axis_label,
                                  x_label=m.scale, included=np.asarray(m.included, bool), in_fit=bool(m.fit_channels[j]))
        if self._view == "data":
            used = np.asarray(m.included, bool)
            for k in m.fitted_indices()[:40]:
                if k != j:
                    view.others.append((m.channel_labels[k], pH[used], Y[used, k]))
            view.others = [] if self.project.mode == kp.UVVIS else view.others
        pred = self._known_prediction() if with_model else None
        if pred is not None:
            rec = self._saved_fit()
            view.model_x = pred["grid"]
            view.model_y = pred["curves"][:, j]
            view.residuals = pred["residuals_all"][:, j]
            stale = " (out of date)" if self._result_stale else ""
            view.model_label = ("Fit" if m.fit_channels[j] else "Model (pKa fitted to the other signals)") + stale
            if self._last_result is None:
                view.model_label = "Model (saved fit)" + stale
            view.pka_steps = list(rec.pka_steps)
            view.pka_labels = [chem.step_label(i + 1) for i in range(len(rec.pka_steps))]
        return view

    def _draw_known(self, fig, tokens, key: str) -> bool:
        m = self._known()
        t = kp.TEXT[self.project.mode]
        if key == "spectra":
            if m is None or not m.n_samples:
                self.canvas_main.show_message("Import the spectra to see them here.")
                return True
            values = m.channel_values
            if not values or any(v is None for v in values) or m.n_channels < 3:
                self.canvas_main.show_message("Spectra need at least three wavelengths with a value in nm.")
                return True
            used = np.asarray(m.included, bool)
            Y = np.asarray(m.signal, float).reshape(m.n_samples, -1)
            abplots.draw_spectra(fig, tokens, np.asarray(values, float), Y[used], np.asarray(m.pH, float)[used],
                                 x_label=m.scale, shown=values[m.shown_channel],
                                 fitted_mask=np.asarray(m.fit_channels, bool))
            self.canvas_main.ax = fig.axes[0]
            return True
        if key in ("data", "fit", "residuals"):
            view = self._signal_view(with_model=key != "data")
            if view is None:
                if m is not None and m.source:
                    self.canvas_main.show_message(f"No {t.signal.lower()} assigned yet: correct the assignment in "
                                                  f"Data and signals, or open the file where it belongs.")
                else:
                    self.canvas_main.show_message(f"Import the {t.signal.lower()} at known pH to see it here.")
                return True
            if key == "residuals":
                if view.residuals is None:
                    self.canvas_main.show_message("Residuals appear after the fit.")
                    return True
                abplots.draw_signal_residuals(fig, tokens, view, t.residual_unit)
            else:
                abplots.draw_signal(fig, tokens, view, show_model=key == "fit")
                if key == "fit" and view.model_x is None:
                    fig.axes[0].text(0.5, 0.02, "Process Data to fit; the prediction appears here.",
                                     transform=fig.axes[0].transAxes, ha="center", va="bottom", fontsize=9,
                                     color=tokens.plot_text)
            self.canvas_main.ax = fig.axes[0]
            return True
        return False

    def _refresh_signals_table(self) -> None:
        m = self._known()
        tb = self.table_signals
        if m is None or not m.n_channels:
            tb.setRowCount(0)
            self.lbl_signals_head.setText("No signals yet.")
            return
        t = kp.TEXT[self.project.mode]
        c = self.project.chemistry
        labels = list(reversed(chem.species_labels(c.name, c.base_charge, c.n_protons)))   # H₂L first
        pred = self._known_prediction()
        rec = self._saved_fit()
        unit = f" ({t.unit})" if t.unit else ""
        what = "A" if self.project.mode == kp.UVVIS else "δ"
        headers = ["Signal", "In the fit"] + [f"{what} {lab}{unit}" for lab in labels] + [f"RMS{unit}", "Samples"]
        tb.setColumnCount(len(headers))
        tb.setHorizontalHeaderLabels(headers)
        order = kp.channel_order(m.channel_labels, m.channel_values)
        tb.setRowCount(len(order))
        used = np.asarray(m.included, bool)
        for r, j in enumerate(order):
            cells = [m.channel_labels[j], "yes" if m.fit_channels[j] else "no (shown only)"]
            if pred is not None:
                coeff = pred["coefficients"][:, j][::-1]          # core order is L first
                cells += [f"{v:.5g}" for v in coeff]
                res = pred["residuals_all"][used, j]
                res = res[np.isfinite(res)]
                cells += [f"{np.sqrt(np.mean(res ** 2)):.3g}" if res.size else "—", str(res.size)]
            else:
                cells += ["—"] * len(labels) + ["—", str(int(used.sum()))]
            for k, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if k >= 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if j == m.shown_channel:
                    f = item.font()
                    f.setBold(True)
                    item.setFont(f)
                item.setData(Qt.ItemDataRole.UserRole, j)
                tb.setItem(r, k, item)
        hh = tb.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        if rec is None:
            self.lbl_signals_head.setText(
                f"{sum(m.fit_channels)} of {m.n_channels} {t.channels} included in the fit. After the fit this table "
                f"gives each signal's own responses and residuals. Click a row to show that signal.")
        else:
            stale = " Out of date: the inputs changed after the fit." if self._result_stale else ""
            self.lbl_signals_head.setText(
                f"<b>Each {t.channel}'s own responses</b> (the {what} of every species, solved by the core with the "
                f"shared pKa) and its residuals. Signals not in the fit are predicted with the same pKa. Click a row "
                f"to show it; Residuals view: observed − model at that signal.{stale}")

    def _on_signal_row_clicked(self, row: int, _col: int) -> None:
        item = self.table_signals.item(row, 0)
        if item is not None:
            self.known_panel.set_shown(int(item.data(Qt.ItemDataRole.UserRole)))

    def _draw_view(self, fig, tokens) -> None:
        key = self._view
        if self._is_known() and self._draw_known(fig, tokens, key):
            return
        if key in ("data", "fit", "residuals"):
            view = self._titration_view()
            if view is None:
                self.canvas_main.show_message("Import the titration to see it here.")
                return
            if key == "residuals":
                if view.residuals is None:
                    self.canvas_main.show_message("Residuals appear after the fit.")
                    return
                abplots.draw_residuals(fig, tokens, view)
            else:
                abplots.draw_titration(fig, tokens, view, show_model=key == "fit")
            self.canvas_main.ax = fig.axes[0]
            return
        rec = self._record_in_use()
        c = self.project.chemistry
        if not rec.pka_steps or not all(math.isfinite(v) for v in rec.pka_steps):
            self.canvas_main.show_message("Enter the pKa to see the distribution.")
            return
        if key == "species_volume":
            t = self.project.titrations[0] if self.project.titrations else None
            if t is None or not t.n_points:
                self.canvas_main.show_message("Import the titration to see the species along it.")
                return
            from hmfit_core.potentiometry import PotentiometryExperiment, simulate_species_vs_volume

            other = rec.other_parameters
            system = chem.make_system(c.name, c.base_charge, rec.pka_steps,
                                      concentration=other.get("analyte_concentration", t.analyte_concentration_M),
                                      pkw=other.get("pKw", self.project.medium.pkw), temperature_k=self.project.medium.temperature_k)
            vols = np.linspace(min(t.volumes_mL), max(t.volumes_mL), 300)
            exp = PotentiometryExperiment(initial_volume=t.initial_volume_mL, titrant_volumes=vols,
                                          analyte_concentration=other.get("analyte_concentration", t.analyte_concentration_M),
                                          titrant_concentration=other.get("titrant_concentration", t.titrant_concentration_M),
                                          titrant_type=t.titrant_type)
            opts = {"volume_offset": other.get("volume_offset", t.volume_offset_mL)}
            if t.strong_acid_added_M:
                opts["initial_strong_charge"] = -t.strong_acid_added_M
            dist = simulate_species_vs_volume(exp, system, opts)
            labels = chem.species_labels(c.name, c.base_charge, c.n_protons)
            abplots.draw_distribution_vs_volume(fig, tokens, dist.x, dist.fractions, labels, self._source_text(rec))
            self.canvas_main.ax = fig.axes[0]
            return
        if self._is_sim():
            lo, hi = self.project.simulation.pH_min, self.project.simulation.pH_max
        else:
            lo, hi = 0.0, 14.0
        dist = chem.distribution_vs_pH(c.name, c.base_charge, rec.pka_steps, pH_min=lo, pH_max=hi)
        km = self._known()
        if km is not None:
            used = [v for v, u in zip(km.pH, km.included) if u and math.isfinite(v)]
            abplots.draw_distribution(fig, tokens, abplots.DistributionView(
                pH=dist.x, fractions=dist.fractions, labels=chem.species_labels(c.name, c.base_charge, c.n_protons),
                pka_steps=rec.pka_steps, source=self._source_text(rec),
                measured_range=(min(used), max(used)) if used else None, x_label=km.scale,
                extra={"pka_labels": [chem.step_label(i + 1) for i in range(len(rec.pka_steps))]}))
            ax = fig.axes[0]
            for patch in ax.patches:
                patch.set_label("Measured range")
            from hmfit_gui_qt.style.plots import style_legend

            style_legend(ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9, frameon=True), tokens)
            self.canvas_main.ax = ax
            return
        measured = None
        t = self.project.titrations[0] if self.project.titrations and not self._is_sim() else None
        if t is not None and t.n_points and t.response_kind in ("pH", "pH*"):
            measured = (float(min(t.response)), float(max(t.response)))
        elif t is not None and t.n_points and t.calibration.e0_mV is not None and t.calibration.slope_mV:
            ph = (np.asarray(t.response) - t.calibration.e0_mV) / t.calibration.slope_mV
            measured = (float(ph.min()), float(ph.max()))
        abplots.draw_distribution(fig, tokens, abplots.DistributionView(
            pH=dist.x, fractions=dist.fractions, labels=chem.species_labels(c.name, c.base_charge, c.n_protons),
            pka_steps=rec.pka_steps, source=self._source_text(rec), measured_range=measured,
            extra={"pka_labels": [chem.step_label(i + 1) for i in range(len(rec.pka_steps))]}))
        self.canvas_main.ax = fig.axes[0]

    def _on_export_png(self) -> None:
        prefix = f"acid_base_{self.project.mode}" if self._is_known() else "acid_base"
        path, _ = QFileDialog.getSaveFileName(self, "Export plot", f"{prefix}_{self._view}.png", "PNG (*.png)")
        if path:
            self.export_png(path)

    def export_png(self, path: str) -> None:
        from hmfit_gui_qt.style.plots import publication_tokens

        fig = self.canvas_main.figure
        try:
            self._draw_view(fig, publication_tokens())
            fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
            self.log.info(f"Exported: {path}")
        finally:
            self._redraw()

    # =================================================================== fit
    def _on_process(self) -> None:
        if self._is_sim():
            self._read_ui_into_project()
            self._redraw()
            return
        if self._worker is not None:
            return
        self._read_ui_into_project()
        issues = self._issues()
        if issues:
            QMessageBox.information(self, "Not ready", "To fit: " + issues[0].message)
            return
        from hmfit_core.api import run_acid_base_fit
        from hmfit_gui_qt.workers.fit_worker import FitWorker

        if self._is_known():
            m = self._known()
            cfg = self.project.known_ph_run_config()
            self._fit_fingerprint = self.project.fit_fingerprint()
            t_txt = kp.TEXT[self.project.mode]
            summary = [("Data", f"{m.name} · {sum(m.included)} samples · {m.scale}"),
                       ("Signals", f"{sum(m.fit_channels)} {t_txt.channels} share the pKa"),
                       ("Equilibria", self._species_short()),
                       ("Fitted", ", ".join(self._fitted_names()))]
            title = f"Acid–base · {t_txt.name} at known {m.scale}"
        else:
            cfg = self.project.titration_run_config(0)
            t = self.project.titrations[0]
            summary = [("Data", f"{t.name} · {t.n_points} points · {t.response_kind}"),
                       ("Equilibria", self._species_short()),
                       ("Fitted", ", ".join(self._fitted_names()))]
            title = "Acid–base titration"
        self.diagnostics.set_running_status(title, summary, config=cfg)
        self._worker = FitWorker(run_acid_base_fit, config=cfg, parent=self)
        self._thread = self._worker
        self._worker.progress.connect(lambda m: self.log.stream(str(m)), Qt.ConnectionType.QueuedConnection)
        self._worker.result.connect(self._on_fit_result, Qt.ConnectionType.QueuedConnection)
        self._worker.error.connect(self._on_fit_error, Qt.ConnectionType.QueuedConnection)
        self._worker.finished.connect(self._on_fit_finished, Qt.ConnectionType.QueuedConnection)
        self._worker.finished.connect(self._on_thread_finished, Qt.ConnectionType.QueuedConnection)
        self._is_running = True
        self._refresh_all()
        self._worker.start()

    def _fitted_names(self) -> list[str]:
        c = self.project.chemistry
        names = [f"{r.label} ({r.reaction})" for r, f in zip(chem.constant_rows(c.name, c.base_charge, c.pka_steps), c.fit_steps) if f]
        if self._is_known():
            return names
        t = self.project.titrations[0]
        for flag, name in ((t.fit_analyte_concentration, "analyte conc."), (t.fit_titrant_concentration, "titrant conc."),
                           (t.fit_volume_offset, "volume offset"), (t.fit_pkw, "pKw"),
                           (t.response_kind == "mV" and t.calibration.mode == "fit", "E₀ and s")):
            if flag:
                names.append(name)
        return names

    @Slot(object)
    def _on_fit_result(self, result: object) -> None:
        if not isinstance(result, dict):
            return
        self.apply_fit_result(result)

    def apply_fit_result(self, result: dict[str, Any]) -> None:
        self._last_result = result
        self._result_stale = False
        if self._is_known():
            m = self._known()
            rec = fitted_record(result, self.project.chemistry, m.name)
            res = np.asarray((result.get("export_data") or {}).get("residuals") or [], float)
            res = res[np.isfinite(res)]
            stats = result.get("statistics") or {}
            if res.size:
                rec.rms = float(np.sqrt(np.mean(res ** 2)))
                rec.rms_unit = kp.TEXT[self.project.mode].residual_unit
                rec.n_points = int(res.size)
                chi, red = stats.get("chi_square"), stats.get("reduced_chi_square")
                if chi is not None and red:
                    rec.dof = int(round(float(chi) / float(red)))
            rec.fingerprint = getattr(self, "_fit_fingerprint", "") or self.project.fit_fingerprint()
            rec.fitted_signals = [m.channel_labels[j] for j in m.fitted_indices()]
            self.project.constants = rec
            self._pred_cache = None
        else:
            t = self.project.titrations[0]
            self.project.constants = fitted_record(result, self.project.chemistry, t.name)
        from hmfit_gui_qt.acid_base.report import relabel_text

        text = relabel_text(str(result.get("results_text") or ""), self.project.chemistry,
                            chem.core_to_steps([c.get("value") for c in result.get("constants") or []
                                                if str(c.get("parameter", "")).startswith("pKa")]) or None)
        # The full report (relabelled) is in Results / Full report; the Console keeps the chronology.
        self.diagnostics.show_result_status(result, indicator=(result.get("export_data") or {}).get("stability_indicator"))
        self.diagnostics.finish_run(result)
        rec = self.project.constants
        rows = chem.constant_rows(self.project.chemistry.name, self.project.chemistry.base_charge, rec.pka_steps)
        self.log.info("In deprotonation order: " + "; ".join(
            f"{r.label} ({r.reaction}) = {r.pka:.4f}" + (f" ± {se:.2g}" if se is not None else "")
            for r, se in zip(rows, rec.se_steps)))
        self._is_running = False
        self._refresh_all()
        self.show_view("fit")
        self.diagnostics.show_tab("results")
        if self._is_known():
            self._check_core_agreement(result)

    def _check_core_agreement(self, result: dict[str, Any]) -> None:
        """The curves drawn are recomputed from the fitted pKa: confirm they reproduce the core's
        own calculated values of the fit (they must, to rounding)."""
        ds = (result.get("errors_context") or {}).get("dataset") or {}
        calc = ds.get("signal_calculated", ds.get("shifts_calculated"))
        pred = self._known_prediction()
        m = self._known()
        if calc is None or pred is None or m is None:
            return
        core = np.asarray(calc, float).reshape(sum(m.included), -1)
        mine = pred["calculated"][:, m.fitted_indices()]
        if core.shape == mine.shape:
            diff = float(np.nanmax(np.abs(core - mine))) if core.size else 0.0
            if diff > 1e-8:
                self.log.warning(f"The curves drawn differ from the core's fitted values by up to {diff:.2g}.")

    @Slot(str)
    def _on_fit_error(self, message: str) -> None:
        self.log.error(f"ERROR: {message}")
        self.diagnostics.set_failed_status(str(message))
        self._is_running = False
        self._refresh_all()
        QMessageBox.critical(self, "Fit error", str(message))

    def _on_fit_finished(self) -> None:
        self._is_running = False
        self._refresh_all()

    def _on_thread_finished(self) -> None:
        self._worker = None
        self._thread = None

    def _on_cancel(self) -> None:
        if self._worker is not None:
            self._worker.request_cancel()
            self.log.info("Cancel requested…")

    # =================================================================== files
    def _on_save_project(self) -> None:
        self._read_ui_into_project()
        m = self._known()
        default = (m.name if m is not None else self.project.titrations[0].name if self.project.titrations
                   else "acid_base") + ".hmab.json"
        path, _ = QFileDialog.getSaveFileName(self, "Save project", default, "Acid-base project (*.json)")
        if path:
            self.save_project(path)

    def save_project(self, path: str) -> None:
        self._read_ui_into_project()
        self.project.save(path)
        self.log.info(f"Project saved: {path}")

    def _on_open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open project", "", "Acid-base project, configuration or HM Fit results (*.json *.xlsx);;"
            "Acid-base project or configuration (*.json);;HM Fit results (*.xlsx)")
        if not path:
            return
        if str(path).lower().endswith((".xlsx", ".xlsm")):
            self._import_config_or_results(path)
            return
        self.open_project(path)

    def open_project(self, path: str) -> bool:
        import json

        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception as exc:
            QMessageBox.warning(self, "Open project", f"Could not read {Path(path).name}:\n{exc}")
            return False
        if data.get("schema") == "hmfit.acid_base_project":
            project = AcidBaseProject.load(path)
            self._open(project)
            self.log.info(f"Project opened: {Path(path).name}")
            return True
        self.load_config(data)
        return True

    def _open(self, project: AcidBaseProject) -> None:
        self.project = project
        self._last_result = None
        self._result_stale = False
        self._df = None
        self._sheets = []
        t = project.titrations[0] if project.titrations else None
        if t is not None and t.source_path and Path(t.source_path).is_file():
            try:
                from hmfit_core.run_acid_base import _read_table

                self._df = _read_table(t.source_path, t.source_sheet or None)
                if Path(t.source_path).suffix.lower() in {".xlsx", ".xls"}:
                    self._sheets = [str(s) for s in pd.ExcelFile(t.source_path).sheet_names]
            except Exception:
                self._df = None
        self._pred_cache = None
        self.diagnostics.clear_result_status()
        self.stack.setCurrentIndex(1)
        self._push_project_to_ui()
        self._update_data_summary()
        rec = self._saved_fit()
        if rec is not None:
            self.log.info(f"Saved fit restored ({rec.describe()}): the curves are recomputed by the core from the "
                          "saved constants; Process Data fits again.")
        self.show_view("species" if self._is_sim() else ("fit" if rec is not None else "data"))

    def load_config(self, config: dict[str, Any]) -> None:
        """Open a project dict, or a configuration of the classic acid-base tab."""
        if config.get("schema") == "hmfit.acid_base_project":
            self._open(AcidBaseProject.from_dict(config))
            return
        project = from_legacy_config(config)
        if project is None:
            self.open_classic_editor(config)
            return
        t = project.titrations[0]
        self._open(project)
        if not t.n_points and t.source_path and Path(t.source_path).is_file():
            self.load_data_file(t.source_path, t.source_sheet or None, volume_column=t.volume_column,
                                response_column=t.response_column)
            self._push_project_to_ui()
            self._update_data_summary()
        self.log.info("Classic acid-base configuration opened as a titration project.")

    def _on_save_results(self) -> None:
        if not self._last_result:
            return
        path, _ = self._ask_results_save_path()
        if not path:
            return
        try:
            self.export_results(path)
        except Exception as exc:
            QMessageBox.critical(self, "Save results", str(exc))

    def export_results(self, path: str) -> None:
        """Results workbook with pKa₁, pKa₂... (deprotonation order) and the core identifiers kept
        as technical detail; numbers exactly as the core produced them."""
        from hmfit_core.exports import write_results_xlsx
        from hmfit_gui_qt.acid_base.report import relabel_export

        constants, export_data, text = relabel_export(self._last_result, self.project.chemistry)
        extra = None
        m = self._known()
        if m is not None:
            from hmfit_gui_qt.acid_base.report import known_ph_tables

            export_data, extra, text = known_ph_tables(self._last_result, self.project.chemistry, m, export_data, text)
        kwargs = self._results_export_kwargs()
        if kwargs:
            def legacy(writer):
                write_results_xlsx(None, constants=constants, statistics=self._last_result.get("statistics") or {},
                                   results_text=text, export_data=export_data, writer=writer)
                for name, frame in (extra or {}).items():
                    frame.to_excel(writer, sheet_name=name[:31], index=False)

            from hmfit_core.reporting.xlsx_report import write_report_workbook

            info = write_report_workbook(path, kwargs["record"], legacy=legacy,
                                         project_config=kwargs.get("project_config"), inputs=kwargs.get("inputs"),
                                         export_mode=kwargs.get("export_mode", "required"))
            self._report_saved(path, info)
            return
        write_results_xlsx(path, constants=constants, statistics=self._last_result.get("statistics") or {},
                           results_text=text, export_data=export_data)
        if extra:
            with pd.ExcelWriter(path, mode="a", engine="openpyxl", if_sheet_exists="replace") as xw:
                for name, frame in extra.items():
                    frame.to_excel(xw, sheet_name=name[:31], index=False)
        self.log.info(f"Results saved to {path}")

    # ---- results workspace -----------------------------------------------------------
    def _relabelled_result(self, result: dict[str, Any]) -> dict[str, Any]:
        """The core result in the workspace's names (pKa₁ = first deprotonation)."""
        from hmfit_gui_qt.acid_base.report import relabel_export

        constants, export_data, text = relabel_export(result, self.project.chemistry)
        return {**result, "constants": constants, "export_data": export_data, "results_text": text}

    def _results_project_snapshot(self, _runtime_config: dict[str, Any]) -> dict[str, Any]:
        """The whole project (data inline: titration volumes/responses or signals at known
        pH); the run configuration sent to the core is the record's configuration."""
        self._read_ui_into_project()
        from hmfit_core.reporting.project import strip_local_paths

        project = strip_local_paths(self.project.to_dict())
        return {"project_config": project, "inputs": {"files": [], "missing": []},
                "record_config": dict(_runtime_config or {})}

    # =================================================================== classic editor
    def open_classic_editor(self, config: dict[str, Any] | None = None) -> None:
        if self._classic is None:
            from hmfit_gui_qt.tabs.acid_base_tab import AcidBaseTab

            holder = QWidget(self)
            v = QVBoxLayout(holder)
            v.setContentsMargins(0, 0, 0, 0)
            bar = QHBoxLayout()
            back = QPushButton("◂ Acid–base workspace", holder)
            back.clicked.connect(lambda: self.stack.setCurrentIndex(0))
            bar.addWidget(back)
            note = QLabel("Classic editor: potentiometry, UV-Vis or NMR against known pH, several components.", holder)
            set_text_kind(note, "muted")
            bar.addWidget(note, 1)
            v.addLayout(bar)
            self._classic = AcidBaseTab(holder)
            from hmfit_gui_qt.widgets.module_panels import decorate_module

            decorate_module(self._classic)
            v.addWidget(self._classic, 1)
            self.stack.addWidget(holder)
        if config is not None:
            self._classic.load_config(config)
        self.stack.setCurrentIndex(2)

    # =================================================================== reset
    def _has_work(self) -> bool:
        p = self.project
        return bool(p.titrations and p.titrations[0].n_points) or bool(p.known_ph_measurements) or \
            self._saved_fit() is not None

    def reset_tab(self) -> None:
        self.project = AcidBaseProject()
        self._df = None
        self._sheets = []
        self._last_result = None
        self._result_stale = False
        self.diagnostics.reset_records()
        self.log.clear()
        self._push_project_to_ui()
        self._update_data_summary()
        self.canvas_main.clear()
        self.stack.setCurrentIndex(0)

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        self._redraw_timer.start()


__all__ = ["AcidBaseWorkspace"]
