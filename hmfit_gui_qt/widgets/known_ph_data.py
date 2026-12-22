"""'Data and signals' of a UV-Vis or NMR pKa analysis: what the file contains, the editable
assignment (which column is the pH/pD of each sample, which are signals), the samples with
their pH, and the signals included in the fit.

The panel edits a :class:`KnownPHMeasurement`; it computes nothing. It emits ``changed("data")``
when something the fit depends on changes, and ``changed("shown")`` when only the signal drawn
changes.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from hmfit_gui_qt.acid_base import known_ph as kp
from hmfit_gui_qt.acid_base.project import KnownPHMeasurement
from hmfit_gui_qt.style.theme import set_role, set_text_kind
from hmfit_gui_qt.widgets.workflow import semantic_colors


def _esc(text: Any) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _float(text: str) -> float | None:
    try:
        v = float(str(text).strip().replace(",", "."))
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _section(text: str, parent: QWidget) -> QLabel:
    lab = QLabel(text, parent)
    f = lab.font()
    f.setBold(True)
    lab.setFont(f)
    return lab


class KnownPHDataPanel(QGroupBox):
    changed = Signal(str)                       # "data" | "shown"
    potentiometry_requested = Signal(str, str)  # path, sheet: open this file as a titration

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Data and signals", parent)
        self.technique = kp.UVVIS
        self.measurement: KnownPHMeasurement | None = None
        self.df: pd.DataFrame | None = None
        self.sheets: list[str] = []
        self.detection: kp.Detection | None = None
        self.pairing: dict[str, Any] | None = None    # from a handover: options and alternatives
        self._handover: dict[str, Any] = {}
        self.unresolved: list[str] = []               # samples the pairing by name leaves open
        self._rows: dict[str, Any] = {}
        self._syncing = False
        self._build()

    # ------------------------------------------------------------------------------ UI
    def _build(self) -> None:
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 6, 8, 8)
        v.setSpacing(6)
        row = QHBoxLayout()
        self.btn_import = QPushButton("Import data…", self)
        self.btn_import.clicked.connect(self._on_import)
        row.addWidget(self.btn_import)
        self.combo_sheet = QComboBox(self)
        self.combo_sheet.setToolTip("Sheet of the workbook")
        self.combo_sheet.activated.connect(lambda _i: self._on_sheet())
        row.addWidget(self.combo_sheet)
        row.addStretch(1)
        v.addLayout(row)
        self.lbl_source = QLabel("", self)
        self.lbl_source.setWordWrap(True)
        set_text_kind(self.lbl_source, "muted")
        v.addWidget(self.lbl_source)
        self.lbl_found = QLabel("", self)
        self.lbl_found.setWordWrap(True)
        self.lbl_found.setTextFormat(Qt.TextFormat.RichText)
        v.addWidget(self.lbl_found)
        fix = QHBoxLayout()
        self.btn_potentiometry = QPushButton("Open in Potentiometry", self)
        set_role(self.btn_potentiometry, "primary")
        self.btn_potentiometry.setToolTip("Open this same file as a potentiometric titration (volume added and pH).")
        self.btn_potentiometry.clicked.connect(self._on_potentiometry)
        fix.addWidget(self.btn_potentiometry)
        self.btn_correct = QPushButton("Correct the assignment", self)
        self.btn_correct.setToolTip("Say in the table below which column holds what.")
        self.btn_correct.clicked.connect(self.focus_assignment)
        fix.addWidget(self.btn_correct)
        fix.addStretch(1)
        v.addLayout(fix)

        self.lbl_pairing_head = QLabel("Pair the rows of the conditions with the samples", self)
        v.addWidget(self.lbl_pairing_head)
        pair = QHBoxLayout()
        self.combo_pairing = QComboBox(self)
        self.combo_pairing.setToolTip("How the rows of the conditions sheet are paired with the samples")
        self.combo_pairing.activated.connect(lambda _i: self._on_pairing())
        pair.addWidget(self.combo_pairing, 1)
        self.btn_confirm_pairing = QPushButton("Use this pairing", self)
        set_role(self.btn_confirm_pairing, "primary")
        self.btn_confirm_pairing.setToolTip("The pH shown in Samples is right for each sample: allow the fit.")
        self.btn_confirm_pairing.clicked.connect(self.confirm_pairing)
        pair.addWidget(self.btn_confirm_pairing)
        v.addLayout(pair)
        cond = QHBoxLayout()
        self.lbl_conditions_sheet = QLabel("Conditions sheet", self)
        cond.addWidget(self.lbl_conditions_sheet)
        self.combo_conditions_sheet = QComboBox(self)
        self.combo_conditions_sheet.setToolTip("The sheet of the workbook with the pH of each sample")
        self.combo_conditions_sheet.activated.connect(lambda _i: self._on_conditions_sheet())
        cond.addWidget(self.combo_conditions_sheet, 1)
        v.addLayout(cond)
        self.lbl_pairing = QLabel("", self)
        self.lbl_pairing.setWordWrap(True)
        self.lbl_pairing.setTextFormat(Qt.TextFormat.RichText)
        v.addWidget(self.lbl_pairing)
        self.conflict_box = QWidget(self)               # one chooser per sample left open
        self.conflict_grid = QGridLayout(self.conflict_box)
        self.conflict_grid.setContentsMargins(0, 0, 0, 0)
        self.conflict_grid.setColumnStretch(1, 1)
        self.conflict_combos: dict[str, QComboBox] = {}
        v.addWidget(self.conflict_box)

        scale_row = QHBoxLayout()
        scale_row.addWidget(QLabel("Acidity of the samples", self))
        self.combo_scale = QComboBox(self)
        for s in kp.SCALES:
            self.combo_scale.addItem(s, s)
        self.combo_scale.setToolTip("The scale the pH values were measured on. It is kept as declared: "
                                    "pD values give pKa on the pD scale.")
        self.combo_scale.activated.connect(lambda _i: self._on_scale())
        scale_row.addWidget(self.combo_scale)
        scale_row.addStretch(1)
        v.addLayout(scale_row)
        self.lbl_scale_note = QLabel("", self)
        self.lbl_scale_note.setWordWrap(True)
        set_text_kind(self.lbl_scale_note, "muted")
        v.addWidget(self.lbl_scale_note)

        v.addWidget(_section("Assignment", self))
        self.table_columns = QTableWidget(0, 3, self)
        self.table_columns.setHorizontalHeaderLabels(["Column", "Used as", "Values"])
        hh = self.table_columns.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table_columns.verticalHeader().setVisible(False)
        self.table_columns.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table_columns.setFixedHeight(150)
        v.addWidget(self.table_columns)

        head = QHBoxLayout()
        head.addWidget(_section("Samples", self))
        self.lbl_samples = QLabel("", self)
        set_text_kind(self.lbl_samples, "muted")
        head.addWidget(self.lbl_samples, 1)
        v.addLayout(head)
        self.btn_concentrations = QPushButton("Concentrations…", self)
        self.btn_concentrations.setToolTip(
            "Total concentration of the compound in each sample: constant, corrected in the file, given per sample "
            "or computed from the volumes added.")
        self.btn_concentrations.clicked.connect(self._on_concentrations)
        v.addWidget(self.btn_concentrations)
        self.table_samples = QTableWidget(0, 4, self)
        self.table_samples.setHorizontalHeaderLabels(["Sample", "pH", "Use", "Signal shown"])
        hh = self.table_samples.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table_samples.verticalHeader().setVisible(False)
        self.table_samples.setFixedHeight(170)
        self.table_samples.itemChanged.connect(self._on_sample_item)
        v.addWidget(self.table_samples)

        head = QHBoxLayout()
        head.addWidget(_section("Signals included in the fit", self))
        head.addStretch(1)
        for text, tip, action in (("All", "Include every signal", lambda: self.set_fit_all(True)),
                                  ("None", "Include no signal", lambda: self.set_fit_all(False)),
                                  ("Largest changes", "Include the signals that change most with pH",
                                   self.set_fit_largest)):
            b = QToolButton(self)
            b.setText(text)
            b.setToolTip(tip)
            b.setAutoRaise(True)
            b.clicked.connect(action)
            head.addWidget(b)
        v.addLayout(head)
        self.lbl_signals = QLabel("", self)
        self.lbl_signals.setWordWrap(True)
        v.addWidget(self.lbl_signals)
        self.list_signals = QListWidget(self)
        self.list_signals.setFixedHeight(150)
        self.list_signals.itemChanged.connect(self._on_signal_item)
        self.list_signals.currentRowChanged.connect(self._on_signal_current)
        v.addWidget(self.list_signals)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self.refresh()

    # ------------------------------------------------------------------------ text
    @property
    def text(self) -> kp.TechniqueText:
        return kp.TEXT[self.technique]

    def set_technique(self, technique: str) -> None:
        self.technique = technique
        t = self.text
        self.btn_import.setToolTip(
            "A CSV, TXT or Excel table: one row per sample with its pH and one column per wavelength "
            "(absorbance), or spectra in columns." if technique == kp.UVVIS else
            "A CSV, TXT or Excel table: one row per sample with its pH (or pD) and one column per "
            "resonance (chemical shift in ppm).")
        self.table_samples.horizontalHeaderItem(3).setToolTip(f"{t.signal} of the signal shown in the plot.")

    # ---------------------------------------------------------------------- loading
    def _on_import(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getOpenFileName(
            self, f"Import {self.text.name} data", "", "Tables (*.csv *.txt *.xlsx *.xls);;All files (*)")
        if path:
            self.load_file(path)

    def load_file(self, path: str, sheet: str | None = None) -> bool:
        try:
            df, sheets, chosen = kp.read_table(path, sheet)
        except Exception as exc:
            QMessageBox.warning(self, "Import data", f"Could not read {Path(path).name}:\n{exc}")
            return False
        self.load_dataframe(df, source_path=str(path), sheet=chosen, sheets=sheets)
        return True

    def load_dataframe(self, df: pd.DataFrame, *, source_path: str = "", sheet: str = "", sheets=(),
                       roles: dict[str, str] | None = None, fit_labels: list[str] | None = None,
                       origin_module: str = "", scale: str | None = None,
                       pairing: dict[str, Any] | None = None, pairing_pending: bool | None = None) -> None:
        """Read a table (from a file or handed over by another module) and propose its assignment.

        ``pairing`` (from a handover) says how the conditions were paired with the samples, with
        the table of every alternative; an ambiguous pairing stays pending until the user picks
        or confirms one."""
        self.df = df
        self.pairing = pairing
        self._handover = {"source_path": source_path, "sheet": sheet, "sheets": tuple(sheets),
                          "origin_module": origin_module}
        self.sheets = list(sheets)
        det = kp.detect(df, self.technique)
        if roles:
            for c in det.columns:
                if c.name in roles:
                    c.role = roles[c.name]
            kp.review(det)
        if scale:
            det.scale = scale
        self.detection = det
        m = KnownPHMeasurement(technique=self.technique, kind="spectroscopy_vs_pH" if self.technique == kp.UVVIS
                               else "nmr_vs_pH")
        m.name = Path(source_path).stem if source_path else (origin_module or self.text.name)
        if sheet and len(self.sheets) > 1:
            m.name += f" · {sheet}"
        m.source_path, m.source_sheet = source_path, sheet
        m.source = Path(source_path).name if source_path else ""
        m.origin_module = origin_module
        m.layout = det.layout
        m.scale = det.scale
        m.column_roles = {c.name: c.role for c in det.columns}
        if pairing:
            opt = next((o for o in pairing.get("options", []) if o["key"] == pairing.get("chosen")), None)
            m.pairing = (opt["label"] + ". " if opt else "") + str(pairing.get("note", ""))
            m.pairing_pending = bool(pairing.get("ambiguous")) if pairing_pending is None else bool(pairing_pending)
        self.measurement = m
        self._rebuild_measurement(fit_labels=fit_labels)
        self.changed.emit("data")

    def _on_pairing(self) -> None:
        """Another pairing of the conditions with the samples: its table replaces the current one."""
        pr, m = self.pairing, self.measurement
        key = str(self.combo_pairing.currentData() or "")
        if not pr or m is None or key not in pr.get("alternatives", {}):
            return
        alt = pr["alternatives"][key]
        fit = [lab for lab, on in zip(m.channel_labels, m.fit_channels) if on]
        pr["chosen"] = key
        h = self._handover
        self.load_dataframe(alt["df"], source_path=h["source_path"], sheet=h["sheet"], sheets=h["sheets"],
                            roles=dict(alt["roles"]), fit_labels=fit, origin_module=h["origin_module"],
                            scale=alt["scale"], pairing=pr, pairing_pending=False)

    def _on_conditions_sheet(self) -> None:
        """The same handover with another conditions sheet of the workbook."""
        pr, m = self.pairing, self.measurement
        sheet = str(self.combo_conditions_sheet.currentData() or "")
        if not pr or m is None or not pr.get("redo") or sheet == pr.get("conditions_sheet"):
            return
        from hmfit_gui_qt.acid_base import handover

        try:
            payload = handover.redo(pr["redo"], sheet)
        except Exception as exc:
            QMessageBox.warning(self, "Conditions sheet", f"Could not use the sheet «{sheet}»:\n{exc}")
            self.refresh()
            return
        fit = [lab for lab, on in zip(m.channel_labels, m.fit_channels) if on]
        if not any(lab in fit for lab in payload["df"].columns):
            fit = payload.get("fit_labels")
        self.load_dataframe(payload["df"], source_path=payload["source_path"], sheet=payload["sheet"],
                            sheets=self._handover.get("sheets", ()), roles=payload["roles"], fit_labels=fit,
                            origin_module=payload["origin_module"], scale=payload["scale"],
                            pairing=payload["pairing"])

    def _unmatched(self) -> tuple[str, list[str]]:
        """The identifier column of the conditions that names none of the samples, and its names."""
        for o in (self.pairing or {}).get("options", []):
            if o.get("unmatched"):
                col, names = next(iter(o["unmatched"].items()))
                return col, list(names)
        return "", []

    def _chosen_option(self) -> dict[str, Any]:
        pr = self.pairing or {}
        return next((o for o in pr.get("options", []) if o["key"] == pr.get("chosen")), {})

    def _update_pending(self) -> None:
        """A pairing by name with samples named by several rows (or none) stays pending until each
        of them has a chosen row or a typed pH; another pairing chosen explicitly settles it."""
        m, opt = self.measurement, self._chosen_option()
        self.unresolved = []
        if m is None or not (opt.get("conflicts") or opt.get("missing")):
            return
        resolved = (self.pairing or {}).get("resolved", {})
        names = self._rows.get("row_names", []) if self._rows else []
        manual = m.manual_pH if len(m.manual_pH) == len(names) else [None] * len(names)
        typed = {str(n) for n, v in zip(names, manual) if v is not None}
        if opt.get("unmatched"):          # nothing from the conditions: settled by any pH the sample has
            row_ph = self._rows.get("row_pH", []) if self._rows else []
            typed |= {str(n) for n, v in zip(names, row_ph) if v is not None}
        self.unresolved = [n for n in [*opt.get("conflicts", {}), *opt.get("missing", [])]
                           if n not in resolved and n not in typed]
        m.pairing_pending = bool(self.unresolved)

    def resolve_sample(self, name: str, row: int | None) -> None:
        """Take row ``row`` of the conditions for sample ``name`` (None: no row)."""
        pr, m = self.pairing, self.measurement
        if not pr or m is None or self.df is None or name not in pr.get("samples", []):
            return
        alt = pr["alternatives"][pr["chosen"]]
        conc, colmap = pr.get("conditions"), alt.get("column_map", {})
        i = pr["samples"].index(name)
        for col, out in colmap.items():
            if out in self.df.columns:
                value = conc[col].iloc[row] if (row is not None and conc is not None) else np.nan
                try:
                    self.df.at[i, out] = value
                except (TypeError, ValueError):     # e.g. text into a numeric column
                    self.df[out] = self.df[out].astype(object)
                    self.df.at[i, out] = value
        if row is None:
            pr["resolved"].pop(name, None)
        else:
            pr["resolved"][name] = int(row)
        self._redetect()
        self._rebuild_measurement()
        self.changed.emit("data")

    def _redetect(self) -> None:
        """Detection of the edited table, keeping the roles and the scale already chosen."""
        old = self.detection
        if old is None or self.df is None:
            return
        det = kp.detect(self.df, self.technique)
        roles = {c.name: c.role for c in old.columns}
        for c in det.columns:
            c.role = roles.get(c.name, c.role)
        det.scale = old.scale
        kp.review(det)
        self.detection = det

    def pairing_issue(self) -> str:
        m = self.measurement
        if m is None or not m.pairing_pending:
            return ""
        col, _names = self._unmatched()
        if self.unresolved and col:
            sheet = (self.pairing or {}).get("conditions_sheet") or "the conditions"
            return (f"no sample is named in «{col}» of «{sheet}»: choose another conditions sheet, type the "
                    f"{m.scale} of each sample, or choose the pairing by row order.")
        if self.unresolved:
            col = str(self._chosen_option().get("key", ""))[3:]
            who = ", ".join(self.unresolved)
            return (f"{who}: the conditions name {'it' if len(self.unresolved) == 1 else 'them'} in several rows "
                    f"(or none) of «{col}»: choose the row, type the {m.scale}, or choose another pairing.")
        return ("the conditions do not say unambiguously which sample each row belongs to: check the pH of "
                "each sample and choose the pairing.")

    def confirm_pairing(self) -> None:
        m = self.measurement
        if m is None or not m.pairing_pending or self.unresolved:
            return
        m.pairing_pending = False
        self.refresh()
        self.changed.emit("data")

    def focus_pairing(self) -> None:
        scroll = self.parentWidget()
        while scroll is not None and not hasattr(scroll, "ensureWidgetVisible"):
            scroll = scroll.parentWidget()
        if scroll is not None:
            scroll.ensureWidgetVisible(self.combo_pairing)
        self.combo_pairing.setFocus()

    def attach(self, m: KnownPHMeasurement | None, technique: str) -> None:
        """Show a measurement from a project (reading its file again when it is there, so the
        assignment stays editable)."""
        self.set_technique(technique)
        self.measurement = m
        self.pairing = None
        self.df, self.detection, self.sheets = None, None, []
        if m is not None and m.source_path and Path(m.source_path).is_file():
            try:
                df, sheets, _chosen = kp.read_table(m.source_path, m.source_sheet or None)
                det = kp.detect(df, technique)
                if det.layout == m.layout:
                    for c in det.columns:
                        if c.name in m.column_roles:
                            c.role = m.column_roles[c.name]
                    det.scale = m.scale
                    kp.review(det)
                    self.df, self.detection, self.sheets = df, det, sheets
            except Exception:
                self.df = None
        self.refresh()

    def _on_sheet(self) -> None:
        m = self.measurement
        if m is None or not m.source_path:
            return
        self.load_file(m.source_path, str(self.combo_sheet.currentData() or ""))

    def _on_concentrations(self) -> None:
        """The totals of the samples of the measurement (those that have a pH)."""
        from hmfit_gui_qt.widgets.sample_concentrations import SampleConcentrationsDialog

        m = self.measurement
        if m is None or not m.n_samples:
            return
        columns, hint = {}, ""
        ok = self._rows.get("row_ok") if self._rows else None
        if self.df is not None and self.detection is not None and ok is not None and len(ok) == len(self.df.index) \
                and self.detection.layout == kp.SAMPLES_IN_ROWS:
            for c in self.detection.columns:
                if c.role in (kp.ROLE_VOLUME, kp.ROLE_UNUSED) and c.n_numeric:
                    values = pd.to_numeric(self.df[c.name], errors="coerce").tolist()
                    columns[c.name] = [x for x, on in zip(values, ok) if on]
                    hint = hint or (c.name if c.role == kp.ROLE_VOLUME else "")
        dialog = SampleConcentrationsDialog(m.sample_names, ["Compound"], m.sample_concentrations_for("Compound"), self,
                                            pH=m.pH, nmr=self.technique == kp.NMR, file_columns=columns,
                                            volume_hint=hint)
        if dialog.exec():
            spec = dialog.spec()
            m.sample_concentrations = {} if spec == {"mode": "constant"} else spec
            self.refresh()
            self.changed.emit("data")

    # ----------------------------------------------------------------- measurement
    def _rebuild_measurement(self, *, fit_labels: list[str] | None = None) -> None:
        """Arrays of the measurement from the table and the assignment, keeping the user's
        choices (signals included, samples used, the signal shown) where labels match."""
        m, det = self.measurement, self.detection
        if m is None or det is None or self.df is None:
            self.refresh()
            return
        old_fit = {lab: on for lab, on in zip(m.channel_labels, m.fit_channels)}
        old_use = {name: on for name, on in zip(m.sample_names, m.included)}
        old_shown = m.channel_labels[m.shown_channel] if 0 <= m.shown_channel < m.n_channels else ""
        old_samples = (list(m.sample_names), list(m.pH))
        manual = list(m.manual_pH)
        a = kp.build_arrays(self.df, det, manual)
        if len(manual) != len(a["row_names"]):
            m.manual_pH = [None] * len(a["row_names"])
        self._rows = a
        m.pH = a["pH"]
        m.signal = a["signal"]
        m.channel_labels = a["channel_labels"]
        m.channel_values = a["channel_values"]
        m.sample_names = a["sample_names"]
        if m.sample_concentrations and len(old_samples[1]) != len(m.pH):
            # the values were given for other samples: they are asked again, never re-paired
            m.sample_concentrations = {"mode": m.sample_concentrations.get("mode", "constant")}
        m.scale = det.scale
        m.layout = det.layout
        m.column_roles = {c.name: c.role for c in det.columns}
        sig = np.asarray(m.signal, float).reshape(len(m.pH), -1) if m.pH else np.empty((0, len(m.channel_labels)))
        if fit_labels is not None:
            m.fit_channels = [lab in fit_labels for lab in m.channel_labels]
        elif old_fit and any(lab in old_fit for lab in m.channel_labels):
            m.fit_channels = [old_fit.get(lab, False) for lab in m.channel_labels]
        else:
            m.fit_channels = kp.default_fit_channels(sig, self.technique)
        m.included = [old_use.get(name, True) for name in m.sample_names]
        if old_shown in m.channel_labels:
            m.shown_channel = m.channel_labels.index(old_shown)
        else:
            m.shown_channel = kp.most_informative(sig, m.fit_channels) if sig.size else 0
        m.normalise()
        self._update_pending()
        self.refresh()

    # ---------------------------------------------------------------------- refresh
    def refresh(self) -> None:
        self._syncing = True
        from hmfit_gui_qt.widgets.sample_concentrations import summary_text

        shown = self.measurement is not None and self.measurement.n_samples > 0
        self.btn_concentrations.setVisible(shown)
        if shown:
            self.btn_concentrations.setText(
                summary_text(self.measurement.sample_concentrations, nmr=self.technique == kp.NMR) + "…")
        try:
            self._refresh_source()
            self._refresh_columns()
            self._refresh_samples()
            self._refresh_signals()
        finally:
            self._syncing = False

    def _refresh_source(self) -> None:
        m, det = self.measurement, self.detection
        c = semantic_colors(self)
        self.combo_sheet.clear()
        for s in self.sheets:
            self.combo_sheet.addItem(s, s)
        self.combo_sheet.setVisible(len(self.sheets) > 1)
        if m is not None and m.source_sheet:
            self.combo_sheet.setCurrentIndex(max(0, self.combo_sheet.findData(m.source_sheet)))
        if m is None:
            what = "absorbance spectra" if self.technique == kp.UVVIS else "chemical shifts"
            self.lbl_source.setText(f"No data yet. Import a table of {what} measured at known pH, or use "
                                    f"«Determine pKa with these data» in the {self.text.name} tab.")
            self.lbl_found.setText("")
            self.btn_potentiometry.setVisible(False)
            self.btn_correct.setVisible(False)
            self.lbl_scale_note.setText("")
            return
        src = m.source or "data in the project"
        if m.source_sheet:
            src += f" › {m.source_sheet}"
        if m.origin_module:
            src += f" · from the {m.origin_module} tab"
        self.lbl_source.setText(f"<b>{_esc(m.name)}</b> · {_esc(src)}")
        self.combo_scale.setCurrentIndex(max(0, self.combo_scale.findData(m.scale)))
        self.lbl_scale_note.setText(kp.SCALE_NOTES.get(m.scale, ""))
        self.lbl_scale_note.setVisible(bool(kp.SCALE_NOTES.get(m.scale)))
        lines = []
        if det is not None:
            lines.append(_esc(det.found_text()))
            for p in det.problems:
                lines.append(f"<span style='color:{c.error}'>Missing: {_esc(p)}</span>")
            if det.looks_like_titration:
                lines.append(f"<span style='color:{c.warn}'>This looks like a potentiometric titration "
                             f"(volume added and pH). It can be opened in Potentiometry with the same file, "
                             f"or the assignment corrected below.</span>")
            for n in det.notes:
                lines.append(f"<span style='color:{c.muted}'>{_esc(n)}</span>")
        elif m.n_samples:
            lines.append(f"{m.n_samples} samples · {m.n_channels} {self.text.channels} (stored in the project).")
        self.lbl_found.setText("<br>".join(lines))
        self._refresh_pairing()
        self.btn_potentiometry.setVisible(bool(det and det.looks_like_titration and m.source_path))
        self.btn_correct.setVisible(bool(det and det.problems and det.layout == kp.SAMPLES_IN_ROWS))

    def _refresh_pairing(self) -> None:
        m, pr = self.measurement, self.pairing
        c = semantic_colors(self)
        options = (pr or {}).get("options", []) if m is not None else []
        choose = bool(m is not None and pr and (len(options) > 1 or m.pairing_pending))
        self.combo_pairing.clear()
        for o in options:
            self.combo_pairing.addItem(o["label"], o["key"])
            self.combo_pairing.setItemData(self.combo_pairing.count() - 1, o.get("detail", ""),
                                           Qt.ItemDataRole.ToolTipRole)
        if pr:
            self.combo_pairing.setCurrentIndex(max(0, self.combo_pairing.findData(pr.get("chosen", ""))))
        for w in (self.lbl_pairing_head, self.combo_pairing):
            w.setVisible(choose)
        self.btn_confirm_pairing.setVisible(bool(choose and m is not None and m.pairing_pending
                                                 and not self.unresolved))
        self._refresh_conflicts()
        sheets = (pr or {}).get("condition_sheets", []) if m is not None else []
        uncol, unnames = self._unmatched()
        show_sheets = bool(sheets and (pr or {}).get("redo") and (uncol or m.pairing_pending))
        self.combo_conditions_sheet.clear()
        if show_sheets:
            for sh in sheets:
                self.combo_conditions_sheet.addItem(sh, sh)
            self.combo_conditions_sheet.setCurrentIndex(
                max(0, self.combo_conditions_sheet.findData(pr.get("conditions_sheet", ""))))
        for w in (self.lbl_conditions_sheet, self.combo_conditions_sheet):
            w.setVisible(show_sheets)
        text = ""
        if m is not None and m.pairing:
            note = _esc((pr or {}).get("note", "") or m.pairing)
            if uncol:                     # both sheets side by side: the user sees they do not match
                ours = pr.get("data_names") or pr.get("samples", [])
                cond_sheet = pr.get("conditions_sheet") or "conditions"
                note = (f"No sample is named in «{_esc(uncol)}» of «{_esc(cond_sheet)}»."
                        f"<br>«{_esc(pr.get('data_sheet', 'data'))}»: {_esc(', '.join(ours))}"
                        f"<br>«{_esc(cond_sheet)}» › {_esc(uncol)}: {_esc(', '.join(unnames))}<br>")
                note += ("Choose another conditions sheet, type the pH of each sample in Samples, or choose "
                         "the pairing by row order." if m.pairing_pending else
                         f"Chosen: {_esc(self._chosen_option().get('label', ''))}.")
            if m.pairing_pending and uncol:
                text = f"<span style='color:{c.warn}'><b>Check the pairing:</b> {note}</span>"
            elif uncol:
                text = f"<span style='color:{c.muted}'>{note}</span>"
            elif m.pairing_pending:
                text = (f"<span style='color:{c.warn}'><b>Check the pairing:</b> {note} The pH each sample "
                        f"received is in Samples.</span>")
            elif self._chosen_option().get("conflicts") or self._chosen_option().get("missing"):
                done = ", ".join(f"{n} → row {r + 1}" for n, r in (pr or {}).get("resolved", {}).items())
                text = (f"<span style='color:{c.muted}'>{note}" + (f" Chosen: {_esc(done)}." if done else "")
                        + "</span>")
            else:
                text = f"<span style='color:{c.muted}'>{note}</span>"
        self.lbl_pairing.setText(text)
        self.lbl_pairing.setVisible(bool(text))

    def _refresh_conflicts(self) -> None:
        """One row per sample named by several rows of the conditions: which row it takes."""
        opt, pr = self._chosen_option(), self.pairing or {}
        conflicts = opt.get("conflicts", {}) if self.measurement is not None else {}
        while self.conflict_grid.count():
            item = self.conflict_grid.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.conflict_combos = {}
        for r, (name, rows) in enumerate(conflicts.items()):
            lab = QLabel(f"Sample {name} takes", self.conflict_box)
            combo = QComboBox(self.conflict_box)
            combo.addItem("Choose its row…", None)
            for cand in rows:
                combo.addItem(cand["label"], cand["row"])
            chosen = pr.get("resolved", {}).get(name)
            combo.setCurrentIndex(max(0, combo.findData(chosen)) if chosen is not None else 0)
            combo.activated.connect(lambda _i, n=name, cb=combo: self.resolve_sample(n, cb.currentData()))
            self.conflict_grid.addWidget(lab, r, 0)
            self.conflict_grid.addWidget(combo, r, 1)
            self.conflict_combos[name] = combo
        self.conflict_box.setVisible(bool(conflicts))

    def _refresh_columns(self) -> None:
        det = self.detection
        tb = self.table_columns
        tb.setRowCount(0)
        if det is None:
            tb.setVisible(False)
            return
        tb.setVisible(True)
        tb.setRowCount(len(det.columns))
        for i, col in enumerate(det.columns):
            name = QTableWidgetItem(col.name)
            name.setFlags(Qt.ItemFlag.ItemIsEnabled)
            tb.setItem(i, 0, name)
            if det.layout == kp.CHANNELS_IN_ROWS and i == 0:
                fixed = QTableWidgetItem("Wavelength axis")
                fixed.setFlags(Qt.ItemFlag.ItemIsEnabled)
                tb.setItem(i, 1, fixed)
            else:
                combo = tb.cellWidget(i, 1)
                if not isinstance(combo, QComboBox):
                    combo = QComboBox(tb)
                    tb.setCellWidget(i, 1, combo)
                    combo.activated.connect(lambda _x, c=combo: self._on_role(c))
                combo.blockSignals(True)
                combo.clear()
                roles = (kp.ROLE_SIGNAL, kp.ROLE_UNUSED) if det.layout == kp.CHANNELS_IN_ROWS else kp.ROLES
                for r in roles:
                    label = ("Spectrum of a sample" if r == kp.ROLE_SIGNAL else "Not used") \
                        if det.layout == kp.CHANNELS_IN_ROWS else self._role_label(r)
                    combo.addItem(label, r)
                combo.setProperty("column", col.name)
                combo.setCurrentIndex(max(0, combo.findData(col.role)))
                combo.blockSignals(False)
            content = QTableWidgetItem(col.range_text())
            content.setFlags(Qt.ItemFlag.ItemIsEnabled)
            content.setToolTip(f"{col.range_text()}\nProposed because: {col.reason}" if col.reason else col.range_text())
            tb.setItem(i, 2, content)

    def _role_label(self, role: str) -> str:
        if role == kp.ROLE_ACIDITY:
            return f"{self.detection.scale if self.detection else 'pH'} of the sample"
        if role == kp.ROLE_SIGNAL:
            return "Absorbance" if self.technique == kp.UVVIS else "Shift (ppm)"
        return kp.ROLE_LABELS[role]

    def _refresh_samples(self) -> None:
        m = self.measurement
        tb = self.table_samples
        tb.blockSignals(True)
        tb.setRowCount(0)
        scale = m.scale if m is not None else "pH"
        tb.horizontalHeaderItem(1).setText(scale)
        if m is None:
            tb.blockSignals(False)
            self.lbl_samples.setText("")
            return
        if self._rows:
            names, row_ph, ok = self._rows["row_names"], self._rows["row_pH"], self._rows["row_ok"]
            file_ph = self._rows["row_file_pH"]
            Y = np.asarray(self._rows["row_signal"], float)
        else:   # stored in the project, no file to re-read
            names, row_ph, ok = m.sample_names, m.pH, [True] * m.n_samples
            file_ph = list(m.pH)
            Y = np.asarray(m.signal, float).reshape(m.n_samples, -1) if m.n_samples else np.empty((0, 0))
        use = dict(zip(m.sample_names, m.included))
        shown = m.shown_channel
        tb.setRowCount(len(names))
        manual = m.manual_pH if len(m.manual_pH) == len(names) else [None] * len(names)
        for i, name in enumerate(names):
            it = QTableWidgetItem(str(name))
            it.setFlags(Qt.ItemFlag.ItemIsEnabled)
            tb.setItem(i, 0, it)
            ph = row_ph[i]
            ph_item = QTableWidgetItem("" if ph is None or not math.isfinite(ph) else f"{ph:.4g}")
            ph_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            ph_item.setData(Qt.ItemDataRole.UserRole, i)
            if manual[i] is not None:
                f = ph_item.font()
                f.setItalic(True)
                ph_item.setFont(f)
                ph_item.setToolTip(f"Typed here; the file says {file_ph[i] if file_ph[i] is not None else 'nothing'}.")
            elif ph is None:
                ph_item.setToolTip(f"Type the {scale} of this sample.")
            if str(name) in self.unresolved:
                ph_item.setBackground(QColor(semantic_colors(self).warn).lighter(170)
                                      if self.palette().window().color().lightness() > 128
                                      else QColor(semantic_colors(self).warn).darker(250))
                ph_item.setToolTip(f"The conditions do not say which row is {name}: choose its row, another "
                                   f"conditions sheet or pairing above, or type its {scale} here.")
            tb.setItem(i, 1, ph_item)
            chk = QTableWidgetItem("")
            chk.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            if ok[i]:
                chk.setCheckState(Qt.CheckState.Checked if use.get(str(name), True) else Qt.CheckState.Unchecked)
            else:
                chk.setFlags(Qt.ItemFlag.NoItemFlags)
                chk.setToolTip(f"No {scale}: not part of the analysis.")
            chk.setData(Qt.ItemDataRole.UserRole, str(name))
            tb.setItem(i, 2, chk)
            val = ""
            if Y.ndim == 2 and Y.shape[0] > i and 0 <= shown < Y.shape[1] and np.isfinite(Y[i, shown]):
                val = f"{Y[i, shown]:.5g}"
            vi = QTableWidgetItem(val)
            vi.setFlags(Qt.ItemFlag.ItemIsEnabled)
            vi.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            tb.setItem(i, 3, vi)
        tb.blockSignals(False)
        label = m.channel_labels[shown] if 0 <= shown < m.n_channels else ""
        tb.horizontalHeaderItem(3).setText(f"{self.text.signal} · {label}" if label else "Signal shown")
        missing = sum(1 for v in row_ph if v is None or not math.isfinite(v))
        used = sum(m.included)
        if not m.n_channels:
            self.lbl_samples.setText(f"{len(names)} rows · no signal assigned yet")
            return
        txt = f"{used} of {m.n_samples} used"
        if missing:
            txt += f" · {missing} without {scale}: type it to include them"
        self.lbl_samples.setText(txt)

    def _refresh_signals(self) -> None:
        m = self.measurement
        lw = self.list_signals
        lw.blockSignals(True)
        lw.clear()
        if m is None or not m.n_channels:
            lw.blockSignals(False)
            self.lbl_signals.setText("")
            return
        Y = np.asarray(m.signal, float).reshape(m.n_samples, -1) if m.n_samples else np.empty((0, m.n_channels))
        unit = f" {self.text.unit}" if self.text.unit else ""
        for j in kp.channel_order(m.channel_labels, m.channel_values):
            col = Y[:, j] if Y.size else np.asarray([])
            fin = col[np.isfinite(col)]
            span = f"   Δ {np.ptp(fin):.3g}{unit}" if fin.size else "   no values"
            item = QListWidgetItem(f"{m.channel_labels[j]}{span}")
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if m.fit_channels[j] else Qt.CheckState.Unchecked)
            item.setData(Qt.ItemDataRole.UserRole, j)
            if j == m.shown_channel:
                f = item.font()
                f.setBold(True)
                item.setFont(f)
                item.setToolTip("Shown in the plot")
            lw.addItem(item)
        lw.blockSignals(False)
        n_fit = sum(m.fit_channels)
        self.lbl_signals.setText(
            f"{n_fit} of {m.n_channels} {self.text.channels} included. Bold: the signal shown in the plot "
            f"(click a name to show it; that does not change the fit).")

    # ---------------------------------------------------------------------- edits
    def _on_scale(self) -> None:
        if self._syncing or self.measurement is None:
            return
        scale = str(self.combo_scale.currentData() or "pH")
        if self.detection is not None:
            self.detection.scale = scale
        self.measurement.scale = scale
        self.refresh()
        self.changed.emit("data")

    def _on_role(self, combo: QComboBox) -> None:
        det = self.detection
        if det is None:
            return
        name = str(combo.property("column"))
        role = str(combo.currentData())
        if role == kp.ROLE_ACIDITY:
            for c in det.columns:     # one pH column
                if c.role == kp.ROLE_ACIDITY and c.name != name:
                    c.role = kp.ROLE_UNUSED
            sc = kp.acidity_scale_of(name)
            if sc:
                det.scale = sc
        for c in det.columns:
            if c.name == name:
                c.role = role
        kp.review(det)
        self._rebuild_measurement()
        self.changed.emit("data")

    def _on_sample_item(self, item: QTableWidgetItem) -> None:
        if self._syncing or self.measurement is None:
            return
        m = self.measurement
        if item.column() == 1:
            idx = int(item.data(Qt.ItemDataRole.UserRole))
            n = len(self._rows.get("row_names", [])) or m.n_samples
            if len(m.manual_pH) != n:
                m.manual_pH = [None] * n
            text = item.text().strip()
            value = _float(text) if text else None
            if text and value is None:
                self.refresh()
                return
            file_value = self._rows["row_file_pH"][idx] if self._rows else None
            m.manual_pH[idx] = None if value is not None and file_value is not None and value == file_value else value
            if not self._rows:          # no file: edit the stored values directly
                if value is not None:
                    m.pH[idx] = value
                self.refresh()
            else:
                self._rebuild_measurement()
            self.changed.emit("data")
        elif item.column() == 2:
            name = str(item.data(Qt.ItemDataRole.UserRole))
            if name in m.sample_names:
                m.included[m.sample_names.index(name)] = item.checkState() == Qt.CheckState.Checked
                self.refresh()
                self.changed.emit("data")

    def _on_signal_item(self, item: QListWidgetItem) -> None:
        if self._syncing or self.measurement is None:
            return
        j = int(item.data(Qt.ItemDataRole.UserRole))
        self.measurement.fit_channels[j] = item.checkState() == Qt.CheckState.Checked
        self.refresh()
        self.changed.emit("data")

    def _on_signal_current(self, row: int) -> None:
        if self._syncing or self.measurement is None or row < 0:
            return
        item = self.list_signals.item(row)
        if item is not None:
            self.set_shown(int(item.data(Qt.ItemDataRole.UserRole)))

    def set_shown(self, index: int) -> None:
        m = self.measurement
        if m is None or not 0 <= index < m.n_channels or index == m.shown_channel:
            return
        m.shown_channel = index
        self.refresh()
        self.changed.emit("shown")

    def set_fit_all(self, on: bool) -> None:
        if self.measurement is None:
            return
        self.measurement.fit_channels = [on] * self.measurement.n_channels
        self.refresh()
        self.changed.emit("data")

    def set_fit_largest(self) -> None:
        m = self.measurement
        if m is None or not m.n_channels:
            return
        Y = np.asarray(m.signal, float).reshape(m.n_samples, -1)
        spread = np.nanmax(Y, axis=0) - np.nanmin(Y, axis=0)
        k = max(1, min(m.n_channels, 8 if m.n_channels > 8 else m.n_channels))
        top = set(np.argsort(np.where(np.isfinite(spread), spread, -np.inf))[::-1][:k].tolist())
        m.fit_channels = [j in top for j in range(m.n_channels)]
        self.refresh()
        self.changed.emit("data")

    def focus_assignment(self) -> None:
        self.table_columns.setFocus()
        if self.table_columns.rowCount():
            self.table_columns.setCurrentCell(0, 1)

    def focus_samples(self) -> None:
        self.table_samples.setFocus()
        for i in range(self.table_samples.rowCount()):
            if not self.table_samples.item(i, 1).text():
                self.table_samples.setCurrentCell(i, 1)
                return

    def _on_potentiometry(self) -> None:
        m = self.measurement
        if m is not None and m.source_path:
            self.potentiometry_requested.emit(m.source_path, m.source_sheet)


__all__ = ["KnownPHDataPanel"]
