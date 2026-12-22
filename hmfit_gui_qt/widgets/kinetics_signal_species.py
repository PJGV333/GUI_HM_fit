"""Observed species of kinetic signals: the expanded editor.

Spectra, single channels and scalar signals first say how the species are chosen: every
species in every channel (the full-spectrum model), the same observed species for every
channel, or a choice per channel. A species that is not chosen is silent: its contribution is
exactly zero. NMR integrals are always assigned per integral.

Per channel, one row per fitted integral. *Species* chooses one species ("Select species…" until the
researcher decides; nothing is preselected) or "Several species…", which enables the species
columns to tick, and then *Contribution*: independent coefficients, a known ratio (e.g. 3:6)
with one common scale factor, or known coefficients that are not refined. "Assign all to…" gives every signal one species at once.
The model behind it is documented in :mod:`hmfit.kinetics.observation.signal_assignment`.
"""
from __future__ import annotations

from typing import Any, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from hmfit.kinetics.observation.signal_assignment import (
    OBS_ALL,
    OBS_COMMON,
    OBS_PER_CHANNEL,
    UNASSIGNED_SPECIES_LABEL,
    observation_mode,
    observed_species,
    parse_assignment,
    parse_coefficient_text,
    parse_ratio_text,
)

SEVERAL_LABEL = "Several species…"
ASSIGN_ALL_LABEL = "Assign all to…"
MODE_INDEPENDENT = "Independent coefficients"
MODE_RATIO = "Known ratio"
MODE_SINGLE = "Coefficient refined"
MODE_KNOWN = "Known coefficients"
#: channels beyond which a choice per channel is not offered (one species set for all, instead)
MAX_CHANNEL_ROWS = 80
OBSERVATION_LABELS = (
    (OBS_ALL, "Every species, in every channel"),
    (OBS_COMMON, "Same observed species for all channels"),
    (OBS_PER_CHANNEL, "Species chosen per channel"),
)


def assignment_summary(dataset: Any, species: Sequence[str]) -> tuple[int, int, list[str]]:
    """(assigned, total, pending labels) of the signals of a data set (invalid = pending)."""
    labels = [str(c) for c in (getattr(dataset, "channel_labels", None) or [])]
    mode = observation_mode(dataset)
    if mode != OBS_PER_CHANNEL:
        try:
            observed_species(dataset, species)
        except ValueError:
            return 0, len(labels), ["the observed species"]
        return len(labels), len(labels), []
    raw = list(getattr(dataset, "signal_assignment", None) or [])
    pending = []
    for j, label in enumerate(labels):
        try:
            ok = parse_assignment(raw[j] if j < len(raw) else None, signal=label, species_names=species) is not None
        except ValueError:
            ok = False
        if not ok:
            pending.append(label)
    return len(labels) - len(pending), len(labels), pending


def observation_text(dataset: Any, species: Sequence[str]) -> str:
    """'all (A, B)' or 'A · silent: B' for the data card and the run summary."""
    seen = observed_species(dataset, species)
    silent = [v for v in species if v not in seen]
    if not silent:
        kind = "all" if observation_mode(dataset) != OBS_PER_CHANNEL else "per channel"
        return f"{kind} ({', '.join(seen)})"
    return f"{', '.join(seen)} · silent: {', '.join(silent)}"


class SignalSpeciesDialog(QDialog):
    COL_SIGNAL, COL_SPECIES, COL_MODE, COL_RATIO = 0, 1, 2, 3

    def __init__(self, dataset: Any, species: Sequence[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.species = [str(s) for s in species]
        self.labels = [str(c) for c in (getattr(dataset, "channel_labels", None) or [])]
        raw = list(getattr(dataset, "signal_assignment", None) or [])
        self.integrals = str(getattr(dataset, "technique", "") or "") == "nmr_integrals"
        self._title = "Species of the NMR integrals" if self.integrals else "Observed species"
        self.setWindowTitle(f"{self._title} · {getattr(dataset, 'name', '')}")
        outer = QVBoxLayout(self)
        intro = QLabel(
            ("Choose the species whose concentration each integral follows: "
             "I<sub>s</sub>(t) = Σ a<sub>si</sub> c<sub>i</sub>(t) over the species chosen (a<sub>si</sub> = 0 for "
             "the others; no baseline). With several species, refine each coefficient or give their known "
             "ratio (e.g. 3:6, one common scale refined). No quantitative-NMR normalisation is assumed.")
            if self.integrals else
            ("Signal(t) = Σ a<sub>i</sub> c<sub>i</sub>(t) over the observed species, without baseline. A species "
             "that is not chosen is silent: it reacts, but its contribution is exactly 0."), self)
        intro.setWordWrap(True)
        outer.addWidget(intro)
        self.mode_combo_obs = QComboBox(self)
        for key, text in OBSERVATION_LABELS:
            self.mode_combo_obs.addItem(text, key)
        self._per_channel_available = self.integrals or len(self.labels) <= MAX_CHANNEL_ROWS
        if not self._per_channel_available:
            item = self.mode_combo_obs.model().item(self.mode_combo_obs.findData(OBS_PER_CHANNEL))
            item.setEnabled(False)
            item.setToolTip(f"Available up to {MAX_CHANNEL_ROWS} channels in the fit.")
        mode_now = observation_mode(dataset)
        self.mode_combo_obs.setCurrentIndex(self.mode_combo_obs.findData(mode_now))
        self.mode_combo_obs.setVisible(not self.integrals)
        outer.addWidget(self.mode_combo_obs)
        self.stack = QStackedWidget(self)
        outer.addWidget(self.stack, 1)

        # every species: nothing to choose
        page_all = QLabel(f"All species contribute: {', '.join(self.species)}.", self)
        page_all.setWordWrap(True)
        page_all.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.stack.addWidget(page_all)
        # one set of species for every channel (nothing preselected)
        page_common = QWidget(self)
        common = QVBoxLayout(page_common)
        common.setContentsMargins(0, 0, 0, 0)
        stored = {str(v) for v in (getattr(dataset, "observed_species", None) or [])}
        self.common_checks: list[QCheckBox] = []
        for name in self.species:
            chk = QCheckBox(name, page_common)
            chk.setChecked(mode_now == OBS_COMMON and name in stored)
            common.addWidget(chk)
            self.common_checks.append(chk)
        common.addStretch(1)
        self.stack.addWidget(page_common)
        page_channels = QWidget(self)
        layout = QVBoxLayout(page_channels)
        layout.setContentsMargins(0, 0, 0, 0)
        self.stack.addWidget(page_channels)
        self.mode_combo_obs.currentIndexChanged.connect(self._sync_mode)
        self._sync_mode()
        bulk = QHBoxLayout()
        self.assign_all_combo = QComboBox(self)
        self.assign_all_combo.addItem(ASSIGN_ALL_LABEL, None)
        for name in self.species:
            self.assign_all_combo.addItem(name, name)
        self.assign_all_combo.activated.connect(self._on_assign_all)
        bulk.addWidget(self.assign_all_combo)
        bulk.addStretch(1)
        layout.addLayout(bulk)

        n_sp = len(self.species)
        rows = self.labels if self._per_channel_available else []
        self.table = QTableWidget(len(rows), 4 + n_sp, self)
        self.table.setHorizontalHeaderLabels(["Signal", "Species", "Contribution", "Ratio / value"] + self.species)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.species_combos: list[QComboBox] = []
        self.mode_combos: list[QComboBox] = []
        self.ratio_edits: list[QLineEdit] = []
        self.checks: list[list[QCheckBox]] = []
        for row, label in enumerate(rows):
            item = QTableWidgetItem(label)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row, self.COL_SIGNAL, item)
            combo = QComboBox(self.table)
            combo.addItem(UNASSIGNED_SPECIES_LABEL, None)
            for name in self.species:
                combo.addItem(name, name)
            combo.addItem(SEVERAL_LABEL, "__several__")
            combo.currentIndexChanged.connect(lambda _i, r=row: self._sync_row(r))
            self.table.setCellWidget(row, self.COL_SPECIES, combo)
            self.species_combos.append(combo)
            mode = QComboBox(self.table)
            self._fill_modes(mode, several=False)
            mode.currentIndexChanged.connect(lambda _i, r=row: self._sync_row(r))
            self.table.setCellWidget(row, self.COL_MODE, mode)
            self.mode_combos.append(mode)
            edit = QLineEdit(self.table)
            edit.setPlaceholderText("")
            self.table.setCellWidget(row, self.COL_RATIO, edit)
            self.ratio_edits.append(edit)
            row_checks = []
            for k in range(n_sp):
                chk = QCheckBox(self.table)
                chk.toggled.connect(lambda _c, r=row: self._sync_row(r))
                self.table.setCellWidget(row, 4 + k, chk)
                row_checks.append(chk)
            self.checks.append(row_checks)
            try:
                current = parse_assignment(raw[row] if row < len(raw) else None, signal=label,
                                           species_names=self.species)
            except ValueError:
                current = None        # stored but no longer valid: shown unassigned, named on Process
            self._load_row(row, current)
        layout.addWidget(self.table, 1)
        layout = outer
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Use these assignments")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.resize(min(980, 460 + 90 * n_sp), min(640, 220 + 34 * max(self.table.rowCount(), 3)))

    def _sync_mode(self, *_args) -> None:
        self.stack.setCurrentIndex([key for key, _ in OBSERVATION_LABELS].index(self.mode_combo_obs.currentData()))

    # ----------------------------------------------------------------- rows
    @staticmethod
    def _fill_modes(combo: QComboBox, *, several: bool) -> None:
        """The contribution modes that apply to one species, or to several."""
        keep = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        for text, key in (((MODE_INDEPENDENT, "independent"), (MODE_RATIO, "ratio")) if several else
                          ((MODE_SINGLE, "single"),)) + ((MODE_KNOWN, "known"),):
            combo.addItem(text, key)
        combo.setCurrentIndex(max(combo.findData(keep), 0))
        combo.blockSignals(False)

    def _load_row(self, row: int, a) -> None:
        combo = self.species_combos[row]
        combo.blockSignals(True)
        for chk in self.checks[row]:
            chk.blockSignals(True)
            chk.setChecked(False)
        if a is None:
            combo.setCurrentIndex(0)
        elif len(a.species) == 1:
            combo.setCurrentIndex(combo.findData(a.species[0]))
            self._fill_modes(self.mode_combos[row], several=False)
            self.mode_combos[row].setCurrentIndex(self.mode_combos[row].findData(a.mode))
        else:
            combo.setCurrentIndex(combo.findData("__several__"))
            for name in a.species:
                self.checks[row][self.species.index(name)].setChecked(True)
            self._fill_modes(self.mode_combos[row], several=True)
            self.mode_combos[row].setCurrentIndex(self.mode_combos[row].findData(a.mode))
            if a.ratios is not None:
                self.ratio_edits[row].setText(":".join(
                    str(int(r)) if float(r).is_integer() else f"{r:g}" for r in a.ratios))
        if a is not None and a.coefficients is not None:
            self.ratio_edits[row].setText("; ".join(f"{v:g}" if float(f"{v:g}") == v else repr(v)
                                                    for v in a.coefficients))
        combo.blockSignals(False)
        for chk in self.checks[row]:
            chk.blockSignals(False)
        self._sync_row(row)

    def _sync_row(self, row: int) -> None:
        from hmfit_gui_qt.style.theme import current_tokens

        data = self.species_combos[row].currentData()
        several = data == "__several__"
        for k, chk in enumerate(self.checks[row]):
            chk.setEnabled(several)
            if not several:
                chk.blockSignals(True)
                chk.setChecked(data == self.species[k])
                chk.blockSignals(False)
        mode = self.mode_combos[row]
        if (mode.findData("ratio") >= 0) != several:
            self._fill_modes(mode, several=several)
        mode.setEnabled(data is not None)
        ratio = several and mode.currentData() == "ratio"
        known = data is not None and mode.currentData() == "known"
        self.ratio_edits[row].setEnabled(ratio or known)
        # an example, only where it applies
        self.ratio_edits[row].setPlaceholderText("3:6" if ratio else ("1; 0.5" if several else "1") if known else "")
        self.ratio_edits[row].setToolTip(
            "One coefficient per species, separated by ';' (signal per concentration unit): 1 when the signal is "
            "the concentration itself, 100/c0 for a percentage of the initial concentration." if known else "")
        pending = data is None
        t = current_tokens()
        self.species_combos[row].setStyleSheet(
            f"QComboBox {{ border: 2px solid {t.error}; border-radius: 3px; }}" if pending else "")
        self.species_combos[row].setToolTip("Choose the species this signal follows." if pending else "")

    def _on_assign_all(self, index: int) -> None:
        name = self.assign_all_combo.itemData(index)
        if name is None:
            return
        for combo in self.species_combos:
            combo.setCurrentIndex(combo.findData(name))
        self.assign_all_combo.setCurrentIndex(0)

    # ---------------------------------------------------------------- result
    def row_assignment(self, row: int) -> dict[str, Any] | None:
        """The row as stored ({"species", "mode", "ratios"}) or None (unassigned). Raises
        ValueError for an incomplete 'Several species…' row."""
        label = self.labels[row]
        data = self.species_combos[row].currentData()
        if data is None:
            return None
        if data != "__several__":
            single: dict[str, Any] = {"species": [str(data)], "mode": str(self.mode_combos[row].currentData())}
            if single["mode"] == "known":
                single["coefficients"] = list(parse_coefficient_text(self.ratio_edits[row].text()))
                parse_assignment(single, signal=label, species_names=self.species)
            return single
        chosen = [self.species[k] for k, chk in enumerate(self.checks[row]) if chk.isChecked()]
        mode = str(self.mode_combos[row].currentData())
        entry: dict[str, Any] = {"species": chosen, "mode": mode}
        if mode == "ratio":
            entry["ratios"] = list(parse_ratio_text(self.ratio_edits[row].text()))
        elif mode == "known":
            entry["coefficients"] = list(parse_coefficient_text(self.ratio_edits[row].text()))
        parse_assignment(entry, signal=label, species_names=self.species)     # same rules as the core
        return entry

    def assignments(self) -> list[dict[str, Any] | None]:
        return [self.row_assignment(r) for r in range(self.table.rowCount())]

    def observation(self) -> dict[str, Any]:
        """The fields of the data set: observation_mode, observed_species, signal_assignment."""
        mode = str(self.mode_combo_obs.currentData())
        chosen = [name for name, chk in zip(self.species, self.common_checks) if chk.isChecked()]
        if mode == OBS_COMMON and not chosen:
            raise ValueError("Tick at least one observed species.")
        return {"observation_mode": mode,
                "observed_species": chosen if mode == OBS_COMMON else [],
                "signal_assignment": self.assignments() if mode == OBS_PER_CHANNEL else []}

    def _accept(self) -> None:
        try:
            self.observation()
        except ValueError as exc:
            QMessageBox.warning(self, self._title, str(exc))
            return
        self.accept()


__all__ = ["SignalSpeciesDialog", "assignment_summary", "observation_text", "SEVERAL_LABEL", "ASSIGN_ALL_LABEL"]
