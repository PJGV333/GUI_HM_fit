# SPDX-License-Identifier: GPL-3.0-or-later
"""Acid-base at known pH: total concentration of each component in each sample.

One compact dialog for the classic and the guided interface. It edits the declaration of
``hmfit_core.acid_base_samples`` (constant, already corrected, per sample, from volumes) and
shows the totals the core computes from it. Nothing is guessed: the default is the same
concentration in every sample, and a volume or concentration column of the file is offered as
a starting value only after the mode that uses it is chosen.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from hmfit_core import acid_base_samples as samples

EXPLAIN = {
    samples.CONSTANT: "The responses absorb the concentration. Use it when no volume was added, or the volume is "
                      "negligible.",
    samples.CORRECTED: "The file already holds signals corrected for dilution. No further correction is applied.",
    samples.PER_SAMPLE: "Type or paste the total (analytical) concentration of each component in each sample. The "
                        "measured signals are not modified: the concentrations enter the model.",
    samples.VOLUMES: "C = (C₀·V₀ + Cₜ·V) / (V₀ + V), additive volumes, with V the total volume added up to each "
                     "sample. The measured signals are not modified.",
}


def summary_text(spec: Mapping[str, Any] | None, *, nmr: bool = False) -> str:
    """One line for the panel: how the concentrations of the samples are taken."""
    try:
        mode = samples.mode_of(spec)
    except samples.SampleConcentrationError:
        return "Concentrations: not valid"
    text = {samples.CONSTANT: "same in every sample", samples.CORRECTED: "signals already corrected for dilution",
            samples.PER_SAMPLE: "given for each sample", samples.VOLUMES: "from the volumes added"}[mode]
    if nmr and mode in (samples.PER_SAMPLE, samples.VOLUMES):
        text += " (recorded; they cancel in the shifts)"
    return f"Concentrations: {text}"


def _num(value: Any) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return ""
    return repr(v) if np.isfinite(v) else ""


class SampleConcentrationsDialog(QDialog):
    def __init__(self, sample_names: Sequence[str], components: Sequence[str], spec: Mapping[str, Any] | None = None,
                 parent: QWidget | None = None, *, pH: Sequence[Any] = (), nmr: bool = False,
                 file_columns: Mapping[str, Sequence[Any]] | None = None, volume_hint: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle("Concentrations of the samples")
        self.names = [str(v) for v in sample_names]
        self.components = [str(c) for c in components]
        self.file_columns = {str(k): list(v) for k, v in dict(file_columns or {}).items()
                             if len(list(v)) == len(self.names)}
        self.volume_hint = volume_hint
        self._pH = list(pH) if len(list(pH)) == len(self.names) else [None] * len(self.names)
        spec = dict(spec or {})
        # file column copied into each target ("added_volume" or a component): it holds
        # conditions, so the fit must not read it as a signal
        self._sources = {str(k): str(c) for k, c in dict(spec.get("source_columns") or {}).items()}
        v = QVBoxLayout(self)
        self.combo_mode = QComboBox(self)
        for m in samples.MODES:
            self.combo_mode.addItem(samples.MODE_TEXT[m], m)
        self.combo_mode.setCurrentIndex(self.combo_mode.findData(samples.mode_of(spec)))
        v.addWidget(self.combo_mode)
        self.lbl_explain = QLabel("", self)
        self.lbl_explain.setWordWrap(True)
        v.addWidget(self.lbl_explain)
        if nmr:
            note = QLabel("NMR shifts at known pH do not depend on the total: it is recorded, not applied.", self)
            note.setWordWrap(True)
            v.addWidget(note)
        # volumes: V0 and one row per component
        self.box_volumes = QWidget(self)
        bv = QVBoxLayout(self.box_volumes)
        bv.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("Initial volume V₀ (same unit as V added)", self))
        self.edit_v0 = QLineEdit(_num(spec.get("initial_volume")), self)
        self.edit_v0.setMaximumWidth(120)
        self.edit_v0.textChanged.connect(self._preview)
        row.addWidget(self.edit_v0)
        row.addStretch(1)
        bv.addLayout(row)
        self.table_stock = QTableWidget(len(self.components), 3, self)
        self.table_stock.setHorizontalHeaderLabels(["Component", "Initial C₀ (M)", "In the titrant Cₜ (M)"])
        self.table_stock.verticalHeader().setVisible(False)
        self.table_stock.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        c0, ct = dict(spec.get("initial") or {}), dict(spec.get("titrant") or {})
        for r, comp in enumerate(self.components):
            self._set(self.table_stock, r, 0, comp, editable=False)
            self._set(self.table_stock, r, 1, _num(c0.get(comp)))
            self._set(self.table_stock, r, 2, _num(ct.get(comp, 0.0)))
        self.table_stock.setFixedHeight(min(160, 34 + 30 * max(len(self.components), 1)))
        self.table_stock.itemChanged.connect(self._preview)
        bv.addWidget(self.table_stock)
        v.addWidget(self.box_volumes)
        # samples
        row = QHBoxLayout()
        self.lbl_fill = QLabel("Fill from a column of the file", self)
        row.addWidget(self.lbl_fill)
        self.combo_target = QComboBox(self)
        row.addWidget(self.combo_target)
        self.combo_fill = QComboBox(self)
        self.combo_fill.addItem("choose a column…", None)
        for name in self.file_columns:
            self.combo_fill.addItem(name, name)
        self.combo_fill.activated.connect(self._on_fill)
        row.addWidget(self.combo_fill)
        row.addStretch(1)
        v.addLayout(row)
        n = len(self.components)
        self.table = QTableWidget(len(self.names), 3 + n, self)
        self.table.setHorizontalHeaderLabels(["Sample", "pH", "V added"] + [f"{c} (M)" for c in self.components])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        totals, added = dict(spec.get("totals") or {}), list(spec.get("added_volume") or [])
        for i, name in enumerate(self.names):
            self._set(self.table, i, 0, name, editable=False)
            ph = self._pH[i]
            self._set(self.table, i, 1, "" if ph is None else f"{float(ph):.4g}", editable=False)
            self._set(self.table, i, 2, _num(added[i]) if i < len(added) else "")
            for j, comp in enumerate(self.components):
                vals = list(totals.get(comp) or [])
                self._set(self.table, i, 3 + j, _num(vals[i]) if i < len(vals) else "")
        self.table.itemChanged.connect(self._preview)
        v.addWidget(self.table, 1)
        row = QHBoxLayout()
        row.addWidget(QLabel("Path length (cm)", self))
        path = spec.get("path_length")
        self._path_list = list(path) if path is not None and np.ndim(path) > 0 else None
        self.edit_path = QLineEdit("" if path is None else "per sample" if self._path_list else _num(path), self)
        self.edit_path.setPlaceholderText("1")
        self.edit_path.setMaximumWidth(120)
        self.edit_path.setEnabled(self._path_list is None)
        row.addWidget(self.edit_path)
        row.addStretch(1)
        self._path_row = [row.itemAt(0).widget(), self.edit_path]
        v.addLayout(row)
        self.lbl_status = QLabel("", self)
        self.lbl_status.setWordWrap(True)
        v.addWidget(self.lbl_status)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        v.addWidget(buttons)
        self.combo_mode.currentIndexChanged.connect(self._sync)
        self._busy = False
        self._sync()
        self.resize(min(760, 420 + 110 * n), 520)

    # ------------------------------------------------------------------------------ helpers
    @staticmethod
    def _set(table: QTableWidget, r: int, c: int, text: str, *, editable: bool = True) -> None:
        item = table.item(r, c)
        if item is None:
            item = QTableWidgetItem()
            table.setItem(r, c, item)
        item.setText(text)
        flags = item.flags() | Qt.ItemFlag.ItemIsEditable
        item.setFlags(flags if editable else flags & ~Qt.ItemFlag.ItemIsEditable)

    def _text(self, table: QTableWidget, r: int, c: int) -> str:
        item = table.item(r, c)
        return "" if item is None else item.text().strip().replace(",", ".")

    def mode(self) -> str:
        return str(self.combo_mode.currentData())

    def _sync(self, *_args) -> None:
        mode = self.mode()
        detailed = mode in (samples.PER_SAMPLE, samples.VOLUMES)
        self.lbl_explain.setText(EXPLAIN[mode])
        self.box_volumes.setVisible(mode == samples.VOLUMES)
        self.table.setVisible(detailed)
        for w in (self.lbl_fill, self.combo_fill, self.combo_target):
            w.setVisible(detailed and bool(self.file_columns))
        for w in self._path_row:
            w.setVisible(detailed)
        self.combo_target.clear()
        if mode == samples.VOLUMES:
            self.combo_target.addItem("V added", 2)
        else:
            for j, comp in enumerate(self.components):
                self.combo_target.addItem(comp, 3 + j)
        self.table.setColumnHidden(2, mode != samples.VOLUMES)
        self._busy = True
        for i in range(len(self.names)):
            for j in range(len(self.components)):
                self._set(self.table, i, 3 + j, self._text(self.table, i, 3 + j), editable=mode == samples.PER_SAMPLE)
        self._busy = False
        if mode == samples.VOLUMES and self.volume_hint in self.file_columns and not any(
                self._text(self.table, i, 2) for i in range(len(self.names))):
            self._fill(2, self.volume_hint)
        self._preview()

    def _fill(self, column: int, name: str) -> None:
        self._sources["added_volume" if column == 2 else self.components[column - 3]] = name
        self._busy = True
        for i, value in enumerate(self.file_columns[name]):
            self._set(self.table, i, column, _num(value))
        self._busy = False
        self._preview()

    def _on_fill(self, index: int) -> None:
        name = self.combo_fill.itemData(index)
        if name is not None and self.combo_target.currentData() is not None:
            self._fill(int(self.combo_target.currentData()), str(name))
        self.combo_fill.setCurrentIndex(0)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """Ctrl+V pastes a block copied from a spreadsheet at the current cell."""
        if event.key() == Qt.Key.Key_V and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.paste(QApplication.clipboard().text())
            return
        super().keyPressEvent(event)

    def paste(self, text: str) -> None:
        r0, c0 = max(self.table.currentRow(), 0), self.table.currentColumn()
        if self.table.isHidden() or c0 < 2:
            return
        self._busy = True
        for i, line in enumerate(text.rstrip("\n").splitlines()):
            for j, cell in enumerate(line.split("\t")):
                item = self.table.item(r0 + i, c0 + j)
                if item is not None and item.flags() & Qt.ItemFlag.ItemIsEditable:
                    item.setText(cell.strip().replace(",", "."))
        self._busy = False
        self._preview()

    def _preview(self, *_args) -> None:
        """Totals the core computes from the declaration, or what is missing."""
        if getattr(self, "_busy", True):
            return
        self.lbl_status.setText("")
        if self.mode() not in (samples.PER_SAMPLE, samples.VOLUMES):
            return
        try:
            out = samples.resolve(self.spec(), self.components, len(self.names))
        except samples.SampleConcentrationError as exc:
            self.lbl_status.setText(str(exc))
            out = None
        if self.mode() == samples.VOLUMES:
            self._busy = True
            for i in range(len(self.names)):
                for j in range(len(self.components)):
                    text = "" if out is None else f"{out['totals'][i, j]:.6g}"
                    self._set(self.table, i, 3 + j, text, editable=False)
            self._busy = False
        if out is not None:
            T = out["totals"]
            self.lbl_status.setText("; ".join(f"{c}: {T[:, j].min():.4g} – {T[:, j].max():.4g} M"
                                              for j, c in enumerate(self.components)))

    # ------------------------------------------------------------------------------- result
    def spec(self) -> dict[str, Any]:
        mode = self.mode()
        out: dict[str, Any] = {"mode": mode}
        n = len(self.names)

        def val(text: str) -> Any:
            try:
                return float(text)
            except ValueError:
                return text or None

        if mode == samples.PER_SAMPLE:
            out["totals"] = {c: [val(self._text(self.table, i, 3 + j)) for i in range(n)]
                             for j, c in enumerate(self.components)}
        elif mode == samples.VOLUMES:
            out["initial_volume"] = val(self.edit_v0.text().strip().replace(",", "."))
            out["added_volume"] = [val(self._text(self.table, i, 2)) for i in range(n)]
            out["initial"] = {c: val(self._text(self.table_stock, r, 1)) for r, c in enumerate(self.components)}
            out["titrant"] = {c: val(self._text(self.table_stock, r, 2)) or 0.0
                              for r, c in enumerate(self.components)}
        else:
            return out
        targets = ["added_volume"] if mode == samples.VOLUMES else self.components
        sources = {t: self._sources[t] for t in targets if t in self._sources}
        if sources:
            out["source_columns"] = sources
        if self._path_list is not None:
            out["path_length"] = self._path_list
        elif self.edit_path.text().strip():
            out["path_length"] = val(self.edit_path.text().strip().replace(",", "."))
        return out

    def _accept(self) -> None:
        try:
            samples.resolve(self.spec(), self.components, len(self.names))
        except samples.SampleConcentrationError as exc:
            QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        self.accept()


__all__ = ["SampleConcentrationsDialog", "summary_text"]
