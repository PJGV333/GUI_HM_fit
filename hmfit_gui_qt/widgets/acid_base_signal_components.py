"""Acid-base at known pH, NMR: the parent component of each signal.

Same principle as the NMR module: the component that carries each nucleus is the
researcher's decision. "Select component…" until chosen (nothing preselected when there are
several components), "Assign all to…" for every signal at once. The proton is not offered.
"""
from __future__ import annotations

from typing import Sequence

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import Qt

from hmfit_core.nmr_assignment import UNASSIGNED_LABEL

ASSIGN_ALL_LABEL = "Assign all to…"


def pending_signals(signals: Sequence[str], assigned: dict[str, str], components: Sequence[str]) -> list[str]:
    return [s for s in signals if str(assigned.get(s) or "") not in set(components)]


class SignalComponentsDialog(QDialog):
    def __init__(self, signals: Sequence[str], components: Sequence[str], assigned: dict[str, str] | None = None,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.signals = [str(s) for s in signals]
        self.components = [str(c) for c in components]
        assigned = dict(assigned or {})
        self.setWindowTitle("Parent component of each NMR signal")
        layout = QVBoxLayout(self)
        intro = QLabel("Choose the acid-base component that carries each nucleus: its signal is "
                       "modelled with the species fractions of that component only.", self)
        intro.setWordWrap(True)
        layout.addWidget(intro)
        row = QHBoxLayout()
        self.assign_all_combo = QComboBox(self)
        self.assign_all_combo.addItem(ASSIGN_ALL_LABEL, None)
        for name in self.components:
            self.assign_all_combo.addItem(name, name)
        self.assign_all_combo.activated.connect(self._on_assign_all)
        row.addWidget(self.assign_all_combo)
        row.addStretch(1)
        layout.addLayout(row)
        self.table = QTableWidget(len(self.signals), 2, self)
        self.table.setHorizontalHeaderLabels(["Signal", "Parent component"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.combos: list[QComboBox] = []
        for r, sig in enumerate(self.signals):
            item = QTableWidgetItem(sig)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(r, 0, item)
            combo = QComboBox(self.table)
            combo.addItem(UNASSIGNED_LABEL, None)
            for name in self.components:
                combo.addItem(name, name)
            idx = combo.findData(assigned.get(sig))
            combo.setCurrentIndex(idx if idx >= 0 else 0)
            combo.currentIndexChanged.connect(lambda _i, c=combo: self._style(c))
            self.table.setCellWidget(r, 1, combo)
            self.combos.append(combo)
            self._style(combo)
        layout.addWidget(self.table, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _style(self, combo: QComboBox) -> None:
        from hmfit_gui_qt.style.theme import current_tokens

        pending = combo.currentData() is None
        combo.setStyleSheet(f"QComboBox {{ border: 2px solid {current_tokens().error}; border-radius: 3px; }}"
                            if pending else "")

    def _on_assign_all(self, index: int) -> None:
        name = self.assign_all_combo.itemData(index)
        if name is None:
            return
        for combo in self.combos:
            combo.setCurrentIndex(combo.findData(name))
        self.assign_all_combo.setCurrentIndex(0)

    def assignments(self) -> dict[str, str]:
        return {s: str(c.currentData()) for s, c in zip(self.signals, self.combos) if c.currentData() is not None}


__all__ = ["SignalComponentsDialog", "pending_signals", "ASSIGN_ALL_LABEL"]
