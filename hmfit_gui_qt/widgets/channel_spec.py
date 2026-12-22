from __future__ import annotations

import math
import re
from typing import Any, Iterable

_RANGE_RE = re.compile(r"^(-?\d+(?:\.\d+)?)\s*-\s*(-?\d+(?:\.\d+)?)$")
DEFAULT_CHANNEL_TOL = 0.5


class ChannelSpecResult(set):
    def __init__(
        self,
        iterable: Iterable[float] | None = None,
        *,
        mode: str = "custom",
        errors: list[str] | None = None,
        mapping_lines: list[str] | None = None,
    ) -> None:
        super().__init__(iterable or [])
        self.mode = mode
        self.errors = list(errors or [])
        self.mapping_lines = list(mapping_lines or [])


def parse_channels_spec(spec: str) -> dict[str, Any]:
    """
    Parse a Channels specification string (ported from the legacy UI).

    Supported (case-insensitive):
    - "all"
    - "250-400"
    - "386, 485, 512.5"
    - combinations like "250-400, 485, 510-520"
    """
    raw = str(spec or "").strip()
    if not raw:
        return {
            "mode": "custom",
            "tokens": [],
            "errors": ["Channels is empty. Use 'All' or a list like 450,650."],
        }

    if raw.lower() == "all":
        return {"mode": "all", "tokens": [], "errors": []}

    parts = [p.strip() for p in raw.split(",") if p.strip()]
    tokens: list[dict[str, Any]] = []
    errors: list[str] = []

    for part in parts:
        m = _RANGE_RE.match(part)
        if m:
            try:
                a = float(m.group(1))
                b = float(m.group(2))
            except Exception:
                errors.append(f"Invalid range: '{part}'.")
                continue
            if not math.isfinite(a) or not math.isfinite(b):
                errors.append(f"Invalid range: '{part}'.")
                continue
            tokens.append({"type": "range", "min": a, "max": b, "raw": part})
            continue

        try:
            v = float(part)
        except Exception:
            errors.append(f"Invalid channel value: '{part}'.")
            continue
        if not math.isfinite(v):
            errors.append(f"Invalid channel value: '{part}'.")
            continue
        tokens.append({"type": "value", "value": v, "raw": part})

    if not tokens and not errors:
        errors.append("No channels parsed. Use 'All' or values like 450,650.")

    return {"mode": "custom", "tokens": tokens, "errors": errors}


def resolve_channels(
    tokens: list[dict[str, Any]],
    axis_values: list[float],
    *,
    tol: float = DEFAULT_CHANNEL_TOL,
) -> dict[str, Any]:
    """
    Resolve parsed tokens onto concrete axis values.

    - For value tokens, picks the nearest axis value and requires diff <= tol.
    - For range tokens, selects all axis values within [min,max] (inclusive).
    """
    axis: list[float] = []
    for v in axis_values or []:
        try:
            f = float(v)
        except Exception:
            continue
        if math.isfinite(f):
            axis.append(f)

    if not axis:
        return {
            "resolved": [],
            "mapping_lines": [],
            "errors": ["Axis not loaded yet. Select a Spectra sheet first."],
        }

    errors: list[str] = []
    mapping_lines: list[str] = []
    resolved_set: set[float] = set()

    def nearest(target: float) -> tuple[float | None, float]:
        best_val: float | None = None
        best_diff = float("inf")
        for a in axis:
            d = abs(a - target)
            if d < best_diff:
                best_val = a
                best_diff = d
        return best_val, best_diff

    for tok in tokens or []:
        ttype = tok.get("type")
        if ttype == "value":
            raw = tok.get("raw") or str(tok.get("value"))
            try:
                target = float(tok.get("value"))
            except Exception:
                errors.append(f"Invalid channel value: '{raw}'.")
                continue
            nearest_val, diff = nearest(target)
            if nearest_val is None or not math.isfinite(diff):
                errors.append(f"No axis values available to resolve '{raw}'.")
                continue
            if diff > float(tol):
                errors.append(f"'{raw}' is not within tolerance (tol={tol}) of any axis value.")
                continue
            resolved_set.add(nearest_val)
            mapping_lines.append(f"{raw} → {nearest_val}")
            continue

        if ttype == "range":
            raw = str(tok.get("raw") or "")
            try:
                lo = float(tok.get("min"))
                hi = float(tok.get("max"))
            except Exception:
                errors.append(f"Invalid range: '{raw}'.")
                continue
            lo2 = min(lo, hi)
            hi2 = max(lo, hi)
            in_range = [v for v in axis if lo2 <= v <= hi2]
            if not in_range:
                errors.append(f"Range '{raw}' matched 0 axis values.")
                continue
            for v in in_range:
                resolved_set.add(v)
            mapping_lines.append(f"{raw} → {len(in_range)} channels")
            continue

        errors.append(f"Unsupported token '{tok.get('raw', '')}'.")

    resolved = [v for v in axis if v in resolved_set]
    return {
        "resolved": resolved,
        "mapping_lines": mapping_lines,
        "errors": errors,
    }


from PySide6.QtCore import Qt, Signal
from hmfit_gui_qt.widgets.adaptive_panels import RowsScrollArea
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QCheckBox,
    QComboBox,
    QLabel,
)

#: first entry of every parent selector: no component assigned (never a valid parent)
from hmfit_core.nmr_assignment import UNASSIGNED_LABEL, missing_assignment_message  # noqa: E402

ASSIGN_ALL_LABEL = "Assign all to…"


class ChannelItem(QWidget):
    """A row in the ChannelSpecWidget: one signal and its explicit parent component.

    The selector starts at "Select component…" (no parent); only the real component names
    are offered and none is chosen automatically.
    """
    toggled = Signal(bool)
    parentChanged = Signal()

    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        self.name = name
        self._pending = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)

        self.checkbox = QCheckBox(name)
        self.checkbox.toggled.connect(self.toggled.emit)
        self.checkbox.toggled.connect(lambda _c: self._update_style())
        layout.addWidget(self.checkbox, 1)

        self.combo_parent = QComboBox()
        # wide enough for "Select component…" at the user's font size (no fixed pixel width)
        self.combo_parent.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_parent.setMinimumContentsLength(len(UNASSIGNED_LABEL))
        self.combo_parent.setAccessibleName(f"Parent component of {name}")
        self.combo_parent.addItem(UNASSIGNED_LABEL, None)
        self.combo_parent.currentIndexChanged.connect(self._on_parent_changed)
        layout.addWidget(self.combo_parent)

        # Color feedback
        self.setAutoFillBackground(True)
        self._update_style()

    def _on_parent_changed(self, _index: int) -> None:
        if self.parent_component() is not None:
            self._pending = False
        self._update_style()
        self.parentChanged.emit()

    def _update_style(self):
        # Explicit parent: selection tint of the theme. Pending (a checked signal without a
        # parent after a blocked Process Data): error border on the selector.
        from hmfit_gui_qt.style.theme import current_tokens

        t = current_tokens()
        if self.parent_component() is not None:
            self.setStyleSheet(f"background-color: {t.info_bg}; border-radius: 4px;")
            self.combo_parent.setStyleSheet("")
            self.combo_parent.setToolTip("")
        elif self._pending and self.is_checked():
            self.setStyleSheet("")
            self.combo_parent.setStyleSheet(f"QComboBox {{ border: 2px solid {t.error}; border-radius: 3px; }}")
            self.combo_parent.setToolTip("Assign the component that carries this nucleus before fitting.")
        else:
            self.setStyleSheet("")
            self.combo_parent.setStyleSheet("")
            self.combo_parent.setToolTip("")

    def set_pending(self, pending: bool) -> None:
        self._pending = bool(pending)
        self._update_style()

    def is_pending(self) -> bool:
        return self._pending and self.is_checked() and self.parent_component() is None

    def parent_component(self) -> str | None:
        data = self.combo_parent.currentData()
        return None if data is None else str(data)

    def set_parent_options(self, options: list[str]):
        """Offer ``options`` (component names). An explicit parent that is still one of them
        is kept (by name, whatever its position); otherwise the row is unassigned."""
        current = self.parent_component()
        self.combo_parent.blockSignals(True)
        self.combo_parent.clear()
        self.combo_parent.addItem(UNASSIGNED_LABEL, None)
        for name in options:
            self.combo_parent.addItem(str(name), str(name))
        index = self.combo_parent.findData(current) if current is not None else -1
        self.combo_parent.setCurrentIndex(index if index > 0 else 0)
        self.combo_parent.blockSignals(False)
        self._update_style()

    def set_parent_component(self, name: str | None) -> bool:
        """Select ``name``; an empty, unknown or retired name leaves "Select component…".
        Returns True when ``name`` was applied."""
        index = self.combo_parent.findData(str(name)) if name else -1
        self.combo_parent.setCurrentIndex(index if index > 0 else 0)
        return index > 0

    def is_checked(self) -> bool:
        return self.checkbox.isChecked()

    def set_checked(self, checked: bool):
        self.checkbox.setChecked(checked)

    def get_data(self) -> dict[str, str]:
        # "" = no parent: never a component name, never an automatic option
        return {"col_name": self.name, "parent": self.parent_component() or ""}

    def set_data(self, data: dict[str, str]) -> bool:
        """Check the signal and restore its parent; False when the stored parent is not
        one of the current components (missing, a retired automatic option, renamed)."""
        self.checkbox.setChecked(True)
        return self.set_parent_component(str(data.get("parent") or ""))


class ChannelSpecWidget(QWidget):
    """Widget to select multiple signals and assign their parents explicitly."""
    selectionChanged = Signal()
    assignmentsChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._items: list[ChannelItem] = []
        self._component_names: list[str] = []
        self._parent_selection = True

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.scroll = RowsScrollArea()
        self.scroll.setWidgetResizable(True)
        self.container = QWidget()
        self.container_layout = QVBoxLayout(self.container)
        self.container_layout.setContentsMargins(0, 0, 0, 0)
        self.container_layout.addStretch(1)
        self.scroll.setWidget(self.container)

        layout.addWidget(self.scroll)

        # Compact "Assign all to…" selector; the owner places it (NMR tab: the row of
        # Select all / Select none, so it takes no extra height).
        self.assign_all_combo = QComboBox(self)
        self.assign_all_combo.setAccessibleName("Assign all selected signals to a component")
        self.assign_all_combo.setToolTip("Assign every selected (checked) signal to one component. "
                                         "Each assignment can still be changed individually.")
        self.assign_all_combo.activated.connect(self._on_assign_all_activated)
        self._refresh_assign_all()

    def set_parent_selection_visible(self, visible: bool) -> None:
        """Channel selection only (no parent selector) where the model does not use a parent:
        kinetics full NMR spectra are fitted as D = C A^T with every species free at every
        point, so a per-point parent would look like a constraint that is not applied."""
        self._parent_selection = bool(visible)
        self.assign_all_combo.setVisible(self._parent_selection)
        for item in self._items:
            item.combo_parent.setVisible(self._parent_selection)

    def _refresh_assign_all(self) -> None:
        c = self.assign_all_combo
        c.blockSignals(True)
        c.clear()
        c.addItem(ASSIGN_ALL_LABEL, None)
        for name in self._component_names:
            c.addItem(str(name), str(name))
        c.setCurrentIndex(0)
        c.setEnabled(bool(self._component_names))
        c.blockSignals(False)

    def _on_assign_all_activated(self, index: int) -> None:
        name = self.assign_all_combo.itemData(index)
        if name is not None:
            self.assign_all(str(name))
        self.assign_all_combo.setCurrentIndex(0)

    def assign_all(self, component: str) -> int:
        """Assign every checked signal to ``component``; unchecked signals are left as they are.
        Returns the number of signals assigned."""
        n = 0
        for item in self._items:
            if item.is_checked() and item.set_parent_component(component):
                n += 1
        if n:
            self.assignmentsChanged.emit()
        return n

    def set_channels(self, names: list[str]):
        # Clear existing
        for item in self._items:
            item.setParent(None)
            item.deleteLater()
        self._items = []

        # Remove stretch temporarily
        if self.container_layout.count() > 0:
            self.container_layout.takeAt(self.container_layout.count() - 1)

        for name in names:
            item = ChannelItem(name)
            item.toggled.connect(lambda _: self.selectionChanged.emit())
            item.parentChanged.connect(self.assignmentsChanged.emit)
            self._items.append(item)
            self.container_layout.addWidget(item)
            item.set_parent_options(self._component_names)
            item.combo_parent.setVisible(self._parent_selection)

        self.container_layout.addStretch(1)

    def update_parent_options(self, component_names: list[str]):
        self._component_names = [str(c) for c in component_names]
        for item in self._items:
            item.set_parent_options(self._component_names)
        self._refresh_assign_all()

    def items(self) -> list[ChannelItem]:
        return list(self._items)

    def get_selected_channels(self) -> list[dict[str, str]]:
        return [item.get_data() for item in self._items if item.is_checked()]

    def pending_signals(self) -> list[str]:
        """Checked signals without an explicit parent component (unchecked ones are ignored)."""
        return [item.name for item in self._items if item.is_checked() and item.parent_component() is None]

    def mark_pending(self) -> list[str]:
        """Highlight the selectors of the checked, unassigned signals; returns their names."""
        pending = self.pending_signals()
        for item in self._items:
            item.set_pending(item.name in pending)
        return pending

    def validate_assignments(self) -> None:
        """Raise ValueError naming the checked signals that still need a parent component."""
        pending = self.mark_pending()
        if pending:
            raise ValueError(missing_assignment_message(pending))

    def set_all_checked(self, checked: bool):
        for item in self._items:
            item.set_checked(checked)
        self.selectionChanged.emit()

    def set_selected_channels(self, selected_names: list[str]):
        names_set = set(selected_names)
        for item in self._items:
            item.set_checked(item.name in names_set)
        self.selectionChanged.emit()

    def set_selected_data(self, selected_data: list[dict[str, str]]) -> list[str]:
        """Restore checked signals and their explicit parents. Returns the restored signals
        whose stored parent could not be applied (left at "Select component…")."""
        data_map = {d.get("col_name"): d for d in selected_data if isinstance(d, dict)}
        unresolved: list[str] = []
        for item in self._items:
            if item.name in data_map:
                if not item.set_data(data_map[item.name]):
                    unresolved.append(item.name)
            else:
                item.set_checked(False)
        self.selectionChanged.emit()
        return unresolved


def parse_channel_spec(
    spec: str,
    available: list[float],
    *,
    tol: float = DEFAULT_CHANNEL_TOL,
) -> ChannelSpecResult:
    parsed = parse_channels_spec(spec)
    mode = str(parsed.get("mode") or "custom")
    if mode == "all":
        return ChannelSpecResult(list(available or []), mode="all")

    resolved_info = resolve_channels(list(parsed.get("tokens") or []), list(available or []), tol=tol)
    errors = list(parsed.get("errors") or []) + list(resolved_info.get("errors") or [])
    resolved = list(resolved_info.get("resolved") or [])
    mapping_lines = list(resolved_info.get("mapping_lines") or [])
    return ChannelSpecResult(resolved, mode="custom", errors=errors, mapping_lines=mapping_lines)
