"""NMR tab: explicit parent component of every signal ("Select component…" by default)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from hmfit_gui_qt.tabs import nmr_tab as nmr_tab_mod  # noqa: E402
from hmfit_gui_qt.tabs.nmr_tab import NMRTab  # noqa: E402
from hmfit_gui_qt.widgets.channel_spec import ASSIGN_ALL_LABEL, ChannelSpecWidget  # noqa: E402

SIG = ["NH", "ArH 1", "ArH 2"]
PLACEHOLDER = "Select component…"


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def book(tmp_path):
    path = tmp_path / "h1.xlsx"
    g = np.linspace(0.0, 3e-2, 8)
    with pd.ExcelWriter(path) as w:
        pd.DataFrame({"H": [2.08e-4] * 8, "G": g}).to_excel(w, sheet_name="Conc", index=False)
        pd.DataFrame({"NH": 9.9 + 0.7 * g / (g + 3e-3), "ArH 1": 8.55 - 0.4 * g / (g + 3e-3),
                      "ArH 2": 6.83 + 0.03 * g / (g + 3e-3)}).to_excel(w, sheet_name="Shifts", index=False)
    return path


class _Warnings:
    def __init__(self, monkeypatch):
        self.messages: list[str] = []
        monkeypatch.setattr(nmr_tab_mod.QMessageBox, "warning",
                            lambda *a, **k: self.messages.append(str(a[2]) if len(a) > 2 else ""))


class _Started(Exception):
    def __init__(self, config):
        super().__init__("worker started")
        self.config = config


def _no_worker(*_a, **kw):
    raise AssertionError("the fit worker must not start")


def _capture_worker(_fn, config=None, parent=None):
    raise _Started(config)


def _base_cfg(book, **kw):
    return dict({"file_path": str(book), "conc_sheet": "Conc", "nmr_sheet": "Shifts", "column_names": ["H", "G"],
                 "signal_names": SIG, "receptor_label": "H", "guest_label": "G",
                 "modelo": [[1, 0], [0, 1], [1, 1]], "initial_k": [2.0], "bounds": [[-2, 12]],
                 "fixed_mask": [False], "optimizer": "trf", "weights_mode": "unit", "weights_schema_version": 1}, **kw)


@pytest.fixture
def tab(qapp, book, monkeypatch):
    w = _Warnings(monkeypatch)
    t = NMRTab()
    t.load_config(_base_cfg(book))
    t._test_warnings = w
    yield t
    t.close()
    t.deleteLater()


def _items(tab):
    return {i.name: i for i in tab.channel_spec_widget.items()}


def test_initial_state_has_no_parent_and_offers_the_real_components(tab):
    for item in _items(tab).values():
        assert item.combo_parent.currentText() == PLACEHOLDER and item.parent_component() is None
        assert [item.combo_parent.itemText(i) for i in range(item.combo_parent.count())] == [PLACEHOLDER, "H", "G"]
    combo = tab.channel_spec_widget.assign_all_combo
    assert [combo.itemText(i) for i in range(combo.count())] == [ASSIGN_ALL_LABEL, "H", "G"]
    # the configuration without parents is reported as needing reassignment
    assert any("Select component" in m and "NH, ArH 1, ArH 2" in m for m in tab._test_warnings.messages)


def test_process_is_blocked_and_pending_selectors_highlighted(tab, monkeypatch):
    monkeypatch.setattr(nmr_tab_mod, "FitWorker", _no_worker)
    tab._test_warnings.messages.clear()
    tab._on_process_clicked()
    assert tab._worker is None
    assert tab._test_warnings.messages == [
        "Assign a parent component to the following NMR signals before fitting: NH, ArH 1, ArH 2."]
    for item in _items(tab).values():
        assert item.is_pending() and "border" in item.combo_parent.styleSheet()


def test_unchecked_signals_are_ignored(tab, monkeypatch):
    monkeypatch.setattr(nmr_tab_mod, "FitWorker", _no_worker)
    items = _items(tab)
    items["ArH 2"].set_checked(False)
    items["NH"].set_parent_component("H")
    tab._test_warnings.messages.clear()
    tab._on_process_clicked()
    assert tab._test_warnings.messages == [
        "Assign a parent component to the following NMR signals before fitting: ArH 1."]
    assert not items["ArH 2"].is_pending() and items["ArH 1"].is_pending()


def test_assign_all_respects_unchecked_signals_and_allows_individual_changes(tab, monkeypatch):
    items = _items(tab)
    items["ArH 2"].set_checked(False)
    combo = tab.channel_spec_widget.assign_all_combo
    combo.activated.emit(combo.findText("H"))
    assert combo.currentIndex() == 0                       # back to "Assign all to…"
    assert [items[s].parent_component() for s in SIG] == ["H", "H", None]
    items["ArH 1"].set_parent_component("G")
    assert [items[s].parent_component() for s in SIG] == ["H", "G", None]
    # with ArH 2 unchecked the fit starts, with the map of the explicit parents
    monkeypatch.setattr(nmr_tab_mod, "FitWorker", _capture_worker)
    with pytest.raises(_Started) as started:
        tab._on_process_clicked()
    cfg = started.value.config
    assert cfg["signal_names"] == ["NH", "ArH 1"]
    assert cfg["signal_data"] == [{"col_name": "NH", "parent": "H"}, {"col_name": "ArH 1", "parent": "G"}]
    assert cfg["stoichiometry_map"] == [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]


def test_component_reorder_keeps_and_removal_clears_the_assignment(qapp):
    w = ChannelSpecWidget()
    w.update_parent_options(["H", "G"])
    w.set_channels(SIG)
    w.set_all_checked(True)
    assert w.assign_all("G") == 3
    w.update_parent_options(["G", "H"])                    # order changed: kept by name
    assert w.pending_signals() == [] and all(i.parent_component() == "G" for i in w.items())
    w.update_parent_options(["H", "G2"])                   # G removed / replaced: unassigned, not converted
    assert w.pending_signals() == SIG
    assert all(i.combo_parent.currentText() == PLACEHOLDER for i in w.items())
    w.deleteLater()


def test_unchecking_a_concentration_column_unassigns_its_signals(tab):
    items = _items(tab)
    tab.channel_spec_widget.assign_all("G")
    for i in range(tab._columns_layout.count()):
        cb = tab._columns_layout.itemAt(i).widget()
        if cb is not None and hasattr(cb, "text") and cb.text() == "G":
            cb.setChecked(False)
    assert all(items[s].parent_component() is None for s in SIG)


def test_legacy_auto_configuration_is_left_unassigned(qapp, book, monkeypatch):
    w = _Warnings(monkeypatch)
    t = NMRTab()
    legacy = _base_cfg(book, signal_data=[{"col_name": "NH", "parent": "Auto (1:1)"},
                                          {"col_name": "ArH 1", "parent": "Mezcla"},
                                          {"col_name": "ArH 2", "parent": "H"}],
                       stoichiometry_map=np.ones((3, 3)).tolist())
    t.load_config(legacy)
    items = _items(t)
    assert items["NH"].parent_component() is None and items["ArH 1"].parent_component() is None
    assert items["ArH 2"].parent_component() == "H"         # explicit and still valid: kept
    assert any("NH, ArH 1" in m and "Assign them" in m for m in w.messages)
    monkeypatch.setattr(nmr_tab_mod, "FitWorker", _no_worker)
    w.messages.clear()
    t._on_process_clicked()
    assert w.messages == ["Assign a parent component to the following NMR signals before fitting: NH, ArH 1."]
    t.close()
    t.deleteLater()


def test_valid_assignments_round_trip_through_the_configuration(tab, qapp, book, monkeypatch):
    items = _items(tab)
    items["NH"].set_parent_component("H")
    items["ArH 1"].set_parent_component("H")
    items["ArH 2"].set_parent_component("G")
    saved = tab._collect_config()
    w = _Warnings(monkeypatch)
    t = NMRTab()
    t.load_config(saved)
    assert [_items(t)[s].parent_component() for s in SIG] == ["H", "H", "G"]
    assert not any("Select component" in m for m in w.messages)
    t.close()
    t.deleteLater()


def test_equation_editor_mode_is_validated_too(tab, monkeypatch):
    monkeypatch.setattr(nmr_tab_mod, "FitWorker", _no_worker)
    tab.model_opt_plots.set_model_definition_mode("equations")
    tab._test_warnings.messages.clear()
    tab._on_process_clicked()
    assert tab._test_warnings.messages[0].startswith("Assign a parent component to the following NMR signals")
