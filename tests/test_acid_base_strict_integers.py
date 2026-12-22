"""Acid-base model integers (stoichiometric coefficients, h_count, charges) are read exactly.

Regression for the silent ``int(float(value))`` reading: 1.5 became 1, a blank cell became 0
and invalid text became 0 or the default. Now 1, 1.0, "-2.0" are accepted; fractions, NaN,
inf, text and blank matrix cells are errors that name species, component and value, in the
core (API, configuration import, equation editor) and in the classic tab, where the cell is
tinted and Process Data does not start. No fit is run.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pytest

from hmfit_core.acid_base_model_utils import (
    StoichiometryValueError,
    acid_base_model_from_equations,
    acid_base_system_from_model,
    canonicalize_acid_base_model,
    parse_model_integer,
)


def _model(matrix, *, charge_a=0, h_ha=1):
    return {
        "components": [{"name": "A", "charge": charge_a}, {"name": "B", "charge": 0}],
        "species": [
            {"name": "B", "parent_component": "B", "h_count": 0},
            {"name": "A", "parent_component": "A", "h_count": 0},
            {"name": "HA", "parent_component": "A", "h_count": h_ha, "log_beta": 4.0},
        ],
        "stoichiometric_matrix": matrix,
    }


GOOD = [[0, 1, 1], [1, 0, 0], [0, 0, 1]]          # columns in input order: B, A, HA


def test_integers_exact_and_invalid_values_rejected_with_location():
    for value, expected in ((1, 1), (1.0, 1), ("1", 1), ("-2.0", -2), (" 3 ", 3), (np.int64(4), 4),
                            (np.float64(-1.0), -1), (0, 0), ("0", 0)):
        assert parse_model_integer(value, field="x") == expected
    for value, reason in (("1.5", "fractional"), (1.5, "fractional"), ("", "empty"), (None, "empty"),
                          (math.nan, "non_finite"), ("inf", "non_finite"), ("-inf", "non_finite"),
                          ("abc", "not_a_number"), (True, "not_a_number")):
        with pytest.raises(StoichiometryValueError) as info:
            parse_model_integer(value, field="x")
        assert info.value.reason == reason
    assert parse_model_integer("", field="x", allow_empty=True) is None

    # valid matrix (with integral floats and text) is accepted, explicit 0 kept, negatives kept
    m = canonicalize_acid_base_model(_model([[0, "1.0", 1.0], [1, 0, "0"], [0, 0, "1"]]))
    # the matrix columns follow the species after they are sorted (A, HA, B)
    assert m["species_names"] == ["A", "HA", "B"]
    assert m["stoichiometric_matrix"] == [[1, 1, 0], [0, 0, 1], [0, 1, 0]]
    assert canonicalize_acid_base_model(_model(GOOD, charge_a="-2.0"))["components"][0]["charge"] == -2

    for bad, reason in (("1.5", "fractional"), ("", "empty"), (math.nan, "non_finite"), ("x", "not_a_number")):
        matrix = [list(r) for r in GOOD]
        matrix[0][2] = bad
        with pytest.raises(StoichiometryValueError) as info:
            canonicalize_acid_base_model(_model(matrix))
        err = info.value
        assert (err.reason, err.row, err.column) == (reason, "HA", "A")
        assert "species HA, component A" in str(err)
    with pytest.raises(StoichiometryValueError, match="has 2 entries for 3 species"):
        canonicalize_acid_base_model(_model([[0, 1], [1, 0, 0], [0, 0, 1]]))
    with pytest.raises(StoichiometryValueError, match="h_count of HA"):
        canonicalize_acid_base_model(_model(GOOD, h_ha=1.5))
    with pytest.raises(StoichiometryValueError):
        acid_base_system_from_model(_model(GOOD, charge_a="minus one"))
    # equation editor: coefficients are integers by syntax; a fraction is not read as 1
    with pytest.raises(ValueError):
        acid_base_model_from_equations("L(-2) + 1.5 H+ <=> HL(-1); pKa=9")
    assert acid_base_model_from_equations("L(-2) + H+ <=> HL(-1); pKa=9")["species"]


def test_configuration_paths_keep_explicit_zero_and_reject_fractions(tmp_path):
    from hmfit_core.run_acid_base import _build_system
    from hmfit_gui_qt.acid_base.project import AcidBaseProject, _config_base_charge

    # base_charge 0 was turned into -1 by ``int(x or -1)``
    system = _build_system({"pka_initial": "5.0", "base_charge": 0})
    assert [sp.charge for sp in sorted(system.components[0].species, key=lambda s: s.h_count)] == [0, 1]
    assert _config_base_charge({"base_charge": 0}) == 0
    assert _config_base_charge({"base_charge": "-2.0"}) == -2
    assert _config_base_charge({}) == -1
    with pytest.raises(StoichiometryValueError):
        _build_system({"pka_initial": "5.0", "base_charge": "-1.5"})
    with pytest.raises(StoichiometryValueError):
        _config_base_charge({"base_charge": 2.5})
    # a project JSON with a fractional charge is rejected on load, not truncated
    project = AcidBaseProject()
    data = project.to_dict()
    data["chemistry"]["base_charge"] = -1.5
    with pytest.raises(StoichiometryValueError):
        AcidBaseProject.from_dict(data)
    data["chemistry"]["base_charge"] = -1.0
    assert AcidBaseProject.from_dict(data).chemistry.base_charge == -1


def test_classic_tab_marks_the_cell_and_blocks_process(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication, QMessageBox

    from hmfit_gui_qt.tabs.acid_base_tab import AcidBaseTab

    app = QApplication.instance() or QApplication([])
    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: shown.append(str(a[2]))))
    tab = AcidBaseTab()
    try:
        tab.chk_advanced_mode.setChecked(True)
        app.processEvents()
        tab._load_template("polyprotic_acid_base")
        app.processEvents()
        table = tab.stoich_table
        assert table.rowCount() >= 2 and table.columnCount() >= 2
        started: list[bool] = []
        monkeypatch.setattr("hmfit_gui_qt.tabs.acid_base_tab.FitWorker",
                            lambda *a, **k: started.append(True) or (_ for _ in ()).throw(AssertionError))
        tab._file_path = "dummy.csv"
        for bad in ("1.5", "", "abc", "nan"):
            table.item(1, table.columnCount() - 1).setText(bad)
            app.processEvents()
            item = table.item(1, table.columnCount() - 1)
            assert item.toolTip(), bad                      # tinted, with the reason
            shown.clear()
            tab._on_process_clicked()
            assert started == [] and shown, bad
            assert "not integers" in shown[0] and repr(bad) in shown[0]
        table.item(1, table.columnCount() - 1).setText("1.0")
        app.processEvents()
        assert not table.item(1, table.columnCount() - 1).toolTip()
        assert tab._stoich_matrix_rows()[table.columnCount() - 1][1] == 1
        # basic table: a fractional h_count is marked and not rewritten as an integer
        tab.chk_advanced_mode.setChecked(False)
        app.processEvents()
        tab.table_basic_species.item(1, 1).setText("1.5")
        app.processEvents()
        assert tab.table_basic_species.item(1, 1).text() == "1.5"
        assert tab.table_basic_species.item(1, 1).toolTip()
        assert any("h_count" in m for m in tab._validate_basic_species_table())
    finally:
        tab.close()
        tab.deleteLater()


def test_custom_species_names_survive_normalization_and_round_trip():
    import json

    from hmfit_core.acid_base_model_utils import canonicalize_acid_base_model as canon

    raw = {"components": [{"name": "L", "charge": -2}],
           "species": [{"name": "Lig", "h_count": 0}, {"name": "HLig", "h_count": 1, "log_beta": 9.0},
                       {"name": "H2Lig", "h_count": 2, "log_beta": 13.0}]}
    once = canon(raw)                                   # no species_names key: names were lost before
    assert once["species_names"] == ["Lig", "HLig", "H2Lig"]
    again = canon(json.loads(json.dumps(once)))         # export -> import
    assert again["species_names"] == once["species_names"]
    assert [s["name"] for s in again["species"]] == ["Lig", "HLig", "H2Lig"]


def test_h_count_explicit_from_matrix_not_applicable_or_unknown():
    from hmfit_core.acid_base_model_utils import StoichiometryValueError
    from hmfit_core.acid_base_model_utils import canonicalize_acid_base_model as canon

    comps = [{"name": "L", "charge": -2}, {"name": "H", "is_proton": True}]
    names = [{"name": "L"}, {"name": "HL", "log_beta": 9.0}, {"name": "H2L", "log_beta": 13.0}]
    # free custom matrix: h_count and charge follow the proton row (they were sent as 0)
    m = canon({"components": comps, "stoichiometric_matrix": [[1, 1, 1], [0, 1, 2]],
               "species": [dict(s, h_count=None, charge=None) for s in names]})
    assert [(s["h_count"], s["charge"], s["h_count_source"]) for s in m["species"]] == [
        (0, -2, "matrix"), (1, -1, "matrix"), (2, 0, "matrix")]
    # an explicit h_count that contradicts the matrix is an error, not silently replaced
    with pytest.raises(StoichiometryValueError) as info:
        canon({"components": comps, "stoichiometric_matrix": [[1, 1, 1], [0, 1, 2]],
               "species": [dict(s, h_count=0) for s in names]})
    assert info.value.reason == "conflict" and "HL" in str(info.value)
    # explicit zero stays an explicit zero
    m = canon({"components": comps[:1], "species": [{"name": "L", "h_count": 0}, {"name": "HL", "h_count": 1,
                                                                                    "log_beta": 9.0}]})
    assert [s["h_count_source"] for s in m["species"]] == ["explicit", "explicit"]
    # unknown (no h_count, no proton row): error naming the species, never 0
    with pytest.raises(StoichiometryValueError, match="h_count of HL is not given"):
        canon({"components": comps[:1], "species": [{"name": "L", "h_count": 0}, {"name": "HL", "log_beta": 9.0}]})
    # no proton component at all: not applicable, recorded as such
    m = canon({"components": [{"name": "M"}], "species": [{"name": "M"}]}, auto_add_proton=False,
              infer_proton_from_name=False)
    assert m["species"][0]["h_count_source"] == "not applicable"
