"""Equation components <-> concentration columns, free-species identity, initial X axis."""
from __future__ import annotations

import numpy as np
import pytest

from hmfit_core.reporting.identity import build_identity
from hmfit_core.reporting.run_record import RunRecord
from hmfit_core.utils.component_mapping import (column_order, match_components, permute_solver_inputs,
                                                solver_component_names)
from hmfit_core.utils.graph_gui_parser import parse_multiline_equilibria
from hmfit_gui_qt.plots.axis_choice import choose_x_axis


def _matrix(text, columns, explicit=None):
    _g, si = parse_multiline_equilibria(text)
    names = solver_component_names(si)
    m = match_components(names, columns, explicit)
    assert m.resolved, m.status
    out = permute_solver_inputs(si, column_order(names, columns, m.mapping))
    return np.asarray(out["solver_inputs"]["modelo"]).T.tolist()


@pytest.mark.parametrize("text,expected", [
    ("R + G <=> RG ; 3", [1, 1]), ("G + R <=> RG ; 3", [1, 1]),
    ("2 R + G <=> R2G ; 3", [2, 1]), ("G + 2 R <=> R2G ; 3", [2, 1]),
    ("R + 2 G <=> RG2 ; 3", [1, 2]), ("2 G + R <=> RG2 ; 3", [1, 2])])
@pytest.mark.parametrize("columns", [["R", "G"], ["G", "R"]])
def test_order_of_names_never_changes_the_chemistry(text, expected, columns):
    M = _matrix(text, columns)
    assert M[:2] == [[1, 0], [0, 1]]                      # free species j = column j
    want = expected if columns == ["R", "G"] else expected[::-1]
    assert M[2] == want


def test_different_names_are_inferred_or_unresolved_never_silent():
    m = match_components(["h", "g"], ["R", "G"])
    assert m.status == "inferred" and m.mapping == {"h": "R", "g": "G"} and not m.resolved
    assert match_components(["h", "x"], ["R", "G"]).status == "unresolved"
    assert match_components(["R", "r"], ["R", "G"]).status == "incompatible"          # duplicated
    assert match_components(["R", "G", "Q"], ["R", "G"]).status == "incompatible"     # counts differ
    assert _matrix("h + 2 g <=> hg2 ; 3", ["R", "G"], {"h": "G", "g": "R"})[2] == [2, 1]   # explicit


def _rec(modelo, names):
    rec = RunRecord(module="nmr", run_id="T", status="completed", created_at="2026-12-17")
    rec.config = {"modelo": modelo, "column_names": names, "model_settings": "Free"}
    rec.parameters = [{"id": "K1", "name": "K1", "status": "Free", "derived": False}]
    return rec


def test_free_species_follow_their_row_not_their_position():
    ident = build_identity(_rec([[0, 1], [1, 0], [1, 1]], ["R", "G"]))
    sp = ident.species
    assert (sp[0]["name"], sp[0]["component"], sp[0]["composition"]) == ("G", "C2", "C2")
    assert (sp[1]["name"], sp[1]["component"]) == ("R", "C1") and "C1" in sp[1]["role"]
    odd = build_identity(_rec([[1, 1], [0, 1], [2, 1]], ["R", "G"]))
    assert odd.species[0]["name"] == "" and any("not inferred" in n for n in odd.notes)


def test_initial_x_axis_is_informative():
    r = [0.0, 0.005, 0.01, 0.019]
    assert choose_x_axis({"G": [1.31e-4] * 4, "R": r}, preferred="G") == "R"
    assert choose_x_axis({"G": [1e-3, 0.95e-3, 0.9e-3, 0.85e-3], "R": r}) == "R"   # dilution vs titrant
    assert choose_x_axis({"G": [1e-3] * 4, "R": [2e-3] * 4}) == ""                  # point index
    assert choose_x_axis({"G": [1e-3, 0.9e-3, 0.8e-3, 0.7e-3], "R": r}, preferred="G") == "G"
