"""Three defects found while writing the manual: units of time, the definition of LOF, a text in Spanish."""
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hmfit.kinetics.data.units import canonical_time_unit, eyring_unit_factors, validate_dataset_units
from hmfit.kinetics.fit.rate_parameters import _rate_parameter_units
from hmfit.kinetics.mechanism_editor import parse_mechanism
from hmfit.kinetics.model.kinetics_model import KineticsModel

ROOT = Path(__file__).resolve().parents[1]


def ds(time, conc="M"):
    return SimpleNamespace(time_unit=time, concentration_unit=conc)


@pytest.mark.parametrize("text", ["d", "day", "days", "Day", " DAYS "])
def test_days_are_recognized(text):
    assert canonical_time_unit(text) == "d"


@pytest.mark.parametrize("text", ["week", "month", "year", "da", "dd", "", None])
def test_other_units_are_not_guessed(text):
    assert canonical_time_unit(text) is None


@pytest.mark.parametrize("time, seconds", [("ms", 1e-3), ("s", 1.0), ("min", 60.0), ("h", 3600.0), ("days", 86400.0)])
@pytest.mark.parametrize("conc, molar", [("M", 1.0), ("mM", 1e-3), ("µM", 1e-6)])
@pytest.mark.parametrize("order", [1, 2, 3])
def test_eyring_factor_of_every_order(time, seconds, conc, molar, order):
    """k(data units) = k(M, s) · seconds · molar^(order − 1)."""
    factor, warnings = eyring_unit_factors(ds(time, conc), order)
    assert factor == pytest.approx(seconds * molar ** (order - 1), rel=1e-12)
    assert not warnings


def test_labels_of_constants_of_different_orders():
    model = KineticsModel(parse_mechanism("species: A, B, C\nA -> B ; k1\n2 A -> C ; k2\n2 A + B -> C ; k3\n"))
    units = _rate_parameter_units(model, [ds("day", "mM")])
    assert units == {"k1": "d⁻¹", "k2": "mM⁻¹·d⁻¹", "k3": "mM^(-2)·d⁻¹"}
    assert "unspecified" in _rate_parameter_units(model, [ds("week", "mM")])["k1"]


def test_nothing_is_converted_silently():
    assert validate_dataset_units([ds("d"), ds("days")]) == []
    with pytest.raises(ValueError, match="incompatible time units"):
        validate_dataset_units([ds("day"), ds("h")])


def test_lof_is_described_as_it_is_calculated():
    from hmfit_core.reporting.run_record import statistics_rows

    y, f = np.array([1.0, 2.0, 4.0]), np.array([1.1, 1.9, 4.1])
    rss, tot = ((y - f) ** 2).sum(), ((y - y.mean()) ** 2).sum()
    rows = statistics_rows("spectroscopy", {}, {"statistics": {"lof": 100 * rss / tot, "RMS": 0.1, "MAE": 0.1, "SSE": rss}})
    lof = next(r for r in rows if "LOF" in r.values())
    assert any("Σ(y−ȳ)²" in str(v) for v in lof.values()) and not any("Σy²" in str(v) for v in lof.values())
    # the core divides by the sum around the mean
    source = (ROOT / "hmfit_core/processors/spectroscopy_processor.py").read_text(encoding="utf-8")
    assert re.search(r"lof = 0\.0 if SS_tot <= 1e-30 else 100\.0 \* SS_res / SS_tot", source)


@pytest.mark.gui
def test_efa_tooltip_is_in_english():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from hmfit_gui_qt.tabs.spectroscopy_tab import SpectroscopyTab

    tab = SpectroscopyTab()
    tab._update_efa_enabled_state()
    assert not tab.chk_efa.isEnabled()
    assert tab.chk_efa.toolTip() == "EFA needs at least 10 selected channels (now: 0)."
    tab.deleteLater()
    app.processEvents()


def test_no_spanish_left_in_the_window():
    words = re.compile(r"""["'][^"'\n]*(?:[¿¡ñ]|\b(?:requiere|seleccionados?|archivo|ajuste|guardar|canales|datos)\b)[^"'\n]*["']""", re.I)
    found = []
    for p in (ROOT / "hmfit_gui_qt").rglob("*.py"):
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not line.lstrip().startswith("#") and words.search(line):
                found.append(f"{p.relative_to(ROOT)}:{i}: {line.strip()[:100]}")
    assert not found, found
