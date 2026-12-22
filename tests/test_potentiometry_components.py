"""Potentiometry: the component that is fitted, and refined conditions in the exported curves."""
from __future__ import annotations

import numpy as np
import pytest

from hmfit_core.acid_base_model_utils import acid_base_system_from_model
from hmfit_core.potentiometry import PotentiometryExperiment, simulate_pH_titration
from hmfit_core.run_acid_base import run_acid_base

MODEL = {"components": [{"name": "A", "charge": -1, "analytical_concentration": 5e-3},
                        {"name": "B", "charge": 0, "analytical_concentration": 8e-3}],
         "species": [{"name": "A", "parent_component": "A", "h_count": 0},
                     {"name": "HA", "parent_component": "A", "h_count": 1, "log_beta": 4.5},
                     {"name": "B", "parent_component": "B", "h_count": 0},
                     {"name": "HB", "parent_component": "B", "h_count": 1, "log_beta": 9.2},
                     {"name": "H2B", "parent_component": "B", "h_count": 2, "log_beta": 15.4}]}
V = np.linspace(0.0, 9.0, 60)
BASE = {"data_type": "potentiometry", "signal_type": "pH", "titrant_volume": V, "titrant_concentration": 0.05,
        "initial_volume": 20.0, "titrant_type": "base", "initial_strong_charge": -11e-3, "defer_graphs": True}


def _curve(titrant=0.05):
    exp = PotentiometryExperiment(initial_volume=20.0, titrant_volumes=V, titrant_concentration=titrant,
                                  titrant_type="base")
    return simulate_pH_titration(exp, acid_base_system_from_model(MODEL), {"initial_strong_charge": -11e-3})


def _values(out):
    return {r["parameter"]: r["value"] for r in out["constants"]}


@pytest.mark.parametrize("name,conc,start,truth", [("A", 5e-3, "4.0", [4.5]), ("B", 8e-3, "9.8, 5.5", [9.2, 6.2])])
def test_the_named_component_is_fitted(name, conc, start, truth):
    """component_name was ignored: the first component was refined whatever the name."""
    out = run_acid_base({**BASE, "acid_base_model": MODEL, "component_name": name, "pka_initial": start,
                         "observed_signal": _curve(), "analyte_concentration": conc}, progress_cb=lambda _m: None)
    got = _values(out)
    assert [got[f"pKa{i + 1}"] for i in range(len(truth))] == pytest.approx(truth, abs=1e-6)
    assert out["statistics"]["chi_square"] < 1e-12
    rows = out["export_data"]["parameter_table"]
    assert all(np.isfinite(r["stderr"]) for r in rows if r["parameter"].startswith("pKa"))


def test_refined_concentration_of_the_second_component():
    out = run_acid_base({**BASE, "acid_base_model": MODEL, "component_name": "B", "pka_initial": "9.8, 5.5",
                         "observed_signal": _curve(), "analyte_concentration": 7e-3, "fit_analyte_concentration": True,
                         "initial_concentrations": {"A": 5e-3, "B": 7e-3}}, progress_cb=lambda _m: None)
    fitted = dict(zip(out["export_data"]["errors_context"]["parameter_names"],
                      out["export_data"]["errors_context"]["theta_hat"]))
    assert fitted["analyte_concentration"] == pytest.approx(8e-3, rel=1e-5)
    assert fitted["pKa1"] == pytest.approx(9.2, abs=1e-4)


def test_unknown_component_is_an_error():
    with pytest.raises(ValueError, match="not in the model"):
        run_acid_base({**BASE, "acid_base_model": MODEL, "component_name": "C", "pka_initial": "5",
                       "observed_signal": _curve()}, progress_cb=lambda _m: None)


@pytest.mark.parametrize("extra", [{"fit_titrant_concentration": True}, {"fit_volume_offset": True},
                                   {"fit_titrant_concentration": True, "fit_volume_offset": True}])
def test_exported_residuals_are_those_of_the_objective(extra):
    """Refined conditions reached the objective but not the exported curve and residuals."""
    y = _curve(0.052) + np.random.default_rng(1).normal(0, 0.01, V.size)
    out = run_acid_base({**BASE, "acid_base_model": MODEL, "component_name": "A", "pka_initial": "4.4",
                         "observed_signal": y, "analyte_concentration": 5e-3, **extra}, progress_cb=lambda _m: None)
    r = np.asarray(out["export_data"]["experimental_vs_calculated"]["residual_pH"], float)
    assert float(r @ r) == pytest.approx(out["statistics"]["chi_square"], rel=1e-8)
