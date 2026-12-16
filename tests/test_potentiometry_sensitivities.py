"""Implicit pH sensitivities agree with central differences of the full residual (root solved
again at every perturbation); the fit uses them and falls back with a recorded reason."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from hmfit_core.acid_base import make_simple_acid_base_system
from hmfit_core.potentiometry import (PotentiometryExperiment, fit_potentiometry, potentiometry_residuals,
                                      simulate_pH_titration)
from hmfit_core.potentiometry_sensitivities import potentiometry_jacobian


def _central(params, exp, system, opts):
    p = np.asarray(params, float)
    cols = []
    for i in range(p.size):
        h = 1e-5 * (abs(p[i]) if p[i] != 0 else 1e-3)   # relative step (Kw ~ 1e-14)
        a, b = p.copy(), p.copy()
        a[i] += h
        b[i] -= h
        cols.append((potentiometry_residuals(a, exp, system, opts) - potentiometry_residuals(b, exp, system, opts))
                    / (2 * h))
    return np.column_stack(cols)


def _case(pkas=(9.5, 4.2), n=40, emf=False):
    system = make_simple_acid_base_system(analytical_concentration=0.01, pka=list(pkas), base_charge=-len(pkas))
    exp = PotentiometryExperiment(initial_volume=20.0, titrant_volumes=np.linspace(0.5, 30.0, n),
                                  analyte_concentration=0.01, titrant_concentration=0.05, titrant_type="base",
                                  electrode_e0=400.0, electrode_slope=-59.0)
    opts = {"initial_strong_charge": -0.02}       # protonated start (acid added)
    ph = simulate_pH_titration(exp, system, opts)
    if emf:
        exp = replace(exp, measured_emf=400.0 - 59.0 * ph + np.random.default_rng(1).normal(0, 0.2, n))
    else:
        exp = replace(exp, measured_pH=ph + np.random.default_rng(1).normal(0, 0.003, n))
    return system, exp, opts


PARAM_SETS = [
    (["pKa1", "pKa2"], [9.3, 4.4], False),
    (["log_beta1", "log_beta2"], [9.3, 13.7], False),
    (["pKa1", "pKa2", "pKw"], [9.3, 4.4, 13.9], False),
    (["pKa1", "pKa2", "Kw"], [9.3, 4.4, 1.2e-14], False),
    (["pKa1", "analyte_concentration", "titrant_concentration"], [9.3, 0.0102, 0.0495], False),
    (["pKa1", "initial_volume", "volume_offset"], [9.3, 20.1, 0.05], False),
    (["pKa1", "pKa2", "electrode_e0", "electrode_slope"], [9.3, 4.4, 401.0, -58.8], True),
]


@pytest.mark.parametrize("names,theta,emf", PARAM_SETS, ids=["pKa", "logbeta", "pKw", "Kw", "concentrations",
                                                               "volumes/dilution", "EMF+calibration"])
def test_implicit_jacobian_matches_central_differences(names, theta, emf):
    system, exp, opts = _case(emf=emf)
    opts = dict(opts, parameter_names=names, fit_signal="emf" if emf else "auto")
    J, why = potentiometry_jacobian(theta, exp, system, opts)
    assert why is None, why
    Jfd = _central(theta, exp, system, opts)
    scale = np.max(np.abs(Jfd), axis=0)
    np.testing.assert_allclose(J / scale, Jfd / scale, atol=1e-6)


def test_ph_from_emf_calibration_in_observed_ph():
    system, exp, opts = _case(emf=True)
    opts = dict(opts, parameter_names=["pKa1", "electrode_e0", "electrode_slope"], fit_signal="pH")
    theta = [9.3, 401.0, -58.8]
    J, why = potentiometry_jacobian(theta, exp, system, opts)
    assert why is None
    Jfd = _central(theta, exp, system, opts)
    np.testing.assert_allclose(J, Jfd, rtol=1e-5, atol=1e-8 * np.abs(Jfd).max())


def test_fit_uses_implicit_jacobian_and_matches_fd_fit():
    system, exp, opts = _case()
    fit = fit_potentiometry(exp, system, initial_pka=[9.0, 4.6], fit_options=dict(opts))
    ref = fit_potentiometry(exp, system, initial_pka=[9.0, 4.6], fit_options=dict(opts, analytic_jacobian=False))
    assert fit.success and ref.success
    se = np.sqrt(np.diag(ref.covariance_matrix))
    assert np.all(np.abs(fit.theta_hat - ref.theta_hat) <= 1e-3 * se)
    info, ref_info = fit.optimizer_stats["jacobian"], ref.optimizer_stats["jacobian"]
    assert fit.jacobian_source == "implicit-analytic" and info["analytic"] > 0
    assert ref.jacobian_source == "finite-difference"
    assert ref_info["reasons"] == {"analytic Jacobian disabled": ref_info["finite_difference"]}


def test_nonunit_charge_steps_fall_back_with_reason():
    system, exp, opts = _case(pkas=(7.0,))
    system.components[0].species[1].charge = -2
    J, why = potentiometry_jacobian([7.0], exp, system, opts)
    assert J is None and "charge steps" in why
