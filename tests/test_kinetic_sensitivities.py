"""Forward sensitivities of the kinetics fit agree with central differences of the residual
(ODE solved again) and give the same fit as finite differences (docs/KINETIC_SENSITIVITIES.md)."""
from __future__ import annotations

import numpy as np
import pytest

from hmfit.kinetics.fit.objective import GlobalKineticsObjective
from hmfit.kinetics.fit.optimizer import fit_global
from hmfit.kinetics.fit.sensitivities import kinetics_jacobian
from hmfit.kinetics.mechanism_editor.parser import parse_mechanism
from hmfit.kinetics.model.kinetics_model import KineticsModel
from hmfit.kinetics.simulate.synth import generate_dataset

MECHS = {
    "A->B": ("species: A, B\nA -> B ; k1\n", {"k1": 1.3}, {"A": 1.0, "B": 0.0}),
    "A<=>B": ("species: A, B\nA <-> B ; k1, k2\n", {"k1": 1.3, "k2": 0.4}, {"A": 1.0, "B": 0.0}),
    "A->B->C": ("species: A, B, C\nA -> B ; k1\nB -> C ; k2\n", {"k1": 1.2, "k2": 0.4},
                {"A": 1.0, "B": 0.0, "C": 0.0}),
    "A+B->C": ("species: A, B, C\nA + B -> C ; k1\n", {"k1": 2.5}, {"A": 1.0, "B": 0.6, "C": 0.0}),
}


def _objective(key, weights=None, log=False):
    text, k, y0 = MECHS[key]
    t = np.linspace(0.0, 4.0, 40)
    ns = len(y0)
    A = np.random.default_rng(3).random((ns, 5)) + 0.2
    ds = generate_dataset(text, k, A, t, y0, noise_level=1e-3, temperatures=[298.15])
    if weights == "row":
        for d in ds:
            d.sigma, d.weights = None, np.linspace(1.0, 2.0, t.size)
    elif weights == "full":
        for d in ds:
            d.sigma, d.weights = None, np.random.default_rng(4).uniform(0.5, 2.0, d.D.shape)
    names = list(k)
    obj = GlobalKineticsObjective(KineticsModel(parse_mechanism(text)), ds, param_names=names,
                                  log_params=set(names) if log else set())
    x = np.asarray([np.log10(v) if log else v for v in k.values()]) * 1.05
    return obj, x


@pytest.mark.parametrize("key", list(MECHS))
@pytest.mark.parametrize("weights,log", [(None, False), (None, True), ("row", True), ("full", False)])
def test_sensitivity_jacobian_matches_central_differences(key, weights, log):
    obj, x = _objective(key, weights, log)
    J, why = kinetics_jacobian(obj, x)
    assert why is None
    cols = []
    for i in range(x.size):
        h = 1e-5 * max(abs(x[i]), 1e-2)
        a, b = x.copy(), x.copy()
        a[i] += h
        b[i] -= h
        cols.append((obj.residuals(a) - obj.residuals(b)) / (2 * h))
    Jfd = np.column_stack(cols)
    scale = np.abs(Jfd).max(axis=0)
    np.testing.assert_allclose(J / scale, Jfd / scale, atol=2e-6)


def test_fit_uses_sensitivities_and_matches_fd_fit():
    obj, x = _objective("A->B->C", log=True)
    a = fit_global(obj, x, bounds=(-3.0, 3.0))
    b = fit_global(obj, x, bounds=(-3.0, 3.0), jacobian="finite-difference")
    assert a.result.jacobian_source == "forward-sensitivity"
    assert b.result.jacobian_source == "finite-difference"
    xa = np.asarray([a.params[n] for n in obj.param_names])
    xb = np.asarray([b.params[n] for n in obj.param_names])
    assert np.all(np.abs(xa - xb) <= 1e-3 * np.asarray(b.errors))


def test_nnls_and_temperature_models_fall_back_with_reason():
    obj, x = _objective("A->B")
    obj.nnls = True
    J, why = kinetics_jacobian(obj, x)
    assert J is None and "NNLS" in why
    res = fit_global(obj, x, bounds=(0.0, 10.0))
    assert res.result.jacobian_source == "finite-difference"
    assert "NNLS absorptivities (active-set derivative not used)" in res.result.jacobian_stats["reasons"]


@pytest.mark.parametrize("key", ["A<=>B", "A->B->C"])
def test_matches_independent_experimental_prototype(key):
    """Cross-check with hmfit_core.derivatives.kinetics (independent implementation, per-channel SVD)."""
    from hmfit_core.derivatives.kinetics import experimental_projected_residual_jacobian
    obj, x = _objective(key, "full", True)
    J, why = kinetics_jacobian(obj, x)
    assert why is None
    J_ref = experimental_projected_residual_jacobian(obj, x)
    scale = np.abs(J_ref).max(axis=0)
    np.testing.assert_allclose(J / scale, J_ref / scale, atol=2e-6)
