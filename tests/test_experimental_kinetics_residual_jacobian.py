"""Experimental full residual derivatives, never a production optimizer switch."""
import numpy as np
import pytest

from hmfit.kinetics.data.dataset import KineticsDataset
from hmfit.kinetics.fit.objective import GlobalKineticsObjective
from hmfit.kinetics.mechanism_editor.parser import parse_mechanism
from hmfit.kinetics.model.kinetics_model import KineticsModel


def _objective(*, weighted=False, nnls=False, singular=False):
    model = KineticsModel(parse_mechanism('species: A, B\nA -> B; k1'))
    times = np.linspace(0, 3, 24)
    datasets = []
    for y0 in ([1., .1], [.7, .3]):
        c = model.solve_concentrations(times, y0, {'k1': .7})
        d = c @ np.array([[1.2, .3], [.2, 1.1]])
        d += .005 * np.column_stack((np.sin(times), np.cos(times)))
        if singular:
            d = d[:1].repeat(len(times), axis=0)
            y0 = [0., 0.]
        weights = np.column_stack((1 + times / 5, 1 + times / 3)) if weighted else None
        datasets.append(KineticsDataset(times, np.asarray(y0), D=d, weights=weights))
    return GlobalKineticsObjective(model, datasets, ['k1'], nnls=nnls, log_params={'k1'})


@pytest.mark.parametrize('weighted', [False, True])
def test_full_residual_jacobian_matches_production_objective(weighted):
    from hmfit_core.derivatives.kinetics import experimental_projected_residual_jacobian
    objective = _objective(weighted=weighted)
    x = np.array([np.log10(.55)])
    jac = experimental_projected_residual_jacobian(objective, x)
    h = 1e-4
    fd = (objective.residuals(x + h) - objective.residuals(x - h)) / (2*h)
    np.testing.assert_allclose(jac[:, 0], fd, atol=2e-6, rtol=2e-4)


def test_nnls_and_singular_projection_are_explicitly_rejected():
    from hmfit_core.derivatives.kinetics import experimental_projected_residual_jacobian
    with pytest.raises(ValueError, match='NNLS'):
        experimental_projected_residual_jacobian(_objective(nnls=True), [0.])
    with pytest.raises(ValueError, match='rank'):
        experimental_projected_residual_jacobian(_objective(singular=True), [0.])


def test_complete_fit_agrees_with_finite_difference_jacobian():
    from scipy.optimize import least_squares
    from hmfit_core.derivatives.kinetics import experimental_projected_residual_jacobian
    objective = _objective(weighted=True)
    initial = [np.log10(.4)]
    fd = least_squares(objective.residuals, initial, jac='3-point', diff_step=1e-4)
    analytic = least_squares(objective.residuals, initial,
        jac=lambda x: experimental_projected_residual_jacobian(objective, x))
    assert fd.success and analytic.success
    np.testing.assert_allclose(analytic.x, fd.x, atol=3e-5)
    np.testing.assert_allclose(analytic.fun, fd.fun, atol=1e-5)
    np.testing.assert_allclose(analytic.jac, fd.jac, atol=1e-5, rtol=1e-3)


def test_temperature_model_full_residual_jacobian_two_experiments():
    from hmfit_core.derivatives.kinetics import experimental_projected_residual_jacobian
    model=KineticsModel(parse_mechanism('species: A, B\nA -> B; k1\narrhenius: k1(A=A0,Ea=E)'))
    times=np.linspace(0.,3.,24)
    data=[]
    for temperature in (290.,320.):
        ds=KineticsDataset(times,np.array([1.,.1]),temperature=temperature)
        c=model.solve_concentrations(times,ds.y0,{'A0':1.5,'E':2000.},ds)
        ds.D=c@np.array([[1.2,.3],[.2,1.1]]) + .001*np.sin(times[:,None])
        data.append(ds)
    objective=GlobalKineticsObjective(model,data,['A0','E'],log_params={'A0'})
    x=np.array([np.log10(1.3),1900.])
    jac=experimental_projected_residual_jacobian(objective,x)
    for j,h in enumerate((1e-4,.1)):
        step=np.zeros(2);step[j]=h
        fd=(objective.residuals(x+step)-objective.residuals(x-step))/(2*h)
        np.testing.assert_allclose(jac[:,j],fd,atol=2e-6,rtol=2e-4)
