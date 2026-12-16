"""Research-only generic equilibrium sensitivity: balanced log-space equations."""
import numpy as np
import pytest

from hmfit_core.solvers import NewtonRaphson


@pytest.mark.parametrize('model,setting,k,B', [
    (np.array([[1, 0, 1], [0, 1, 1]], float), 'Free', [3.0], [[0], [0], [1]]),
    (np.array([[1, 0, 1, 1], [0, 1, 1, 2]], float), 'Free', [3.0, 5.0], [[0,0], [0,0], [1,0], [0,1]]),
    (np.array([[1, 0, 1, 1], [0, 1, 1, 2]], float), 'Step by step', [3.0, 2.0], [[0,0], [0,0], [1,0], [1,1]]),
    (np.array([[1, 0, 1, 1], [0, 1, 1, 2]], float), 'Non-cooperative', [3.0], [[0], [0], [1], [2]]),
])
def test_generic_log_sensitivity_matches_solver_and_mass_balance(model, setting, k, B):
    from hmfit_core.derivatives.equilibrium import stoichiometric_log_sensitivity
    total = np.array([.001, .002])
    solver = NewtonRaphson(total[None,:], model, nas=[], model_sett=setting, tol=1e-16)
    k = np.asarray(k, float)
    _, conc = solver.concentraciones(k)
    derivative, diag = stoichiometric_log_sensitivity(model, conc[0], total, B)
    h = 1e-4
    fd = []
    for j in range(len(k)):
        step = np.zeros_like(k); step[j] = h
        cp = np.asarray(solver.concentraciones(k+step)[1][0])
        cm = np.asarray(solver.concentraciones(k-step)[1][0])
        fd.append((cp-cm)/(2*h))
    np.testing.assert_allclose(derivative, np.column_stack(fd), rtol=5e-6, atol=2e-12)
    np.testing.assert_allclose(model @ derivative, 0., atol=1e-15)
    assert diag['relative_balance_error'] < 1e-9


def test_generic_sensitivity_fixed_and_unbalanced_or_singular_rejected():
    from hmfit_core.derivatives.equilibrium import stoichiometric_log_sensitivity
    model=np.array([[1.,0.,1.],[0.,1.,1.]])
    solver=NewtonRaphson(np.array([[.001,.002]]),model,[], 'Free',tol=1e-16)
    _, c=solver.concentraciones([3.])
    d,_=stoichiometric_log_sensitivity(model,c[0],[.001,.002],[[0],[0],[1]],fixed_mask=[True])
    np.testing.assert_array_equal(d, np.zeros((3,1)))
    with pytest.raises(ValueError, match='balance'):
        stoichiometric_log_sensitivity(model,c[0],[.002,.002],[[0],[0],[1]])
    with pytest.raises(ValueError, match='ill-conditioned'):
        stoichiometric_log_sensitivity([[1,1],[1,1]],[1.,1.],[2.,2.],[[0],[1]])


def test_generic_11_agrees_with_independent_specialized_prototype():
    from hmfit_core.derivatives.equilibrium import association_11_logk_sensitivity, stoichiometric_log_sensitivity
    from tests.test_derivatives_equilibrium import _association_11
    total = np.array([.001, .002])
    c = _association_11(total, 3.)
    actual, _ = stoichiometric_log_sensitivity([[1,0,1],[0,1,1]], c, total, [[0],[0],[1]])
    expected, _ = association_11_logk_sensitivity(total, c[:2], 3.)
    np.testing.assert_allclose(actual[:,0], expected, rtol=1e-12, atol=1e-18)


@pytest.mark.parametrize('setting,k', [('Free',[3.,5.]), ('Step by step',[3.,2.]), ('Non-cooperative',[3.])])
def test_newton_adapter_infers_transform_and_validates_mass_action(setting, k):
    from hmfit_core.derivatives.equilibrium import newton_stoichiometric_sensitivity
    model=np.array([[1,0,1,1],[0,1,1,2]],float)
    solver=NewtonRaphson(np.array([[.001,.002],[.002,.001]]), model, [], setting, tol=1e-16)
    k=np.asarray(k,float)
    deriv, reports = newton_stoichiometric_sensitivity(solver, k)
    h=1e-4
    for j in range(len(k)):
        step=np.zeros_like(k);step[j]=h
        fd=(np.asarray(solver.concentraciones(k+step)[1])-np.asarray(solver.concentraciones(k-step)[1]))/(2*h)
        np.testing.assert_allclose(deriv[:,:,j],fd,rtol=5e-6,atol=2e-12)
    assert len(reports)==2


def test_newton_adapter_rejects_inconsistent_mass_action(monkeypatch):
    from hmfit_core.derivatives.equilibrium import newton_stoichiometric_sensitivity
    model=np.array([[1.,0.,1.],[0.,1.,1.]])
    solver=NewtonRaphson(np.array([[.001,.002]]),model,[], 'Free',tol=1e-16)
    _, c=solver.concentraciones([3.])
    # Keep balances unchanged while breaking the mass-action relation.
    c[0] += np.array([1.,1.,-1.])*1e-5
    monkeypatch.setattr(solver, 'concentraciones', lambda _k: (c,c))
    with pytest.raises(ValueError,match='mass.action'):
        newton_stoichiometric_sensitivity(solver,[3.])


def test_newton_adapter_fixed_column_and_clipped_zero_fallback():
    from hmfit_core.derivatives.equilibrium import newton_stoichiometric_sensitivity
    model=np.array([[1,0,1,1],[0,1,1,2]],float)
    solver=NewtonRaphson(np.array([[.001,.002]]), model, [], 'Free',tol=1e-16)
    d,_=newton_stoichiometric_sensitivity(solver,[3.,5.],fixed_mask=[False,True])
    np.testing.assert_array_equal(d[:,:,1],np.zeros((1,4)))
    # A zero total is now an exact zero of the reduced system (final consolidation,
    # P0.2), no longer a 1e-14 clipped floor: the derivative is that of the reduced
    # system and is exactly zero for every species containing the absent component.
    zero=NewtonRaphson(np.array([[.001,0.]]),model,[], 'Free',tol=1e-12)
    dz,_=newton_stoichiometric_sensitivity(zero,[3.,5.])
    np.testing.assert_array_equal(dz[0,1:,:],np.zeros((3,2)))
    np.testing.assert_array_equal(dz[0,0,:],np.zeros(2))  # free host = total for every beta
    # a zero that the totals do not prove is still rejected
    clipped=NewtonRaphson(np.array([[.001,.002]]),model,[], 'Free',tol=1e-12)
    clipped.concentraciones=lambda k: (None, np.array([[.001,0.,0.,0.]]))
    with pytest.raises(ValueError,match='zero free concentration without a zero total'):
        newton_stoichiometric_sensitivity(clipped,[3.,5.])
