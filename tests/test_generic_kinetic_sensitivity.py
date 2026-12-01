"""Experimental mass-action sensitivities built from the parsed mechanism."""
import numpy as np
import pytest
from hmfit.kinetics.mechanism_editor.parser import parse_mechanism
from hmfit.kinetics.model.kinetics_model import KineticsContext, KineticsModel


@pytest.mark.parametrize('text,initial,rates,fixed', [
    ('species: A, B\nA -> B; k1', [1., 0.], {'k1': .8}, {}),
    ('species: A, B, C\nA + B -> C; k1', [1., .5, 0.], {'k1': .4}, {}),
    ('species: A, B, C\nA <-> B; k1, k2\nB -> C; k1', [1., 0., 0.], {'k1': .7, 'k2': .3}, {}),
    ('species: A, B, C\nfixed: B\nA + B -> C; k1', [1., 0.], {'k1': .7}, {'B': .5}),
])
def test_generic_mass_action_sensitivities_match_production_finite_differences(text, initial, rates, fixed):
    from hmfit_core.derivatives.kinetics import solve_mass_action_sensitivities
    model = KineticsModel(parse_mechanism(text))
    times = np.linspace(0., 2., 17)
    names = list(rates)
    c, sens, info = solve_mass_action_sensitivities(model, times, initial, rates, names,
                                                   fixed_conc=fixed, rtol=1e-10, atol=1e-13)
    ctx = KineticsContext(fixed, 298.15)
    expected = model.solve_concentrations(times, initial, rates, ctx, rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(c, expected, rtol=1e-7, atol=1e-9)
    for j, name in enumerate(names):
        h=1e-4
        plus=dict(rates); minus=dict(rates)
        plus[name]+=h; minus[name]-=h
        cp=model.solve_concentrations(times, initial, plus, ctx, rtol=1e-10, atol=1e-13)
        cm=model.solve_concentrations(times, initial, minus, ctx, rtol=1e-10, atol=1e-13)
        np.testing.assert_allclose(sens[:,:,j], (cp-cm)/(2*h), rtol=1e-5, atol=1e-8)
    assert info['nfev'] > 0


def test_generic_sensitivity_rejects_unimplemented_temperature_models():
    from hmfit_core.derivatives.kinetics import solve_mass_action_sensitivities
    mechanism = parse_mechanism('species: A, B\nA -> B; k1\narrhenius: k1(A=A0,Ea=E)')
    with pytest.raises(ValueError, match='temperature'):
        solve_mass_action_sensitivities(KineticsModel(mechanism), [0,1], [1,0], {'A0':1.,'E':0.}, ['A0'])


def test_generic_zero_rate_zero_reactant_and_initial_sensitivity():
    from hmfit_core.derivatives.kinetics import solve_mass_action_sensitivities
    model = KineticsModel(parse_mechanism('species: A, B\nA -> B; k1'))
    t=np.linspace(0., 1., 5)
    c, d, _=solve_mass_action_sensitivities(model,t,[0.,1.],{'k1':0.},['k1'],
                                             initial_sensitivity=np.array([[1.],[0.]]))
    np.testing.assert_allclose(c[:,0], 0., atol=1e-14)
    np.testing.assert_allclose(d[:,0,0], 1., atol=1e-12)
    assert np.isfinite(d).all()
