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


@pytest.mark.parametrize('rate', [0., .8, 10.])
def test_generic_first_order_matches_specialized_reference(rate):
    from hmfit_core.derivatives.kinetics import solve_first_order_sensitivity, solve_mass_action_sensitivities
    model=KineticsModel(parse_mechanism('species: A, B\nA -> B; k1'))
    t=np.linspace(.2, 2.2, 21)
    c, d, _ = solve_mass_action_sensitivities(model,t,[1.,.3],{'k1':rate},['k1'],rtol=1e-10,atol=1e-13)
    c_ref, d_ref, _ = solve_first_order_sensitivity(t,[1.,.3],rate,rtol=1e-10,atol=1e-13)
    np.testing.assert_allclose(c, c_ref, rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(d[:,:,0], d_ref, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(d[:,:,0].sum(axis=1), 0., atol=1e-10)


@pytest.mark.parametrize('kind,text,params,names', [
    ('arrhenius', 'arrhenius: k1(A=A0,Ea=E)', {'A0':4.,'E':2000.}, ['A0','E']),
    ('eyring', 'eyring: k1(dH=H,dS=S)', {'H':70000.,'S':-30.}, ['H','S']),
])
def test_temperature_sensitivities_match_production_fixed_temperature(kind,text,params,names):
    from hmfit.kinetics.data.dataset import KineticsDataset
    from hmfit_core.derivatives.kinetics import solve_temperature_sensitivities
    model=KineticsModel(parse_mechanism(f'species: A, B\nA -> B; k1\n{text}'))
    t=np.linspace(0., 2., 15)
    context=KineticsDataset(t,np.array([1.,0.]),temperature=300.)
    context.time_unit='min'
    c,d,_=solve_temperature_sensitivities(model,context,params,names,rtol=1e-10,atol=1e-13)
    expected=model.solve_concentrations(t,context.y0,params,context,rtol=1e-10,atol=1e-13)
    np.testing.assert_allclose(c,expected,rtol=1e-7,atol=1e-9)
    for j,name in enumerate(names):
        h=max(abs(params[name])*1e-4,1e-4)
        p=dict(params); m=dict(params); p[name]+=h; m[name]-=h
        fd=(model.solve_concentrations(t,context.y0,p,context,rtol=1e-10,atol=1e-13)-
            model.solve_concentrations(t,context.y0,m,context,rtol=1e-10,atol=1e-13))/(2*h)
        np.testing.assert_allclose(d[:,:,j],fd,rtol=1e-4,atol=1e-8)


def test_eyring_bimolecular_units_and_variable_temperature_guard():
    from hmfit.kinetics.data.dataset import KineticsDataset
    from hmfit_core.derivatives.kinetics import solve_temperature_sensitivities
    model=KineticsModel(parse_mechanism('species: A, B, C\nA + B -> C; k1\neyring: k1(dH=H,dS=S)'))
    t=np.linspace(0.,1.,12)
    ds=KineticsDataset(t,np.array([1.,.5,0.]),temperature=310.)
    setattr(ds,'time_unit','min'); setattr(ds,'concentration_unit','mM')
    params={'H':50000.,'S':-20.}
    c,d,_=solve_temperature_sensitivities(model,ds,params,['H','S'],rtol=1e-10,atol=1e-13)
    np.testing.assert_allclose(c,model.solve_concentrations(t,ds.y0,params,ds,rtol=1e-10,atol=1e-13),rtol=1e-7,atol=1e-9)
    for j,name in enumerate(('H','S')):
        h=max(abs(params[name])*1e-4,1e-4)
        p=dict(params);m=dict(params);p[name]+=h;m[name]-=h
        fd=(model.solve_concentrations(t,ds.y0,p,ds,rtol=1e-10,atol=1e-13)-model.solve_concentrations(t,ds.y0,m,ds,rtol=1e-10,atol=1e-13))/(2*h)
        np.testing.assert_allclose(d[:,:,j],fd,rtol=2e-4,atol=1e-8)
    ds.temperature=lambda t: 300.+t
    with pytest.raises(ValueError,match='time-dependent'):
        solve_temperature_sensitivities(model,ds,params,['H','S'])
