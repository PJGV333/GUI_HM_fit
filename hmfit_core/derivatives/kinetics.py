"""Experimental direct sensitivities for a first-order kinetic model."""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


def solve_temperature_sensitivities(model, dataset, parameters, parameter_names, *,
                                    method='BDF', rtol=1e-8, atol=1e-12):
    """Experimental constant-temperature chain rule using production rate units."""
    from copy import copy
    from dataclasses import replace
    from hmfit.kinetics.model.kinetics_model import KineticsModel, _coerce_y0
    from hmfit.kinetics.model.temperature import ParamResolver, R_GAS, arrhenius

    if (type(model) is not KineticsModel or type(model.param_resolver) is not ParamResolver
            or (model.param_resolver.temp_models or {}) != (model.mechanism.temp_models or {})):
        raise ValueError('custom models or rate resolvers are unsupported')
    if callable(dataset.temperature):
        raise ValueError('time-dependent temperature is unsupported')
    temperature = float(dataset.temperature)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be positive and finite')
    names = list(parameter_names)
    if not names or len(set(names)) != len(names):
        raise ValueError('parameter names must be nonempty and unique')
    param_index = {name: j for j, name in enumerate(names)}
    rate_names = list(dict.fromkeys(reaction.k_name for reaction in model.reactions))
    models = model.mechanism.temp_models
    supported = set(rate_names) - set(models)
    for spec in models.values():
        supported.update(spec.params.values())
    if not set(names).issubset(supported):
        raise ValueError('unsupported parameter name')
    resolved = model.param_resolver.resolve(parameters, temperature)
    factors = model._eyring_unit_factors(dataset)
    resolved.update({name: resolved[name] * factor for name, factor in factors.items()})
    chain = np.zeros((len(rate_names), len(names)))
    for i, rate_name in enumerate(rate_names):
        spec = models.get(rate_name)
        if spec is None:
            if rate_name in param_index:
                chain[i, param_index[rate_name]] += 1.
        elif spec.kind == 'arrhenius':
            a, e = spec.params['A'], spec.params['Ea']
            if a in param_index:
                chain[i, param_index[a]] += arrhenius(1., parameters[e], temperature)
            if e in param_index:
                chain[i, param_index[e]] -= resolved[rate_name] / (R_GAS * temperature)
        elif spec.kind == 'eyring':
            h, s = spec.params['dH'], spec.params['dS']
            if h in param_index:
                chain[i, param_index[h]] -= resolved[rate_name] / (R_GAS * temperature)
            if s in param_index:
                chain[i, param_index[s]] += resolved[rate_name] / R_GAS
        else:
            raise ValueError('unsupported temperature model')
    physical = copy(model)
    physical.mechanism = replace(model.mechanism, temp_models={})
    physical.param_resolver = ParamResolver()
    c, dk, info = solve_mass_action_sensitivities(
        physical, dataset.t, _coerce_y0(dataset.y0, model.dynamic_species), resolved, rate_names,
        fixed_conc=dataset.fixed_conc, method=method, rtol=rtol, atol=atol)
    return c, np.einsum('tnr,rp->tnp', dk, chain), info


def experimental_projected_residual_jacobian(objective, parameters):
    """Jacobian of the unconstrained, weighted global projected residual.

    Experimental only. Rejects NNLS, variable temperature and near-rank-deficient
    linear projections. It is not connected to the production optimizer.
    """
    from hmfit.kinetics.fit.objective import _dataset_weights
    from hmfit.kinetics.model.kinetics_model import _coerce_y0

    if objective.nnls:
        raise ValueError('NNLS active-set derivatives are not supported')
    names = list(objective.param_names or [])
    n_species = len(objective.model.dynamic_species)
    for dataset in objective.datasets:
        blocks_obs = objective.observation_blocks(dataset)
        if len(blocks_obs) != 1 or len(blocks_obs[0].species) != n_species or blocks_obs[0].known is not None:
            raise ValueError('only the observation model with every species active is supported here')
    values = np.asarray(parameters, float).reshape(-1)
    if not names or len(names) != values.size or len(set(names)) != len(names):
        raise ValueError('a unique name for each parameter is required')
    rates = objective._coerce_params(values)
    chain = np.array([np.log(10.) * rates[n] if n in objective.log_params else 1. for n in names])
    blocks = []
    for dataset in objective.datasets:
        D = np.asarray(dataset.D, float)
        if D.ndim != 2 or not np.isfinite(D).all():
            raise ValueError('observations must be a finite matrix')
        if objective.model.mechanism.temp_models:
            C, sensitivities, _ = solve_temperature_sensitivities(objective.model, dataset, rates, names)
        else:
            C, sensitivities, _ = solve_mass_action_sensitivities(
                objective.model, dataset.t, _coerce_y0(dataset.y0, objective.model.dynamic_species),
                rates, names, fixed_conc=dataset.fixed_conc)
        sensitivities = sensitivities * chain[None, None, :]
        weights = _dataset_weights(dataset)
        if weights is None:
            weights = np.ones((D.shape[0], 1))
        block = np.empty((D.shape[0], D.shape[1], len(names)))
        for channel in range(D.shape[1]):
            w = weights[:, 0 if weights.shape[1] == 1 else channel]
            X = C * w[:, None]
            y = D[:, channel] * w
            U, s, vt = np.linalg.svd(X, full_matrices=False)
            if (len(s) != X.shape[1] or not len(s) or not np.isfinite(s).all()
                    or s[0] <= 0 or s[-1] <= s[0] * 1e-8):
                raise ValueError('linear projection is rank deficient or near rank change')
            a = vt.T @ ((U.T @ y) / s)
            residual = y - X @ a
            for p in range(len(names)):
                dX = sensitivities[:, :, p] * w[:, None]
                v = dX @ a
                block[:, channel, p] = -(v - U @ (U.T @ v)) - U @ ((vt @ (dX.T @ residual)) / s)
        blocks.append(block.reshape(-1, len(names)))
    if not blocks:
        raise ValueError('at least one dataset is required')
    return np.concatenate(blocks, axis=0)


def solve_mass_action_sensitivities(model, times, initial, rates, parameter_names, *,
                                    fixed_conc=None, initial_sensitivity=None,
                                    method='BDF', rtol=1e-8, atol=1e-12):
    """Experimental parsed mass-action concentrations and physical-rate sensitivities.

    Parameters are physical rate constants, not logarithms. Temperature models,
    observation models and variable projection are deliberately unsupported.
    """
    from hmfit.kinetics.model.temperature import ParamResolver

    if (model.mechanism.temp_models or type(model.param_resolver) is not ParamResolver
            or model.param_resolver.temp_models):
        raise ValueError('temperature models or custom rate resolvers are not supported')
    t = np.asarray(times, dtype=float)
    y0 = np.asarray(initial, dtype=float)
    n = len(model.dynamic_species)
    names = list(parameter_names)
    if (t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or y0.shape != (n,) or not np.isfinite(y0).all() or np.any(y0 < 0)):
        raise ValueError('invalid time grid or initial concentrations')
    if not names or len(set(names)) != len(names):
        raise ValueError('parameter names must be nonempty and unique')
    required = {reaction.k_name for reaction in model.reactions}
    if not set(names).issubset(required) or not required.issubset(rates):
        raise ValueError('missing or unsupported physical rate parameter')
    if any(not np.isfinite(float(rates[k])) or float(rates[k]) < 0 for k in required):
        raise ValueError('physical rates must be finite and nonnegative')
    fixed = dict(fixed_conc or {})
    if not model.fixed_species.issubset(fixed) or any(not np.isfinite(float(fixed[k])) or float(fixed[k]) < 0
                                                       for k in model.fixed_species):
        raise ValueError('fixed concentrations must be present, finite and nonnegative')
    rtol, atol = float(rtol), float(atol)
    if not np.isfinite(rtol) or not np.isfinite(atol) or rtol <= 0 or atol <= 0:
        raise ValueError('integration tolerances must be finite and positive')
    q0 = np.zeros((n, len(names))) if initial_sensitivity is None else np.asarray(initial_sensitivity, float)
    if q0.shape != (n, len(names)) or not np.isfinite(q0).all():
        raise ValueError('invalid initial sensitivity')
    p_index = {name: i for i, name in enumerate(names)}

    def rhs(_time, state):
        y = state[:n]
        q = state[n:].reshape(n, len(names))
        v = np.zeros(len(model.reactions))
        dvdy = np.zeros((len(model.reactions), n))
        dvdk = np.zeros((len(model.reactions), len(names)))
        for row, reaction in enumerate(model.reactions):
            # Product form avoids division by concentrations or rate constants,
            # including at zero concentration and k=0.
            terms = [(name, int(power), y[model.species_index[name]] if name in model.species_index
                      else float(fixed[name])) for name, power in reaction.reactants.items()]
            product = float(np.prod([value**power for _, power, value in terms]))
            rate = float(rates[reaction.k_name])
            v[row] = rate * product
            if reaction.k_name in p_index:
                dvdk[row, p_index[reaction.k_name]] = product
            for species, power, value in terms:
                if species not in model.species_index or power == 0:
                    continue
                term = rate * power
                for other, exponent, other_value in terms:
                    term *= other_value ** (exponent - (1 if other == species else 0))
                dvdy[row, model.species_index[species]] = term
        return np.concatenate((model.S @ v, (model.S @ (dvdy @ q + dvdk)).ravel()))

    sol = solve_ivp(rhs, (float(t[0]), float(t[-1])), np.concatenate((y0, q0.ravel())),
                    t_eval=t, method=method, rtol=rtol, atol=atol)
    if not sol.success or sol.y.shape != (n + n*len(names), len(t)) or not np.isfinite(sol.y).all():
        raise RuntimeError(f'sensitivity integration failed: {sol.message}')
    return sol.y[:n].T, sol.y[n:].T.reshape(len(t), n, len(names)), {
        'nfev': int(sol.nfev), 'njev': int(sol.njev), 'method': method, 'rtol': rtol, 'atol': atol}


def solve_first_order_sensitivity(times, initial, rate, *, initial_sensitivity=None,
                                  method="BDF", rtol=1e-8, atol=1e-12):
    """Integrate A -> B and d[A,B]/dk for physical rate k, using SciPy.

    ``initial`` gives concentrations [A, B] at times[0]. ``rate`` has inverse
    time units. ``initial_sensitivity`` gives their derivatives with respect to
    k and defaults to zero. Results are arrays of shape (n_times, 2), followed
    by solver diagnostics. This experimental model is not used by fitting.
    """
    t = np.asarray(times, dtype=float)
    y0 = np.asarray(initial, dtype=float)
    s0 = np.zeros(2) if initial_sensitivity is None else np.asarray(initial_sensitivity, dtype=float)
    if t.ndim != 1 or t.size < 2 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("time grid must have at least two finite, strictly increasing entries")
    if y0.shape != (2,) or not np.all(np.isfinite(y0)) or np.any(y0 < 0):
        raise ValueError("initial concentrations must be finite nonnegative [A, B]")
    if s0.shape != (2,) or not np.all(np.isfinite(s0)):
        raise ValueError("initial_sensitivity must be a finite length-two vector")
    rate = float(rate)
    if not np.isfinite(rate) or rate < 0:
        raise ValueError("rate must be finite and nonnegative")
    rtol, atol = float(rtol), float(atol)
    if not np.isfinite(rtol) or not np.isfinite(atol) or rtol <= 0 or atol <= 0:
        raise ValueError("integration tolerances must be finite and positive")

    def rhs(_t, state):
        a, _b, sa, _sb = state
        flux = rate * a
        dflux = a + rate * sa
        return [-flux, flux, -dflux, dflux]

    sol = solve_ivp(rhs, (float(t[0]), float(t[-1])), np.concatenate((y0, s0)),
                    t_eval=t, method=method, rtol=rtol, atol=atol)
    if not sol.success or sol.y.shape != (4, t.size) or not np.all(np.isfinite(sol.y)):
        raise RuntimeError(f"sensitivity integration failed: {sol.message}")
    return sol.y[:2].T, sol.y[2:].T, {
        "nfev": int(sol.nfev), "njev": int(sol.njev), "method": method,
        "rtol": rtol, "atol": atol,
    }
