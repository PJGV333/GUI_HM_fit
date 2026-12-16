# SPDX-License-Identifier: GPL-3.0-or-later
"""Implicit sensitivities of the potentiometric pH (docs/POTENTIOMETRY_SENSITIVITIES.md).

At every titration point the computed pH is the root of the charge balance

    F(pH; theta) = [H+] - Kw/[H+] + q_strong + sum_c T_c (z0_c + nbar_c(pH; log beta_c)) = 0,

so, by the implicit function theorem, dpH/dtheta = -(dF/dtheta) / (dF/dpH), with

    dF/dpH       = -ln10 ([H+] + [OH-]) - ln10 sum_c T_c var_c(n)          (analytic)
    dF/dlogb_n,c = ln10 T_c a_n,c (n - nbar_c)                              (analytic)
    dF/dpKa_j,c  = sum_{n >= j} dF/dlogb_n,c     (log beta_n = pKa_1 + ... + pKa_n)
    dF/dKw       = -1/[H+];  dF/dpKw = ln10 Kw/[H+]                          (analytic)

and, for the experimental conditions (analyte and titrant concentrations, initial volume, blank
volume), dF/dtheta by central differences of the explicit balance at fixed pH (no root is solved
again; dilution enters through the same totals and strong-ion charge code as the fit). The
electrode parameters do not change the pH: they enter the residual directly
(E = E0 + s pH, or pH_obs = (E - E0)/s). The roots themselves are still found by the existing
bracketed Newton/Brent solver.

When the analytic route does not apply (non-unit charge steps, negative totals, non-positive Kw,
mixed pKa and log beta parameters, a pH at the search bound or a point that is not a root) the
caller falls back to finite differences and records the reason.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from hmfit_core.acid_base import (
    _LOGBETA_RE,
    _PKA_RE,
    _match_index,
    component_charges,
    component_log_beta,
    update_system_from_parameter_vector,
)

LN10 = float(np.log(10.0))
_CONDITION_NAMES = {
    "analyte_concentration": "conc", "c0": "conc", "concentration": "conc",
    "titrant_concentration": "conc", "ctitrant": "conc", "ct": "conc",
    "initial_volume": "volume", "v0": "volume",
    "blank_volume": "volume", "volume_offset": "volume", "vblank": "volume",
}
_E0_NAMES = {"electrode_e0", "e0"}
_SLOPE_NAMES = {"electrode_slope", "slope"}


def _norm(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def _vector_model(exp, system, opts):
    from hmfit_core.potentiometry import _component_totals_for_experiment, _strong_ion_charge

    if not np.isfinite(system.kw) or system.kw <= 0:
        return None, "Kw is not positive and finite"
    totals = _component_totals_for_experiment(exp, system, opts)
    strong = np.asarray(_strong_ion_charge(exp, opts), dtype=float)
    comps = []
    for comp in system.components:
        charges = component_charges(comp)
        total = np.asarray(totals[str(comp.name)], dtype=float)
        if not np.all(np.diff(charges) == 1) or np.any(total < 0):
            return None, "charge steps other than one proton, or negative totals"
        counts = np.arange(charges.size, dtype=float)
        comps.append((total, np.asarray([0.0, *component_log_beta(comp)], dtype=float), counts, float(charges[0])))
    return (strong, float(system.kw), comps), None


def _balance(ph, model):
    """F, dF/dpH, per-component fractions and mean protonation (same formulas as the solver)."""
    strong, kw, comps = model
    h = np.exp(-LN10 * ph)
    oh = kw / np.maximum(h, 1e-300)
    value = h - oh + strong
    deriv = -LN10 * (h + oh)
    scale = np.abs(h) + np.abs(oh) + np.abs(strong)
    parts = []
    for total, log_beta, counts, charge0 in comps:
        log_terms = log_beta[None, :] - ph[:, None] * counts[None, :]
        log_terms -= np.max(log_terms, axis=1, keepdims=True)
        terms = np.exp(np.maximum(log_terms, -300.0) * LN10)
        frac = terms / np.sum(terms, axis=1, keepdims=True)
        mean = frac @ counts
        variance = np.maximum(frac @ (counts * counts) - mean * mean, 0.0)
        value = value + total * (charge0 + mean)
        deriv = deriv - LN10 * total * variance
        scale = scale + total * (abs(charge0) + counts[-1])
        parts.append((frac, mean))
    return value, deriv, scale, parts


def _setup(params, experiment, system_template, fit_options):
    from hmfit_core.potentiometry import _apply_potentiometry_local_params

    p = np.asarray(params, dtype=float).reshape(-1)
    system, consumed = update_system_from_parameter_vector(p, system_template, fit_options)
    exp, system, opts = _apply_potentiometry_local_params(p, consumed, experiment, system, fit_options)
    return exp, system, opts, consumed


def _chemical_columns(p, consumed, fit_options, n_pka):
    """[(column, 'pka'|'logbeta', 0-based index)] for the chemical parameters, or (None, reason)."""
    names = [str(n) for n in (fit_options.get("parameter_names") or [])]
    out = []
    if names:
        kinds = set()
        for i, name in enumerate(names):
            if not consumed[i]:
                continue
            j = _match_index(_PKA_RE, name)
            if j is not None:
                out.append((i, "pka", int(j)))
                kinds.add("pka")
                continue
            j = _match_index(_LOGBETA_RE, name)
            if j is not None:
                out.append((i, "logbeta", int(j)))
                kinds.add("logbeta")
        if kinds == {"pka", "logbeta"}:
            return None, "pKa and log beta parameters mixed"
    else:
        out = [(i, "pka", i) for i in range(min(p.size, n_pka))]
    return out, None


def potentiometry_jacobian(params, experiment, system_template, fit_options: Mapping[str, Any]):
    """d(residual)/d(theta) of :func:`potentiometry_residuals`, or (None, reason)."""
    from hmfit_core.potentiometry import electrode_pH_from_emf, simulate_pH_titration

    opts0 = dict(fit_options or {})
    p = np.asarray(params, dtype=float).reshape(-1)
    exp, system, opts, consumed = _setup(p, experiment, system_template, opts0)
    model, why = _vector_model(exp, system, opts)
    if model is None:
        return None, why
    pH = simulate_pH_titration(exp, system, opts)
    lo, hi = map(float, opts.get("pH_bounds", (-2.0, 16.0)))
    F, FpH, scale, parts = _balance(pH, model)
    if not (np.all(np.isfinite(pH)) and np.all(pH > lo) and np.all(pH < hi)):
        return None, "computed pH at the search bound or not finite"
    if not (np.all(np.isfinite(FpH)) and np.all(FpH < 0.0)):
        return None, "charge balance not strictly monotone at the root"
    if np.any(np.abs(F) > 1e-8 * scale):
        return None, "a computed pH is not a root of the charge balance"

    comp_index = int(opts0.get("component_index", 0) or 0)
    strong, kw, comps = model
    total_c = comps[comp_index][0]
    frac_c, mean_c = parts[comp_index]
    n_pka = frac_c.shape[1] - 1
    chem, why = _chemical_columns(p, consumed, opts0, n_pka)
    if chem is None:
        return None, why

    names = [str(n) for n in (opts0.get("parameter_names") or [])]
    n_pts = pH.size
    dF = np.zeros((n_pts, p.size))       # dF/dtheta at fixed pH
    dobs = np.zeros((n_pts, p.size))     # explicit dependence of observed pH (pH-from-EMF data)
    dcalc_emf = np.zeros((n_pts, p.size))  # explicit dependence of calculated EMF
    h = np.exp(-LN10 * pH)
    counts = np.arange(n_pka + 1, dtype=float)
    dF_dlogb = LN10 * total_c[:, None] * frac_c * (counts[None, :] - mean_c[:, None])   # column n = log beta_n
    for col, kind, j in chem:
        if kind == "pka":
            dF[:, col] = dF_dlogb[:, j + 1:].sum(axis=1)
        else:
            dF[:, col] = dF_dlogb[:, j + 1]

    use_emf_fit = str(opts.get("fit_signal", "auto")).strip().lower()
    use_emf = use_emf_fit in {"emf", "e", "potential"} or (
        use_emf_fit == "auto" and exp.measured_pH is None and exp.measured_emf is not None)
    e0 = 0.0 if exp.electrode_e0 is None else float(exp.electrode_e0)
    slope = -59.16 if exp.electrode_slope is None else float(exp.electrode_slope)
    obs_from_emf = (not use_emf and exp.measured_pH is None and exp.measured_emf is not None
                    and exp.ph_from_emf_intercept is None and exp.ph_from_emf_slope is None)

    for i, raw in enumerate(names):
        if consumed[i]:
            continue
        name = _norm(raw)
        if name == "kw":
            dF[:, i] = -1.0 / h
        elif name in {"pkw", "pkw_app", "apparent_pkw", "operational_pkw"}:
            dF[:, i] = LN10 * kw / h
        elif name in _CONDITION_NAMES:
            base = abs(p[i])
            ref = float(exp.initial_volume) if _CONDITION_NAMES[name] == "volume" else max(
                float(exp.analyte_concentration or 0.0), float(exp.titrant_concentration or 0.0), 1e-6)
            step = 1e-6 * max(base, ref)
            vals = []
            for sgn in (1.0, -1.0):
                q = p.copy()
                q[i] += sgn * step
                e2, s2, o2, _ = _setup(q, experiment, system_template, opts0)
                m2, why2 = _vector_model(e2, s2, o2)
                if m2 is None:
                    return None, f"{raw}: {why2}"
                vals.append(_balance(pH, m2)[0])
            dF[:, i] = (vals[0] - vals[1]) / (2.0 * step)
        elif name in _E0_NAMES:
            if use_emf:
                dcalc_emf[:, i] = 1.0
            elif obs_from_emf:
                dobs[:, i] = -1.0 / slope
        elif name in _SLOPE_NAMES:
            if use_emf:
                dcalc_emf[:, i] = pH
            elif obs_from_emf:
                E = np.asarray(exp.measured_emf, dtype=float).reshape(-1)
                dobs[:, i] = -(E - e0) / (slope * slope)
        # any other name does not enter the model: zero column, as in the residual

    dpH = -dF / FpH[:, None]
    if use_emf:
        obs = np.asarray(exp.measured_emf, dtype=float).reshape(-1)
        calc = e0 + slope * pH
        sigma = float(opts.get("sigma_E", opts.get("sigma_emf", 1.0)) or 1.0)
        dres = -(slope * dpH + dcalc_emf)
    else:
        if exp.measured_pH is not None:
            obs = np.asarray(exp.measured_pH, dtype=float).reshape(-1)
        else:
            obs = electrode_pH_from_emf(exp.measured_emf, electrode_e0=exp.electrode_e0,
                                        electrode_slope=exp.electrode_slope,
                                        ph_from_emf_intercept=exp.ph_from_emf_intercept,
                                        ph_from_emf_slope=exp.ph_from_emf_slope).reshape(-1)
        calc = pH
        sigma = float(opts.get("sigma_pH", 1.0) or 1.0)
        dres = dobs - dpH
    sigma = max(sigma, 1e-300)
    keep = np.isfinite((obs - calc) / sigma)
    return dres[keep] / sigma, None


def potentiometry_jacobian_fn(residual, experiment, system_template, fit_options, bounds, stats=None):
    """Jacobian callable for least_squares: implicit sensitivities, else SciPy's 2-point
    differences (the previous default), with the reason counted in ``stats``."""
    from scipy.optimize._numdiff import approx_derivative

    stats = stats if stats is not None else {}
    lo, hi = bounds

    def jac(theta):
        theta = np.asarray(theta, dtype=float)
        if (fit_options or {}).get("analytic_jacobian") is not False:
            try:
                J, why = potentiometry_jacobian(theta, experiment, system_template, fit_options)
            except Exception as exc:  # never let the derivative break a fit
                J, why = None, f"error: {exc}"
        else:
            J, why = None, "analytic Jacobian disabled"
        if J is not None:
            stats["analytic"] = stats.get("analytic", 0) + 1
            return J
        stats["finite_difference"] = stats.get("finite_difference", 0) + 1
        reasons = stats.setdefault("reasons", {})
        reasons[why] = reasons.get(why, 0) + 1
        return approx_derivative(residual, theta, method="2-point",
                                 bounds=(np.broadcast_to(np.asarray(lo, float), theta.shape),
                                         np.broadcast_to(np.asarray(hi, float), theta.shape)))
    return jac


__all__ = ["potentiometry_jacobian", "potentiometry_jacobian_fn"]
