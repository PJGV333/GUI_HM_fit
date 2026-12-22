# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Mapping, Sequence
import re

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

if TYPE_CHECKING:  # pragma: no cover - import only for type checkers
    from hmfit_core.potentiometry import PotentiometryExperiment


@dataclass
class AcidBaseSpecies:
    name: str
    charge: int
    h_count: int
    log_beta: float | None = None
    fixed: bool = False


@dataclass
class AcidBaseComponent:
    name: str
    analytical_concentration: float
    species: list[AcidBaseSpecies]


@dataclass
class AcidBaseSystem:
    components: list[AcidBaseComponent]
    temperature: float = 298.15
    ionic_strength: float | None = None
    kw: float = 1e-14


@dataclass
class SpeciesDistributionResult:
    x: np.ndarray
    x_label: str
    species_names: list[str]
    concentrations: np.ndarray
    fractions: np.ndarray
    pH: np.ndarray | None = None


@dataclass
class SpectroscopicAcidBaseDataset:
    pH: np.ndarray
    signal: np.ndarray
    wavelengths: np.ndarray | None = None
    technique: str = "uvvis"
    #: total concentration of each component in each sample (samples x components) and path
    #: length of each sample; None: the same in every sample (hmfit_core.acid_base_samples)
    totals: np.ndarray | None = None
    path_length: np.ndarray | None = None


@dataclass
class NMRAcidBaseDataset:
    pH: np.ndarray
    shifts: np.ndarray
    nuclei_labels: list[str]
    exchange_regime: str = "fast"


@dataclass
class GlobalAcidBaseFit:
    system_template: AcidBaseSystem
    potentiometry_experiments: list["PotentiometryExperiment"] = field(default_factory=list)
    spectroscopy_datasets: list[SpectroscopicAcidBaseDataset] = field(default_factory=list)
    nmr_datasets: list[NMRAcidBaseDataset] = field(default_factory=list)
    shared_parameters: list[str] = field(default_factory=list)
    local_parameters: dict[str, Any] = field(default_factory=dict)


@dataclass
class AcidBaseFitResult:
    success: bool
    message: str
    fitted_pka: list[float]
    fitted_log_beta: list[float]
    parameter_table: pd.DataFrame
    covariance_matrix: np.ndarray | None
    correlation_matrix: np.ndarray | None
    residuals: np.ndarray
    chi_square: float
    reduced_chi_square: float | None
    aic: float | None
    bic: float | None
    parameter_names: list[str] = field(default_factory=list)
    theta_hat: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=float))
    jacobian: np.ndarray | None = None
    bounds: Any = None
    fixed_mask: list[bool] = field(default_factory=list)
    parameter_space: str = "pka"
    #: Jacobian used by the optimizer ("analytic", "finite-difference") and evaluation counts
    jacobian_source: str = "finite-difference"
    optimizer_stats: dict = field(default_factory=dict)
    # several components at known pH: fitted/held components, signal components or absorbing species
    known_ph_layout: dict | None = None


_PKA_RE = re.compile(r"^pka(?:[_\-\s]*|\[)?(\d+)\]?$", re.IGNORECASE)
_LOGBETA_RE = re.compile(
    r"^(?:log[_\-\s]*beta|logbeta|beta)(?:[_\-\s]*|\[)?(\d+)\]?$",
    re.IGNORECASE,
)


def _as_1d_float(values: Sequence[float] | np.ndarray, *, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    return arr


def pka_to_log_beta(pka_values: list[float]) -> list[float]:
    """
    Convert stepwise pKa values to cumulative protonation constants.

    Convention used by HM Fit acid-base tools:

        L + n H+ <=> H_nL
        beta_n = [H_nL] / ([L] [H+]**n)

    with log_beta_0 = 0. Therefore:

        pKa_n = log_beta_n - log_beta_(n-1)
        log_beta_n = pKa_1 + ... + pKa_n

    The returned list contains log_beta_1, ..., log_beta_n.
    """
    pka = _as_1d_float(pka_values, name="pka_values")
    return np.cumsum(pka).astype(float).tolist()


def log_beta_to_pka(log_beta_values: list[float]) -> list[float]:
    """
    Convert cumulative protonation constants to stepwise pKa values.

    See :func:`pka_to_log_beta` for the chemical convention. The input list
    contains log_beta_1, ..., log_beta_n and log_beta_0 is assumed to be 0.
    """
    log_beta = _as_1d_float(log_beta_values, name="log_beta_values")
    prev = np.concatenate(([0.0], log_beta[:-1]))
    return (log_beta - prev).astype(float).tolist()


def distribution_fractions_from_pH(
    pH: np.ndarray,
    log_beta: list[float],
) -> np.ndarray:
    """
    Return species fractions for L, HL, H2L, ..., HnL at imposed pH.

    For cumulative protonation constants beta_i and beta_0 = 1:

        alpha_i = beta_i [H+]**i / sum_j(beta_j [H+]**j)

    The output has shape ``n_points x n_species``. Each row sums to 1 within
    numerical precision.
    """
    ph_arr = np.asarray(pH, dtype=float).reshape(-1)
    if not np.all(np.isfinite(ph_arr)):
        raise ValueError("pH contains non-finite values.")

    lb = _as_1d_float(log_beta, name="log_beta")
    log_beta_full = np.concatenate(([0.0], lb))
    h_counts = np.arange(log_beta_full.size, dtype=float)
    log_terms = log_beta_full[None, :] - ph_arr[:, None] * h_counts[None, :]
    log_terms -= np.max(log_terms, axis=1, keepdims=True)
    terms = np.power(10.0, np.clip(log_terms, -300.0, 300.0))
    denom = np.sum(terms, axis=1, keepdims=True)
    if np.any(denom <= 0.0):
        raise ValueError("Invalid distribution denominator.")
    return terms / denom


def component_species_sorted(component: AcidBaseComponent) -> list[AcidBaseSpecies]:
    species = sorted(list(component.species or []), key=lambda sp: int(sp.h_count))
    if not species:
        raise ValueError(f"Component {component.name!r} has no acid-base species.")
    counts = [int(sp.h_count) for sp in species]
    expected = list(range(max(counts) + 1))
    if counts != expected:
        raise ValueError(
            f"Species for component {component.name!r} must use consecutive h_count values "
            f"starting at 0; got {counts}."
        )
    return species


def component_log_beta(component: AcidBaseComponent) -> list[float]:
    species = component_species_sorted(component)
    vals: list[float] = []
    for sp in species[1:]:
        if sp.log_beta is None:
            raise ValueError(
                f"Species {sp.name!r} needs log_beta for h_count={sp.h_count}."
            )
        vals.append(float(sp.log_beta))
    return vals


def component_charges(component: AcidBaseComponent) -> np.ndarray:
    return np.asarray([int(sp.charge) for sp in component_species_sorted(component)], dtype=float)


def component_species_names(component: AcidBaseComponent) -> list[str]:
    return [str(sp.name) for sp in component_species_sorted(component)]


def system_pka_values(system: AcidBaseSystem, *, component_index: int = 0) -> list[float]:
    return log_beta_to_pka(component_log_beta(system.components[int(component_index)]))


def pka_equilibria(system: AcidBaseSystem, *, component_index: int = 0) -> list[str]:
    """Deprotonation equilibrium of each pKa, in HM fit order: ``pKa_n`` belongs to
    ``H_nL <=> H_(n-1)L + H+`` (pKa_n = log beta_n - log beta_(n-1)), so pKa1 is the
    *most basic* site, e.g. ``["HL ⇌ L + H⁺", "H2L ⇌ HL + H⁺"]``."""
    species = component_species_sorted(system.components[int(component_index)])
    return [f"{cur.name} ⇌ {prev.name} + H⁺" for prev, cur in zip(species[:-1], species[1:])]


def inverted_pka_pairs(pka_values: Sequence[float]) -> list[tuple[int, int]]:
    """1-based index pairs (n, n+1) with pKa_(n+1) > pKa_n.

    In the HM fit convention a physical (non-cooperative) ladder has
    pKa1 > pKa2 > ... An increasing pair means the protonation constants are
    inverted (the second proton binds more strongly than the first); such data
    mostly determine the sum of the two constants, not each one."""
    vals = [float(v) for v in pka_values]
    return [(i + 1, i + 2) for i in range(len(vals) - 1)
            if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and vals[i + 1] > vals[i]]


def inverted_pka_warning(pka_values: Sequence[float], equilibria: Sequence[str] | None = None) -> str:
    """Readable warning for :func:`inverted_pka_pairs` ("" when the order is physical).
    The values are never reordered."""
    pairs = inverted_pka_pairs(pka_values)
    if not pairs:
        return ""
    eq = list(equilibria or [])
    parts = []
    for a, b in pairs:
        la = f"pKa{a}" + (f" ({eq[a - 1]})" if len(eq) >= a else "")
        lb = f"pKa{b}" + (f" ({eq[b - 1]})" if len(eq) >= b else "")
        parts.append(f"{lb} = {float(pka_values[b - 1]):g} > {la} = {float(pka_values[a - 1]):g}")
    return (
        "Inverted protonation constants: " + "; ".join(parts) + ". In HM fit pKa1 belongs to the most "
        "basic site (pKa1 = log beta1), so a non-cooperative ligand has pKa1 > pKa2 > ... The values "
        "were used as entered (not reordered); check the order, since inverted constants are usually "
        "determined only through their sum."
    )


def system_log_beta_values(system: AcidBaseSystem, *, component_index: int = 0) -> list[float]:
    return component_log_beta(system.components[int(component_index)])


def clone_system(system: AcidBaseSystem) -> AcidBaseSystem:
    return AcidBaseSystem(
        components=[
            AcidBaseComponent(
                name=str(comp.name),
                analytical_concentration=float(comp.analytical_concentration),
                species=[
                    AcidBaseSpecies(
                        name=str(sp.name),
                        charge=int(sp.charge),
                        h_count=int(sp.h_count),
                        log_beta=(None if sp.log_beta is None else float(sp.log_beta)),
                        fixed=bool(sp.fixed),
                    )
                    for sp in comp.species
                ],
            )
            for comp in system.components
        ],
        temperature=float(system.temperature),
        ionic_strength=(
            None if system.ionic_strength is None else float(system.ionic_strength)
        ),
        kw=float(system.kw),
    )


def clone_system_with_log_beta(
    system: AcidBaseSystem,
    log_beta: Sequence[float],
    *,
    component_index: int = 0,
) -> AcidBaseSystem:
    out = clone_system(system)
    comp = out.components[int(component_index)]
    lb = _as_1d_float(log_beta, name="log_beta")
    species = component_species_sorted(comp)
    if lb.size != len(species) - 1:
        raise ValueError(
            f"Expected {len(species) - 1} log_beta values for {comp.name!r}, got {lb.size}."
        )
    by_h = {int(sp.h_count): sp for sp in comp.species}
    for h_count, value in enumerate(lb.tolist(), start=1):
        by_h[h_count].log_beta = float(value)
    return out


def clone_system_with_pka(
    system: AcidBaseSystem,
    pka: Sequence[float],
    *,
    component_index: int = 0,
) -> AcidBaseSystem:
    return clone_system_with_log_beta(
        system,
        pka_to_log_beta([float(v) for v in pka]),
        component_index=component_index,
    )


def make_simple_acid_base_system(
    *,
    name: str = "L",
    analytical_concentration: float = 1.0e-3,
    pka: Sequence[float] | None = None,
    log_beta: Sequence[float] | None = None,
    base_charge: int = -1,
    temperature: float = 298.15,
    ionic_strength: float | None = None,
    kw: float = 1e-14,
) -> AcidBaseSystem:
    if log_beta is None:
        if pka is None:
            pka = [5.0]
        log_beta = pka_to_log_beta([float(v) for v in pka])
    lb = _as_1d_float(log_beta, name="log_beta")
    species = [
        AcidBaseSpecies(name=str(name), charge=int(base_charge), h_count=0, log_beta=None)
    ]
    for h_count, value in enumerate(lb.tolist(), start=1):
        prefix = "H" if h_count == 1 else f"H{h_count}"
        species.append(
            AcidBaseSpecies(
                name=f"{prefix}{name}",
                charge=int(base_charge) + h_count,
                h_count=h_count,
                log_beta=float(value),
            )
        )
    return AcidBaseSystem(
        components=[
            AcidBaseComponent(
                name=str(name),
                analytical_concentration=float(analytical_concentration),
                species=species,
            )
        ],
        temperature=float(temperature),
        ionic_strength=ionic_strength,
        kw=float(kw),
    )


def build_solver_inputs_for_component(
    component: AcidBaseComponent,
    *,
    proton_name: str = "H",
    exclude_free_proton: bool = True,
) -> dict[str, Any]:
    """
    Build HM Fit mass-balance solver inputs for L + nH <=> HnL.

    The existing concentration solvers use components as rows and species as
    columns. This helper exposes acid-base chemistry in that same convention.
    Potentiometric pH fitting still needs an outer electroneutrality equation,
    because the current mass-balance solver does not directly solve charge
    balance.
    """
    species = component_species_sorted(component)
    component_names = [str(component.name), str(proton_name)]
    species_names = [str(component.name), str(proton_name)]
    model_cols = [[1.0, 0.0], [0.0, 1.0]]
    log_beta = []
    for sp in species[1:]:
        species_names.append(str(sp.name))
        model_cols.append([1.0, float(sp.h_count)])
        log_beta.append(float(sp.log_beta))
    modelo = np.asarray(model_cols, dtype=float).T
    nas = [1] if exclude_free_proton else []
    return {
        "component_names": component_names,
        "species_names": species_names,
        "modelo": modelo,
        "nas": nas,
        "log_beta": np.asarray(log_beta, dtype=float),
    }


def simulate_species_vs_pH(
    system: AcidBaseSystem,
    pH_min: float = 0.0,
    pH_max: float = 14.0,
    n_points: int = 500,
) -> SpeciesDistributionResult:
    ph = np.linspace(float(pH_min), float(pH_max), int(n_points))
    names: list[str] = []
    concentrations_blocks: list[np.ndarray] = []
    fractions_blocks: list[np.ndarray] = []
    for comp in system.components:
        frac = distribution_fractions_from_pH(ph, component_log_beta(comp))
        conc = frac * float(comp.analytical_concentration)
        names.extend(component_species_names(comp))
        fractions_blocks.append(frac)
        concentrations_blocks.append(conc)
    fractions = np.concatenate(fractions_blocks, axis=1) if fractions_blocks else np.empty((ph.size, 0))
    concentrations = (
        np.concatenate(concentrations_blocks, axis=1)
        if concentrations_blocks
        else np.empty((ph.size, 0))
    )
    return SpeciesDistributionResult(
        x=ph,
        x_label="pH",
        species_names=names,
        concentrations=concentrations,
        fractions=fractions,
        pH=ph,
    )


def _match_index(pattern: re.Pattern[str], name: str) -> int | None:
    match = pattern.match(str(name).strip())
    if not match:
        return None
    idx = int(match.group(1)) - 1
    if idx < 0:
        raise ValueError(f"Parameter index in {name!r} must be one-based.")
    return idx


def update_system_from_parameter_vector(
    params: Sequence[float] | np.ndarray,
    system_template: AcidBaseSystem,
    fit_options: Mapping[str, Any] | None = None,
) -> tuple[AcidBaseSystem, np.ndarray]:
    """
    Apply pKa/log_beta parameters to a system template.

    If ``fit_options["parameter_names"]`` is absent, the leading parameters are
    interpreted as pKa_1..pKa_n for the selected component. The returned boolean
    mask marks which entries of ``params`` were consumed as chemical parameters.
    """
    opts = dict(fit_options or {})
    p = np.asarray(params, dtype=float).reshape(-1)
    consumed = np.zeros(p.size, dtype=bool)
    component_index = int(opts.get("component_index", 0) or 0)
    base_log_beta = np.asarray(
        component_log_beta(system_template.components[component_index]), dtype=float
    )
    pka = np.asarray(log_beta_to_pka(base_log_beta.tolist()), dtype=float)
    log_beta = base_log_beta.copy()
    pka_touched = False
    log_beta_touched = False

    names_raw = opts.get("parameter_names")
    names = [str(n) for n in names_raw] if names_raw is not None else []
    if names:
        if len(names) != p.size:
            raise ValueError("parameter_names length must match params length.")
        for i, name in enumerate(names):
            pka_idx = _match_index(_PKA_RE, name)
            if pka_idx is not None:
                if pka_idx >= pka.size:
                    raise ValueError(f"{name!r} is outside the pKa vector.")
                pka[pka_idx] = float(p[i])
                consumed[i] = True
                pka_touched = True
                continue
            lb_idx = _match_index(_LOGBETA_RE, name)
            if lb_idx is not None:
                if lb_idx >= log_beta.size:
                    raise ValueError(f"{name!r} is outside the log_beta vector.")
                log_beta[lb_idx] = float(p[i])
                consumed[i] = True
                log_beta_touched = True
        if pka_touched and not log_beta_touched:
            log_beta = np.asarray(pka_to_log_beta(pka.tolist()), dtype=float)
    else:
        n = min(int(p.size), int(pka.size))
        if n:
            pka[:n] = p[:n]
            consumed[:n] = True
            log_beta = np.asarray(pka_to_log_beta(pka.tolist()), dtype=float)

    if pka_touched and log_beta_touched:
        # Explicit log_beta entries are allowed to override pKa-derived entries.
        pass

    return (
        clone_system_with_log_beta(
            system_template,
            log_beta,
            component_index=component_index,
        ),
        consumed,
    )


def _normalise_observed_matrix(values: np.ndarray | Sequence[float], *, name: str) -> tuple[np.ndarray, bool]:
    arr = np.asarray(values, dtype=float)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be one- or two-dimensional.")
    return arr, was_1d


def _sigma_array(sigma: Any, shape: tuple[int, int]) -> np.ndarray:
    if sigma is None:
        return np.ones(shape, dtype=float)
    arr = np.asarray(sigma, dtype=float)
    if arr.ndim == 0:
        return np.full(shape, max(float(arr), 1e-300), dtype=float)
    if arr.shape == shape:
        out = arr.astype(float, copy=True)
    elif arr.size == shape[0]:
        out = np.broadcast_to(arr.reshape(-1, 1), shape).astype(float, copy=True)
    elif arr.size == shape[1]:
        out = np.broadcast_to(arr.reshape(1, -1), shape).astype(float, copy=True)
    else:
        raise ValueError(f"sigma shape {arr.shape} is incompatible with {shape}.")
    out[~np.isfinite(out) | (out <= 0.0)] = 1.0
    return out


def _linear_observable_prediction(
    fractions: np.ndarray,
    observed: np.ndarray,
    *,
    baseline: bool = False,
    sigma: Any = None,
    pure_values: np.ndarray | None = None,
    column_groups: list | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Observable model Y ~ X E (X = species fractions [+ baseline column]).

    Unknown pure-species values E are the weighted least-squares solution of every channel
    (``lstsq`` with rcond = 1e-12, the historical rank criterion), computed for all channels
    that share a design at once (:func:`linear_column_groups`); ``column_groups`` may be
    passed when prepared beforehand. Known pure values (``pure_values``) are used as given.
    """
    F = np.asarray(fractions, dtype=float)
    Y = np.asarray(observed, dtype=float)
    if F.ndim != 2 or Y.ndim != 2 or F.shape[0] != Y.shape[0]:
        raise ValueError("fractions and observed data have incompatible shapes.")
    X = F
    if baseline:
        X = np.column_stack([F, np.ones(F.shape[0], dtype=float)])

    weights = _sigma_array(sigma, Y.shape)
    if pure_values is None:
        coeff = np.full((X.shape[1], Y.shape[1]), np.nan, dtype=float)
        calc = np.full_like(Y, np.nan, dtype=float)
        x_finite = np.isfinite(X).all(axis=1)
        groups = column_groups
        if groups is None:
            groups = linear_column_groups(Y, weights, x_finite, X.shape[1])
        for cols, rows, w in groups:
            Xw = X[rows, :] * w[:, None]
            Yw = Y[np.ix_(rows, cols)] * w[:, None]
            coeff[:, cols], *_ = np.linalg.lstsq(Xw, Yw, rcond=1e-12)
        solved = ~np.all(np.isnan(coeff), axis=0)
        calc[:, solved] = X @ coeff[:, solved]
    else:
        coeff = np.asarray(pure_values, dtype=float)
        if coeff.ndim == 1:
            coeff = coeff.reshape(-1, 1)
        if coeff.shape[0] != X.shape[1]:
            raise ValueError(
                f"pure_values has {coeff.shape[0]} rows, expected {X.shape[1]}."
            )
        calc = X @ coeff
    residual = Y - calc
    residual = residual / weights
    return calc, coeff, residual


def linear_column_groups(Y: np.ndarray, weights: np.ndarray, x_finite: np.ndarray, n_coef: int) -> list:
    """Channels that share one weighted least-squares design.

    Channel j is fitted on the rows ``mask_j`` (finite observation, finite design row,
    finite sigma; all finite rows when that leaves fewer rows than ``n_coef``) with row
    multipliers 1/sigma, exactly as the historical per-channel loop. Channels with the same
    rows and proportional multipliers have the same solution operator (a positive scale
    cancels), so each group is one least-squares problem with several right-hand sides.
    Returns ``[(columns, rows, multipliers)]``; it depends on the data and sigma only, so it
    can be prepared once per data set. Channels without any usable row are omitted.
    """
    Y = np.asarray(Y, dtype=float)
    m, nw = Y.shape
    y_finite = np.isfinite(Y)
    w_finite = np.isfinite(weights)
    if y_finite.all() and w_finite.all() and x_finite.all() and np.all(weights == weights[:, :1]):
        return [(np.arange(nw), np.arange(m), 1.0 / np.maximum(weights[:, 0], 1e-300))]
    groups: dict[tuple[bytes, bytes], list[int]] = {}
    payload: dict[tuple[bytes, bytes], tuple[np.ndarray, np.ndarray]] = {}
    for j in range(nw):
        mask = y_finite[:, j] & x_finite & w_finite[:, j]
        if int(mask.sum()) < n_coef:
            mask = y_finite[:, j] & x_finite
        if not np.any(mask):
            continue
        rows = np.flatnonzero(mask)
        w = 1.0 / np.maximum(weights[rows, j], 1e-300)
        key = (mask.tobytes(), (w / w[0]).tobytes())
        if key not in groups:
            groups[key] = []
            payload[key] = (rows, w)
        groups[key].append(j)
    return [(np.asarray(cols), payload[key][0], payload[key][1]) for key, cols in groups.items()]


def predict_spectroscopy_acid_base(
    dataset: SpectroscopicAcidBaseDataset,
    system: AcidBaseSystem,
    fit_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    opts = dict(fit_options or {})
    pH = np.asarray(dataset.pH, dtype=float).reshape(-1)
    Y, was_1d = _normalise_observed_matrix(dataset.signal, name="signal")
    if Y.shape[0] != pH.size:
        raise ValueError("dataset.pH and dataset.signal have incompatible lengths.")
    if uses_component_model(system, dataset):
        return _predict_known_ph_multi("spectroscopy", dataset, system, opts, was_1d)
    comp = system.components[int(opts.get("component_index", 0) or 0)]
    fractions = distribution_fractions_from_pH(pH, component_log_beta(comp))
    calc, coeff, residual = _linear_observable_prediction(
        fractions,
        Y,
        baseline=bool(opts.get("baseline", False)),
        sigma=opts.get("sigma"),
        pure_values=opts.get("species_signals"),
    )
    return {
        "pH": pH,
        "fractions": fractions,
        "calculated": calc[:, 0] if was_1d else calc,
        "coefficients": coeff[:, 0] if was_1d and coeff.shape[1] == 1 else coeff,
        "residuals": residual[:, 0] if was_1d else residual,
        "species_names": component_species_names(comp),
    }


def uses_component_model(system: AcidBaseSystem, dataset) -> bool:
    """Known pH: several components, or concentrations / path that change along the samples
    (:class:`hmfit_core.acid_base_multicomponent.MultiComponentKnownPHModel`). Otherwise the
    single-component path at constant concentration."""
    return (len(system.components) > 1 or getattr(dataset, "totals", None) is not None
            or getattr(dataset, "path_length", None) is not None)


def _fitted_component_option(opts: Mapping[str, Any]):
    """The component whose constants are the parameters: explicit with several components
    (``fitted_component`` or ``component_index``), never component 0 by default."""
    if opts.get("fitted_component") is not None:
        return opts.get("fitted_component")
    return opts.get("component_index")


def _predict_known_ph_multi(kind, dataset, system, opts, was_1d) -> dict[str, Any]:
    """Known-pH prediction with several components (hmfit_core.acid_base_multicomponent)."""
    from hmfit_core.acid_base_multicomponent import MultiComponentKnownPHModel

    o = dict(opts)
    o["fitted_component"] = _fitted_component_option(opts)
    model = MultiComponentKnownPHModel(dataset, system, o, kind=kind)
    theta = system_pka_values(system, component_index=model.fitted)
    R, calc, coeffs, F = model._residual_matrix(theta)
    names = [component_species_names(c) for c in system.components]
    flat = [(c, k) for c in range(len(system.components)) for k in range(len(names[c]))]
    pos = {pair: i for i, pair in enumerate(flat)}
    coefficient = np.zeros((len(flat) + (1 if model.baseline else 0), model.Y.shape[1]))
    for cols, pairs, E in coeffs:
        for r, pair in enumerate(pairs):
            coefficient[pos[pair], cols] = E[r]
        if model.baseline:
            coefficient[-1, cols] = E[-1]
    out = {
        "pH": model.pH,
        "fractions": np.column_stack(F),
        "calculated": calc[:, 0] if was_1d else calc,
        "coefficients": coefficient[:, 0] if was_1d else coefficient,
        "residuals": (R[:, 0] if was_1d else R),
        "species_names": [n for group in names for n in group],
        "n_linear": model.n_linear(theta),
        "known_ph_layout": model.layout_record(theta),
    }
    if kind == "nmr":
        out["nuclei_labels"] = list(getattr(dataset, "nuclei_labels", None) or [])
    return out


def spectroscopy_acid_base_residuals(
    params: np.ndarray,
    dataset: SpectroscopicAcidBaseDataset,
    system_template: AcidBaseSystem,
    fit_options: dict,
) -> np.ndarray:
    system, _consumed = update_system_from_parameter_vector(
        params,
        system_template,
        fit_options,
    )
    pred = predict_spectroscopy_acid_base(dataset, system, fit_options)
    residual = np.asarray(pred["residuals"], dtype=float)
    return residual[np.isfinite(residual)].reshape(-1)


def predict_nmr_acid_base(
    dataset: NMRAcidBaseDataset,
    system: AcidBaseSystem,
    fit_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    opts = dict(fit_options or {})
    if str(dataset.exchange_regime or "fast").lower() != "fast":
        raise NotImplementedError("Only fast-exchange NMR is implemented in v1.")
    pH = np.asarray(dataset.pH, dtype=float).reshape(-1)
    Y, was_1d = _normalise_observed_matrix(dataset.shifts, name="shifts")
    if Y.shape[0] != pH.size:
        raise ValueError("dataset.pH and dataset.shifts have incompatible lengths.")
    if len(system.components) > 1:
        return _predict_known_ph_multi("nmr", dataset, system, opts, was_1d)
    comp = system.components[int(opts.get("component_index", 0) or 0)]
    fractions = distribution_fractions_from_pH(pH, component_log_beta(comp))
    calc, coeff, residual = _linear_observable_prediction(
        fractions,
        Y,
        baseline=bool(opts.get("baseline", False)),
        sigma=opts.get("sigma"),
        pure_values=opts.get("species_shifts"),
    )
    return {
        "pH": pH,
        "fractions": fractions,
        "calculated": calc[:, 0] if was_1d else calc,
        "coefficients": coeff[:, 0] if was_1d and coeff.shape[1] == 1 else coeff,
        "residuals": residual[:, 0] if was_1d else residual,
        "species_names": component_species_names(comp),
        "nuclei_labels": list(dataset.nuclei_labels or []),
    }


def nmr_acid_base_residuals(
    params: np.ndarray,
    dataset: NMRAcidBaseDataset,
    system_template: AcidBaseSystem,
    fit_options: dict,
) -> np.ndarray:
    system, _consumed = update_system_from_parameter_vector(
        params,
        system_template,
        fit_options,
    )
    pred = predict_nmr_acid_base(dataset, system, fit_options)
    residual = np.asarray(pred["residuals"], dtype=float)
    return residual[np.isfinite(residual)].reshape(-1)


class AcidBaseLinearModel:
    """Residual and analytic Jacobian of the imposed-pH acid-base observable model.

    Residual (exactly :func:`spectroscopy_acid_base_residuals` /
    :func:`nmr_acid_base_residuals`): r = vec_finite[(Y - X(theta) E) / sigma] with
    X = species fractions alpha(pH; log beta) [+ baseline] and E the weighted least-squares
    pure signals (or the known pure signals).

    Jacobian (docs/ACID_BASE_ANALYTICAL_JACOBIAN.md). With alpha_i = beta_i h^i / sum_k beta_k h^k
    (beta_0 = 1),

        d alpha_i / d log beta_j = ln 10 alpha_i (delta_ij - alpha_j),

    and the chain rule through log beta = T theta: pKa parameters (log beta_n = pKa_1 + ... +
    pKa_n, T lower-triangular ones), log beta parameters (T = identity columns), fixed
    parameters handled by the caller. The projected residual is differentiated with the full
    Golub-Pereyra formula (``ols_varpro_jacobian``) per group of channels sharing a design;
    known pure signals give dr = -sigma^-1 dX E. Where the design is rank deficient (the
    projector is then not differentiable) or the parameter naming mixes pKa and log beta,
    central finite differences are used and the source is reported.

    The last speciation and residual are cached (one entry, this model only): least_squares
    evaluates ``fun`` and then ``jac`` at the same point. With ``row_reduction='auto'`` and a
    single shared design with more channels than points, the residual handed to the
    optimizer is the exact QR-reduced one (docs/EXACT_QR_REDUCTION.md):
    ||(I - P) W Y|| = ||(I - P) B||, B = R^T from (W Y)^T = Q R; ``residual_full`` and
    ``jacobian_full`` always use the original data.
    """

    def __init__(self, dataset, system_template, fit_options=None, *, kind="spectroscopy",
                 row_reduction="off", analytic=True):
        from hmfit_core.optimization.varpro import ols_varpro_jacobian  # noqa: F401  (import check)

        opts = dict(fit_options or {})
        self.kind = str(kind)
        if self.kind == "spectroscopy":
            Y, _ = _normalise_observed_matrix(dataset.signal, name="signal")
            pure_key = "species_signals"
        elif self.kind == "nmr":
            if str(getattr(dataset, "exchange_regime", "fast") or "fast").lower() != "fast":
                raise NotImplementedError("Only fast-exchange NMR is implemented in v1.")
            Y, _ = _normalise_observed_matrix(dataset.shifts, name="shifts")
            pure_key = "species_shifts"
        else:
            raise ValueError(f"unknown acid-base observable kind {kind!r}")
        self.pH = np.asarray(dataset.pH, dtype=float).reshape(-1)
        if Y.shape[0] != self.pH.size:
            raise ValueError("pH and observations have incompatible lengths.")
        if not np.all(np.isfinite(self.pH)):
            raise ValueError("pH contains non-finite values.")
        self.Y = Y
        self.opts = opts
        self.system_template = system_template
        self.component_index = int(opts.get("component_index", 0) or 0)
        self.baseline = bool(opts.get("baseline", False))
        self.weights = _sigma_array(opts.get("sigma"), Y.shape)
        pure = opts.get(pure_key)
        self.pure = None if pure is None else np.asarray(pure, dtype=float)
        if self.pure is not None and self.pure.ndim == 1:
            self.pure = self.pure.reshape(-1, 1)
        comp = system_template.components[self.component_index]
        self.base_log_beta = np.asarray(component_log_beta(comp), dtype=float)
        self.n_species = self.base_log_beta.size + 1
        n_cols = self.n_species + (1 if self.baseline else 0)
        self.groups = linear_column_groups(Y, self.weights, np.ones(Y.shape[0], bool), n_cols)
        self.analytic = bool(analytic)
        self._last = None
        self.stats = {"residual_evaluations": 0, "jacobian_evaluations": 0, "speciations": 0,
                      "speciations_reused": 0, "analytic_jacobians": 0, "fd_jacobians": 0,
                      "fallback_reasons": {}}
        self.row_reduction = {"active": False, "reason": "off"}
        self._B = None
        if row_reduction not in ("off", "auto"):
            raise ValueError("row_reduction must be 'off' or 'auto'")
        if row_reduction == "auto":
            self._setup_row_reduction()

    # -------------------------------------------------------------- parameters
    def _log_beta_and_T(self, theta):
        """log beta(theta) as :func:`update_system_from_parameter_vector`, and T = d log beta / d theta
        (None when the naming mixes pKa and log beta entries)."""
        p = np.asarray(theta, dtype=float).reshape(-1)
        n = self.base_log_beta.size
        names_raw = self.opts.get("parameter_names")
        names = [str(v) for v in names_raw] if names_raw is not None else []
        T = np.zeros((n, p.size))
        if not names:
            k = min(p.size, n)
            pka = np.asarray(log_beta_to_pka(self.base_log_beta.tolist()), dtype=float)
            pka[:k] = p[:k]
            for i in range(k):
                T[i:, i] = 1.0
            return np.cumsum(pka), T
        if len(names) != p.size:
            raise ValueError("parameter_names length must match params length.")
        pka = np.asarray(log_beta_to_pka(self.base_log_beta.tolist()), dtype=float)
        log_beta = self.base_log_beta.copy()
        pka_idx, lb_idx = {}, {}
        for i, name in enumerate(names):
            j = _match_index(_PKA_RE, name)
            if j is not None:
                if j >= n:
                    raise ValueError(f"{name!r} is outside the pKa vector.")
                pka[j] = p[i]
                pka_idx[i] = j
                continue
            j = _match_index(_LOGBETA_RE, name)
            if j is not None:
                if j >= n:
                    raise ValueError(f"{name!r} is outside the log_beta vector.")
                log_beta[j] = p[i]
                lb_idx[i] = j
        if pka_idx and lb_idx:
            return None, None
        if pka_idx:
            for i, j in pka_idx.items():
                T[j:, i] = 1.0
            return np.cumsum(pka), T
        for i, j in lb_idx.items():
            T[j, i] = 1.0
        return log_beta, T

    # ---------------------------------------------------------------- residual
    def _design(self, theta):
        key = np.asarray(theta, dtype=float).tobytes()
        if self._last is not None and self._last[0] == key:
            self.stats["speciations_reused"] += 1
            return self._last[1], self._last[2]
        log_beta, T = self._log_beta_and_T(theta)
        if log_beta is None:            # mixed naming: the reference parameter path
            system, _ = update_system_from_parameter_vector(theta, self.system_template, self.opts)
            log_beta = np.asarray(component_log_beta(system.components[self.component_index]), dtype=float)
        F = distribution_fractions_from_pH(self.pH, log_beta.tolist())
        self.stats["speciations"] += 1
        self._last = (key, F, T)
        return F, T

    def _X(self, F):
        return np.column_stack([F, np.ones(F.shape[0])]) if self.baseline else F

    def residual_full(self, theta):
        """The production residual vector (original data, finite entries, row-major)."""
        self.stats["residual_evaluations"] += 1
        F, _ = self._design(theta)
        _, _, residual = _linear_observable_prediction(
            F, self.Y, baseline=self.baseline, sigma=self.opts.get("sigma"), pure_values=self.pure,
            column_groups=self.groups)
        return residual[np.isfinite(residual)].reshape(-1)

    def residual(self, theta):
        if self._B is None:
            return self.residual_full(theta)
        self.stats["residual_evaluations"] += 1
        F, _ = self._design(theta)
        Cw = self._X(F) * self._w[:, None]
        E = np.linalg.lstsq(Cw, self._B, rcond=1e-12)[0]
        return (self._B - Cw @ E).reshape(-1)

    __call__ = residual

    # ---------------------------------------------------------------- jacobian
    def _dX(self, F, T):
        """d X / d theta: params x points x columns."""
        n = self.base_log_beta.size
        ln10 = np.log(10.0)
        # D[j] = d F / d log beta_(j+1) = ln10 F (e_(j+1) - F[:, j+1])
        D = -ln10 * F[None, :, :] * F.T[1:, :, None]                       # n x m x (n+1)
        idx = np.arange(n)
        D[idx, :, idx + 1] += ln10 * F[:, 1:].T
        dF = np.tensordot(T.T, D, axes=(1, 0))                              # p x m x (n+1)
        if self.baseline:
            dF = np.concatenate([dF, np.zeros(dF.shape[:2] + (1,))], axis=2)
        return dF

    def _fallback(self, reason):
        self.stats["fallback_reasons"][reason] = self.stats["fallback_reasons"].get(reason, 0) + 1

    def _fd(self, theta, fun):
        theta = np.asarray(theta, dtype=float).reshape(-1)
        h = np.cbrt(np.finfo(float).eps) * np.maximum(np.abs(theta), 1.0)
        cols = []
        for j in range(theta.size):
            e = np.zeros_like(theta)
            e[j] = h[j]
            cols.append((fun(theta + e) - fun(theta - e)) / (2.0 * h[j]))
        self.stats["fd_jacobians"] += 1
        return np.column_stack(cols) if cols else np.zeros((fun(theta).size, 0))

    def jacobian_full(self, theta):
        """d residual_full / d theta (analytic where valid, else central differences)."""
        J, _ = self._jacobian(theta, reduced=False)
        return J

    def jacobian(self, theta):
        J, _ = self._jacobian(theta, reduced=self._B is not None)
        return J

    def residual_jacobian(self, theta):
        J, info = self._jacobian(theta, reduced=self._B is not None)
        return self.residual(theta), J, info

    def _jacobian(self, theta, *, reduced):
        from hmfit_core.optimization.varpro import ols_varpro_jacobian

        self.stats["jacobian_evaluations"] += 1
        fun = self.residual if reduced else self.residual_full
        if not self.analytic:
            return self._fd(theta, fun), {"jacobian_source": "finite-difference", "reason": "requested"}
        F, T = self._design(theta)
        if T is None:
            self._fallback("mixed pKa / log beta naming")
            return self._fd(theta, fun), {"jacobian_source": "finite-difference",
                                          "reason": "mixed pKa / log beta naming"}
        X = self._X(F)
        dX = self._dX(F, T)
        p = dX.shape[0]
        m, nw = self.Y.shape
        if reduced:
            Cw = X * self._w[:, None]
            if not self._full_rank(Cw):
                self._fallback("rank-deficient design")
                return self._fd(theta, fun), {"jacobian_source": "finite-difference",
                                              "reason": "rank-deficient design"}
            _, _, J0, _ = ols_varpro_jacobian(Cw, dX * self._w[None, :, None], self._B, rcond=None)
            self.stats["analytic_jacobians"] += 1
            return J0, {"jacobian_source": "analytic", "path": "qr-reduced"}
        Jcube = np.full((m, nw, p), np.nan)
        if self.pure is not None:
            dmodel = dX @ self.pure                                         # p x m x nw
            Jcube[...] = -(np.moveaxis(dmodel, 0, 2) / self.weights[:, :, None])
        else:
            for cols, rows, w in self.groups:
                Cw = X[rows] * w[:, None]
                if not self._full_rank(Cw):
                    self._fallback("rank-deficient design")
                    return self._fd(theta, fun), {"jacobian_source": "finite-difference",
                                                  "reason": "rank-deficient design"}
                Yw = self.Y[np.ix_(rows, cols)] * w[:, None]
                _, _, J0, _ = ols_varpro_jacobian(Cw, dX[:, rows, :] * w[None, :, None], Yw, rcond=None)
                J0 = J0.reshape(rows.size, cols.size, p)
                # proportional multipliers within the group: residual_j = (w_j / w) R0_j
                scale = (1.0 / np.maximum(self.weights[rows[0], cols], 1e-300)) / w[0]
                Jcube[np.ix_(rows, cols)] = J0 * scale[None, :, None]
        finite = np.isfinite(self._residual_matrix(theta))
        self.stats["analytic_jacobians"] += 1
        return Jcube[finite], {"jacobian_source": "analytic", "path": "grouped" if self.pure is None else "known"}

    def _residual_matrix(self, theta):
        F, _ = self._design(theta)
        _, _, residual = _linear_observable_prediction(
            F, self.Y, baseline=self.baseline, sigma=self.opts.get("sigma"), pure_values=self.pure,
            column_groups=self.groups)
        return residual

    @staticmethod
    def _full_rank(Cw):
        """Full column rank under the production criterion (lstsq rcond = 1e-12)."""
        s = np.linalg.svd(Cw, compute_uv=False)
        return bool(s.size == Cw.shape[1] and s[0] > 0 and s[-1] > 1e-12 * s[0])

    # ----------------------------------------------------------- row reduction
    def _setup_row_reduction(self):
        m, nw = self.Y.shape
        why = None
        if self.pure is not None:
            why = "known pure signals (no projection)"
        elif len(self.groups) != 1 or self.groups[0][0].size != nw or self.groups[0][1].size != m:
            why = "channels with different valid rows or weight profiles"
        elif nw <= m:
            why = "no more channels than points"
        if why is not None:
            self.row_reduction = {"active": False, "reason": why}
            return
        _, rows, w = self.groups[0]
        scale = (1.0 / np.maximum(self.weights[0, :], 1e-300)) / w[0]     # per-channel factor (1 if common)
        Yw = self.Y * w[:, None] * scale[None, :]
        self._w = w
        self._B = np.ascontiguousarray(np.linalg.qr(Yw.T, mode="r").T)
        self.row_reduction = {"active": True, "rows_original": int(m * nw), "rows_reduced": int(m * m),
                              "factor": float(nw / m)}


def _covariance_and_correlation(
    opt_result: Any,
    residuals: np.ndarray,
    n_params: int,
    n_linear: int = 0,
    fixed_mask: Sequence[bool] | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Linearized covariance (fixed: exactly 0; NaN when dof <= 0 or not identifiable)."""
    jac = getattr(opt_result, "jac", None)
    if jac is None or n_params <= 0:
        return None, None
    J = np.asarray(jac, dtype=float)
    if J.ndim != 2 or J.shape[1] != n_params:
        return None, None
    from hmfit_core.utils.errors import linearized_covariance

    fixed = np.zeros(n_params, dtype=bool)
    if fixed_mask is not None and len(fixed_mask) == n_params:
        fixed = np.asarray(fixed_mask, dtype=bool)
    free = np.where(~fixed)[0]
    lin = linearized_covariance(J[:, free], float(np.sum(residuals**2)), int(residuals.size), int(n_linear))
    cov = np.zeros((n_params, n_params), dtype=float)
    cov[np.ix_(free, free)] = lin["cov"]
    diag = np.diag(cov)
    corr = np.full_like(cov, np.nan, dtype=float)
    good = np.isfinite(diag) & (diag > 0.0)
    if np.any(good):
        denom = np.sqrt(np.outer(np.where(good, diag, np.nan), np.where(good, diag, np.nan)))
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = cov / denom
        corr[~np.isfinite(corr)] = np.nan
    return cov, corr


def _information_criteria(chi_square: float, n_obs: int, n_params: int) -> tuple[float | None, float | None]:
    if n_obs <= 0:
        return None, None
    rss_per_obs = max(float(chi_square) / float(n_obs), 1e-300)
    aic = float(n_obs) * float(np.log(rss_per_obs)) + 2.0 * float(n_params)
    bic = float(n_obs) * float(np.log(rss_per_obs)) + float(n_params) * float(np.log(n_obs))
    return aic, bic


def _build_fit_result(
    opt_result: Any,
    system: AcidBaseSystem,
    residuals: np.ndarray,
    parameter_names: Sequence[str],
    *,
    bounds: Any = None,
    fixed_mask: Sequence[bool] | None = None,
    parameter_space: str = "pka",
    n_linear: int = 0,
    component_index: int = 0,
) -> AcidBaseFitResult:
    pka = system_pka_values(system, component_index=component_index)
    log_beta = system_log_beta_values(system, component_index=component_index)
    residuals = np.asarray(residuals, dtype=float).reshape(-1)
    n_params = len(parameter_names)
    fixed_list = [
        bool(v)
        for v in (fixed_mask if fixed_mask is not None and len(fixed_mask) == n_params else [False] * n_params)
    ]
    n_free = n_params - sum(fixed_list)
    chi = float(np.sum(residuals**2))
    dof = int(residuals.size) - int(n_free) - int(n_linear)
    red = (chi / float(dof)) if dof > 0 else None
    aic, bic = _information_criteria(chi, int(residuals.size), int(n_free) + int(n_linear))
    cov, corr = _covariance_and_correlation(
        opt_result, residuals, n_params, n_linear=n_linear, fixed_mask=fixed_list
    )
    values = np.asarray(getattr(opt_result, "x", []), dtype=float).reshape(-1)
    if values.size != n_params:
        values = np.asarray(pka[:n_params], dtype=float)
    stderr = None
    if cov is not None and cov.shape[0] == n_params:
        _d = np.diag(cov)
        stderr = np.where(np.isfinite(_d), np.sqrt(np.clip(_d, 0.0, np.inf)), np.nan)
    table = pd.DataFrame(
        {
            "parameter": list(parameter_names),
            "value": values.tolist(),
            "stderr": (
                stderr.tolist()
                if stderr is not None
                else [np.nan for _ in range(n_params)]
            ),
            "fixed": list(fixed_list),
        }
    )
    return AcidBaseFitResult(
        success=bool(getattr(opt_result, "success", False)),
        message=str(getattr(opt_result, "message", "")),
        fitted_pka=[float(v) for v in pka],
        fitted_log_beta=[float(v) for v in log_beta],
        parameter_table=table,
        covariance_matrix=cov,
        correlation_matrix=corr,
        residuals=residuals,
        chi_square=chi,
        reduced_chi_square=red,
        aic=aic,
        bic=bic,
        parameter_names=[str(name) for name in parameter_names],
        theta_hat=np.asarray(getattr(opt_result, "x", values), dtype=float).reshape(-1),
        jacobian=(
            None
            if getattr(opt_result, "jac", None) is None
            else np.asarray(getattr(opt_result, "jac"), dtype=float)
        ),
        bounds=bounds,
        fixed_mask=list(fixed_list),
        parameter_space=str(parameter_space or "pka"),
    )


def _default_pka_start(
    system_template: AcidBaseSystem,
    initial_pka: Sequence[float] | None,
) -> np.ndarray:
    if initial_pka is None:
        return np.asarray(system_pka_values(system_template), dtype=float)
    arr = _as_1d_float(initial_pka, name="initial_pka")
    expected = len(system_pka_values(system_template))
    if arr.size != expected:
        raise ValueError(f"Expected {expected} initial pKa values, got {arr.size}.")
    return arr


def _least_squares_with_fixed(residual, x0, bounds, fixed_mask=None, jac=None, **kwargs):
    """
    least_squares over the free parameters only. Fixed parameters keep x0 exactly; the
    returned result has full-length ``x`` and a full Jacobian (zero columns for fixed).
    Bounds: (lo, hi) scalars or arrays; lo > hi or NaN raise ValueError.
    """
    x0 = np.asarray(x0, dtype=float).reshape(-1)
    n = x0.size
    lo, hi = bounds if bounds is not None else (-np.inf, np.inf)
    lo = np.broadcast_to(np.asarray(lo, dtype=float), (n,)).astype(float)
    hi = np.broadcast_to(np.asarray(hi, dtype=float), (n,)).astype(float)
    if np.any(np.isnan(lo)) or np.any(np.isnan(hi)):
        raise ValueError("pKa bounds contain NaN.")
    if np.any(lo > hi):
        raise ValueError("Invalid pKa bounds (lower > upper).")
    fixed = np.zeros(n, dtype=bool)
    if fixed_mask is not None and len(fixed_mask) > 0:
        fm = np.asarray(fixed_mask, dtype=bool).reshape(-1)
        if fm.size != n:
            raise ValueError(f"fixed_mask has {fm.size} entries for {n} parameters.")
        fixed = fm.copy()
    fixed |= np.isfinite(lo) & np.isfinite(hi) & (lo == hi) & ~fixed
    free = np.where(~fixed)[0]

    def full(xf):
        x = x0.copy()
        x[free] = xf
        return x

    if free.size == 0:
        from scipy.optimize import OptimizeResult

        fun = np.asarray(residual(x0), dtype=float)
        return OptimizeResult(x=x0.copy(), fun=fun, jac=np.zeros((fun.size, n)), success=True,
                              status=1, message="All parameters fixed.", nfev=1), fixed
    if jac is not None:
        kwargs = dict(kwargs, jac=lambda xf: np.asarray(jac(full(xf)), dtype=float)[:, free])
    opt = least_squares(lambda xf: residual(full(xf)), x0[free], bounds=(lo[free], hi[free]), **kwargs)
    jac_full = np.zeros((np.asarray(opt.fun).size, n), dtype=float)
    jac_full[:, free] = np.asarray(opt.jac, dtype=float)
    opt.x = full(np.asarray(opt.x, dtype=float))
    opt.jac = jac_full
    return opt, fixed


def _count_linear_coefficients(pred: Mapping[str, Any], opts: Mapping[str, Any], fixed_key: str) -> int:
    """
    Number of linear observation coefficients actually estimated: for every observed
    channel, the effective rank of the design matrix (species fractions [+ baseline])
    restricted to the rows observed in that channel. Imposed pure-species values -> 0.
    """
    if opts.get(fixed_key) is not None:
        return 0
    if pred.get("n_linear") is not None:          # several components: counted by their model
        return int(pred["n_linear"])
    F = np.asarray(pred.get("fractions"), dtype=float)
    if F.ndim != 2:
        return 0
    X = np.column_stack([F, np.ones(F.shape[0])]) if bool(opts.get("baseline", False)) else F
    R = np.asarray(pred.get("residuals"), dtype=float)
    if R.ndim == 1:
        R = R.reshape(-1, 1)
    total = 0
    x_finite = np.all(np.isfinite(X), axis=1)
    ranks: dict[bytes, int] = {}
    for j in range(R.shape[1]):
        rows = np.isfinite(R[:, j]) & x_finite
        if np.any(rows):
            key = rows.tobytes()                     # channels with the same rows: same rank
            if key not in ranks:
                ranks[key] = int(np.linalg.matrix_rank(X[rows, :]))
            total += ranks[key]
    return total


def _fit_imposed_ph(kind, dataset, system_template, initial_pka, fit_options):
    """Least-squares fit of pKa at imposed pH (UV-Vis or NMR observable). The optimizer uses
    the analytic Jacobian of :class:`AcidBaseLinearModel` (and the exact QR-reduced residual
    where it applies); ``fit_options['analytic_jacobian'] = False`` selects the historical
    finite-difference path. The returned residuals and Jacobian are those of the original
    data at the solution."""
    opts = dict(fit_options or {})
    if uses_component_model(system_template, dataset):
        return _fit_imposed_ph_multi(kind, dataset, system_template, initial_pka, opts)
    x0 = _default_pka_start(system_template, initial_pka)
    bounds = opts.get("bounds", (-5.0, 25.0))
    parameter_names = [f"pKa{i+1}" for i in range(x0.size)]
    analytic = bool(opts.get("analytic_jacobian", True))
    pure_key = "species_signals" if kind == "spectroscopy" else "species_shifts"
    predict = predict_spectroscopy_acid_base if kind == "spectroscopy" else predict_nmr_acid_base
    reference = spectroscopy_acid_base_residuals if kind == "spectroscopy" else nmr_acid_base_residuals
    model = None
    if analytic:
        model = AcidBaseLinearModel(dataset, system_template, opts, kind=kind,
                                    row_reduction=str(opts.get("row_reduction", "auto")))

        def residual(theta: np.ndarray) -> np.ndarray:
            return model.residual_full(theta)

        opt, fixed = _least_squares_with_fixed(
            model.residual, x0, bounds, opts.get("fixed_mask"), jac=model.jacobian,
            xtol=1e-10, ftol=1e-10, gtol=1e-10,
        )
        opt.fun = model.residual_full(opt.x)
        J = model.jacobian_full(opt.x)
        J[:, np.asarray(fixed, dtype=bool)] = 0.0
        opt.jac = J
    else:
        def residual(theta: np.ndarray) -> np.ndarray:
            return reference(theta, dataset, system_template, opts)

        opt, fixed = _least_squares_with_fixed(
            residual, x0, bounds, opts.get("fixed_mask"), xtol=1e-10, ftol=1e-10, gtol=1e-10
        )
    opts["fixed_mask"] = fixed.tolist()
    fitted_system = clone_system_with_pka(system_template, opt.x)
    n_linear = _count_linear_coefficients(predict(dataset, fitted_system, opts), opts, pure_key)
    result = _build_fit_result(
        opt,
        fitted_system,
        residual(opt.x),
        parameter_names,
        bounds=bounds,
        fixed_mask=opts.get("fixed_mask"),
        parameter_space="pka",
        n_linear=n_linear,
    )
    if model is not None:
        src = "analytic" if model.stats["fd_jacobians"] == 0 else (
            "finite-difference" if model.stats["analytic_jacobians"] == 0 else "mixed")
        result.jacobian_source = src
        result.optimizer_stats = dict(model.stats, row_reduction=model.row_reduction,
                                      nfev=int(getattr(opt, "nfev", 0) or 0), njev=int(getattr(opt, "njev", 0) or 0))
    else:
        result.optimizer_stats = {"nfev": int(getattr(opt, "nfev", 0) or 0)}
    return result


def _fit_imposed_ph_multi(kind, dataset, system_template, initial_pka, opts):
    """Known pH, several components: the pKa of the fitted component are the parameters,
    the other components keep the model constants (hmfit_core.acid_base_multicomponent)."""
    from hmfit_core.acid_base_multicomponent import MultiComponentKnownPHModel

    opts = dict(opts)
    opts["fitted_component"] = _fitted_component_option(opts)
    model = MultiComponentKnownPHModel(dataset, system_template, opts, kind=kind)
    ci = model.fitted
    opts["component_index"] = ci
    start = system_pka_values(system_template, component_index=ci)
    x0 = np.asarray(start if initial_pka is None else _as_1d_float(initial_pka, name="initial_pka"), dtype=float)
    if x0.size != len(start):
        raise ValueError(f"Expected {len(start)} initial pKa values for {system_template.components[ci].name!r}, "
                         f"got {x0.size}.")
    bounds = opts.get("bounds", (-5.0, 25.0))
    parameter_names = [f"pKa{i+1}" for i in range(x0.size)]
    opt, fixed = _least_squares_with_fixed(model.residual, x0, bounds, opts.get("fixed_mask"), jac=model.jacobian,
                                           xtol=1e-10, ftol=1e-10, gtol=1e-10)
    opt.fun = model.residual(opt.x)
    J = model.jacobian(opt.x)
    J[:, np.asarray(fixed, dtype=bool)] = 0.0
    opt.jac = J
    fitted_system = clone_system_with_pka(system_template, opt.x, component_index=ci)
    result = _build_fit_result(opt, fitted_system, model.residual(opt.x), parameter_names, bounds=bounds,
                               fixed_mask=fixed.tolist(), parameter_space="pka", n_linear=model.n_linear(opt.x),
                               component_index=ci)
    result.jacobian_source = "analytic" if model.stats["fd_jacobians"] == 0 else (
        "finite-difference" if model.stats["analytic_jacobians"] == 0 else "mixed")
    result.optimizer_stats = dict(model.stats, row_reduction=model.row_reduction,
                                  nfev=int(getattr(opt, "nfev", 0) or 0), njev=int(getattr(opt, "njev", 0) or 0))
    result.known_ph_layout = model.layout_record(opt.x)
    return result


def fit_spectroscopy_acid_base(
    dataset: SpectroscopicAcidBaseDataset,
    system_template: AcidBaseSystem,
    initial_pka: Sequence[float] | None = None,
    fit_options: Mapping[str, Any] | None = None,
) -> AcidBaseFitResult:
    return _fit_imposed_ph("spectroscopy", dataset, system_template, initial_pka, fit_options)


def fit_nmr_acid_base(
    dataset: NMRAcidBaseDataset,
    system_template: AcidBaseSystem,
    initial_pka: Sequence[float] | None = None,
    fit_options: Mapping[str, Any] | None = None,
) -> AcidBaseFitResult:
    return _fit_imposed_ph("nmr", dataset, system_template, initial_pka, fit_options)


def global_acid_base_residuals(
    params: np.ndarray,
    global_fit: GlobalAcidBaseFit,
) -> np.ndarray:
    shared_names = list(global_fit.shared_parameters or [])
    opts: dict[str, Any] = {}
    if shared_names:
        opts["parameter_names"] = shared_names
    system, _consumed = update_system_from_parameter_vector(
        params,
        global_fit.system_template,
        opts,
    )
    residual_blocks: list[np.ndarray] = []

    if global_fit.potentiometry_experiments:
        from hmfit_core.potentiometry import potentiometry_residuals

        pot_opts = dict((global_fit.local_parameters or {}).get("potentiometry") or {})
        for idx, experiment in enumerate(global_fit.potentiometry_experiments):
            local_opts = dict(pot_opts)
            local_opts.update((global_fit.local_parameters or {}).get(f"potentiometry_{idx}") or {})
            residual_blocks.append(
                potentiometry_residuals(np.asarray([], dtype=float), experiment, system, local_opts)
            )

    spec_opts = dict((global_fit.local_parameters or {}).get("spectroscopy") or {})
    for idx, dataset in enumerate(global_fit.spectroscopy_datasets or []):
        local_opts = dict(spec_opts)
        local_opts.update((global_fit.local_parameters or {}).get(f"spectroscopy_{idx}") or {})
        residual_blocks.append(
            spectroscopy_acid_base_residuals(np.asarray([], dtype=float), dataset, system, local_opts)
        )

    nmr_opts = dict((global_fit.local_parameters or {}).get("nmr") or {})
    for idx, dataset in enumerate(global_fit.nmr_datasets or []):
        local_opts = dict(nmr_opts)
        local_opts.update((global_fit.local_parameters or {}).get(f"nmr_{idx}") or {})
        residual_blocks.append(
            nmr_acid_base_residuals(np.asarray([], dtype=float), dataset, system, local_opts)
        )

    if not residual_blocks:
        return np.asarray([], dtype=float)
    return np.concatenate([np.asarray(block, dtype=float).reshape(-1) for block in residual_blocks])


def fit_global_acid_base(
    global_fit: GlobalAcidBaseFit,
    initial_pka: Sequence[float] | None = None,
    fit_options: Mapping[str, Any] | None = None,
) -> AcidBaseFitResult:
    opts = dict(fit_options or {})
    x0 = _default_pka_start(global_fit.system_template, initial_pka)
    parameter_names = list(global_fit.shared_parameters or [f"pKa{i+1}" for i in range(x0.size)])
    bounds = opts.get("bounds", (-5.0, 25.0))

    def residual(theta: np.ndarray) -> np.ndarray:
        return global_acid_base_residuals(theta, global_fit)

    opt = least_squares(residual, x0, bounds=bounds, xtol=1e-10, ftol=1e-10, gtol=1e-10)
    fitted_system = clone_system_with_pka(global_fit.system_template, opt.x)
    return _build_fit_result(opt, fitted_system, residual(opt.x), parameter_names)


__all__ = [
    "AcidBaseSpecies",
    "AcidBaseComponent",
    "AcidBaseSystem",
    "SpeciesDistributionResult",
    "SpectroscopicAcidBaseDataset",
    "NMRAcidBaseDataset",
    "GlobalAcidBaseFit",
    "AcidBaseFitResult",
    "AcidBaseLinearModel",
    "pka_to_log_beta",
    "log_beta_to_pka",
    "distribution_fractions_from_pH",
    "component_log_beta",
    "component_charges",
    "component_species_names",
    "system_pka_values",
    "pka_equilibria",
    "inverted_pka_pairs",
    "inverted_pka_warning",
    "system_log_beta_values",
    "clone_system",
    "clone_system_with_log_beta",
    "clone_system_with_pka",
    "make_simple_acid_base_system",
    "build_solver_inputs_for_component",
    "simulate_species_vs_pH",
    "update_system_from_parameter_vector",
    "predict_spectroscopy_acid_base",
    "spectroscopy_acid_base_residuals",
    "fit_spectroscopy_acid_base",
    "predict_nmr_acid_base",
    "nmr_acid_base_residuals",
    "fit_nmr_acid_base",
    "global_acid_base_residuals",
    "fit_global_acid_base",
]
