"""P0 speciation counterexamples of the final scientific consolidation.

Reference: the 1:1 quadratic in a cancellation-free form, evaluated with the
standard-library decimal module at 50 digits (validation/p0_speciation_cases.py).
Each case is solved in M, mM and uM with log10 K' = log10 K - p (1:1 formation
constant, every concentration multiplied by 10^p).
"""
import numpy as np
import pytest

from hmfit_core.solvers import LevenbergMarquardt, NewtonRaphson
from hmfit_core.solvers.speciation_core import SpeciationError, balance_report, solve_point
from hmfit_core.utils.errors import sensitivities_wrt_logK
from validation.p0_speciation_cases import CASES, analytic_11

MODEL = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
SOLVERS = [NewtonRaphson, LevenbergMarquardt]


@pytest.mark.parametrize("solver_cls", SOLVERS)
@pytest.mark.parametrize("power", [0, 3, 6])
@pytest.mark.parametrize("case", sorted(CASES))
def test_p0_case_matches_exact_solution_per_component(case, power, solver_cls):
    H, G, log_k = CASES[case]
    s = 10.0 ** power
    totals = np.array([[H * s, G * s]])
    _, full = solver_cls(totals, MODEL, [], "Free").concentraciones(np.array([log_k - power]))
    c = np.asarray(full, float)[0]
    ref = [float(v) for v in analytic_11(H * s, G * s, log_k - power)]
    for j in range(3):
        if ref[j] == 0.0:
            assert c[j] == 0.0  # exact zero, not a floor
        else:
            assert abs(c[j] - ref[j]) <= 1e-8 * ref[j], (j, c[j], ref[j])
    report = balance_report(MODEL, totals, full, rtol=1e-10)
    assert report["valid"], report


def test_zero_guest_with_strong_binding_gives_exact_zeros():
    totals = np.array([[1e-3, 0.0], [1e-3, 1e-3]])
    for solver_cls in SOLVERS:
        _, full = solver_cls(totals, MODEL, [], "Free").concentraciones(np.array([8.0]))
        full = np.asarray(full, float)
        assert full[0, 1] == 0.0 and full[0, 2] == 0.0  # exact zeros
        assert abs(full[0, 0] - 1e-3) <= 1e-14 * 1e-3  # exp(ln T) round trip


def test_non_cooperative_series_with_zero_guest():
    m12 = np.array([[1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 2.0]])
    totals = np.column_stack([np.full(4, 1e-3), [0.0, 1e-3, 2e-3, 4e-3]])
    _, full = NewtonRaphson(totals, m12, [], "Non-cooperative").concentraciones(np.array([9.0]))
    full = np.asarray(full, float)
    assert np.all(full[0, 1:] == 0.0) and abs(full[0, 0] - 1e-3) <= 1e-14 * 1e-3
    assert balance_report(m12, totals, full)["valid"]


def test_signed_proton_row_is_not_reduced():
    # Components H+ ; species H+, OH- (nu = -1, log beta = -14). A zero net proton
    # total does not mean absence: pure water has [H+] = [OH-] = 1e-7.
    m = np.array([[1.0, -1.0]])
    free, species, info = solve_point(m, np.array([1.0, 1e-14]), np.array([0.0]))
    assert info["reduced_components"] == []
    np.testing.assert_allclose(species, [1e-7, 1e-7], rtol=1e-9)


def test_negative_total_on_positive_row_is_infeasible():
    with pytest.raises(SpeciationError):
        solve_point(MODEL, np.array([1.0, 1.0, 1e3]), np.array([1e-3, -1e-6]))


def test_tiny_positive_total_is_not_treated_as_zero():
    free, species, info = solve_point(MODEL, np.array([1.0, 1.0, 1e8]), np.array([1e-3, 1e-300]))
    assert info["reduced_components"] == []
    assert species[1] > 0.0 and species[2] > 0.0
    assert abs(species[1] + species[2] - 1e-300) <= 1e-10 * 1e-300


def test_initial_guess_is_tested_like_any_iterate(monkeypatch):
    # Case A: the raw start (free = totals) has a 100 % guest-balance error and
    # must not be accepted; disable the balancing passes to test the raw start.
    from hmfit_core.solvers import speciation_core
    monkeypatch.setattr(speciation_core, "BALANCING_PASSES", 0)
    free, species, info = solve_point(MODEL, np.array([1.0, 1.0, 10.0]), np.array([0.1, 5e-12]))
    assert info["iterations"] > 0
    assert abs(species[1] + species[2] - 5e-12) <= 1e-10 * 5e-12


def test_sensitivity_at_exact_zero_is_reduced_and_matches_finite_differences():
    m12 = np.array([[1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 2.0]])
    k = np.array([4.0, 7.0])

    def species(kk, totals):
        _, f = NewtonRaphson(np.array([totals]), m12, [], "Free").concentraciones(kk)
        return np.asarray(f, float)[0]

    for totals in ([1e-3, 0.0], [1e-3, 5e-4]):
        c = species(k, totals)
        d = sensitivities_wrt_logK(c, m12, param_idx=[2, 3])
        assert np.all(np.isfinite(d))
        h = 1e-6
        fd = np.column_stack([(species(k + h * e, totals) - species(k - h * e, totals)) / (2 * h)
                              for e in np.eye(2)])
        np.testing.assert_allclose(d, fd, rtol=1e-5, atol=1e-12 * max(totals))
        if totals[1] == 0.0:
            assert np.all(d[1:, :] == 0.0)


# --- globalization and species accuracy (counterexamples from the P1.5 campaign) ---
from validation.speciation_campaign import model_matrix, reference  # noqa: E402

THREE = model_matrix("three")
M22 = model_matrix("2:2")


def _check_against_reference(M, logK, T, rtol=1e-8):
    free, species, info = solve_point(M, 10.0 ** np.asarray(logK), np.asarray(T, float))
    ref = reference(M, 10.0 ** np.asarray(logK), np.asarray(T, float))
    assert ref is not None
    for x, r in zip(species, ref):
        if r == 0:
            assert x == 0.0
        else:
            assert abs(x - float(r)) <= rtol * float(r), (x, float(r))
    return info


@pytest.mark.parametrize("T", [
    [2.4945673099703324e-03, 1.7992685042187803e-04, 5.057999721469512e-03],
    [4.9672767281667994e+01, 4.404175059151712e+02, 6.384841051342459e+02],
])
def test_extreme_coupled_system_converges_to_the_reference(T):
    # log beta up to 48.5 (stepwise constants accumulated): free concentrations
    # end near 1e-50; the capped Newton step needed > 200 iterations before.
    info = _check_against_reference(THREE, [0, 0, 0, 10.28, 21.96, 34.97, 48.54], T)
    assert info["iterations"] < 200


def test_species_error_is_bounded_not_only_the_balances():
    # balances held to 1e-10 while a minor species was off by 3e-8 before the
    # first-order species check at convergence
    _check_against_reference(M22, [0, 0, 14.09, 27.57, 27.28, 39.75],
                             [1.0e-2, 3.0e-3], rtol=1e-9)


def test_overshooting_hint_is_not_used(monkeypatch):
    # a previous-point solution with a 100 % balance error used to be preferred
    # to the default start and stalled the iteration
    m = model_matrix("protonation")
    logk = np.array([0, 0, 0, 10.7, 15.66, -14.0, 10.22])
    T = np.array([7.42110002e-03, -1.46096603e-03, 1.15501025e-07])
    bad_hint = np.array([1.57981290e-18, 9.99987950e-08, 6.12907096e-05])
    free, species, info = solve_point(m, 10.0 ** logk, T, free_hint=bad_hint)
    assert info["iterations"] < 60
    assert balance_report(m, T[None], species[None])["valid"]


@pytest.mark.parametrize("row", [0, 1])
def test_single_row_solve_is_exact_for_positive_and_signed_rows(row):
    from hmfit_core.solvers.speciation_core import _solve_row
    m = model_matrix("protonation")  # row 1 (protons) has a -1 (hydroxide)
    logK = np.log(10.0) * np.array([0, 0, 0, 9.0, 14.0, -14.0, 6.0])
    T = np.array([1e-3, -2e-4, 5e-4])
    u = np.log(np.array([1e-4, 1e-9, 1e-5]))
    nz = np.flatnonzero(m[row] != 0)
    u[row] = _solve_row(row, u, m, logK, T, nz)
    c = np.exp(logK + m.T @ u)
    g = m[row] @ c
    assert abs(g - T[row]) <= 1e-12 * np.abs(m[row]) @ c


def test_coordinate_sweeps_alone_converge(monkeypatch):
    # with both line searches disabled every iteration is a coordinate sweep:
    # exact 1-D minimizations of the convex potential, globally convergent
    from hmfit_core.solvers import speciation_core
    monkeypatch.setattr(speciation_core, "POTENTIAL_BACKTRACK", 0)
    monkeypatch.setattr(speciation_core, "BALANCING_PASSES", 0)
    m = model_matrix("1:2")
    free, species, info = solve_point(m, 10.0 ** np.array([0, 0, 4.0, 7.0]), np.array([1e-3, 2e-3]),
                                      max_backtrack=0, max_iter=5000)
    assert info["coordinate_sweeps"] == info["iterations"] > 0
    ref = reference(m, 10.0 ** np.array([0, 0, 4.0, 7.0]), np.array([1e-3, 2e-3]))
    np.testing.assert_allclose(species, [float(x) for x in ref], rtol=1e-8)
