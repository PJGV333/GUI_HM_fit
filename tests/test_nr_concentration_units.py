"""The equilibrium solvers must not depend on the concentration unit.

Expressing totals in 10^-p M multiplies every concentration by 10^p and, for a
1:1 complex, shifts log10 K by -p. The speciation in molar units must be the
same. Before the fix, NewtonRaphson capped each step at 2.0 *concentration
units* and failed ("Non-convergent model") for uM data at the true constant.
"""
import numpy as np
import pytest

from hmfit_core.solvers import NewtonRaphson
from hmfit_core.solvers.lm_conc import LevenbergMarquardt

MODEL = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
CTOT_M = np.column_stack([np.full(10, 1.0e-3), np.linspace(0.0, 2.0e-3, 10)])


def _molar(solver_cls, power, log_k_molar=3.0, ctot_m=CTOT_M):
    scale = 10.0 ** power
    solver = solver_cls(ctot_m * scale, MODEL, nas=[], model_sett="Free")
    c, _ = solver.concentraciones(np.array([log_k_molar - power]))
    return np.asarray(c, dtype=float) / scale


@pytest.mark.parametrize("solver_cls", [NewtonRaphson, LevenbergMarquardt])
@pytest.mark.parametrize("power", [3, 6])
def test_speciation_is_invariant_to_concentration_unit(solver_cls, power):
    reference = _molar(solver_cls, 0)
    scaled = _molar(solver_cls, power)
    # atol: totals are matched to ~1e-10 M; a free concentration that is exactly
    # zero is floored at 1e-14 (NR) or 1e-18 (LM) in the user's unit, which is
    # a different molar number in each unit and carries no information.
    np.testing.assert_allclose(scaled, reference, rtol=1e-8, atol=1e-8 * CTOT_M.max())
    complex_ = scaled[1:, 2]  # first point has no guest
    k = complex_ / (scaled[1:, 0] * scaled[1:, 1])
    np.testing.assert_allclose(np.log10(k), 3.0, atol=1e-8)


def test_nr_large_totals_converge_with_strong_binding():
    # mM totals up to 100 with log K = 6 (molar): steps far above 2 units are needed.
    # The guest starts above zero: a zero total with K*[H] > ~1e4 is a separate,
    # pre-existing limitation of the 1e-14 floor (docs/PRE_THERMODYNAMICS_AUDIT.md).
    ctot = np.column_stack([np.full(8, 0.05), np.linspace(0.01, 0.1, 8)])
    np.testing.assert_allclose(_molar(NewtonRaphson, 3, 6.0, ctot), _molar(NewtonRaphson, 0, 6.0, ctot),
                               rtol=1e-8, atol=1e-8 * ctot.max())


def test_trace_component_is_not_hidden_by_a_major_one():
    # Case A of the final consolidation: before, the absolute tolerance (M) or a
    # tolerance scaled by the largest total (mM, uM; e785824) accepted the initial
    # guess with a 100 % error in the guest balance.
    for solver_cls in (NewtonRaphson, LevenbergMarquardt):
        for power in (0, 3, 6):
            s = 10.0 ** power
            solver = solver_cls(np.array([[0.1 * s, 5e-12 * s]]), MODEL, nas=[], model_sett="Free")
            _, c = solver.concentraciones(np.array([1.0 - power]))
            c = np.asarray(c, float)[0] / s
            assert abs(c[1] + c[2] - 5e-12) <= 1e-10 * 5e-12
            np.testing.assert_allclose(c[2], 5e-12 * 10 * 0.1 / (1 + 10 * 0.1), rtol=1e-8)
