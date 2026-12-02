"""Overhead-reduced Newton-Raphson path: bitwise identity with the reference solver.

Identity is required on the tested inputs (validation/stage_nr_fast_equivalence.py runs
the larger set); it is evidence, not a proof for every input.  Paths the fast solver does
not handle (Gauss-Newton fallback, singular Jacobian, non-convergence, non-finite values)
must reproduce the reference exactly because the reference re-solves those points.
"""
import numpy as np
import pytest

from hmfit_core.solvers import NewtonRaphson
from hmfit_core.solvers import nr_conc
from validation import stage_nr_fast_equivalence as eq


def test_fast_path_is_default():
    assert NewtonRaphson.fast_path is True


def test_bitwise_identity_on_reduced_case_set():
    rows = [eq.compare_case(*c) for c in eq.cases(8, np.random.default_rng(7))]
    assert sum(r["mismatch"] for r in rows) == 0, [r["case"] for r in rows if r["mismatch"]]
    assert sum(r["fallback_points"] for r in rows) > 0  # Gauss-Newton / non-convergence paths exercised
    assert sum(r["fast_points"] for r in rows) > 0
    assert any(r["exceptions"] for r in rows)


def test_singular_jacobian_falls_back_to_reference(monkeypatch):
    totals = np.column_stack([np.full(6, 1e-3), np.linspace(0, 3e-3, 6)])
    model = np.asarray(eq.M12, float).T
    ref = NewtonRaphson(totals, model, nas=[1]); ref.fast_path = False
    want = ref.concentraciones(np.array([3.5, 6.5]))

    class Failing:
        @staticmethod
        def solve1(*a, **k):
            raise np.linalg.LinAlgError("Singular matrix")

    monkeypatch.setattr(nr_conc, "_np_umath_linalg", Failing)
    fast = NewtonRaphson(totals, model, nas=[1]); fast.solve_log = []
    got = fast.concentraciones(np.array([3.5, 6.5]))
    # points already converged at the start never call the linear solver
    assert all(x["path"] == "reference" for x in fast.solve_log if x["iterations"] > 0)
    assert any(x["path"] == "reference" for x in fast.solve_log)
    for a, b in zip(want, got):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("k", [np.inf, np.nan, 400.0])
def test_non_finite_constants_raise_like_reference(k):
    totals = np.column_stack([np.full(4, 1e-3), np.linspace(0, 2e-3, 4)])
    for fast in (False, True):
        s = NewtonRaphson(totals, np.asarray(eq.M11, float).T, nas=[1]); s.fast_path = fast
        with pytest.raises(ValueError, match="Non-convergent model"):
            s.concentraciones(np.array([k]))
