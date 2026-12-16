"""Overhead-reduced Newton-Raphson path: binary identity with the reference solver.

Identity means the same dtype, shape and bytes of every returned array (and the same
IEEE-754 bits for scalars), not numerical closeness.  It is required on the tested inputs
(validation/stage_nr_fast_equivalence.py runs the larger set); it is evidence, not a
proof for every input.  A singular or non-finite linear system in the fast
kernel makes the reference re-solve the point from the start, so it reproduces the
reference exactly.
"""
import numpy as np
import pytest

from hmfit_core.solvers import NewtonRaphson
from hmfit_core.solvers import nr_conc
from validation import stage_nr_fast_equivalence as eq

TOT = np.column_stack([np.full(6, 1e-3), np.linspace(0, 3e-3, 6)])
M12 = np.asarray(eq.M12, float).T


def _bits(a, b):
    return all(eq.same_bits(x, y) for x, y in zip(a, b))


def test_fast_path_enabled_when_numpy_is_compatible():
    assert nr_conc._FAST_SOLVE1 is not None
    assert NewtonRaphson.fast_path is True


def test_bitwise_identity_on_reduced_case_set():
    rows = [eq.compare_case(*c) for c in eq.cases(8, np.random.default_rng(7))]
    assert sum(r["mismatch"] for r in rows) == 0, [r["case"] for r in rows if r["mismatch"]]
    assert sum(r["fast_points"] for r in rows) > 0
    # Before the final consolidation the first point of every series (guest total
    # exactly 0) raised "Non-convergent model" for strong binding or was floored at
    # 1e-14; it is now an exact zero of the reduced system and must not raise.
    # The only exceptions left are the deliberately overflowing constants of the case set.
    reasons = {key for r in rows for key in r["exceptions"]}
    assert reasons <= {"SpeciationError: Non-convergent model: non-finite or non-positive formation constant"}, reasons
    assert sum(r["max_rel_balance_residual"] <= 1e-10 for r in rows) == len(rows)


def test_same_bits_is_binary_not_numerical():
    assert not eq.same_bits(np.array([0.0]), np.array([-0.0]))
    assert not eq.same_bits(0.0, -0.0)
    assert not eq.same_bits(np.array([1.0]), np.array([1.0], dtype=np.float32))
    assert eq.same_bits(np.array([np.nan]), np.array([np.nan]))


class _Umath:
    def __init__(self, solve1):
        self.solve1 = solve1


def _good_solve1(a, b, signature):
    return np.linalg.solve(a, b)


@pytest.mark.parametrize("umath,raiser", [
    (None, nr_conc._np_raise_singular),                                   # private module absent
    (object(), nr_conc._np_raise_singular),                               # no solve1
    (nr_conc._np_umath_linalg, None),                                     # no singular handler
    (_Umath(lambda a, b: np.linalg.solve(a, b)), nr_conc._np_raise_singular),  # no 'signature' keyword
    (_Umath(lambda a, b, signature: np.zeros_like(b)), nr_conc._np_raise_singular),  # wrong values
    (_Umath(lambda a, b, signature: np.linalg.lstsq(a, b, rcond=None)[0]), nr_conc._np_raise_singular),  # no error when singular
])
def test_probe_rejects_absent_or_incompatible_interfaces(umath, raiser):
    assert nr_conc._probe_fast_linalg(umath, raiser) is None


def test_probe_accepts_the_real_interfaces():
    assert nr_conc._probe_fast_linalg(nr_conc._np_umath_linalg, nr_conc._np_raise_singular) is not None


def test_unavailable_interfaces_use_reference_solver(monkeypatch):
    k = np.array([3.5, 6.5])
    ref = NewtonRaphson(TOT, M12, nas=[1]); ref.fast_path = False
    want = ref.concentraciones(k)
    monkeypatch.setattr(nr_conc, "_FAST_SOLVE1", None)
    s = NewtonRaphson(TOT, M12, nas=[1]); s.fast_path = True; s.solve_log = []
    got = s.concentraciones(k)
    assert _bits(want, got) and {x["path"] for x in s.solve_log} == {"reference"}


def test_singular_jacobian_falls_back_to_reference(monkeypatch):
    ref = NewtonRaphson(TOT, M12, nas=[1]); ref.fast_path = False
    want = ref.concentraciones(np.array([3.5, 6.5]))

    def failing(*a, **k):
        raise np.linalg.LinAlgError("Singular matrix")

    monkeypatch.setattr(nr_conc, "_FAST_SOLVE1", failing)
    fast = NewtonRaphson(TOT, M12, nas=[1]); fast.solve_log = []
    got = fast.concentraciones(np.array([3.5, 6.5]))
    # points already converged at the start never call the linear solver
    assert all(x["path"] == "reference" for x in fast.solve_log if x["iterations"] > 0)
    assert any(x["path"] == "reference" for x in fast.solve_log)
    assert _bits(want, got)


@pytest.mark.parametrize("k", [np.inf, np.nan, 400.0])
def test_non_finite_constants_raise_like_reference(k):
    totals = np.column_stack([np.full(4, 1e-3), np.linspace(0, 2e-3, 4)])
    for fast in (False, True):
        s = NewtonRaphson(totals, np.asarray(eq.M11, float).T, nas=[1]); s.fast_path = fast
        with pytest.raises(ValueError, match="Non-convergent model"):
            s.concentraciones(np.array([k]))
