"""Exact-key equilibrium solution cache (active only inside equilibrium_solution_cache())."""
import contextlib

import numpy as np
import pytest

from hmfit_core.solvers import NewtonRaphson
from hmfit_core.solvers import nr_conc
from hmfit_core.solvers.nr_conc import equilibrium_solution_cache

M12 = np.asarray([[1, 0], [0, 1], [1, 1], [1, 2]], float).T
TOT = np.column_stack([np.full(8, 1e-3), np.linspace(0, 4e-3, 8)])


def _solver(totals=TOT, model=M12, **kw):
    return NewtonRaphson(totals.copy(), model, nas=[1], **kw)


def test_inactive_outside_context_and_identity_inside():
    ks = [np.array([3.5, 6.5]), np.array([3.0, 6.0]), np.array([3.5, 6.5])]
    ref = [_solver().concentraciones(k) for k in ks]
    assert nr_conc._ACTIVE_CACHE is None
    with equilibrium_solution_cache() as cache:
        s = _solver()
        got = [s.concentraciones(k) for k in ks] + [_solver().concentraciones(ks[0])]  # new instance hits too
    assert nr_conc._ACTIVE_CACHE is None
    assert (cache.hits, cache.misses) == (2, 2)
    for (a, b), (c, d) in zip(ref + [ref[0]], got):
        assert np.array_equal(a, c) and np.array_equal(b, d)


def test_returned_arrays_can_be_mutated_without_affecting_cache():
    k = np.array([3.5, 6.5])
    want = _solver().concentraciones(k)
    with equilibrium_solution_cache():
        s = _solver()
        C, full = s.concentraciones(k)
        C[:] = -1; full[:] = -1
        C2, full2 = s.concentraciones(k)
        C2[:] = -2
        C3, full3 = s.concentraciones(k)
    assert np.array_equal(C3, want[0]) and np.array_equal(full3, want[1])


def test_key_covers_problem_definition():
    k = np.array([3.5, 6.5])
    with equilibrium_solution_cache() as cache:
        s = _solver(); s.concentraciones(k)
        other = TOT.copy(); other[2, 1] *= 1.0000000000000002  # one ulp
        variants = [_solver(totals=other), _solver(tol=1e-11), _solver(max_iter=150),
                    _solver(max_step=1.0), _solver(max_backtrack=4),
                    _solver(model_sett="Step by step")]  # different numeric K for the same input
        for v in variants:
            v.concentraciones(k)
        s.ctot[3, 1] = 2.5e-3  # in-place change of the totals
        got = s.concentraciones(k)
    assert cache.hits == 0 and cache.misses == 2 + len(variants)
    fresh = NewtonRaphson(s.ctot.copy(), M12, nas=[1]).concentraciones(k)
    assert np.array_equal(got[1], fresh[1])


def test_exceptions_are_not_cached():
    with equilibrium_solution_cache() as cache:
        for _ in range(2):
            with pytest.raises(ValueError, match="Non-convergent"):
                _solver().concentraciones(np.array([np.inf, 6.0]))
    assert len(cache) == 0


def test_byte_bound_evicts_least_recent():
    with equilibrium_solution_cache(max_bytes=2000) as cache:
        s = _solver()
        for x in np.linspace(3, 4, 30):
            s.concentraciones(np.array([x, 6.5]))
        assert cache.bytes <= 2000 and 0 < len(cache) < 30


def test_hit_updates_graph_last_solution_like_a_solve():
    class Graph:
        revision = 0
        def __init__(self): self.last = None
        def compile(self): return M12, [1]
        def set_last_solution(self, c): self.last = c

    g = Graph()
    s = NewtonRaphson(TOT, None, graph=g)
    with equilibrium_solution_cache():
        _, full1 = s.concentraciones(np.array([3.5, 6.5]))
        assert g.last is not None
        g.last = None
        _, full2 = s.concentraciones(np.array([3.5, 6.5]))
    assert g.last is full2 or np.shares_memory(g.last, full2)  # same aliasing as a real solve
    assert np.array_equal(full1, full2)


def test_full_refit_bootstrap_identical_with_and_without_cache(monkeypatch):
    from hmfit_core.utils import errors
    from validation import irls_refit_campaign as camp

    cell = dict(next(c for c in camp.grid() if c["id"] == "p11-hetero"), B=6)
    with_cache = camp.run_replicate(cell, 900_003)
    monkeypatch.setattr(nr_conc, "equilibrium_solution_cache", lambda *a, **k: contextlib.nullcontext())
    without = camp.run_replicate(cell, 900_003)
    for key in ("fr_el", "fr_row"):
        a, b = with_cache["methods"][key], without["methods"][key]
        assert a["samples"] == b["samples"] and a["n_fail"] == b["n_fail"] and a["lo"] == b["lo"]
