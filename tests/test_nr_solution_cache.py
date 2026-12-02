"""Exact-key equilibrium solution cache: active only inside equilibrium_solution_cache(),
only in the thread that opened it.  Identity checks compare bytes, not values."""
import contextlib
import threading

import numpy as np
import pytest

from hmfit_core.solvers import NewtonRaphson
from hmfit_core.solvers import nr_conc
from hmfit_core.solvers.nr_conc import equilibrium_solution_cache
from validation.stage_nr_fast_equivalence import same_bits

M12 = np.asarray([[1, 0], [0, 1], [1, 1], [1, 2]], float).T
TOT = np.column_stack([np.full(8, 1e-3), np.linspace(0, 4e-3, 8)])
K = np.array([3.5, 6.5])


def _solver(totals=TOT, model=M12, nas=(1,), **kw):
    return NewtonRaphson(totals.copy(), model, nas=list(nas), **kw)


def _reference(k=K, **kw):
    s = _solver(**kw); s.fast_path = False
    return s.concentraciones(k)


def _bits(a, b):
    return all(same_bits(x, y) for x, y in zip(a, b))


def test_inactive_outside_context_and_identity_inside():
    ks = [K, np.array([3.0, 6.0]), K]
    ref = [_reference(k) for k in ks]
    assert nr_conc._active_cache() is None
    with equilibrium_solution_cache() as cache:
        s = _solver()
        got = [s.concentraciones(k) for k in ks] + [_solver().concentraciones(ks[0])]  # new instance hits too
    assert nr_conc._active_cache() is None
    assert (cache.hits, cache.misses) == (2, 2)
    for a, b in zip(ref + [ref[0]], got):
        assert _bits(a, b)


def test_nested_contexts_share_and_restore():
    with equilibrium_solution_cache() as outer:
        with equilibrium_solution_cache() as inner:
            assert inner is outer and nr_conc._active_cache() is outer
        assert nr_conc._active_cache() is outer
    assert nr_conc._active_cache() is None


def test_state_restored_after_exception():
    with pytest.raises(RuntimeError):
        with equilibrium_solution_cache():
            raise RuntimeError("boom")
    assert nr_conc._active_cache() is None
    with equilibrium_solution_cache() as outer:
        with pytest.raises(RuntimeError):
            with equilibrium_solution_cache():
                raise RuntimeError("boom")
        assert nr_conc._active_cache() is outer
    assert nr_conc._active_cache() is None


def test_concurrent_contexts_in_threads_are_isolated():
    barrier = threading.Barrier(2)
    out = {}

    def work(name, k):
        with equilibrium_solution_cache() as cache:
            barrier.wait()  # both contexts open at the same time
            s = _solver()
            res = [s.concentraciones(k) for _ in range(3)]
            barrier.wait()
            out[name] = (cache, res, nr_conc._active_cache() is cache)
        out[name + "_after"] = nr_conc._active_cache()

    threads = [threading.Thread(target=work, args=("a", K)), threading.Thread(target=work, args=("b", np.array([3.0, 6.0])))]
    for t in threads: t.start()
    for t in threads: t.join()
    ca, cb = out["a"][0], out["b"][0]
    assert ca is not cb and out["a"][2] and out["b"][2]
    assert (ca.hits, ca.misses, cb.hits, cb.misses) == (2, 1, 2, 1)
    assert out["a_after"] is None and out["b_after"] is None
    assert _bits(out["a"][1][0], _reference(K)) and _bits(out["b"][1][0], _reference(np.array([3.0, 6.0])))
    assert nr_conc._active_cache() is None


def test_ordinary_fit_in_another_thread_is_not_affected():
    seen = {}
    with equilibrium_solution_cache() as cache:
        _solver().concentraciones(K)

        def ordinary():
            seen["active"] = nr_conc._active_cache()
            seen["res"] = _solver().concentraciones(K)

        t = threading.Thread(target=ordinary); t.start(); t.join()
    assert seen["active"] is None and (cache.hits, cache.misses) == (0, 1)
    assert _bits(seen["res"], _reference())


def test_returned_arrays_can_be_mutated_without_affecting_cache():
    want = _reference()
    with equilibrium_solution_cache():
        s = _solver()
        C, full = s.concentraciones(K)
        C[:] = -1; full[:] = -1
        C2, full2 = s.concentraciones(K)
        C2[:] = -2
        got = s.concentraciones(K)
    assert _bits(got, want)


def test_key_covers_problem_definition_and_numerical_path():
    with equilibrium_solution_cache() as cache:
        s = _solver(); s.concentraciones(K)
        other = TOT.copy(); other[2, 1] = np.nextafter(other[2, 1], 1.0)  # one ulp
        variants = [_solver(totals=other), _solver(tol=1e-11), _solver(max_iter=150),
                    _solver(max_step=1.0), _solver(max_backtrack=4), _solver(nas=()),
                    _solver(model_sett="Step by step")]  # same input, different numeric K
        for v in variants:
            v.concentraciones(K)
        ref_path = _solver(); ref_path.fast_path = False; ref_path.concentraciones(K)  # numerical path
        s.ctot[3, 1] = 2.5e-3  # in-place change of the totals
        got = s.concentraciones(K)
    assert cache.hits == 0 and cache.misses == 3 + len(variants)
    fresh = NewtonRaphson(s.ctot.copy(), M12, nas=[1]).concentraciones(K)
    assert _bits(got, fresh)


def test_diagnostics_bypass_the_cache():
    with equilibrium_solution_cache() as cache:
        s = _solver(); s.concentraciones(K)
        s.solve_log = []
        s.concentraciones(K); s.concentraciones(K)
    assert len(s.solve_log) == 2 * TOT.shape[0]  # every point solved and logged twice
    assert (cache.hits, cache.misses) == (0, 1)


def test_no_non_absorbing_species_keeps_aliasing():
    plain = _solver(nas=()); plain.fast_path = False
    C0, full0 = plain.concentraciones(K)
    assert C0 is full0  # original behaviour: same array object
    with equilibrium_solution_cache() as cache:
        s = _solver(nas=())
        miss = s.concentraciones(K)
        hit = s.concentraciones(K)
    assert cache.hits == 1
    for C, full in (miss, hit):
        assert C is full and same_bits(full, full0)


def test_exceptions_are_not_cached():
    with equilibrium_solution_cache() as cache:
        for _ in range(2):
            with pytest.raises(ValueError, match="Non-convergent"):
                _solver().concentraciones(np.array([np.inf, 6.0]))
    assert len(cache) == 0


def test_memory_estimate_accounts_entries_and_problem_keys():
    with equilibrium_solution_cache(max_bytes=12_000) as cache:
        for totals in (TOT, TOT * 2):
            s = _solver(totals=totals)
            for x in np.linspace(3, 4, 25):
                s.concentraciones(np.array([x, 6.5]))
            entries = sum(v[2] for v in cache._entries.values())
            problems = sum(r[2] for r in cache._problems.values())
            assert cache.bytes == entries + problems <= cache.max_bytes
            assert all(r[1] == sum(1 for (p, _) in cache._entries if p is r[0]) for r in cache._problems.values())
        assert 0 < len(cache) < 50
        assert len(cache._problems) == 1  # the first problem's entries were all evicted


def test_hit_updates_graph_last_solution_like_a_solve():
    class Graph:
        revision = 0
        def __init__(self): self.last = None
        def compile(self): return M12, [1]
        def set_last_solution(self, c): self.last = c

    g = Graph()
    s = NewtonRaphson(TOT, None, graph=g)
    with equilibrium_solution_cache():
        _, full1 = s.concentraciones(K)
        g.last = None
        _, full2 = s.concentraciones(K)
    assert g.last is full2
    assert same_bits(full1, full2)


def test_full_refit_bootstrap_identical_with_and_without_cache(monkeypatch):
    from validation import irls_refit_campaign as camp
    from validation.stage_nr_fast_benchmark import diff_paths

    cell = dict(next(c for c in camp.grid() if c["id"] == "p11-hetero"), B=6)
    with_cache = camp.run_replicate(cell, 900_003)
    monkeypatch.setattr(nr_conc, "equilibrium_solution_cache", lambda *a, **k: contextlib.nullcontext())
    without = camp.run_replicate(cell, 900_003)
    assert diff_paths(with_cache, without) == []  # all fields except timing, binary comparison
