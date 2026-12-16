# SPDX-License-Identifier: GPL-3.0-or-later
# NR_conc_algoritm.py
# ---------------------------------------------
# Mass-balance speciation (Newton in log-concentrations, shared core in
# speciation_core.py). Computation in real NumPy (onp), output in the backend (np).


import numpy as onp
from typing import Optional
from numpy.linalg import LinAlgError
try:  # private NumPy entry points used by numpy.linalg.solve itself (same LAPACK kernel)
    from numpy.linalg import _umath_linalg as _np_umath_linalg
except ImportError:  # pragma: no cover - layout without the private module
    _np_umath_linalg = None
try:
    from numpy.linalg._linalg import _raise_linalgerror_singular as _np_raise_singular
except ImportError:  # pragma: no cover
    _np_raise_singular = None


def _probe_fast_linalg(umath, raise_singular):
    """Return the private ``solve1`` gufunc if it behaves exactly as numpy.linalg.solve uses it.

    Checks that it exists, accepts ``signature='dd->d'``, gives the same bytes as
    ``numpy.linalg.solve`` on non-trivial 2x2 and 3x3 systems, and raises ``LinAlgError``
    for a singular matrix under the same ``errstate`` handler.  Any failure -> ``None``
    (the solver then always uses the reference implementation).
    """
    try:
        solve1 = getattr(umath, "solve1", None)
        if umath is None or raise_singular is None or not callable(solve1) or not callable(raise_singular):
            return None
        for a, b in ((onp.array([[3.0, 1.1], [0.7, 2.9]]), onp.array([1.0, -2.0])),
                     (onp.array([[4.0, 1.0, 0.3], [1.0, 3.0, 0.5], [0.3, 0.5, 2.0]]), onp.array([1.0, 0.1, -0.7]))):
            with onp.errstate(call=raise_singular, invalid='call', over='ignore', divide='ignore', under='ignore'):
                got = solve1(a, b, signature='dd->d')
            want = onp.linalg.solve(a, b)
            if not (isinstance(got, onp.ndarray) and got.dtype == want.dtype and got.shape == want.shape
                    and got.tobytes() == want.tobytes()):
                return None
        try:
            with onp.errstate(call=raise_singular, invalid='call', over='ignore', divide='ignore', under='ignore'):
                solve1(onp.zeros((2, 2)), onp.ones(2), signature='dd->d')
        except LinAlgError:
            return solve1
        return None
    except Exception:  # incompatible signature or behaviour
        return None


_FAST_SOLVE1 = _probe_fast_linalg(_np_umath_linalg, _np_raise_singular)


def _fast_solve(A, b):
    """NumPy's solve1 kernel without the per-call error-state switch.

    A singular system gives a non-finite step, which the shared core rejects
    with SpeciationError; ``_solve_single_nr`` then re-solves the point from the
    start on the reference path (numpy.linalg.solve with pinv fallback).
    """
    return _FAST_SOLVE1(A, b, signature='dd->d')


from .speciation_core import SPECIATION_ALGORITHM, SpeciationError, _robust_solve, solve_point, warm_start_hints  # noqa: E402
from ..utils.np_backend import xp as np  # backend conmutable (JAX/NumPy)
from ..utils.noncoop_utils import infer_noncoop_series
from ..graph.hmgraph import HMGraph

# ------------------------------------------------------------------
# Exact-key cache of equilibrium solutions, active only inside
# ``equilibrium_solution_cache()`` and only in the thread that opened it (used by
# full-refit bootstraps, whose replicas share totals and model and revisit identical
# constants).  The key is every input that determines the numerical problem, byte for
# byte, plus the numerical path; no rounding.  Exceptions are not cached.
import contextlib as _contextlib
import threading as _threading
from collections import OrderedDict as _OrderedDict

_THREAD_STATE = _threading.local()  # .cache: the cache active in this thread, if any


def _active_cache():
    return getattr(_THREAD_STATE, "cache", None)


def _array_key(a):
    a = onp.asarray(a)
    return (a.dtype.str, a.shape, a.tobytes())


_ENTRY_OVERHEAD = 400  # estimated bytes of Python objects per entry (tuples, bytes header, LRU node)


class EquilibriumSolutionCache:
    """LRU of (absorbing, all-species) concentration matrices for one thread.

    ``max_bytes`` bounds an *estimate* of the cache's own data: stored arrays, keys and
    per-problem keys plus a fixed per-entry overhead.  It is not a strict limit on the
    memory of the process.
    """

    def __init__(self, max_bytes=64 * 2**20):
        self.max_bytes = int(max_bytes)
        self.bytes = 0
        self.hits = 0
        self.misses = 0
        self._entries = _OrderedDict()
        self._problems = {}  # problem key -> [canonical key, number of entries, estimated bytes]

    @staticmethod
    def problem_key(solver):
        return (_array_key(solver.ctot), _array_key(solver.modelo), _array_key(solver.nas),
                float(solver.tol), int(solver.max_iter), float(solver.max_step), int(solver.max_backtrack),
                bool(solver.fast_path and _FAST_SOLVE1 is not None), type(solver).__name__,
                str(getattr(solver, "batched", "off")),
                float(getattr(solver, "_damping", 0.0)), SPECIATION_ALGORITHM)

    def get(self, solver, K_num):
        key = (self.problem_key(solver), _array_key(K_num))
        hit = self._entries.get(key)
        if hit is None:
            self.misses += 1
            return key, None
        self._entries.move_to_end(key)
        self.hits += 1
        return key, hit

    def put(self, key, C, full):
        if key in self._entries:
            return
        problem, k_key = key
        C = onp.array(C, dtype=float, copy=True)
        full = onp.array(full, dtype=float, copy=True)
        record = self._problems.get(problem)
        new_problem = record is None
        if new_problem:
            p_bytes = sum(len(part[2]) for part in problem[:3]) + _ENTRY_OVERHEAD
            record = [problem, 0, p_bytes]
        size = C.nbytes + full.nbytes + len(k_key[2]) + _ENTRY_OVERHEAD
        if size + (record[2] if new_problem else 0) > self.max_bytes:
            return
        if new_problem:
            self._problems[problem] = record
            self.bytes += record[2]
        record[1] += 1
        self._entries[(record[0], k_key)] = (C, full, size)
        self.bytes += size
        while self.bytes > self.max_bytes and self._entries:
            (old_problem, _), (_, _, old_size) = self._entries.popitem(last=False)
            self.bytes -= old_size
            rec = self._problems[old_problem]
            rec[1] -= 1
            if rec[1] == 0:
                del self._problems[old_problem]
                self.bytes -= rec[2]

    def __len__(self):
        return len(self._entries)


@_contextlib.contextmanager
def equilibrium_solution_cache(max_bytes=64 * 2**20):
    """Activate an exact-key solution cache for solves made *in this thread*.

    A nested context in the same thread reuses the outer cache; other threads are not
    affected and get their own cache if they open a context.  The previous state is
    restored on exit, also after an exception.
    """
    previous = _active_cache()
    cache = previous if previous is not None else EquilibriumSolutionCache(max_bytes)
    _THREAD_STATE.cache = cache
    try:
        yield cache
    finally:
        _THREAD_STATE.cache = previous


class NewtonRaphson:
    """
    Llamada esperada por la GUI:
        res = NewtonRaphson(ctot, modelo, nas, model_sett, ...)
    Donde:
      - ctot   : (n_reacciones, n_componentes)
      - modelo : (n_componentes, nspec)
      - nas    : índices de especies no-absorbentes (columnas a eliminar)
      - model_sett : 'Free' | 'Step by step' | 'Non-cooperative'
    """

    def __init__(self, ctot, modelo, nas=None, model_sett=None,
                 graph: Optional[HMGraph] = None,
                 tol=1e-10, max_iter=200, k_is_log10=True,
                 max_step=2.0, max_backtrack=8):

        self.graph = graph
        self._graph_revision = None

        if self.graph is not None:
            modelo_g, nas_g = self.graph.compile()
            self._graph_revision = self.graph.revision
            self.modelo = onp.asarray(modelo_g, dtype=float)
            self.nas = onp.asarray(nas_g if nas is None else nas, dtype=int)
        else:
            self.modelo = onp.asarray(modelo, dtype=float)
            self.nas = onp.asarray(nas if nas is not None else [], dtype=int)

        self.ctot = onp.asarray(ctot, dtype=float)
        self.model_sett = model_sett or "Free"

        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.k_is_log10 = bool(k_is_log10)  # la GUI manda log10(K); lo mantenemos por compatibilidad

        self.max_step = float(max_step)
        self.max_backtrack = int(max_backtrack)

        # shapes
        self.n_componentes, self.nspec = self.modelo.shape
        self.n_reacciones = self.ctot.shape[0]

        self.mt = self.modelo.T  # (nspec, n_componentes)

    def _recompile_graph_if_needed(self) -> None:
        if self.graph is None:
            return
        rev = self.graph.revision
        if self._graph_revision != rev:
            modelo_g, nas_g = self.graph.compile()
            self.modelo = onp.asarray(modelo_g, dtype=float)
            self.nas = onp.asarray(nas_g, dtype=int)
            self.n_componentes, self.nspec = self.modelo.shape
            self.mt = self.modelo.T
            self._graph_revision = rev

    # ----- transformaciones de K según configuración -----

    def step_by_step(self, K_log):
        # cumsum en log10 → β acumuladas
        return onp.cumsum(onp.asarray(K_log, dtype=float))

    def non_coop(self, K_log):
        """
        Modo estadístico / no cooperativo para una serie 1:N (o N:1) con 2 componentes.

        Entrada:
          - K_log: vector en log10 que incluye ceros para componentes al inicio.
            En modo Non-cooperative se espera que el usuario provea SOLO log10(K1)
            (primer paso macroscópico).

        Salida:
          - log10(beta) por especie (tamaño nspec), con asignación robusta aunque
            el orden de columnas de complejos no sea HG, HG2, ...
        """
        K_log = onp.asarray(K_log, dtype=float).ravel()
        n_comp = self.n_componentes
        nspec = self.nspec
        if K_log.size < n_comp + 1:
            return onp.cumsum(K_log)

        # Infer N and mapping j -> complex column
        N, j_per_complex, complex_cols = infer_noncoop_series(self.modelo)

        logK1 = float(K_log[n_comp])
        js = onp.arange(1, N + 1, dtype=float)
        # logK_j = logK1 + log10((N-j+1)/(j*N))
        logK_by_j = logK1 + onp.log10((N - js + 1.0) / (js * float(N)))
        logBeta_by_j = onp.cumsum(logK_by_j)

        logBeta_species = onp.zeros(nspec, dtype=float)
        for col, j in zip(complex_cols.tolist(), j_per_complex.tolist()):
            logBeta_species[int(col)] = float(logBeta_by_j[int(j) - 1])
        return logBeta_species

    def _prepare_K_numeric(self, k_in):
        """
        Aplica model_sett y regresa K numérico (no log10), con dtype promovido.
        La GUI envía K en log10 para los complejos:
          - Free / Step by step → n_complex valores
          - Non-cooperative     → n_complex - 1 (p.ej. 1:2 → solo K1)
        """
        k_in = onp.asarray(k_in, dtype=float).ravel()
        n_comp   = self.n_componentes
        nspec    = self.nspec
        n_complex = nspec - n_comp

        # Pre-padding de ceros (componentes) en log10
        pre_ko = onp.zeros(n_comp, dtype=float)
        K_log_full = onp.concatenate((pre_ko, k_in))  # aún en log10

        ms = self.model_sett
        if ms == "Free":
            # Deben venir todos los complejos
            if k_in.size != n_complex:
                raise ValueError(f"Para 'Free' se esperan {n_complex} constantes, llegaron {k_in.size}.")
            K_log_eff = K_log_full
        elif ms == "Step by step":
            if k_in.size != n_complex:
                raise ValueError(f"Para 'Step by step' se esperan {n_complex} constantes, llegaron {k_in.size}.")
            K_log_eff = self.step_by_step(K_log_full)
        elif ms in ("Non-cooperative", "Statistical"):
            # Non-cooperative: por defecto se espera SOLO K1 (un parámetro).
            # Por compatibilidad, aceptamos también n_complex (y se trata como step-by-step).
            if not (k_in.size == 1 or k_in.size == n_complex):
                raise ValueError(
                    f"Para 'Non-cooperative' se esperan 1 o {n_complex} constantes, "
                    f"llegaron {k_in.size}."
                )
            K_log_eff = self.non_coop(K_log_full) if k_in.size == 1 else self.step_by_step(K_log_full)
        else:
            # fallback conservador
            K_log_eff = K_log_full

        # A numérico
        K_num = onp.power(10.0, K_log_eff)

        # dtype consistente
        dtype = onp.result_type(K_num.dtype, onp.float64)
        return onp.asarray(K_num, dtype=dtype)

    # ------------------ Núcleo NR por corrida ------------------
    #
    # Since the final scientific consolidation the point solver is the shared
    # log-concentration Newton of ``speciation_core``: per-component relative
    # convergence (``tol`` is the relative balance tolerance), exact zeros for
    # provably absent components, and step control in ln units (``max_step``).
    # See docs/SPECIATION_NUMERICAL_METHODS.md.

    #: Use NumPy's private ``solve1`` kernel for the linear solves (same bytes as
    #: numpy.linalg.solve); any linear-algebra failure re-solves the point on the
    #: reference path from the start.
    fast_path = _FAST_SOLVE1 is not None
    #: When a list, each solve appends {"path", "iterations", "residual", ...}.
    solve_log = None
    #: Levenberg-Marquardt damping of the shared core (0 = Newton).
    _damping = 0.0

    def _solve_single_nr(self, ctot_row, K_num, free_hint=None, log_k=None):
        """Solve one titration point; returns (free, max relative residual, species).

        ``free_hint`` (the previous point of the same call) is only a candidate
        start; the result does not depend on solve history outside the call.
        """
        if self.fast_path and _FAST_SOLVE1 is not None:
            try:
                return self._solve_point(ctot_row, K_num, _fast_solve, "fast", free_hint, log_k)
            except (SpeciationError, LinAlgError, FloatingPointError):
                pass  # any failure is re-solved from the start on the reference path
        return self._solve_point(ctot_row, K_num, _robust_solve, "reference", free_hint, log_k)

    def _solve_point(self, ctot_row, K_num, solve, path, free_hint=None, log_k=None):
        free, species, info = solve_point(
            self.modelo, K_num, ctot_row, rtol=self.tol, max_iter=self.max_iter,
            max_step=self.max_step, max_backtrack=self.max_backtrack, solve=solve,
            damping=self._damping, free_hint=free_hint, log_k=log_k)
        if self.solve_log is not None:
            self.solve_log.append({"path": path, "iterations": info["iterations"],
                                   "residual": info["max_rel_residual"], "max_eta": info["max_eta"],
                                   "reduced_species": info["reduced_species"]})
        return free, info["max_rel_residual"], species

    # ------------------ Batched path (docs/BATCHED_NEWTON_RAPHSON.md) ------------------
    #: "auto": batched Newton when the call has at least MIN_BATCH_POINTS points; "off": the
    #: per-point reference solver only; "on": batched whenever possible (tests, benchmarks)
    batched = "auto"
    #: cumulative counters of the batched path (points solved, points handed to the reference)
    batch_stats = None

    def _use_batch(self):
        mode = self.batched
        if mode == "off" or self.solve_log is not None or self._damping != 0.0:
            return False
        from .batched_newton import MIN_BATCH_POINTS
        return mode == "on" or self.n_reacciones >= MIN_BATCH_POINTS

    def _solve_batched(self, log_k, c_calculada):
        """Batched Newton on the points with all totals > 0; returns (done mask, free)."""
        from .batched_newton import solve_batch

        n = self.n_componentes
        T = onp.asarray(self.ctot, dtype=float)[:, :n]
        pos = onp.flatnonzero(onp.all(T > 0.0, axis=1))
        done = onp.zeros(self.n_reacciones, dtype=bool)
        free = onp.zeros((self.n_reacciones, n))
        if pos.size:
            f, sp, ok, _it, reasons = solve_batch(self.modelo, log_k, T[pos], rtol=self.tol, max_iter=self.max_iter,
                                                  max_step=self.max_step, max_backtrack=self.max_backtrack)
            idx = pos[ok]
            c_calculada[idx] = sp[ok]
            free[idx] = f[ok]
            done[idx] = True
        else:
            reasons = {}
        stats = self.batch_stats if self.batch_stats is not None else {}
        stats["calls"] = stats.get("calls", 0) + 1
        stats["batched_points"] = stats.get("batched_points", 0) + int(done.sum())
        stats["reference_points"] = stats.get("reference_points", 0) + int(self.n_reacciones - done.sum())
        rs = stats.setdefault("reference_reasons", {})
        for why in reasons.values():
            rs[why] = rs.get(why, 0) + 1
        nonpos = int(self.n_reacciones - pos.size)
        if nonpos:
            rs["non-positive total"] = rs.get("non-positive total", 0) + nonpos
        self.batch_stats = stats
        return done, free

    # ------------------ API llamado por la GUI ------------------

    def concentraciones(self, k):
        """
        Devuelve:
          C            : (n_reacciones, nspec - len(nas))  (solo absorbentes)
          c_calculada  : (n_reacciones, nspec)             (todas las especies)
        """
        self._recompile_graph_if_needed()
        K_num = self._prepare_K_numeric(k)

        # chequeo defensivo
        if K_num.size != self.nspec:
            raise ValueError(f"K_num tiene tamaño {K_num.size}, pero nspec={self.nspec}.")

        # The cache is bypassed when per-solve diagnostics are requested (they need solves).
        cache = _active_cache() if self.solve_log is None else None
        cache_key = None
        if cache is not None:
            cache_key, hit = cache.get(self, K_num)
            if hit is not None:
                C_hit, full_hit, _ = hit
                c_calculada = full_hit.copy()
                if self.graph is not None:
                    self.graph.set_last_solution(c_calculada)
                # same aliasing as a solve: without non-absorbing species C *is* c_calculada
                C_out = C_hit.copy() if self.nas.size > 0 else c_calculada
                return np.asarray(C_out, dtype=float), np.asarray(c_calculada, dtype=float)

        nspec = self.nspec
        c_calculada = onp.zeros((self.n_reacciones, nspec), dtype=float)

        K_flat = onp.asarray(K_num, dtype=float).ravel()
        if not (onp.isfinite(K_flat).all() and (K_flat > 0.0).all()):
            raise SpeciationError("non-finite or non-positive formation constant")
        log_k = onp.log(K_flat)
        solved = None
        if self._use_batch():
            solved = self._solve_batched(log_k, c_calculada)
        free_prev = free_prev2 = None
        for i in range(self.n_reacciones):
            if solved is not None and solved[0][i]:
                free_prev2, free_prev = free_prev, solved[1][i]
                continue
            try:
                hint = warm_start_hints(free_prev, free_prev2)
                free_i, _, c_spec_i = self._solve_single_nr(self.ctot[i, :], K_num, hint, log_k)
                free_prev2, free_prev = free_prev, free_i
            except SpeciationError as exc:
                exc.info.setdefault("point", i)
                raise
            c_calculada[i, :] = c_spec_i

        if self.graph is not None:
            self.graph.set_last_solution(c_calculada)

        # eliminar no-absorbentes en NumPy real
        if self.nas.size > 0:
            C_np = onp.delete(c_calculada, self.nas, axis=1)
        else:
            C_np = c_calculada

        if cache_key is not None:
            cache.put(cache_key, C_np, c_calculada)

        # salida en backend
        return np.asarray(C_np, dtype=float), np.asarray(c_calculada, dtype=float)
