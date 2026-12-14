# SPDX-License-Identifier: GPL-3.0-or-later
# NR_conc_algoritm.py
# ---------------------------------------------
# Newton–Raphson para balance de masa con:
#  - Paso positivo (c >= 0)
#  - Búsqueda de línea (Armijo) y paso máximo
#  - Cálculo interno en NumPy real (onp), salida en backend (np)

import math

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
                bool(solver.fast_path and _FAST_SOLVE1 is not None))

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


def pinv_cs(A, rcond=1e-12):
    A = onp.asarray(A)
    try:
        return onp.linalg.pinv(A, rcond=rcond)
    except onp.linalg.LinAlgError:
        ATA = A.T @ A + (rcond if onp.isscalar(rcond) else 1e-12) * onp.eye(A.shape[1], dtype=A.dtype)
        return onp.linalg.solve(ATA, A.T)
# ------------------------------------------------------------------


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

    #: Use the overhead-reduced Newton path (bit-identical on the paths it handles).
    fast_path = _FAST_SOLVE1 is not None
    #: When a list, each solve appends {"path", "iterations", "residual"} (diagnostics/tests).
    solve_log = None

    @staticmethod
    def _concentration_scale(ctot_row, n_comp):
        """Unit scale of one titration point: max(1, max |total concentration|).

        ``tol`` (mass-balance residual) and ``max_step`` (Newton step norm) act on
        concentrations in the user's unit. Multiplying both by this scale makes the
        iteration invariant to expressing the same data in M, mM or uM. The scale is
        exactly 1.0 whenever every total concentration is <= 1, so those solves
        (all molar data) perform the same floating-point operations as before.
        """
        scale = float(onp.max(onp.abs(onp.asarray(ctot_row[:n_comp], dtype=float)), initial=0.0))
        return scale if math.isfinite(scale) and scale > 1.0 else 1.0

    def _solve_single_nr(self, ctot_row, K_num):
        """Solve one titration point.

        The fast path performs the same floating-point operations, in the same order, as
        :meth:`_solve_single_nr_reference` along the damped-Newton steps that are accepted
        by the backtracking line search.  Any other situation (singular Jacobian, the
        Gauss-Newton fallback, non-finite values, non-convergence or an exception) makes it
        return ``None`` and the reference solves the point from the start, so those cases
        keep their original behaviour exactly.
        """
        if self.fast_path:
            out = self._solve_single_nr_fast(ctot_row, K_num)
            if out is not None:
                return out
        return self._solve_single_nr_reference(ctot_row, K_num)

    def _solve_single_nr_fast(self, ctot_row, K_num):
        try:
            K_flat = K_num.ravel()
            for v in K_flat.tolist():
                if not math.isfinite(v):
                    return None
            n_comp = self.n_componentes
            M = self.modelo
            MT = self.mt
            scale = self._concentration_scale(ctot_row, n_comp)
            tol, max_iter = self.tol * scale, self.max_iter
            max_step, max_backtrack = self.max_step * scale, self.max_backtrack
            c = onp.maximum(ctot_row[:n_comp].astype(float).copy(), 1e-14)
            ctot_comp = onp.asarray(ctot_row[:n_comp], dtype=float)
            log_c = onp.empty(n_comp, dtype=float)
            exp_arg = onp.empty(self.nspec, dtype=float)
            c_spec = onp.empty(self.nspec, dtype=float)
            residuals = onp.empty(n_comp, dtype=float)
            term = onp.empty((n_comp, self.nspec), dtype=float)
            cand = onp.empty(n_comp, dtype=float)
            d_trial = onp.empty(n_comp, dtype=float)
            c_spec_trial = onp.empty(self.nspec, dtype=float)
            solve1 = _FAST_SOLVE1
            if solve1 is None:
                return None
            log, matmul, exp, multiply, subtract, maximum = (
                onp.log, onp.matmul, onp.exp, onp.multiply, onp.subtract, onp.maximum)
            isfinite, sqrt = math.isfinite, math.sqrt

            # Concentrations are kept >= 1e-14 (initial maximum and every candidate), so the
            # reference's clip(c, 1e-300, inf) is the identity and is omitted.
            def eval_state(c_vec, c_spec_out, residual_out):
                log(c_vec, out=log_c)
                matmul(MT, log_c, out=exp_arg)
                exp(exp_arg, out=exp_arg)
                multiply(exp_arg, K_num, out=c_spec_out)
                subtract(ctot_comp, M @ c_spec_out, out=residual_out)

            eval_state(c, c_spec, residuals)
            prev = sqrt(residuals.dot(residuals))  # numpy.linalg.norm(x, 2) for real 1-D x
            if not isfinite(prev):
                return None
            it = 0
            while prev > tol and it < max_iter:
                multiply(M, c_spec, out=term)
                jacobian = (term @ M.T) / c[None, :]
                for v in jacobian.ravel().tolist():
                    if not isfinite(v):
                        return None
                with onp.errstate(call=_np_raise_singular, invalid='call', over='ignore',
                                  divide='ignore', under='ignore'):
                    delta = solve1(jacobian, residuals, signature='dd->d')
                for v in delta.tolist():
                    if not isfinite(v):
                        return None
                ndelta = sqrt(delta.dot(delta))
                if ndelta > max_step:
                    delta *= (max_step / max(ndelta, 1e-18))
                alpha = 1.0
                accepted = False
                for _ in range(max_backtrack):
                    cand[:] = c
                    cand += alpha * delta
                    maximum(cand, 1e-14, out=cand)
                    eval_state(cand, c_spec_trial, d_trial)
                    cur = sqrt(d_trial.dot(d_trial))
                    if cur < prev:
                        accepted = True
                        break
                    alpha *= 0.5
                if not accepted:
                    return None  # Gauss-Newton fallback: reference path
                c[:] = cand
                residuals[:] = d_trial
                c_spec[:] = c_spec_trial
                prev = cur
                it += 1
            if prev > tol:
                return None
            for v in c_spec.tolist():
                if not isfinite(v):
                    return None
        except (LinAlgError, FloatingPointError, ValueError, TypeError):
            return None
        if self.solve_log is not None:
            self.solve_log.append({"path": "fast", "iterations": it, "residual": prev})
        return c, prev, c_spec

    def _solve_single_nr_reference(self, ctot_row, K_num):
        """
        Resuelve c (componentes) por NR amortiguado para una corrida.
        Retorna (c_final, ||res||, c_spec_final).
        """
        def _raise_non_convergent(exc: Exception | None = None) -> None:
            if exc is None:
                raise ValueError("Non-convergent model")
            raise ValueError("Non-convergent model") from exc

        n_comp = self.n_componentes
        M  = self.modelo
        MT = self.mt

        if not onp.all(onp.isfinite(K_num)):
            _raise_non_convergent()

        # Tolerance and step cap in the unit of the data (see _concentration_scale).
        scale = self._concentration_scale(ctot_row, n_comp)
        tol, max_step = self.tol * scale, self.max_step * scale

        # inicial positivo
        c = onp.maximum(ctot_row[:n_comp].astype(float).copy(), 1e-14)
        ctot_comp = onp.asarray(ctot_row[:n_comp], dtype=float)

        # Buffers preasignados para minimizar allocaciones por iteración.
        c_clip = onp.empty(n_comp, dtype=float)
        log_c = onp.empty(n_comp, dtype=float)
        exp_arg = onp.empty(self.nspec, dtype=float)
        c_spec = onp.empty(self.nspec, dtype=float)
        residuals = onp.empty(n_comp, dtype=float)
        jacobian = onp.empty((n_comp, n_comp), dtype=float)
        term = onp.empty((n_comp, self.nspec), dtype=float)
        tmp_comp = onp.empty(n_comp, dtype=float)
        jtj = onp.empty((n_comp, n_comp), dtype=float)
        g = onp.empty(n_comp, dtype=float)
        cand = onp.empty(n_comp, dtype=float)
        d_trial = onp.empty(n_comp, dtype=float)
        c_spec_trial = onp.empty(self.nspec, dtype=float)
        eye_n = onp.eye(n_comp, dtype=float)

        def eval_state(
            c_vec: onp.ndarray,
            c_spec_out: onp.ndarray,
            residual_out: onp.ndarray,
        ) -> None:
            # c_spec = K * exp(M^T log(c))
            onp.clip(c_vec, 1e-300, onp.inf, out=c_clip)
            onp.log(c_clip, out=log_c)
            exp_arg[:] = MT @ log_c
            onp.exp(exp_arg, out=exp_arg)
            onp.multiply(exp_arg, K_num, out=c_spec_out)

            tmp_comp[:] = M @ c_spec_out
            residual_out[:] = ctot_comp
            residual_out -= tmp_comp

        def fill_jacobian(c_vec: onp.ndarray, c_spec_vec: onp.ndarray) -> None:
            onp.clip(c_vec, 1e-300, onp.inf, out=c_clip)
            onp.multiply(M, c_spec_vec, out=term)
            jacobian[:] = term @ M.T
            jacobian[:] = jacobian / c_clip[None, :]

        # estado inicial
        eval_state(c, c_spec, residuals)
        prev = float(onp.linalg.norm(residuals, ord=2))
        if not onp.isfinite(prev):
            _raise_non_convergent()
        it = 0
        ridge = 1e-12

        while prev > tol and it < self.max_iter:
            fill_jacobian(c, c_spec)
            if not onp.all(onp.isfinite(jacobian)):
                _raise_non_convergent()

            try:
                delta = onp.linalg.solve(jacobian, residuals)
            except onp.linalg.LinAlgError:
                try:
                    delta = pinv_cs(jacobian) @ residuals
                except onp.linalg.LinAlgError as exc:
                    _raise_non_convergent(exc)
            if not onp.all(onp.isfinite(delta)):
                _raise_non_convergent()

            ndelta = float(onp.linalg.norm(delta, ord=2))
            if ndelta > max_step:
                delta *= (max_step / max(ndelta, 1e-18))

            alpha = 1.0
            accepted = False
            for _ in range(self.max_backtrack):
                cand[:] = c
                cand += alpha * delta
                onp.maximum(cand, 1e-14, out=cand)
                eval_state(cand, c_spec_trial, d_trial)
                cur = float(onp.linalg.norm(d_trial, ord=2))
                if cur < prev:
                    accepted = True
                    break
                alpha *= 0.5

            if accepted:
                c[:] = cand
                residuals[:] = d_trial
                c_spec[:] = c_spec_trial
                prev = cur
                it += 1
                continue

            # Gauss–Newton regularizado
            jtj[:] = jacobian.T @ jacobian
            jtj += ridge * eye_n
            g[:] = jacobian.T @ residuals
            if not (onp.all(onp.isfinite(jtj)) and onp.all(onp.isfinite(g))):
                _raise_non_convergent()
            try:
                delta_gn = onp.linalg.solve(jtj, g)
            except onp.linalg.LinAlgError:
                try:
                    delta_gn = pinv_cs(jtj) @ g
                except onp.linalg.LinAlgError as exc:
                    _raise_non_convergent(exc)
            if not onp.all(onp.isfinite(delta_gn)):
                _raise_non_convergent()

            ndelta = float(onp.linalg.norm(delta_gn, ord=2))
            if ndelta > max_step:
                delta_gn *= (max_step / max(ndelta, 1e-18))

            alpha = 1.0
            accepted = False
            for _ in range(self.max_backtrack):
                cand[:] = c
                cand += alpha * delta_gn
                onp.maximum(cand, 1e-14, out=cand)
                eval_state(cand, c_spec_trial, d_trial)
                cur = float(onp.linalg.norm(d_trial, ord=2))
                if cur < prev:
                    accepted = True
                    break
                alpha *= 0.5

            if accepted:
                c[:] = cand
                residuals[:] = d_trial
                c_spec[:] = c_spec_trial
                prev = cur
                it += 1
            else:
                c += 0.1 * delta_gn
                onp.maximum(c, 1e-14, out=c)
                eval_state(c, c_spec, residuals)
                prev = float(onp.linalg.norm(residuals, ord=2))
                if not onp.isfinite(prev):
                    _raise_non_convergent()
                it += 1

        if prev > tol or not onp.all(onp.isfinite(c_spec)):
            _raise_non_convergent()

        if self.solve_log is not None:
            self.solve_log.append({"path": "reference", "iterations": it, "residual": prev})
        return c, prev, c_spec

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

        for i in range(self.n_reacciones):
            _, _, c_spec_i = self._solve_single_nr(self.ctot[i, :], K_num)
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
