"""Batched Newton-Raphson speciation agrees with the per-point reference solver
(docs/BATCHED_NEWTON_RAPHSON.md): same balance tolerance, same exact zeros, points the batch
cannot finish are solved by the reference path and counted."""
from __future__ import annotations

import numpy as np
import pytest

from hmfit_core.solvers import NewtonRaphson
from hmfit_core.solvers.speciation_core import balance_report

HG = np.array([[1, 0, 1], [0, 1, 1]], float)
HG2 = np.array([[1, 0, 1, 1], [0, 1, 1, 2]], float)
H2G = np.array([[1, 0, 1, 2], [0, 1, 1, 1]], float)
DIMER = np.array([[1, 0, 0, 1], [0, 1, 2, 1]], float)          # G2 self-association + HG
# competition: H binds G and a competitor C
COMP = np.array([[1, 0, 0, 1, 1], [0, 1, 0, 1, 0], [0, 0, 1, 0, 1]], float)
# protonation: components L, H+; species L, H+, HL, H2L, OH- (signed row: -1 for OH-)
PROT = np.array([[1, 0, 1, 1, 0], [0, 1, 1, 2, -1]], float)


def _titration(n, ncomp, g_max=4e-3, h=1e-3):
    cols = [np.full(n, h), np.linspace(0.0, g_max, n)]
    for _ in range(ncomp - 2):
        cols.append(np.full(n, 5e-4))
    return np.column_stack(cols)


CASES = [
    ("1:1", HG, [4.0], "Free", _titration(40, 2)),
    ("1:2", HG2, [4.0, 7.0], "Free", _titration(40, 2)),
    ("2:1", H2G, [5.0, 9.0], "Free", _titration(40, 2)),
    ("self-association", DIMER, [2.5, 4.5], "Free", _titration(40, 2)),
    ("competition", COMP, [5.0, 3.0], "Free", _titration(40, 3)),
    ("large constants", HG2, [11.0, 20.0], "Free", _titration(40, 2)),
    ("tiny concentrations", HG2, [4.0, 7.0], "Free", _titration(40, 2, g_max=4e-9, h=1e-9)),
    ("step by step", HG2, [4.0, 3.0], "Step by step", _titration(40, 2)),
    ("non-cooperative", HG2, [4.0], "Non-cooperative", _titration(40, 2)),
    ("zero totals", HG2, [4.0, 7.0], "Free",
     np.vstack([_titration(20, 2), np.zeros((3, 2)), np.column_stack([np.zeros(5), np.linspace(1e-4, 1e-3, 5)])])),
    ("protonation (signed balance)", PROT, [9.0, 14.0, -14.0], "Free",
     np.column_stack([np.full(30, 1e-3), np.linspace(-1e-3, 3e-3, 30)])),
]


@pytest.mark.parametrize("name,M,k,sett,T", CASES, ids=[c[0] for c in CASES])
def test_batched_matches_reference(name, M, k, sett, T):
    k = np.asarray(k, float)
    ref = NewtonRaphson(T, M, nas=[], model_sett=sett)
    ref.batched = "off"
    bat = NewtonRaphson(T, M, nas=[], model_sett=sett)
    bat.batched = "on"
    C0, F0 = ref.concentraciones(k)
    C1, F1 = bat.concentraciones(k)
    assert F1.shape == F0.shape and C1.shape == C0.shape
    assert np.array_equal(F0 == 0.0, F1 == 0.0), "exact zeros must coincide"
    for F in (F0, F1):
        rep = balance_report(M, T, F, rtol=1e-9)
        assert rep["valid"], rep
    nz = F0 > 0
    rel = np.abs(F1 - F0)[nz] / F0[nz]
    assert rel.max() < 1e-7, (name, rel.max())
    st = bat.batch_stats
    assert st["batched_points"] + st["reference_points"] == T.shape[0]
    if name.startswith("zero"):
        assert st["reference_reasons"]["non-positive total"] == 9   # zero guest, zero rows, zero host


def test_auto_threshold_and_off():
    T = _titration(5, 2)
    s = NewtonRaphson(T, HG, nas=[], model_sett="Free")
    s.concentraciones(np.array([4.0]))
    assert s.batch_stats is None                     # 5 points: per-point path
    s = NewtonRaphson(_titration(40, 2), HG, nas=[], model_sett="Free")
    s.concentraciones(np.array([4.0]))
    assert s.batch_stats["batched_points"] == 39     # first point (zero guest) -> reference


def test_hard_points_fall_back_to_reference(monkeypatch):
    """A point the batch gives up on is solved by the reference path, never approximated."""
    import hmfit_core.solvers.batched_newton as BN
    real = BN.solve_batch

    def give_up_on_odd(M, logK, T, **kw):
        f, sp, done, it, reasons = real(M, logK, T, **kw)
        done[1::2] = False
        sp[1::2] = np.nan
        for i in range(1, T.shape[0], 2):
            reasons[i] = "line search not accepted"
        return f, sp, done, it, reasons
    monkeypatch.setattr(BN, "solve_batch", give_up_on_odd)
    T = _titration(30, 2)
    s = NewtonRaphson(T, HG2, nas=[], model_sett="Free")
    s.batched = "on"
    _, F = s.concentraciones(np.array([4.0, 7.0]))
    assert np.isfinite(F).all() and balance_report(HG2, T, F, rtol=1e-9)["valid"]
    assert s.batch_stats["reference_reasons"]["line search not accepted"] == 14


def test_failed_reference_point_still_raises():
    from hmfit_core.solvers.speciation_core import SpeciationError
    s = NewtonRaphson(_titration(20, 2), HG, nas=[], model_sett="Free")
    s.batched = "on"
    with pytest.raises(SpeciationError):
        s.concentraciones(np.array([np.inf]))
