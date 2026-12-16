"""Solver / optimizer comparative audit (docs/SOLVER_OPTIMIZER_COMPARATIVE_AUDIT.md).

Reproducible checks of the audit's building blocks and of the defects it found.
Defects are strict xfails: they document current behaviour and will flag when
the production code is corrected. Nothing here changes production code.
"""
from __future__ import annotations

import warnings
from decimal import Decimal

import numpy as np
import pytest

from validation import solver_optimizer_audit as A


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def test_nr_and_lm_share_the_speciation_core():
    from hmfit_core.solvers import NewtonRaphson, LevenbergMarquardt, nr_conc, lm_conc, speciation_core
    assert nr_conc.solve_point is speciation_core.solve_point
    assert lm_conc.solve_point is speciation_core.solve_point
    M = A.spec_model("HG+HG2+H2G")
    T = np.array([[1e-3, 2e-3], [1e-6, 5e-3], [1e-3, 1e-9]])
    lk = [8.0, 15.0, 13.0]
    _, c_nr = NewtonRaphson(T, M, nas=[], model_sett="Free").concentraciones(lk)
    _, c_lm = LevenbergMarquardt(T, M, nas=[], model_sett="Free").concentraciones(lk)
    c_nr, c_lm = np.asarray(c_nr), np.asarray(c_lm)
    assert np.max(np.abs(c_nr - c_lm) / np.maximum(c_nr, 1e-300)) < 1e-9


def test_independent_speciation_matches_50_digit_reference():
    from validation.speciation_campaign import reference
    for sc in ("M4", "M5", "M6", "M7b"):
        d = A.make_data(sc)
        lb = A.species_logbeta(d["model"], A.SCENARIOS[sc]["log_beta"])
        for p in (0, len(d["c_tot"]) // 2, len(d["c_tot"]) - 1):
            ref = reference(d["model"]["M"], 10.0 ** lb, d["c_tot"][p])
            for x, r in zip(d["C_true"][p], ref):
                if r == 0:
                    assert x == 0
                else:
                    assert float(abs(Decimal(repr(float(x))) - r) / r) < 1e-12


def test_every_optimizer_evaluates_the_same_objective():
    data = A.model_dataset("M2-neg", "low", 0)
    box = A._box(data["model"])
    x0 = A.start_vectors("M2-neg")["manual"]
    for opt in ("powell", "nelder-mead", "l-bfgs-b"):
        r = A.prod_fit(data, opt, x0, box, keep_calls=True)
        f = A.prod_objective(data)
        for theta, v in r["calls"][:: max(1, len(r["calls"]) // 5)]:
            assert float(f(theta)) == v


def test_production_objective_agrees_with_independent_varpro():
    data = A.model_dataset("M4", "low", 0)
    ref = A.RefModel(data)
    f = A.prod_objective(data)
    th = np.asarray(A.SCENARIOS["M4"]["log_beta"]) + 0.3
    F = ref.F(th)
    assert abs(float(f(th)) ** 2 * data["y"].size - F) / F < 1e-7


def test_direct_single_start_equals_run_spectroscopy():
    import tempfile
    from pathlib import Path
    import pandas as pd
    from validation import unprocessed_spectroscopy as U
    d1 = U.make_dataset(dict(kind="synthetic", design="A", log_beta=3.0, sigma=2e-4, noise_seed=A.seed_of(82)))
    with tempfile.TemporaryDirectory() as td:
        pth = Path(td) / "c.xlsx"
        U.write_xlsx(d1, pth)
        y = pd.read_excel(pth, "Spectra", header=0, index_col=0).to_numpy().T
        c = pd.read_excel(pth, "Conc").to_numpy()
    data = A.make_data_1to1(3.0, 2e-4, None)
    data["y"], data["c_tot"] = y, c
    a = A.e2e_fit(d1, "powell", 1.7, (0.0, 6.0))
    b = A.prod_fit(data, "powell", [1.7], [(0.0, 6.0)])
    assert a["theta"] == b["theta"]


@pytest.mark.xfail(strict=True, reason="AUDIT DEFECT: CG and BFGS drop the user's bounds (SciPy RuntimeWarning only); "
                                       "HM Fit returns a constant outside the box")
@pytest.mark.parametrize("opt", ["cg", "bfgs"])
def test_cg_bfgs_respect_user_bounds(opt):
    data = A.make_data_1to1(4.0, 0.0, None)
    r = A.prod_fit(data, opt, [3.0], [(0.0, 3.5)])
    assert 0.0 <= r["theta"][0] <= 3.5


@pytest.mark.xfail(strict=True, reason="AUDIT DEFECT: SLSQP (absolute ftol=1e-6 on an RMS objective) stops at the "
                                       "start and reports success")
def test_slsqp_moves_from_the_start():
    data = A.make_data_1to1(3.0, 2e-4, A.seed_of(82))
    r = A.prod_fit(data, "slsqp", [1.7], [(0.0, 6.0)])
    assert r["success"]
    assert abs(r["theta"][0] - 1.7) > 0.5


def test_profile_scan_recovers_the_bounded_powell_case():
    """S4 (validation prototype) on the noise-free case where bounded Powell fails from every start."""
    data = A.make_data_1to1(4.0, 0.0, None)
    f = A.prod_objective(data)
    b = A.Budget()
    cands, _ = A.profile_scan(f, [(-1.0, 9.0)], 0.25, 0.137, b)
    th, rms = A._best(cands)
    assert abs(th[0] - 4.0) < 1e-4
    assert b.evals < 120


@pytest.mark.xfail(strict=True, reason="AUDIT DEFECT: absolute gtol/ftol of the gradient methods on an RMS objective; "
                                       "the result depends on the absorbance unit (L-BFGS-B stops at the start)")
def test_l_bfgs_b_is_invariant_to_the_absorbance_scale():
    base = A.model_dataset("M1-lb3", "low", 0)
    box = A._box(base["model"])
    x0 = A.start_vectors("M1-lb3")["manual"]
    th = []
    for scale in (1e-3, 1.0):
        d = dict(base, y=np.asarray(base["y"]) * scale)
        th.append(A.prod_fit(d, "l-bfgs-b", x0, box)["theta"][0])
    assert abs(th[0] - th[1]) < 1e-3


def test_powell_and_nelder_mead_are_invariant_to_the_absorbance_scale():
    base = A.model_dataset("M1-lb3", "low", 0)
    box = A._box(base["model"])
    x0 = A.start_vectors("M1-lb3")["manual"]
    for opt in ("powell", "nelder-mead"):
        th = [A.prod_fit(dict(base, y=np.asarray(base["y"]) * s), opt, x0, box)["theta"][0] for s in (1e-3, 1.0, 1e3)]
        assert max(th) - min(th) < 1e-3
