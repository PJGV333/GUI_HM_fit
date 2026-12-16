"""Schema v2 of the optimization validation: six separate assessments.

Each case builds a residual/Jacobian pair with a known property and checks that
the assessments, the overall status and the text/XLSX rows agree.
"""
from __future__ import annotations

import numpy as np
import pytest

from hmfit_core.optimization.validation import (
    GN_DCHI2_TOL, WEAK_SE_LOG10, assess_point, build_optimization_validation, identifiability,
    upgrade_validation, validation_rows, validation_text)

SCI_OK = {"speciation_converged": True, "mass_balance_valid": True, "inner_solver_converged": True,
          "physical_solution_valid": True}


class FakeModel:
    def __init__(self, r, J, data_norm=None):
        self.r, self.J = np.asarray(r, float), np.asarray(J, float)
        if data_norm is not None:
            self.data_norm = data_norm

    def residual_jacobian(self, theta):
        return self.r, self.J, {"jacobian_source": "analytic"}


def _stationary(J, rng, scale=1.0):
    """A residual orthogonal to range(J): an exact first-order stationary point."""
    r = rng.normal(scale=scale, size=J.shape[0])
    return r - J @ np.linalg.lstsq(J, r, rcond=None)[0]


def _validate(model, theta, bounds, fixed, *, dof, sci=SCI_OK, **kw):
    pc = assess_point(model, theta, bounds, fixed, dof=dof, names=[f"K{i + 1}" for i in range(len(theta))])
    v = build_optimization_validation(
        scientific_status=sci, optimizer_success=kw.pop("optimizer_success", True), rms_start=1.0,
        rms_final=kw.pop("rms_final", 0.5), theta_start=np.zeros(len(theta)) - 1, theta_final=theta, bounds=bounds,
        fixed_mask=fixed, search_strategy=kw.pop("strategy", "local"), requested_optimizer="trf",
        actual_optimizer="trf", jacobian_source="analytic", point_check=pc,
        uncertainty_status=kw.pop("uncertainty_status", None), **kw)
    # the human-readable and tabular forms are built from the same dictionary
    text = validation_text(v)
    rows = dict(validation_rows(v))
    assert rows["overall_status"] == v["overall_status"] == rows["validation_status"]
    assert v["overall_status"].replace("_", " ").upper() in text.splitlines()[0]
    return v


@pytest.fixture
def rng():
    return np.random.default_rng(20261215)


def test_full_rank_stationary_point_is_locally_verified(rng):
    J = rng.normal(size=(60, 3)) * 0.05
    r = _stationary(J, rng, 1e-3)
    v = _validate(FakeModel(r, J), np.array([2.0, 3.0, 4.0]), [(0, 9)] * 3, [False] * 3, dof=40)
    a = v["assessments"]
    assert a["local_optimality"]["status"] == "first_order_satisfied"
    assert a["identifiability"]["status"] == "identifiable" and a["identifiability"]["practical"] == "assessed"
    assert a["uncertainty"]["status"] == "linearized"
    assert a["alternative_minima"]["status"] == "not_assessed"        # single start: not a favourable claim
    assert v["overall_status"] == "locally_verified"
    assert "global" in a["local_optimality"]["scope"]                   # scope stated, never certified


def test_null_column_with_orthogonal_residual_is_not_reported_as_verified(rng):
    """The reported defect: stationary, but one constant has no effect."""
    J = rng.normal(size=(60, 3))
    J[:, 1] = 0.0
    r = _stationary(J, rng, 1e-3)
    v = _validate(FakeModel(r, J), np.array([2.0, 3.0, 4.0]), [(0, 9)] * 3, [False] * 3, dof=40)
    a = v["assessments"]
    assert a["local_optimality"]["status"] == "first_order_satisfied"     # the fit is converged ...
    assert a["identifiability"]["status"] == "not_identifiable"           # ... the constants are not determined
    assert a["identifiability"]["undetermined_parameters"] == ["K2"]
    assert a["identifiability"]["scaled_condition"] == float("inf")
    assert a["uncertainty"]["status"] == "not_available"
    assert v["overall_status"] == "locally_verified_with_limitations"
    assert v["validation_status"] != "locally_verified"
    assert any("identifiability" in lim for lim in v["limitations"])


def test_linearly_dependent_columns_name_the_undetermined_constants(rng):
    J = rng.normal(size=(60, 3))
    J[:, 2] = 2.0 * J[:, 0]
    r = _stationary(J, rng, 1e-3)
    v = _validate(FakeModel(r, J), np.array([2.0, 3.0, 4.0]), [(0, 9)] * 3, [False] * 3, dof=40)
    ident = v["assessments"]["identifiability"]
    assert ident["structural"] == "not_identifiable" and ident["rank"] == 2
    assert ident["undetermined_parameters"] == ["K1", "K3"]
    assert v["overall_status"] == "locally_verified_with_limitations"


def test_weakly_identifiable_constant_is_flagged_by_its_linearized_se(rng):
    J = rng.normal(size=(60, 2))
    J[:, 1] = J[:, 0] + 1e-3 * rng.normal(size=60)        # nearly collinear: large SE, modest condition
    r = _stationary(J, rng, 0.05)
    ident = identifiability(J, np.ones(2, bool), r=r, dof=50)
    assert ident["structural"] == "identifiable" and ident["scaled_condition"] < 1e8
    assert max(ident["se_linearized"].values()) > WEAK_SE_LOG10
    v = _validate(FakeModel(r, J), np.array([2.0, 3.0]), [(0, 9)] * 2, [False] * 2, dof=50)
    assert v["identifiability_status"] == "weakly_identified"
    assert v["uncertainty_status"] == "unreliable"
    assert v["overall_status"] == "locally_verified_with_limitations"


def test_poorly_conditioned_but_full_rank(rng):
    J = rng.normal(size=(60, 2))
    J[:, 1] = J[:, 0] + 1e-10 * rng.normal(size=60)
    ident = identifiability(J, np.ones(2, bool))
    assert ident["structural"] == "identifiable" and ident["status"] == "poorly_conditioned"


def test_fixed_constants_do_not_enter_identifiability_or_the_first_order_test(rng):
    J = rng.normal(size=(60, 3)) * 0.05
    J[:, 2] = 0.0                                              # a fixed constant may have any column
    r = _stationary(J[:, :2], rng, 1e-3) + 0.5 * rng.normal(size=60) * 0  # stationary for the free ones
    v = _validate(FakeModel(r, J), np.array([2.0, 3.0, 4.0]), [(0, 9)] * 3, [False, False, True], dof=40)
    ident = v["assessments"]["identifiability"]
    assert ident["n_free"] == 2 and ident["status"] == "identifiable" and "K3" not in ident["se_linearized"]
    assert v["overall_status"] == "locally_verified"


def test_constant_held_by_an_active_bound(rng):
    J = rng.normal(size=(60, 2)) * 0.05
    r = _stationary(J[:, :1], rng, 1e-3)
    J[:, 1] = J[:, 1] + 0.5 * r / np.linalg.norm(r)            # gradient J2^T r > 0 at the lower bound
    theta = np.array([2.0, 0.0])
    v = _validate(FakeModel(r, J), theta, [(0, 9), (0, 9)], [False, False], dof=40)
    lo = v["assessments"]["local_optimality"]
    assert lo["status"] == "first_order_satisfied" and lo["held_by_active_bound"] == [1]
    assert "K2" not in v["assessments"]["identifiability"]["se_linearized"]
    assert v["uncertainty_status"] == "unreliable"             # SE at a bound is not valid
    assert v["overall_status"] == "locally_verified_with_limitations"
    # the same point with the bound pushing the other way is not stationary
    v2 = _validate(FakeModel(-r, J), theta, [(0, 9), (0, 9)], [False, False], dof=40)
    assert v2["assessments"]["local_optimality"]["status"] == "first_order_not_satisfied"
    assert v2["overall_status"] == "not_verified"


def test_no_residual_degrees_of_freedom(rng):
    J = rng.normal(size=(6, 2))
    r = _stationary(J, rng, 1e-3)
    v = _validate(FakeModel(r, J), np.array([2.0, 3.0]), [(0, 9)] * 2, [False] * 2, dof=0)
    assert v["assessments"]["local_optimality"]["status"] == "not_assessed"
    assert v["local_optimality_verified"] is None
    assert v["uncertainty_status"] == "not_available"
    assert v["assessments"]["identifiability"]["practical"] == "not_assessed"
    assert v["overall_status"] == "not_verified"


def test_unknown_dof_is_flagged_not_invented(rng):
    J = rng.normal(size=(60, 2))
    r = _stationary(J, rng, 1e-3)
    pc = assess_point(FakeModel(r, J), np.array([2.0, 3.0]), [(0, 9)] * 2, [False] * 2, dof=None)
    assert pc["residual_dof"] == 58 and "not counted" in pc["residual_dof_source"]


def test_uncertainty_not_validated_for_the_estimator(rng):
    J = rng.normal(size=(60, 2)) * 0.05
    r = _stationary(J, rng, 1e-3)
    v = _validate(FakeModel(r, J), np.array([2.0, 3.0]), [(0, 9)] * 2, [False] * 2, dof=40,
                  uncertainty_status="not_validated_for_constrained_smoothed_estimator")
    assert v["uncertainty_status"] == "not_validated"
    assert v["assessments"]["uncertainty"]["technique_status"].startswith("not_validated")
    assert v["overall_status"] == "locally_verified_with_limitations"


def test_invalid_mass_balance_and_speciation_failure_are_failures_not_limitations(rng):
    J = rng.normal(size=(60, 2)) * 0.05
    r = _stationary(J, rng, 1e-3)
    bad_balance = dict(SCI_OK, mass_balance_valid=False)
    v = _validate(FakeModel(r, J), np.array([2.0, 3.0]), [(0, 9)] * 2, [False] * 2, dof=40, sci=bad_balance)
    assert v["assessments"]["feasibility"]["status"] == "failed" and v["overall_status"] == "failed"
    assert v["uncertainty_status"] == "not_available"
    bad_spec = dict(SCI_OK, speciation_converged=False, mass_balance_valid=None)
    v = _validate(FakeModel(r, J), np.array([2.0, 3.0]), [(0, 9)] * 2, [False] * 2, dof=40, sci=bad_spec)
    assert v["overall_status"] == "failed"
    assert "final speciation did not converge" in v["assessments"]["feasibility"]["reasons"]


def test_unassessed_feasibility_is_not_favourable(rng):
    J = rng.normal(size=(60, 2)) * 0.05
    r = _stationary(J, rng, 1e-3)
    v = _validate(FakeModel(r, J), np.array([2.0, 3.0]), [(0, 9)] * 2, [False] * 2, dof=40, sci={})
    assert v["assessments"]["feasibility"]["status"] == "not_assessed"
    assert v["overall_status"] == "not_verified"


def test_numerical_failure_is_distinguished_from_statistical_limitation(rng):
    J = rng.normal(size=(60, 2)) * 0.05
    r = rng.normal(size=60)                                   # not stationary
    v = _validate(FakeModel(r, J), np.array([2.0, 3.0]), [(0, 9)] * 2, [False] * 2, dof=40,
                  optimizer_success=False, rms_final=2.0)
    assert v["assessments"]["numerical_convergence"]["status"] == "failed" and v["overall_status"] == "failed"
    # optimizer flag false but the point is stationary and improved: accepted with a warning
    r = _stationary(J, rng, 1e-3)
    v = _validate(FakeModel(r, J), np.array([2.0, 3.0]), [(0, 9)] * 2, [False] * 2, dof=40,
                  optimizer_success=False)
    assert v["assessments"]["numerical_convergence"]["status"] == "passed_with_warnings"
    assert v["overall_status"] == "locally_verified"


def test_alternative_minima(rng):
    J = rng.normal(size=(60, 2)) * 0.05
    r = _stationary(J, rng, 1e-3)
    v = _validate(FakeModel(r, J), np.array([2.0, 3.0]), [(0, 9)] * 2, [False] * 2, dof=40, strategy="multistart",
                  alternatives=[{"theta": [5.0, 1.0], "delta_chi2": 0.4}, {"theta": [7.0, 1.0], "delta_chi2": 9.0}],
                  explored_multiple_starts=True)
    alt = v["assessments"]["alternative_minima"]
    assert alt["status"] == "found" and alt["count"] == 1 and v["alternative_solution_found"] is True
    assert v["uncertainty_status"] == "unreliable"
    assert v["overall_status"] == "locally_verified_with_limitations"
    v = _validate(FakeModel(r, J), np.array([2.0, 3.0]), [(0, 9)] * 2, [False] * 2, dof=40, strategy="multistart",
                  alternatives=[{"theta": [7.0, 1.0], "delta_chi2": 9.0}], explored_multiple_starts=True)
    assert v["assessments"]["alternative_minima"]["status"] == "none_found"
    assert v["overall_status"] == "locally_verified"


def test_stationary_point_with_undetermined_constants_combination(rng):
    """A sum of two constants is determined, their difference is not."""
    base = rng.normal(size=60)
    J = np.column_stack([base, base, rng.normal(size=60)])
    r = _stationary(J, rng, 1e-3)
    v = _validate(FakeModel(r, J), np.array([2.0, 3.0, 4.0]), [(0, 9)] * 3, [False] * 3, dof=40)
    assert v["local_optimality_verified"] is True
    assert v["assessments"]["identifiability"]["undetermined_parameters"] == ["K1", "K2"]
    assert v["overall_status"] == "locally_verified_with_limitations"


def test_exact_fit_at_round_off_is_first_order_satisfied(rng):
    J = rng.normal(size=(60, 2))
    r = rng.normal(size=60) * 1e-17                           # round-off residual of noise-free data
    pc = assess_point(FakeModel(r, J, data_norm=1.0), np.array([2.0, 3.0]), [(0, 9)] * 2, [False] * 2, dof=40)
    assert pc["local_optimality_status"] == "first_order_satisfied"
    assert "round-off" in pc["local_optimality_reason"]
    # without the data scale the ratio test sees round-off only and fails
    pc = assess_point(FakeModel(r, J), np.array([2.0, 3.0]), [(0, 9)] * 2, [False] * 2, dof=40)
    assert pc["gauss_newton_dchi2"] > GN_DCHI2_TOL


def test_exact_fit_threshold_is_the_calibrated_one(rng):
    """Calibrated round-off factor (docs/LOCAL_OPTIMALITY_CALIBRATION.md section 2): a noise-free
    fit at the speciation solver's precision (~1e-11 relative) is an exact fit; a residual at
    the level of measured noise (1e-4 relative) is never taken for one."""
    J = rng.normal(size=(60, 2))
    r = rng.normal(size=60)
    for rel, exact in ((1e-11, True), (1e-8, True), (1e-4, False)):
        rr = r / np.linalg.norm(r) * rel
        pc = assess_point(FakeModel(rr, J, data_norm=1.0), np.array([2.0, 3.0]), [(0, 9)] * 2, [False] * 2, dof=40)
        assert ("round-off" in (pc.get("local_optimality_reason") or "")) is exact


def test_schema_v1_dictionaries_are_upgraded():
    v1 = {"schema": "optimization_validation_v1", "validation_status": "verified",
          "identifiability_status": "not_identifiable", "local_optimality_verified": True,
          "alternative_solution_found": None, "diagnostics": {"gauss_newton_dchi2": 1e-6}}
    v2 = upgrade_validation(v1)
    assert v2["schema_version"] == 2 and v2["overall_status"] == "locally_verified_with_limitations"
    assert v2["assessments"]["alternative_minima"]["status"] == "not_assessed"
    assert "LOCALLY VERIFIED WITH LIMITATIONS" in validation_text(v1)
    assert dict(validation_rows(v1))["schema_version"] == "2"
