"""Phase 6: full-refit bootstrap accounting (requested/executed/converged/valid/discarded, reasons,
optimizers, seed, refit strategy, failure-side test)."""
from __future__ import annotations

import numpy as np
import pytest

from hmfit_core.utils.errors import bootstrap_full_refit, failure_side_test


def _make(rng, wild="rademacher"):
    return rng.normal(size=3)


def _refit_factory(fail_when, converge=True):
    def refit(data, theta0, max_iter=30, tol=1e-8):
        theta = theta0 + data[:2]
        if fail_when(theta):
            return theta0, False, {"failure_reason": "optimizer_not_converged", "optimizer_success": False,
                                   "theta_at_failure": theta.tolist(), "optimizer_requested": "trf",
                                   "optimizer_used": "trf"}
        return theta, True, {"optimizer_success": converge, "optimizer_requested": "trf", "optimizer_used": "trf"}
    return refit


def test_accounting_is_complete_and_consistent():
    out = bootstrap_full_refit(np.zeros(2), _make, _refit_factory(lambda t: t[0] > 1.0), 200, seed=5)
    assert out["n_requested"] == 200 and out["n_executed"] == 200
    assert out["n_valid"] + out["n_discarded"] == 200 == out["n_attempted"]
    assert out["n_valid"] == out["n_success"] and out["n_discarded"] == out["n_fail"]
    assert out["discard_reasons"] == {"optimizer_not_converged": out["n_discarded"]}
    assert out["n_converged"] == out["n_valid"]
    assert out["optimizers_used"] == {"trf": 200} and out["seed"] == 5
    assert "conditional on the selected minimum" in out["refit_strategy"]
    assert len(out["replicates"]) == 200 and out["failure_fraction"] == pytest.approx(out["n_discarded"] / 200)
    # failures are the upper tail of parameter 1: flagged as concentrated, with a bias warning
    side = {r["parameter"]: r for r in out["failure_side_test"]}
    assert side[0]["concentrated"] and side[0]["fraction_above"] == 1.0
    assert any("one side of parameter 1" in n for n in out["quality_notes"])


def test_random_failures_are_not_flagged_and_seed_reproduces():
    flags = iter(np.random.default_rng(1).random(10_000) < 0.15)
    out = bootstrap_full_refit(np.zeros(2), _make, _refit_factory(lambda t: next(flags)), 300, seed=9)
    assert out["n_discarded"] > 10
    assert not any(r["concentrated"] for r in out["failure_side_test"])
    flags = iter(np.random.default_rng(1).random(10_000) < 0.15)
    again = bootstrap_full_refit(np.zeros(2), _make, _refit_factory(lambda t: next(flags)), 300, seed=9)
    np.testing.assert_array_equal(out["samples"], again["samples"])


def test_valid_but_unconverged_replicates_are_counted():
    out = bootstrap_full_refit(np.zeros(2), _make, _refit_factory(lambda t: False, converge=False), 20, seed=0)
    assert out["n_valid"] == 20 and out["n_converged"] == 0 and out["n_valid_unconverged"] == 20
    assert any("did not report convergence" in n for n in out["quality_notes"])


def test_failure_side_test_needs_enough_failures():
    assert failure_side_test(np.zeros((50, 2)), np.ones((3, 2))) == []
