"""Full-refit bootstrap: Standard / Robust strategies, per-replicate random streams, adaptive
execution (sequential / worker processes), cancellation and the long-run decision.

docs/BOOTSTRAP_STRATEGIES.md, docs/ADAPTIVE_PARALLELISM.md. Functional sizes only (10-20
replicates).
"""
from __future__ import annotations

import pickle

import numpy as np
import pytest

from hmfit_core.compute import replicates as R
from hmfit_core.compute.resources import Hardware, plan_execution, recommended_workers
from hmfit_core.utils.errors import BootstrapCancelled, bootstrap_full_refit


# ----------------------------------------------------------------------------- synthetic problem
def _data(rng, wild="rademacher"):
    return rng.normal(size=2)


def _two_minima_refit(data, theta0, max_iter=30, tol=1e-8):
    """Converges to the minimum of the basin of theta0[0]: basin < 0 -> objective 1.0 (worse),
    basin >= 0 -> objective 0.5. theta0[1] is returned unchanged (a fixed constant)."""
    x0 = np.asarray(theta0, float)
    if x0[0] < 0:
        theta, obj = np.array([-1.0 + 0.01 * data[0], x0[1]]), 1.0
    else:
        theta, obj = np.array([1.0 + 0.01 * data[0], x0[1]]), 0.5
    return theta, True, {"optimizer_success": True, "objective": obj, "start": x0.tolist()}


def _starts_recorder(data, theta0, max_iter=30, tol=1e-8):
    return np.asarray(theta0, float), True, {"optimizer_success": True, "objective": float(np.sum(theta0 ** 2))}


def test_seeded_replicates_do_not_depend_on_order_or_count():
    """Replicate b's data come from its own stream: the first 10 replicates of a 20-replicate run
    equal a 10-replicate run with the same seed."""
    a = bootstrap_full_refit(np.zeros(2), _data, _starts_recorder, 20, seed=3, execution={"policy": "sequential"})
    b = bootstrap_full_refit(np.zeros(2), _data, _starts_recorder, 10, seed=3, execution={"policy": "sequential"})
    np.testing.assert_array_equal(a["samples"][:10], b["samples"])
    assert a["seed_entropy"] == 3 and "spawn_key" in a["seed_policy"]
    assert bootstrap_full_refit(np.zeros(2), _data, _starts_recorder, 5, seed=None)["seed_entropy"] > 0


def test_robust_keeps_the_best_converged_start_and_records_other_minima():
    theta_hat = np.array([-1.0, 7.0])           # the selected minimum is the worse one
    std = bootstrap_full_refit(theta_hat, _data, _two_minima_refit, 12, seed=1)
    assert np.all(std["samples"][:, 0] < 0) and std["strategy"] == "standard" and std["n_starts"] == 1
    rob = bootstrap_full_refit(theta_hat, _data, _two_minima_refit, 12, seed=1, strategy="robust",
                               strategy_options={"bounds": [(-3, 3), (None, None)], "fixed_mask": [False, True],
                                                 "guided_start": [2.0, 0.0]})
    assert rob["strategy"] == "robust" and rob["n_starts"] == 5
    assert np.all(rob["samples"][:, 0] > 0)      # the better minimum, from another start
    assert np.all(rob["samples"][:, 1] == 7.0)   # fixed constant untouched
    assert rob["n_replicates_with_alternative_minima"] == 12 and rob["n_conditional_start_worse"] == 12
    assert any("Robust Bootstrap or profile likelihood" in n for n in rob["quality_notes"])
    rec = rob["replicates"][0]
    labels = [s["label"] for s in rec["starts"]]
    assert labels[:2] == ["theta_hat", "guided"] and len(labels) == 5
    # guided start: fixed constant reset to theta_hat; perturbations: inside the bounds
    assert rec["starts"][1]["theta"][1] == 7.0
    assert all(-3 <= s["theta"][0] <= 3 for s in rec["starts"])
    # same seed -> same data in both strategies (paired comparison)
    np.testing.assert_allclose(np.abs(std["samples"][:, 0] + 1.0), np.abs(rob["samples"][:, 0] - 1.0))


def test_robust_starts_are_deterministic_and_respect_fixed_parameters():
    common = dict(seed=4, strategy="robust", strategy_options={"bounds": [(0, 1), (0, 1)], "fixed_mask": [True, False]})
    a = bootstrap_full_refit(np.array([0.5, 0.5]), _data, _starts_recorder, 10, **common)
    b = bootstrap_full_refit(np.array([0.5, 0.5]), _data, _starts_recorder, 10, **common)
    for ra, rb in zip(a["replicates"], b["replicates"]):
        assert [s["theta"] for s in ra["starts"]] == [s["theta"] for s in rb["starts"]]
        for s in ra["starts"]:
            assert s["theta"][0] == 0.5 and 0 <= s["theta"][1] <= 1


def test_unconverged_replicates_are_discarded_not_replaced():
    def refit(data, theta0, max_iter=30, tol=1e-8):
        bad = data[0] > 0
        return theta0 + 1, not bad, ({"failure_reason": "optimization_failed", "optimizer_success": False}
                                     if bad else {"optimizer_success": True})
    out = bootstrap_full_refit(np.zeros(2), _data, refit, 20, seed=2)
    assert out["n_valid"] + out["n_discarded"] == 20 and out["n_discarded"] > 0
    assert out["discard_reasons"] == {"optimization_failed": out["n_discarded"]}
    assert out["samples"].shape[0] == out["n_valid"]


def test_cancel_and_long_run_decisions():
    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] > 3
    with pytest.raises(BootstrapCancelled):
        bootstrap_full_refit(np.zeros(2), _data, _starts_recorder, 20, seed=1, cancel_cb=cancel)

    old = R.ETA_CONFIRM_SECONDS
    R.ETA_CONFIRM_SECONDS = -1.0                 # every run "needs" a decision
    try:
        full = bootstrap_full_refit(np.zeros(2), _data, _starts_recorder, 20, seed=8,
                                    confirm_cb=lambda est: {"action": "continue"})
        red = bootstrap_full_refit(np.zeros(2), _data, _starts_recorder, 20, seed=8,
                                   confirm_cb=lambda est: {"action": "reduce", "n": 12})
        assert red["n_requested"] == 12 and red["n_requested_initially"] == 20
        np.testing.assert_array_equal(red["samples"], full["samples"][:12])
        assert any("reduced from 20 to 12" in n for n in red["quality_notes"])
        for action in ("cancel", "change_strategy"):
            with pytest.raises(BootstrapCancelled) as exc:
                bootstrap_full_refit(np.zeros(2), _data, _starts_recorder, 20, seed=8,
                                     confirm_cb=lambda est, a=action: {"action": a})
            assert exc.value.reason == {"cancel": "cancelled"}.get(action, action)
    finally:
        R.ETA_CONFIRM_SECONDS = old


@pytest.mark.parametrize("physical,expected", [(1, 1), (2, 1), (4, 3), (6, 5), (8, 7), (16, 15)])
def test_recommended_workers_follow_the_core_count(physical, expected):
    hw = Hardware(logical_cpus=2 * physical, available_cpus=2 * physical, physical_cores=physical,
                  physical_cores_source="test", memory_available_mb=64_000.0, memory_total_mb=64_000.0)
    assert recommended_workers(hw) == expected


def test_execution_plan_policies():
    hw = Hardware(8, 8, 4, "test", 16_000.0, 16_000.0)
    assert plan_execution(200, 0.002, hw=hw).workers == 1                     # 0.4 s: no pool
    assert plan_execution(200, 0.5, hw=hw).workers == 3                       # 100 s: 3 workers
    assert plan_execution(200, 0.5, policy="sequential", hw=hw).workers == 1
    assert plan_execution(200, 0.5, policy="manual", manual_workers=64, hw=hw).workers == 8
    low_mem = Hardware(8, 8, 4, "test", 700.0, 1000.0)
    assert plan_execution(200, 0.5, hw=low_mem).workers == 1                  # memory cap
    with pytest.raises(ValueError):
        plan_execution(10, 1.0, policy="fast", hw=hw)


def test_blas_environment_is_restored():
    import os
    before = {k: os.environ.get(k) for k in R.BLAS_ENV}
    with R.single_thread_blas_env(1):
        assert all(os.environ[k] == "1" for k in R.BLAS_ENV)
    assert {k: os.environ.get(k) for k in R.BLAS_ENV} == before


# ----------------------------------------------------------------------------- acid-base, real refit
@pytest.fixture(scope="module")
def acid_base_context():
    from hmfit_core.acid_base import fit_spectroscopy_acid_base  # noqa: F401 (import check)
    from hmfit_core.run_acid_base import run_acid_base

    rng = np.random.default_rng(5)
    pH = np.linspace(2, 12, 21)
    wl = np.linspace(250, 450, 60)
    pka = np.array([9.0, 5.0])
    h = 10.0 ** -pH
    beta = 10.0 ** np.cumsum(pka)
    frac = np.vstack([np.ones_like(h), beta[0] * h, beta[1] * h * h]).T
    frac /= frac.sum(axis=1, keepdims=True)
    eps = np.vstack([np.exp(-((wl - c) / 30.0) ** 2) for c in (300, 350, 400)])
    Y = frac @ eps + rng.normal(scale=1e-3, size=(pH.size, wl.size))
    run = run_acid_base({"data_type": "spectroscopy", "known_pH": pH.tolist(), "signal_matrix": Y.tolist(),
                         "channel_values": wl.tolist(), "pka_initial": "8.5,5.5", "analyte_concentration": 1e-3,
                         "base_charge": -2, "baseline": False}, progress_cb=lambda m: None)
    ctx = run["errors_context"]
    assert ctx["robust_bootstrap"] is True
    return ctx


def _ab(ctx, cancel_cb=None, **opts):
    from hmfit_core.acid_base_errors import compute_errors_acid_base_from_context
    base = {"method": "bootstrap_full_refit_audit", "B": 12, "seed": 21}
    base.update(opts)
    return compute_errors_acid_base_from_context(ctx, base, cancel_cb=cancel_cb)


def test_acid_base_refit_and_data_are_picklable(acid_base_context):
    from hmfit_core.acid_base_errors import _AcidBaseRefit
    refit = pickle.loads(pickle.dumps(_AcidBaseRefit(acid_base_context)))
    assert callable(refit)


def test_acid_base_results_do_not_depend_on_the_number_of_workers(acid_base_context):
    seq = _ab(acid_base_context, execution_policy="sequential")
    par = _ab(acid_base_context, execution_policy="manual", workers=2)
    s1 = seq["export_frames"]["Bootstrap samples"].to_numpy()
    s2 = par["export_frames"]["Bootstrap samples"].to_numpy()
    np.testing.assert_array_equal(s1, s2)
    acc = par["bootstrap_accounting"]
    assert acc["execution"]["workers"] == 2 and acc["n_valid"] == 12 and acc["strategy"] == "standard"
    assert seq["bootstrap_accounting"]["execution"]["workers"] == 1


def test_acid_base_robust_runs_and_reports(acid_base_context):
    rob = _ab(acid_base_context, bootstrap_strategy="robust")
    acc = rob["bootstrap_accounting"]
    assert acc["strategy"] == "robust" and acc["n_starts"] == 5 and acc["n_valid"] == 12
    assert "Strategy: robust" in rob["summary"]
    # well-identified two-pKa model: every start reaches the same minimum
    assert acc["n_replicates_with_alternative_minima"] == 0


def test_parallel_cancel_stops_the_pool(acid_base_context):
    import time
    state = {"n": 0}

    def cancel():
        state["n"] += 1
        return state["n"] > 12                     # after the pilot, while the pool runs
    t0 = time.monotonic()
    with pytest.raises(BootstrapCancelled):
        _ab(acid_base_context, cancel_cb=cancel, B=200, execution_policy="manual", workers=2,
            bootstrap_strategy="robust")
    assert time.monotonic() - t0 < 30


# ----------------------------------------------------------------------------- spectroscopy, real refit
def test_spectroscopy_refit_core_is_picklable_and_worker_independent(tmp_path):
    from test_phase2_weights import _cfg, _quiet, _spectro_fixture

    from hmfit_core import run_spectroscopy
    from hmfit_core.processors.spectroscopy_refit import SpectroscopyRefit
    from hmfit_core.utils.errors import make_wild_data_star_fn

    path, Y = _spectro_fixture(tmp_path, n_points=8, n_lam=9, seed=5)
    out = _quiet(run_spectroscopy, _cfg(path, {}))["export_data"]
    ctx = {"C_T": out["C_T"], "modelo_solver": out["modelo"], "weights": out["weights"], "non_abs_species": [],
           "algorithm": "Newton-Raphson", "model_settings": "Free", "optimizer": "powell", "bounds": [(0.0, 6.0)],
           "eps_solver_mode": "soft_penalty", "refit_from_data": lambda *a, **k: None}
    refit = pickle.loads(pickle.dumps(SpectroscopyRefit(ctx)))
    k_hat = np.asarray(out["k"], float)
    theta, ok, info = refit(np.asarray(out["Y"]), k_hat, max_iter=100, tol=1e-9)
    assert ok and info["final_rms"] >= 0
    np.testing.assert_allclose(theta, k_hat, atol=2e-5, rtol=0)
    star = make_wild_data_star_fn(np.asarray(out["yfit"]), np.asarray(out["Y"]), point_axis=1)
    pickle.dumps(star)
    common = dict(seed=13, max_iter=100, tol=1e-9)
    seq = bootstrap_full_refit(k_hat, star, refit, 12, execution={"policy": "sequential"}, **common)
    par = bootstrap_full_refit(k_hat, star, refit, 12, execution={"policy": "manual", "workers": 2}, **common)
    np.testing.assert_array_equal(seq["samples"], par["samples"])
    assert par["execution"]["workers"] == 2 and seq["n_valid"] == 12
    rob = bootstrap_full_refit(k_hat, star, refit, 10, strategy="robust",
                               strategy_options={"bounds": [(0.0, 6.0)]}, **common)
    assert rob["n_starts"] == 5 and rob["n_valid"] == 10
    np.testing.assert_allclose(rob["samples"], seq["samples"][:10], atol=1e-4)


# ----------------------------------------------------------------------------- GUI defaults
def test_error_panel_defaults_keep_custom_replicates_and_gate_robust():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from hmfit_gui_qt.widgets.error_analysis_widget import ErrorAnalysisWidget

    app = QApplication.instance() or QApplication([])  # noqa: F841
    w = ErrorAnalysisWidget(lambda payload, **k: {})
    combo = w.combo_error_method
    assert combo.currentData() == "analytic"                      # analytical covariance by default

    def select(key):
        combo.setCurrentIndex(combo.findData(key))
    select("bootstrap_linear")
    assert w.spin_error_b.value() == 1000
    select("bootstrap_onestep")
    assert w.spin_error_b.value() == 500
    select("bootstrap_full_refit_audit")
    assert w.spin_error_b.value() == 200
    assert w.combo_error_strategy.currentData() == "standard"     # Robust is never selected for the user
    w.spin_error_b.setValue(321)                                  # custom value survives method changes
    select("bootstrap_linear")
    assert w.spin_error_b.value() == 321
    select("bootstrap_full_refit_audit")
    assert w.spin_error_b.value() == 321

    robust_item = w.combo_error_strategy.model().item(w.combo_error_strategy.findData("robust"))
    w.set_errors_context({"technique": "nmr", "param_names": ["K1"]})
    assert not robust_item.isEnabled()
    w.set_errors_context({"analysis_kind": "spectroscopy", "robust_bootstrap": True, "parameter_names": ["pKa1"]})
    assert robust_item.isEnabled()
    w.combo_error_strategy.setCurrentIndex(w.combo_error_strategy.findData("robust"))
    w.combo_error_execution.setCurrentIndex(w.combo_error_execution.findData("manual"))
    opts = w._collect_errors_options()
    assert opts["bootstrap_strategy"] == "robust" and opts["execution_policy"] == "manual" and opts["workers"] >= 1
    w.set_errors_context({"technique": "nmr", "param_names": ["K1"]})
    assert w.combo_error_strategy.currentData() == "standard"
