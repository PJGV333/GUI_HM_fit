"""Unprocessed-spectroscopy audit (docs/UNPROCESSED_SPECTROSCOPY_AUDIT.md).

Checks the independent simulator and reference estimator, that the OLS
configuration of HM Fit is effectively unprocessed, that HM Fit agrees with
the reference, and records (strict xfail) the bounded-Powell defect found by
the audit, so that a fix is noticed.
"""
import warnings

import numpy as np
import pytest

import validation.unprocessed_spectroscopy as U


def _data(sigma=0.0, seed=None, log_beta=3.0, design="A"):
    return U.make_dataset(dict(kind="synthetic", design=design, log_beta=log_beta, sigma=sigma,
                               noise_seed=None if seed is None else U._seed(99, seed)))


@pytest.mark.parametrize("log_beta,design", [(-1.0, "A"), (3.0, "A"), (7.0, "A"), (12.0, "A"), (7.0, "B")])
def test_closed_form_speciation_matches_50_digit_arithmetic(log_beta, design):
    h, g = U.design_totals(design, min(log_beta, 9.0))
    C = U.conc_1to1(h, g, log_beta)
    err, bal = U.mp_check(h, g, log_beta, C)
    assert err < 1e-14 and bal < 1e-14


def test_reference_estimator_recovers_noise_free_constant_exactly():
    d = _data()
    r = U.Reference(d["y"], d["c_tot"]).fit(0.0, 6.0)
    assert abs(r["log_beta"] - 3.0) < 1e-12
    assert r["grid_interior_minima"] == 1
    np.testing.assert_allclose(r["E"], d["eps"], rtol=0, atol=1e-9 * np.abs(d["eps"]).max())
    assert r["dof"] == 310 - 93 - 1 and r["joint_rank"] == r["joint_params"] == 94


def test_ols_configuration_is_effectively_unprocessed(tmp_path):
    d = _data(2e-4, 1)
    row = U.run_hmfit(d, 1.0, (0.0, 6.0), tmp_path, audit=True)
    eff, chk = row["audit"]["effective"], row["audit"]["checks"]
    assert eff["baseline_vals_max_abs"] == 0.0 and eff["baseline_meta"]["mode"] == "off"
    assert eff["weights_min"] == eff["weights_max"] == 1.0
    assert eff["lower_bound"] is None and eff["mu"] == 0.0 and eff["alpha_smooth"] == 0.0
    assert eff["regularization"]["mu_effective"] == 0.0 and eff["regularization"]["alpha_effective"] == 0.0
    assert chk["all_channels"] and chk["A_exp_used_equals_A_exp_raw"] and chk["Y_fit_equals_Y_raw"]
    # the XLSX writer keeps 16 significant digits: at most ~1 ulp from the generated data
    assert chk["Y_raw_minus_input_max_rel"] < 1e-15
    assert chk["A_solver_vs_lstsq_max_rel"] < 1e-12
    assert chk["A_solver_negative_entries"] > 0          # no clipping, no bounds
    assert chk["mu_penalty_term"] == 0.0
    assert abs(chk["rms_reported_minus_recomputed"]) < 1e-15


def test_hmfit_agrees_with_independent_reference_on_noisy_data(tmp_path):
    for seed in (2, 3):
        d = _data(2e-4, seed)
        hm = U.run_hmfit(d, 4.5, (0.0, 6.0), tmp_path)
        ref = U.Reference(d["y"], d["c_tot"]).fit(0.0, 6.0)
        # Powell's default tolerance bounds the agreement (audit: <= 2e-5)
        assert abs(hm["log_beta"] - ref["log_beta"]) < 5e-5
        assert abs(hm["se"] / ref["se_full"] - 1.0) < 1e-3


def test_unconstrained_absorptivities_absorb_the_golden_drift_exactly():
    spec = dict(kind="golden", seed=1002, unit_power=0, tail_noise=0.0)
    c2 = U.make_dataset(dict(spec, component="C2"))
    c3 = U.make_dataset(dict(spec, component="C3"))
    r2 = U.Reference(c2["y"], c2["c_tot"]).fit(0.0, 6.0)
    r3 = U.Reference(c3["y"], c3["c_tot"]).fit(0.0, 6.0)
    assert abs(r2["log_beta"] - r3["log_beta"]) < 1e-9
    np.testing.assert_allclose(r3["E"] - r2["E"], np.repeat(U.DRIFT_COEF_M[:, None], 31, axis=1), atol=1e-6)


def test_gui_ols_settings_reproduce_the_api_fit():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from hmfit_core import run_spectroscopy
    from hmfit_gui_qt.tabs.spectroscopy_tab import SpectroscopyTab
    app = QApplication.instance() or QApplication([])
    path = U.OUT / "gui_examples" / "E1_noise_2e-4.xlsx"
    cfg = U.hm_config(path, 1.0, (0.0, 6.0))
    cfg.pop("weights_matrix")
    tab = SpectroscopyTab()
    tab.load_config(cfg)
    app.processEvents()
    gui_cfg = tab._collect_config()
    gui_cfg["render_graphs"] = False
    for key in ("baseline_mode", "weighting_mode", "efa_enabled", "eps_solver_mode", "mu", "delta_mode",
                "alpha_smooth", "channels_raw", "multi_start_runs", "optimizer", "algorithm", "model_settings"):
        assert gui_cfg[key] == cfg[key], key
    a = U._quiet(run_spectroscopy, gui_cfg)["export_data"]
    b = U._quiet(run_spectroscopy, cfg)["export_data"]
    assert a["k"] == b["k"] and a["SE_log10K"] == b["SE_log10K"]
    assert a["regularization"]["convention"] == "legacy"


@pytest.mark.xfail(strict=True, reason=(
    "Known defect (audit, Phase 6): with a finite box SciPy's Powell line search spans the whole "
    "feasible segment, misses the narrow basin at log beta = 4 (design A) and stops in a false "
    "local minimum; HM Fit then reports a 'valid' result. Remove the xfail when fixed."))
def test_bounded_powell_recovers_noise_free_log_beta_4(tmp_path):
    warnings.simplefilter("ignore")
    d = _data(log_beta=4.0)
    x0 = U._uniform_start(U._seed(5, 0, 4, 6), -1.0, 9.0, 4.0)
    row = U.run_hmfit(d, x0, (-1.0, 9.0), tmp_path)
    assert abs(row["err"]) < 1e-4, (row["log_beta"], row["scientific_status"])
