"""Non-destructive Powell local-optimality diagnostic for NMR fits."""
import contextlib
import io

import numpy as np

from validation import irls_refit_campaign as camp


def _fit(cell, data, mode, **extra):
    from hmfit_core.api import run_nmr_fit
    cfg = dict(camp.fit_config(cell, mode), **extra)
    with contextlib.redirect_stdout(io.StringIO()):
        return run_nmr_fit(cfg, progress_cb=lambda _: None, data_frames=camp._frames(cell, data))


def test_premature_powell_stop_is_flagged_without_changing_the_fit():
    camp._install_hooks()
    cell = next(c for c in camp.grid() if c["id"] == "p12-homo")
    data = camp.simulate(cell, np.random.default_rng(camp.seed_for(cell["id"], 2).spawn(3)[0]))
    on, off = _fit(cell, data, "unit"), _fit(cell, data, "unit", local_optimality_check=False)
    a, b = on["export_data"], off["export_data"]
    assert a["k"] == b["k"] and a["SE_log10K"] == b["SE_log10K"]
    assert a["local_optimality"]["status"] == "improvement_found"
    assert a["local_optimality"]["relative_objective_gap"] > 1e-6
    assert b["local_optimality"]["status"] == "not_run"
    assert any("stopped before a local minimum" in n for n in a["uncertainty_notes"])
    assert "WARNING: Optimizer stopped before a local minimum" in on["results_text"]
    assert on["irls_diagnostics"]["local_optimality"] == a["local_optimality"]


def test_converged_fit_reports_no_improvement_and_irls_uses_final_weights():
    camp._install_hooks()
    cell = next(c for c in camp.grid() if c["id"] == "p11-hetero")
    data = camp.simulate(cell, np.random.default_rng(1))
    fit = _fit(cell, data, "irls")
    lo = fit["export_data"]["local_optimality"]
    assert lo["status"] == "no_improvement_found" and lo["relative_objective_gap"] < 1e-6
    assert not any("local minimum" in n for n in fit["export_data"]["uncertainty_notes"])
