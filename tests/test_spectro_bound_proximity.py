"""Spectroscopy must flag a constant stopped on its box limit, as NMR does.

Powell exposes no active set, so before the fix ``active_bound_mask`` was always
False and a log beta pinned at a bound was reported with a symmetric SE.
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from hmfit_core import run_spectroscopy  # noqa: E402
from test_spectro_golden_regression import _base_config, _build_dataset  # noqa: E402

NOTE = "near a bound"


def _missing(v):
    """Exports are JSON-sanitised: a withheld SE is NaN or None."""
    return v is None or math.isnan(v)


def _fit(tmp_path, bounds):
    path = tmp_path / "golden.xlsx"
    _build_dataset(path, seed=1)
    cfg = _base_config(path)
    cfg.update(render_graphs=False, mu=0.0, bounds=[bounds], initial_k=[2.0])
    out = run_spectroscopy(cfg)
    assert out["success"], out.get("error")
    return out


def test_estimate_on_upper_bound_is_flagged_without_symmetric_se(tmp_path):
    out = _fit(tmp_path, (0.0, 2.5))  # true log beta is 3
    ed = out["export_data"]
    assert abs(ed["k"][0] - 2.5) < 1e-4
    assert ed["active_bound_mask"] == [True]
    assert all(_missing(v) for v in ed["SE_log10K"])
    assert _missing(out["constants"][0]["SE_log10K"])
    assert _missing(out["constants"][0]["percent_error"])
    assert any(NOTE in w for w in out["warnings"])
    assert any(NOTE in n for n in ed["uncertainty_notes"])
    assert NOTE in out["results_text"]


def test_interior_estimate_is_not_flagged(tmp_path):
    out = _fit(tmp_path, (0.0, 6.0))
    ed = out["export_data"]
    assert 2.9 < ed["k"][0] < 3.1
    assert ed["active_bound_mask"] == [False]
    assert np.isfinite(ed["SE_log10K"][0])
    assert not any(NOTE in w for w in out["warnings"])
