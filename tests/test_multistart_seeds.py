"""Multi-start reproducibility (NMR and Spectroscopy).

Regressions: invalid or mismatched seeds were silently dropped (runs became unseeded and not
repeatable), the Multi-start field turned unparseable text into 10 runs and a stored list of
non-consecutive seeds into a run count, and the parallel path chose the best run in
completion order. Now explicit seeds are used exactly or rejected, generated seeds are
recorded, and the result does not depend on the number of workers or on which finishes first.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from hmfit_core.optimization.multistart_seeds import (
    MultiStartSeedError,
    format_multistart_text,
    parse_multistart_text,
    resolve_multistart_seeds,
)


def test_seed_resolution_exact_validated_and_recorded():
    info = resolve_multistart_seeds(3, [5, "7", 7.0])
    assert info["seeds"] == [5, 7, 7] and info["seed_source"] == "explicit" and info["duplicates"] == [7]
    for runs, seeds in ((3, [1, 2]), (2, [1, -1]), (2, [1, 2.5]), (2, [1, "x"]), (2, [1, True]),
                        (2.5, None), ("abc", None), (0, None), (2, "1,2")):
        with pytest.raises(MultiStartSeedError):
            resolve_multistart_seeds(runs, seeds)
    gen = resolve_multistart_seeds(4, None)
    assert gen["seed_source"] == "generated" and len(gen["seeds"]) == 4
    assert all(isinstance(s, int) and s >= 0 for s in gen["seeds"])
    again = resolve_multistart_seeds(4, gen["seeds"])          # a replay uses the recorded seeds
    assert again["seeds"] == gen["seeds"]
    # the Multi-start field
    assert parse_multistart_text("10") == (10, None)
    assert parse_multistart_text("3-6") == (4, [3, 4, 5, 6])
    assert parse_multistart_text("9, 2, 41") == (3, [9, 2, 41])
    assert parse_multistart_text("seed 3712345") == (1, [3712345])
    assert format_multistart_text(1, [3712345]) == "seed 3712345"    # a bare number is a run count
    assert parse_multistart_text(format_multistart_text(1, [3712345])) == (1, [3712345])
    for bad in ("", "ten", "6-3", "1,,2", "2.5", "1, -4", "-3", "3712345", "seed", "seed x"):
        with pytest.raises(MultiStartSeedError):
            parse_multistart_text(bad)
    assert format_multistart_text(3, [9, 2, 41]) == "9, 2, 41"     # was shown as "3" (seeds lost)
    assert format_multistart_text(3, [4, 5, 6]) == "4-6"


def _nmr_mocks(monkeypatch, order, table=None):
    """The parallel NMR path with a fake pool: ``order`` decides which run finishes first."""
    import hmfit_core.processors.nmr_processor as nmr_mod

    conc = pd.DataFrame({"H": [1.0, 1.1, 1.2, 1.3], "G": [0.5, 0.6, 0.7, 0.8]})
    shifts = pd.DataFrame({"sig1": [0.1, 0.1, 0.1, 0.1]})

    def _read(file_path, sheet_name=None, header=0, *a, **k):
        return (shifts if sheet_name == "nmr" else conc).copy()

    class _Algo:
        def __init__(self, c_t_df, modelo, nas, model_settings):
            self._n = int(c_t_df.shape[0])

        def concentraciones(self, k_full):
            c = np.tile(np.asarray(k_full, float).ravel()[:1], (self._n, 1))
            return c, np.zeros_like(c)

    def _project(dq, c, *a, **k):
        return np.tile(np.asarray(c, float)[:, :1], (1, np.asarray(dq).shape[1]))

    def _errors(*a, **k):
        return {"SE_log10K": np.array([0.1]), "percK": np.array([1.0]), "covfit": 1.0, "rms": 0.01,
                "residuals_vec": np.array([0.01, -0.01]), "stability_diag": {}}

    class _Fut:
        def __init__(self, value, idx):
            self.value, self.idx = value, idx

        def result(self):
            return self.value

    submitted: list[_Fut] = []

    class _Pool:
        def __init__(self, max_workers=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def submit(self, fn, payload):
            fut = _Fut(fn(payload), len(submitted))
            submitted.append(fut)
            return fut

    def _wait(pending, timeout=None, return_when=None):
        ranked = sorted(pending, key=lambda f: order.index(f.idx % len(order)))   # each IRLS cycle
        return {ranked[0]}, set(ranked[1:])

    seen_seeds: list[int] = []

    def _worker(payload):
        seed = int(payload["seed"])
        seen_seeds.append(seed)
        # runs 2 and 3 tie at the lowest objective with different constants
        runs = table if table is not None else {11: (0.4, [1.1]), 22: (0.1, [2.2]), 33: (0.1, [3.3])}
        entry = runs.get(seed, (1.0, [0.0]))
        if entry == "failed":
            return {"ok": False, "error": "solver exception", "objective_evaluations": 1}
        rms, full = entry
        return {"ok": True, "error": "", "objective_evaluations": 1, "run_rms": rms, "run_full": full,
                "success": True, "message": "ok"}

    monkeypatch.setattr(nmr_mod.pd, "read_excel", _read)
    monkeypatch.setattr(nmr_mod, "NewtonRaphson", _Algo)
    monkeypatch.setattr(nmr_mod, "LevenbergMarquardt", _Algo)
    monkeypatch.setattr(nmr_mod, "project_coeffs_block_onp_frac", _project)
    monkeypatch.setattr(nmr_mod, "compute_errors_nmr_varpro", _errors)
    monkeypatch.setattr(nmr_mod, "generate_figure_base64", lambda *a, **k: "img")
    monkeypatch.setattr(nmr_mod, "generate_figure2_base64", lambda *a, **k: "img")
    monkeypatch.setattr(nmr_mod, "ProcessPoolExecutor", _Pool)
    monkeypatch.setattr(nmr_mod, "wait", _wait)
    monkeypatch.setattr(nmr_mod, "_run_nmr_single_start", _worker)
    return nmr_mod, seen_seeds


def _run_nmr(nmr_mod, *, seeds, runs=3, workers=2):
    return nmr_mod.process_nmr_data(
        file_path="dummy.xlsx", spectra_sheet="nmr", conc_sheet="conc", column_names=["H", "G"],
        signal_names=["sig1"], receptor_label="H", guest_label="G", model_matrix=[[1, 0], [0, 1], [1, 1]],
        k_initial=[1.0], k_bounds=[{"min": -2, "max": 5}], algorithm="Newton-Raphson", optimizer="powell",
        model_settings="Free", non_absorbent_species=[], k_fixed=[False], multi_start_runs=runs,
        multi_start_seeds=seeds, multi_start_parallel=True, multi_start_max_workers=workers,
        signal_parents=["H"])


@pytest.mark.parametrize("order,workers", [([0, 1, 2], 2), ([2, 1, 0], 2), ([1, 2, 0], 4), ([2, 0, 1], 1)])
def test_nmr_parallel_result_independent_of_completion_order_and_workers(monkeypatch, order, workers):
    nmr_mod, seen = _nmr_mocks(monkeypatch, order)
    out = _run_nmr(nmr_mod, seeds=[11, 22, 33], workers=workers)
    assert out.get("success") is True, out
    # tie between runs 2 and 3: the lower run index wins, whichever finished first
    assert float(out["export_data"]["k"][0]) == pytest.approx(2.2, abs=1e-12)
    ms = out["export_data"]["multistart"]
    assert ms["seeds_used"] == [11, 22, 33] and ms["seed_source"] == "explicit"
    records = out["export_data"]["irls_diagnostics"]["optimizer_start_records"]
    assert [r["start"] for r in records if r["cycle"] == 1] == [1, 2, 3]       # recorded in run order
    assert sorted(set(seen)) == [11, 22, 33]


def test_nmr_and_spectroscopy_reject_bad_seeds_and_record_generated(monkeypatch):
    nmr_mod, _ = _nmr_mocks(monkeypatch, [0, 1, 2])
    for seeds in ([11, 22], [11, 22, "x"], [11, 22, -3]):
        with pytest.raises(MultiStartSeedError):
            _run_nmr(nmr_mod, seeds=seeds)
    out = _run_nmr(nmr_mod, seeds=None)
    ms = out["export_data"]["multistart"]
    assert ms["seed_source"] == "generated" and len(ms["seeds_used"]) == 3
    # replay: the recorded seeds reproduce the run exactly
    again = _run_nmr(nmr_mod, seeds=ms["seeds_used"])
    assert again["export_data"]["multistart"]["seeds_used"] == ms["seeds_used"]
    assert np.allclose(again["export_data"]["k"], out["export_data"]["k"])

    from hmfit_core.processors.spectroscopy_processor import process_spectroscopy_data

    with pytest.raises(MultiStartSeedError):
        process_spectroscopy_data(
            file_path="missing.xlsx", spectra_sheet="s", conc_sheet="c", column_names=["H", "G"],
            receptor_label="H", guest_label="G", efa_enabled=False, efa_eigenvalues=0,
            modelo=[[1, 0], [0, 1], [1, 1]], non_abs_species=[], species_names=None, abs_groups=None,
            solver_param_transform=None, solver_model_settings=None, param_names=None,
            algorithm="Newton-Raphson", model_settings="Free", optimizer="powell", initial_k=[1.0],
            bounds=[(-2, 5)], multi_start_runs=2, multi_start_seeds=[1, 1.5])


def test_gui_field_records_seeds_and_restores_them(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication

    from hmfit_gui_qt.widgets.model_opt_plots import ModelOptPlotsWidget

    app = QApplication.instance() or QApplication([])
    w = ModelOptPlotsWidget()
    try:
        w.chk_multistart.setChecked(True)
        w.edit_multistart.setText("ten")
        with pytest.raises(ValueError):
            w.get_multi_start()                   # was silently 10 runs
        w.edit_multistart.setText("9, 2, 41")
        assert w.get_multi_start() == (3, [9, 2, 41])
        w.set_multi_start(3, [9, 2, 41])          # restoring a stored run keeps its seeds
        assert w.edit_multistart.text() == "9, 2, 41"
        assert w.get_multi_start() == (3, [9, 2, 41])
        w.set_multi_start(1, None)
        assert not w.chk_multistart.isChecked()
        app.processEvents()
    finally:
        w.deleteLater()


def test_selection_rule_failed_nonfinite_invalid_ties_and_near_ties():
    from hmfit_core.optimization.multistart_seeds import SELECTION_RTOL, best_run, select_run

    nan, inf = float("nan"), float("inf")
    # failed (None), NaN / inf objective and non-finite parameters are never selected
    assert best_run({0: None, 1: (nan, [1.0]), 2: (inf, [1.0]), 3: (0.5, [nan]), 4: (0.7, [2.0])}) == 4
    assert best_run({0: None, 1: (nan, [1.0])}) is None
    # exact tie and a round-off tie: the lowest run index
    assert best_run({0: (0.1, [1.0]), 1: (0.1, [2.0])}) == 0
    assert best_run({0: (0.1, [1.0]), 1: (0.1 * (1 - 0.1 * SELECTION_RTOL), [2.0])}) == 0
    # a real improvement wins wherever it is
    assert best_run({0: (0.1, [1.0]), 1: (0.1 * (1 - 1e-6), [2.0])}) == 1
    # the equivalence is measured from the real minimum: a chain of steps below the tolerance
    # does not keep a run that is above it (the sequential comparison kept run 0 or 2)
    step = 0.7 * SELECTION_RTOL
    chain = {i: (0.1 * (1 - i * step), [float(i)]) for i in range(4)}
    assert best_run(chain) == 2 and best_run(dict(reversed(list(chain.items())))) == 2
    # objectives that are zero to round-off: a relative comparison would pick by noise
    zero = {0: (3e-13, [1.0]), 1: (1e-16, [1.0]), 2: (0.0, [1.0])}
    assert best_run(zero) == 2 and best_run(zero, scale=1.0) == 0
    s = select_run({0: (0.1, [1.0]), 1: (0.1, [2.0]), 2: (0.2, [1.0])})
    assert s == {"index": 0, "equivalent": [0, 1], "differ": True}


@pytest.mark.parametrize("order,workers", [([0, 1, 2], 2), ([2, 1, 0], 3)])
def test_nmr_failed_and_invalid_runs_are_skipped(monkeypatch, order, workers):
    table = {11: "failed", 22: (float("nan"), [9.9]), 33: (0.2, [3.3])}
    nmr_mod, _ = _nmr_mocks(monkeypatch, order, table)
    out = _run_nmr(nmr_mod, seeds=[11, 22, 33], workers=workers)
    assert float(out["export_data"]["k"][0]) == pytest.approx(3.3)
    records = [r for r in out["export_data"]["irls_diagnostics"]["optimizer_start_records"] if r["cycle"] == 1]
    assert [r["status"] for r in records] == ["exception", "invalid_result", "completed"]


def test_nmr_no_valid_parallel_run_falls_back_to_the_recorded_user_start(monkeypatch):
    """No valid worker run: the user's start is run again in this process (same start, same
    optimizer: an equivalent fallback), recorded as such and accepted only if valid."""
    nmr_mod, _ = _nmr_mocks(monkeypatch, [0, 1, 2], {11: "failed", 22: (float("nan"), [1.0]),
                                                      33: (0.3, [float("inf")])})
    out = _run_nmr(nmr_mod, seeds=[11, 22, 33])
    records = out["export_data"]["irls_diagnostics"]["optimizer_start_records"]
    cycle1 = [r for r in records if r["cycle"] == 1]
    assert [r["status"] for r in cycle1] == ["exception", "invalid_result", "invalid_result", "completed"]
    assert cycle1[-1]["start"] == "fallback" and np.all(np.isfinite(out["export_data"]["k"]))


def test_generated_seeds_replay_from_a_saved_configuration(monkeypatch):
    import json

    nmr_mod, _ = _nmr_mocks(monkeypatch, [0, 1, 2], {})
    first = _run_nmr(nmr_mod, seeds=None)
    ms = first["export_data"]["multistart"]
    saved = json.loads(json.dumps({"multi_start_runs": ms["runs"], "multi_start_seeds": ms["seeds_used"],
                                   "multi_start_seed_source": "generated"}))
    again = _run_nmr(nmr_mod, seeds=saved["multi_start_seeds"], runs=saved["multi_start_runs"])
    assert again["export_data"]["multistart"]["seeds_used"] == ms["seeds_used"]
    assert np.allclose(again["export_data"]["k"], first["export_data"]["k"], rtol=1e-12, atol=0)
