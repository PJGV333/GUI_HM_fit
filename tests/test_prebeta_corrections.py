"""Corrections before the first beta: statistics of fits with EFA (truncated SVD), the
Non-cooperative model, alternative minima of one-constant fits and one-component models.

Small data of the manual (docs/manual/data/tutorials); seconds per test, no campaign."""
from __future__ import annotations

import copy
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hmfit_core.reporting import project as P  # noqa: E402
from hmfit_core.reporting.full_report import report_sections, to_text  # noqa: E402
from hmfit_core.reporting.identity import build_identity  # noqa: E402
from hmfit_core.reporting.run_record import RunRecord, build_run_record  # noqa: E402
from hmfit_core.reporting.xlsx_report import parameter_table  # noqa: E402
from hmfit_core.run_nmr import run_nmr  # noqa: E402
from hmfit_core.run_spectroscopy import run_spectroscopy  # noqa: E402
from hmfit_core.utils import svd_reconstruction as svd  # noqa: E402
from hmfit_core.utils.noncoop_utils import noncoop_derived_from_logK1  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "docs/manual/data/tutorials"
SPANISH = re.compile(r"[¿¡ñáéíóú]|\b(de|los|las|del|para|con|absortividades|matriz|varianza|constante)\b", re.I)


def _config(file, comps, model, start, *, signals=None, silent=(), setting="Free", **extra):
    n = len(comps)
    cfg = {"file_path": str(DATA / file), "conc_sheet": "C", "column_names": list(comps),
           "receptor_label": comps[0], "guest_label": comps[1] if n > 1 else "",
           "modelo": np.eye(n).tolist() + [list(map(float, m)) for m in model], "non_abs_species": list(silent),
           "algorithm": "Newton-Raphson", "model_settings": setting, "optimizer": "trf", "initial_k": list(start),
           "bounds": [[-2.0, 15.0]] * len(start), "fixed_mask": [False] * len(start), "multi_start_runs": 1,
           "render_graphs": False}
    if signals is None:
        cfg.update(spectra_sheet="D", channels_mode="all", channels_raw="All", eps_solver_mode="unconstrained",
                   weighting_mode="none")
    else:
        cfg.update(nmr_sheet="D", weights_mode="unit", signal_names=[s for s, _ in signals],
                   signal_data=[{"col_name": s, "parent": p} for s, p in signals])
    cfg.update(extra)
    return cfg


def _t20(rank=None, **k):
    return _config("T02_uvvis_1_2.xlsx", ["H", "G"], [[1, 1], [1, 2]], [4.0, 8.0], silent=[1],
                   efa_enabled=rank is not None, efa_eigenvalues=rank or 0, **k)


def _t17(start, comps=("H", "G"), model=((1, 1), (1, 2)), **k):
    return _config("T03_nmr_musketeer_H1.xlsx", list(comps), model, [start],
                   signals=[("NH", "H"), ("ArH 1", "H"), ("ArH 2", "H")], setting="Non-cooperative", **k)


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def t20():
    return {rank: run_spectroscopy(_t20(rank)) for rank in (None, 24, 4, 3, 2)}


@pytest.fixture(scope="module")
def t17():
    return {start: run_nmr(_t17(start)) for start in (2.5, 3.0)}


def _se(result):
    return np.array([np.nan if v is None else v for v in result["export_data"]["SE_log10K"]], float)


# ------------------------------------------------------------------------ truncated SVD
def test_derivative_of_the_truncated_svd():
    rng = np.random.default_rng(3)
    Y, G, B = (rng.normal(size=(9, 14)) for _ in range(3))
    U, s, Vt = np.linalg.svd(Y, full_matrices=False)
    k, h = 3, 1e-6

    def cut(M):
        u, d, v = np.linalg.svd(M, full_matrices=False)
        return (u[:, :k] * d[:k]) @ v[:k]

    numeric = (cut(Y + h * G) - cut(Y - h * G)) / (2 * h)
    analytic = svd.truncated_svd_derivative(U, s, Vt, k, G)
    np.testing.assert_allclose(analytic, numeric, atol=1e-7)
    np.testing.assert_allclose(np.sum(analytic * B), np.sum(G * svd.truncated_svd_derivative(U, s, Vt, k, B)),
                               rtol=1e-11)


# ------------------------------------------------------------------------ statistics with EFA
def test_efa_does_not_improve_the_reported_precision(t20):
    ref = t20[None]
    for rank in (24, 4, 3):
        r = t20[rank]
        np.testing.assert_allclose(r["export_data"]["k"], ref["export_data"]["k"], atol=1e-6)
        np.testing.assert_allclose(_se(r), _se(ref), rtol=1e-4)
        assert r["statistics"]["RMS"] == pytest.approx(ref["statistics"]["RMS"], rel=1e-6)
    assert "efa" not in ref["statistics"] and not t20[24]["statistics"].get("efa")   # nothing was removed


def test_efa_separates_the_three_residuals(t20):
    ed = t20[3]["export_data"]
    efa = ed["efa"]
    exp, rec, cal = (np.array(ed[k], float) for k in ("Y_experimental", "Y_reconstructed", "yfit"))
    for name, r in (("experimental", exp - cal), ("reconstruction", rec - cal), ("removed", exp - rec)):
        assert efa[name]["RSS"] == pytest.approx(np.sum(r ** 2), rel=1e-9)
        assert efa[name]["RMS"] == pytest.approx(np.sqrt(np.mean(r ** 2)), rel=1e-9)
    # orthogonal parts of an unweighted, unconstrained fit
    assert efa["experimental"]["RSS"] == pytest.approx(efa["reconstruction"]["RSS"] + efa["removed"]["RSS"], rel=1e-9)
    assert efa["reconstruction"]["RMS"] < 0.3 * efa["experimental"]["RMS"]
    assert np.linalg.matrix_rank(rec, tol=1e-10) == 3 and efa["rank"] == 3
    assert t20[3]["statistics"]["RMS"] == pytest.approx(efa["experimental"]["RMS"])
    np.testing.assert_array_equal(ed["Y"], ed["Y_reconstructed"])          # the objective is unchanged
    text = t20[3]["results_text"]
    assert "experimental - fit" in text and "reconstructed - fit" in text and "discarded by EFA" in text


def test_se_is_withheld_when_efa_cannot_describe_the_species(t20):
    r = t20[2]
    assert np.isnan(_se(r)).all()
    assert "not reported (EFA rank)" in r["results_text"]
    efa = r["statistics"]["efa"]
    assert not efa["rank_sufficient"] and efa["removed"]["structure_above_noise"]
    un = r["optimization_validation"]["assessments"]["uncertainty"]
    assert un["status"] == "not_available"
    rec = build_run_record("spectroscopy", _t20(2), r)
    assert all(p["se"] is None and "EFA" in p["notes"] for p in rec.parameters)
    assert any(d["check"] == "EFA: singular values kept" and d["status"] == "Warning" for d in rec.diagnostics)


def test_record_and_report_name_the_reference_of_each_statistic(t20):
    rec = build_run_record("spectroscopy", _t20(3), t20[3])
    stat = {s["name"]: s["value"] for s in rec.statistics}
    assert stat["RMS (experimental spectra, unweighted)"] == pytest.approx(7.578252e-4, rel=1e-5)
    assert stat["RMS (reconstructed spectra)"] == pytest.approx(1.940784e-4, rel=1e-5)
    assert stat["EFA rank"] == "3 of 24"
    assert rec.versions["uncertainty_schema"] == svd.UNCERTAINTY_SCHEMA
    assert all(p["uncertainty_method"] == svd.METHOD_RECONSTRUCTED for p in rec.parameters)
    text = to_text(rec)
    assert "RMS discarded by EFA" in text and svd.METHOD_RECONSTRUCTED in text


def test_one_step_bootstrap_sees_the_experimental_noise(t20):
    from hmfit_core.solvers import NewtonRaphson
    from hmfit_core.utils.errors import bootstrap_one_step_spectro
    import pandas as pd

    def spread(ed, experimental, block):
        solver = NewtonRaphson(pd.DataFrame(ed["C_T"]), np.array(ed["modelo"]), [1], "Free")
        b = bootstrap_one_step_spectro(ed["k"], solver, np.array(ed["Y"]), np.array(ed["modelo"]), [1], B=300, seed=5,
                                       experimental=experimental, wild_block=block)
        return np.asarray(b["samples"]).std(0, ddof=1)

    ed = t20[3]["export_data"]
    for block in ("row", "element"):
        reference = spread(t20[None]["export_data"], None, block)
        np.testing.assert_allclose(spread(ed, svd.errors_context(ed), block), reference, rtol=1e-3)
        old = spread(ed, None, block) / reference
        # Resampling whole spectra was not affected (the discarded part is orthogonal within each
        # spectrum); resampling single values took the noise from the reconstruction.
        assert (abs(old - 1) < 0.01).all() if block == "row" else (old < 0.5).all()


# ------------------------------------------------------------------------ interface, export, reopening
@pytest.fixture
def spectro_tab(qapp, tmp_path):
    from test_xlsx_reports import _wait
    from hmfit_gui_qt.tabs.spectroscopy_tab import SpectroscopyTab

    tab = SpectroscopyTab()
    cfg = _t20(3)
    cfg["bounds"] = [{"min": -2.0, "max": 15.0}] * 2
    tab.load_config(cfg)
    tab._on_process_clicked()
    _wait(tab, qapp)
    yield tab
    tab.close()


def test_errors_tab_export_and_reopen(spectro_tab, t20, qapp, tmp_path, monkeypatch):
    from test_xlsx_reports import _assert_consolidated, _rows, _save
    from hmfit_gui_qt.widgets import model_opt_plots

    tab = spectro_tab
    rec = tab.diagnostics.current_record
    assert rec.ok
    np.testing.assert_allclose([p["se"] for p in rec.parameters], _se(t20[3]), rtol=1e-4)
    panel = next(w for w in tab.findChildren(model_opt_plots.ModelOptPlotsWidget))
    ctx = panel._errors_context
    base = {"seed": 1, "wild": "rademacher", "lam": 1e-3, "include_16_84": False, "max_iter": 50, "tol": 1e-8,
            "fail_policy": "skip"}
    ref = t20[None]["export_data"]          # the same methods and seed on the fit without EFA
    ctx_ref = {**ctx, "efa_context": None, "k_hat": ref["k"], "Y": ref["Y"], "y_fit_hat": ref["yfit"]}
    for method, B, block in (("analytic", 0, "row"), ("bootstrap_linear", 400, "row"),
                             ("bootstrap_linear", 400, "element"), ("bootstrap_onestep", 300, "element"),
                             ("bootstrap_full_refit_audit", 20, "element")):
        se, se_ref = (np.asarray(panel._compute_errors_from_context(c, options={**base, "method": method, "B": B,
                                                                               "wild_block": block})
                                 ["se_log10"], float) for c in (ctx, ctx_ref))
        np.testing.assert_allclose(se, se_ref, rtol=2e-3, err_msg=f"{method} {block}")
    # with too few values the discarded chemistry would be resampled as noise: refused, not reported
    low = t20[2]["export_data"]
    ctx_low = {**ctx, "k_hat": low["k"], "Y": low["Y"], "y_fit_hat": low["yfit"], "efa_context": svd.errors_context(low)}
    with pytest.raises(ValueError, match="not available"):
        panel._compute_errors_from_context(ctx_low, options={**base, "method": "bootstrap_full_refit_audit", "B": 5})
    for method in ("analytic", "bootstrap_linear", "bootstrap_onestep"):
        out = panel._compute_errors_from_context(ctx_low, options={**base, "method": method, "B": 20})
        assert np.isnan(np.asarray(out["se_log10"], float)).all() and out["param_status"] == ["efa_rank"] * 2
    path = tmp_path / "efa.xlsx"
    _save(tab, path, monkeypatch, tab._on_save_results_clicked)
    names = _assert_consolidated(path)
    assert {"Y_experimental", "Y_observed", "Residuals_recon", "Discarded_EFA"} <= set(names)
    assert any(r[0] == "RMS (reconstructed spectra)" or "RMS (reconstructed spectra)" in r for r in _rows(path, "Statistics"))
    payload = P.read_project_sheet(path)
    again = RunRecord.from_dict(payload["stored_results"], config=payload["config"])
    assert svd.LEGACY_NOTE not in again.warnings
    assert again.versions["uncertainty_schema"] == svd.UNCERTAINTY_SCHEMA
    np.testing.assert_allclose([p["se"] for p in again.parameters], [p["se"] for p in rec.parameters])


def test_results_of_an_earlier_version_are_marked_not_changed(t20):
    rec = build_run_record("spectroscopy", _t20(3), t20[3])
    stored = rec.to_dict()
    stored["versions"].pop("uncertainty_schema")
    for p in stored["parameters"]:
        p["se"] = 0.00046
    cfg = _t20(3)
    old = RunRecord.from_dict(stored, config=cfg)
    assert old.warnings[0] == svd.LEGACY_NOTE and [p["se"] for p in old.parameters] == [0.00046] * 2
    assert old.warnings.count(svd.LEGACY_NOTE) == 1
    twice = RunRecord.from_dict(old.to_dict(), config=cfg)
    assert twice.warnings.count(svd.LEGACY_NOTE) == 1
    for harmless in (_t20(None), _t20(24)):
        assert svd.LEGACY_NOTE not in RunRecord.from_dict(copy.deepcopy(stored), config=harmless).warnings


# ------------------------------------------------------------------------ Non-cooperative
def _check_noncoop(record, k1, se1, names, species):
    refined = [p for p in record.parameters if not p["derived"]]
    derived = {p["name"]: p for p in record.parameters if p["derived"]}
    assert [p["name"] for p in refined] == ["K1"] and refined[0]["species"] == species[0]
    assert sum(p["name"] == "K1" for p in record.parameters) == 1
    assert list(derived) == names
    k2, beta = (derived[n] for n in names)
    assert k2["value"] == pytest.approx(k1 - np.log10(4.0)) and k2["se"] == pytest.approx(se1)
    assert beta["value"] == pytest.approx(2 * k1 - np.log10(4.0)) and beta["se"] == pytest.approx(2 * se1)
    assert k2["species"] == beta["species"] == species[1]
    assert record.free_parameters() == refined


def test_noncooperative_constants_one_to_two(t17):
    r = t17[2.5]
    ed = r["export_data"]
    rec = build_run_record("nmr", _t17(2.5), r)
    _check_noncoop(rec, ed["k"][0], ed["SE_log10K"][0], ["K2", "β12"], ["HG", "HG2"])
    by = {p["name"]: p for p in rec.parameters}
    assert (by["K1"]["reaction"], by["K2"]["reaction"], by["β12"]["reaction"]) == (
        "H + G ⇌ HG", "HG + G ⇌ HG2", "H + 2G ⇌ HG2")
    ident = build_identity(rec)
    assert ident.parameters["K1"]["species"] == "Sp3" and ident.parameters["K2_derived"]["species"] == "Sp4"
    assert ident.parameters["K1"]["equilibrium"] == "C1 + C2 ⇌ Sp3"
    header, rows, _ = parameter_table(rec, ident)
    assert [r[header.index("Status")] for r in rows] == ["Free", "Derived", "Derived"]


@pytest.mark.parametrize("comps,model,first,beta", [
    (("H", "G"), ((1, 2), (1, 1)), "Sp4", "β12"),      # species written in the other order
    (("G", "H"), ((1, 1), (2, 1)), "Sp3", "β21"),      # components in the other order
])
def test_noncooperative_association_does_not_depend_on_the_order(t17, comps, model, first, beta):
    cfg = _t17(2.5, comps, model)
    r = run_nmr(cfg)
    np.testing.assert_allclose(r["export_data"]["k"], t17[2.5]["export_data"]["k"], atol=1e-6)
    rec = build_run_record("nmr", cfg, r)
    named = {p["name"]: p for p in rec.parameters}
    assert set(named) == {"K1", "K2", beta}
    assert build_identity(rec).parameters["K1"]["species"] == first
    assert named["K1"]["reaction"].count("2") == 0 and named[beta]["reaction"].count("2") >= 1


def test_noncooperative_n_to_one_and_spectroscopy():
    model = np.array([[1, 0, 1, 2, 3], [0, 1, 1, 1, 1]], float)
    d = noncoop_derived_from_logK1(model, 5.0)
    np.testing.assert_allclose(d["logbeta_by_j"], np.cumsum(d["logK_by_j"]))
    assert list(d["species_by_j"]) == [2, 3, 4]
    cfg = _config("T02_uvvis_1_2.xlsx", ["H", "G"], [[1, 1], [1, 2]], [4.5], silent=[1], setting="Non-cooperative")
    r = run_spectroscopy(cfg)
    ed = r["export_data"]
    _check_noncoop(build_run_record("spectroscopy", cfg, r), ed["k"][0], ed["SE_log10K"][0], ["K2", "β12"], ["HG", "HG2"])


# ------------------------------------------------------------------------ alternative minima
def test_both_starts_report_the_other_minimum(t17):
    good, worse = t17[2.5], t17[3.0]
    assert good["export_data"]["k"][0] == pytest.approx(2.47399622, abs=2e-5)
    assert worse["export_data"]["k"][0] == pytest.approx(3.01402679, abs=2e-5)     # Local refinement is not changed
    val = {k: r["optimization_validation"]["assessments"] for k, r in t17.items()}
    assert val[2.5]["alternative_minima"]["status"] == "none_found"
    am = val[3.0]["alternative_minima"]
    assert am["status"] == "better_found" and am["better"]
    assert "A better minimum exists" in worse["results_text"] and "2.474" in worse["results_text"]
    assert "A better minimum exists" not in good["results_text"]
    assert "global minimum" not in good["results_text"].replace("not a proof of global", "")
    rec = build_run_record("nmr", _t17(3.0), worse)
    row = next(d for d in rec.diagnostics if d["check"] == "Alternative minima search")
    assert row["status"] == "Warning" and "2.474" in row["details"]
    assert any("better minimum" in w.lower() for w in rec.warnings)


def test_scan_respects_the_bounds_of_the_user():
    cfg = _t17(3.0)
    cfg["bounds"] = [[2.8, 4.0]]
    am = run_nmr(cfg)["optimization_validation"]["assessments"]["alternative_minima"]
    assert am["status"] != "better_found"


# ------------------------------------------------------------------------ one component
@pytest.mark.parametrize("n", [2, 3])
def test_one_component_model_has_no_auxiliary_component(n):
    cfg = _config("T24_dimer.xlsx", ["D"], [[n]], [4.0 * (n - 1)])
    r = run_spectroscopy(cfg)
    ed = r["export_data"]
    assert np.shape(ed["modelo"]) == (1, 2) and np.shape(ed["C_T"])[1] == 1
    assert np.shape(ed["C"])[1] == 2
    assert "DUMMY" not in str(r).upper()
    if n == 2:
        assert ed["k"][0] == pytest.approx(4.49324042, abs=1e-5)
        assert ed["SE_log10K"][0] == pytest.approx(0.0074032, rel=1e-4)
        assert r["scientific_status"]["mass_balance_valid"]
        assert r["optimization_validation"]["assessments"]["identifiability"]["status"] == "identifiable"


@pytest.mark.parametrize("name", ["NewtonRaphson", "LevenbergMarquardt"])
def test_one_component_solvers_against_the_closed_solution(name):
    import pandas as pd
    from hmfit_core import solvers

    T, K = np.array([[1e-5], [1e-4], [1e-3]]), 10.0 ** 4.5
    free = (-1 + np.sqrt(1 + 8 * K * T)) / (4 * K)
    for model, expected in (([[1, 2]], np.c_[free, K * free ** 2]),          # 2A = A2
                            ([[1, 1]], np.c_[T / (1 + K), K * T / (1 + K)])):  # A = A'
        s = getattr(solvers, name)(pd.DataFrame(T), np.array(model, float), [], "Free")
        C = np.asarray(s.concentraciones([4.5])[1], float)
        np.testing.assert_allclose(C, expected, rtol=1e-7)


# ------------------------------------------------------------------------ language
def test_reports_are_in_english(t20, t17):
    dimer = run_spectroscopy(_config("T24_dimer.xlsx", ["D"], [[2]], [4.0]))
    for module, cfg, r in (("spectroscopy", _t20(3), t20[3]), ("nmr", _t17(3.0), t17[3.0]),
                           ("spectroscopy", _config("T24_dimer.xlsx", ["D"], [[2]], [4.0]), dimer)):
        text = r["results_text"] + to_text(build_run_record(module, cfg, r))
        text = re.sub(r"/\S+", "", text)
        assert not SPANISH.findall(text), sorted(set(m.group(0) for m in SPANISH.finditer(text)))
        assert "(Singular) (singular)" not in text


def test_kinetics_import_does_not_offer_an_option_that_is_not_applied(qapp):
    from hmfit.kinetics.gui.import_wizard import ImportWizard

    w = ImportWizard()
    try:
        assert not w._efa_check.isChecked() and not w._efa_check.isEnabled() and w._efa_check.toolTip()
    finally:
        w.close()
