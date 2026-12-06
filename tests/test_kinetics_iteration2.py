"""Kinetics, second iteration: manual mechanism editor, hypotheses, run names and fitted
channels, model-derived fitted curves and the plot key."""
import json
import time

import numpy as np
import pytest

pytest.importorskip("PySide6.QtWidgets")

from hmfit.kinetics.mechanism_editor.parser import parse_mechanism  # noqa: E402
from hmfit.kinetics.model.kinetics_model import KineticsModel  # noqa: E402

ABC = "species: A, B, C\nA -> B ; k1\nB -> C ; k2\n"
WAVES = [320, 350, 380, 410, 440, 470, 500]


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def tab(qapp):
    from hmfit_gui_qt.tabs.kinetics_tab import KineticsTab

    w = KineticsTab()
    w.resize(1366, 740)
    yield w
    w.deleteLater()


def _pump(qapp, seconds=0.05):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.005)


def _workbook(path):
    """Two sheets of one workbook, like Cinetica_UVVis.xlsx: A -> B -> C at two [A]0."""
    import openpyxl

    model = KineticsModel(parse_mechanism(ABC))
    t = np.linspace(0.0, 600.0, 121)
    eps = np.array([[9, 7, 5, 3, 2, 1, 0.5], [1, 3, 8, 12, 9, 4, 1], [0.5, 1, 2, 2, 6, 10, 12]], float) * 1e3
    rng = np.random.default_rng(5)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for sheet, a0 in (("data", 5e-5), ("UV_30uM", 3e-5)):
        C = model.solve_concentrations(t, {"A": a0, "B": 0.0, "C": 0.0}, {"k1": 0.04, "k2": 0.01})
        D = C @ eps + rng.normal(0, 1e-3, (t.size, len(WAVES)))
        ws = wb.create_sheet(sheet)
        ws.append(["t"] + WAVES)
        for i in range(t.size):
            ws.append([float(t[i])] + [float(v) for v in D[i]])
    wb.save(path)


def _import_sheets(qapp, tab, path, sheets=("data", "UV_30uM")):
    from hmfit.kinetics.gui.import_wizard import ImportWizard

    for sheet in sheets:
        wizard = ImportWizard(tab, dynamic_species=[], fixed_species=[])
        wizard.load_paths([str(path)])
        wizard._sheet_combo.setCurrentText(sheet)
        _pump(qapp)
        wizard._build_datasets()
        tab._add_datasets(wizard.datasets)


def _set_conditions(qapp, tab, values_per_run):
    for i, values in enumerate(values_per_run):
        tab._dataset_list.setCurrentRow(i)
        _pump(qapp, 0.01)
        table = tab.model_opt_plots.y0_table
        for r in range(table.rowCount()):
            table.cellWidget(r, 1).setValue(values.get(table.item(r, 0).text(), 0.0))


# ---- mechanism builder (no data needed) -------------------------------------------
def test_reaction_table_and_text_stay_in_step(qapp):
    from hmfit_gui_qt.widgets.mechanism_builder import MechanismBuilder, ReactionRow

    b = MechanismBuilder()
    assert b.btn_create.isVisibleTo(b) and b.btn_template.isVisibleTo(b)   # both entries visible
    b.create_mechanism()
    b.set_row(0, ReactionRow("H + G", "HG", True, "k_on", "k_off"))
    assert b.text() == "species: H, G, HG\nH + G <-> HG ; k_on, k_off\n"
    b.set_view("text")
    b.text_edit.setPlainText(b.text() + "HG -> \n")          # incomplete: kept, not dropped
    b.set_view("table")
    assert b.table.rowCount() == 2
    b.set_view("text")
    assert "HG -> " in b.text()


def test_parse_errors_name_the_line_and_keep_the_text(tab):
    from hmfit_gui_qt.widgets.mechanism_builder import error_line

    text = "species: A, B\nA -> B ; k1\nB -> ; k2\n"
    tab.model_opt_plots.set_mechanism_text(text)
    tab._on_validate_mechanism()
    assert error_line(tab._mechanism_error) == 3
    assert tab.model_opt_plots.mechanism_text() == text                 # nothing rewritten
    assert "line 3" in tab.model_opt_plots.mechanism_builder.lbl_state.text().lower()


def test_interpretation_is_read_from_the_engine_model():
    from hmfit_gui_qt.widgets.mechanism_builder import describe_model

    model = KineticsModel(parse_mechanism("species: H, G, HG\nH + G <-> HG ; k_on, k_off\n"))
    desc = describe_model(model, {"k_on": "M⁻¹·s⁻¹", "k_off": "s⁻¹"})
    assert [(s["rate"], s["units"]) for s in desc["steps"]] == [
        ("k_on·[H]·[G]", "M⁻¹·s⁻¹"), ("k_off·[HG]", "s⁻¹")]
    assert [b["equation"] for b in desc["balances"]][2] == "d[HG]/dt = v₁ − v₋₁"
    blank = describe_model(model, {"k_on": "concentration unit unspecified⁻¹·s⁻¹"})
    assert blank["steps"][0]["units"] == "conc⁻¹·s⁻¹" and blank["unit_notes"]


# ---- runs, channels, hypotheses on the two-sheet workbook ---------------------------
def test_two_sheets_named_fitted_and_restored(qapp, tab, tmp_path):
    from hmfit_gui_qt.tabs.kinetics_tab import KineticsTab, _apply_channel_selection
    from hmfit_gui_qt.widgets.kinetics_model_opt_plots import KineticsParamState
    from hmfit_gui_qt.widgets.mechanism_builder import ReactionRow

    book = tmp_path / "Cinetica_UVVis.xlsx"
    _workbook(book)
    _import_sheets(qapp, tab, book)
    assert [d.name for d in tab._datasets] == ["Cinetica_UVVis · data", "Cinetica_UVVis · UV_30uM"]
    b = tab.model_opt_plots.mechanism_builder
    b.create_mechanism()
    b.set_row(0, ReactionRow("A", "B", False, "k1"))
    b.add_reaction()
    b.set_row(1, ReactionRow("B", "C", False, "k2"))
    tab._on_validate_mechanism()
    _set_conditions(qapp, tab, [{"A": 5e-5}, {"A": 3e-5}])
    st = tab.model_opt_plots.get_params_state()
    start = {"k1": 0.03, "k2": 0.008}
    tab.model_opt_plots.set_params_state(KineticsParamState(
        st.param_names, [start[n] for n in st.param_names], st.bounds, st.fixed_mask, st.log_mask))
    assert not tab._readiness_issues()

    tab.rename_dataset(tab._datasets[1], "30 µM")
    from hmfit_gui_qt.tabs.kinetics_tab import _run_kinetics_fit

    result = _run_kinetics_fit(tab._collect_fit_config(tab._datasets))
    tab._on_fit_result(result)
    _pump(qapp, 0.1)
    assert result["params"]["k1"] == pytest.approx(0.04, rel=0.02)
    assert result["params"]["k2"] == pytest.approx(0.01, rel=0.02)
    assert "30 µM" in tab.lbl_result_runs.text()
    # A -> B -> C: k1 and k2 can be exchanged; the note sits beside the parameter table
    assert tab.frame_equivalence.isVisibleTo(tab)
    assert "same quality" in tab.lbl_equivalence.text()
    # the alias is the run's identity in the plots too
    legend = [t.get_text() for t in tab.canvas_main.ax.get_legend().get_texts()]
    assert "30 µM" in legend and legend[-2:] == ["Observed", "Fit"]

    # Showing one channel is a view; the fitted data do not change
    index = tab.combo_show_channel.findData("410 nm")
    tab.combo_show_channel.setCurrentIndex(index)
    tab.combo_show_channel.activated.emit(index)          # as when the user picks it
    assert tab._datasets[0].D.shape == (121, 7) and tab._last_result is result
    assert "Fit: 7 of 7 channels" in tab.lbl_channels.text() and "Showing: 410 nm" in tab.lbl_channels.text()
    # Fitting one channel is a change of data
    _apply_channel_selection(tab._datasets[0], [3])
    tab._dataset_list.setCurrentRow(0)
    tab._refresh_dataset_card()
    assert "Fit: 1 of 7 channels · 410 nm" in tab.lbl_channels.text()

    cfg = tmp_path / "analysis.json"
    tab.save_config_to(str(cfg))
    saved = json.loads(cfg.read_text(encoding="utf-8"))
    assert [d["source"]["sheet"] for d in saved["datasets"]] == ["data", "UV_30uM"]
    other = KineticsTab()
    try:
        other.open_config(str(cfg))
        assert [d.name for d in other._datasets] == ["Cinetica_UVVis · data", "30 µM"]
        assert [d.loader_sheet for d in other._datasets] == ["data", "UV_30uM"]
        assert other._datasets[0].channel_indices == [3] and other._datasets[1].D.shape == (121, 7)
        assert [d.y0["A"] for d in other._datasets] == [5e-5, 3e-5]
        assert not other._readiness_issues()
    finally:
        other.deleteLater()


def test_hypothesis_copy_keeps_runs_and_conditions(qapp, tab, tmp_path):
    from hmfit_gui_qt.tabs.kinetics_tab import KineticsTab
    from hmfit_gui_qt.widgets.mechanism_builder import ReactionRow

    book = tmp_path / "book.xlsx"
    _workbook(book)
    _import_sheets(qapp, tab, book)
    b = tab.model_opt_plots.mechanism_builder
    b.create_mechanism()
    b.set_row(0, ReactionRow("H + G", "HG", True, "k_on", "k_off"))
    tab._on_validate_mechanism()
    _set_conditions(qapp, tab, [{"H": 5e-5, "G": 1e-4}, {"H": 3e-5, "G": 1e-4}])
    tab._hypotheses[0]["name"] = "1:1 binding"

    tab.duplicate_hypothesis("Binding + reorganization")
    b.add_reaction()
    b.set_row(1, ReactionRow("HG", "HGr", True, "k_r", "k_mr"))
    assert tab._mechanism_is_stale() and tab._readiness_issues()[0].step == "mechanism"
    tab._on_validate_mechanism()
    assert [d.y0 for d in tab._datasets] == [
        {"H": 5e-5, "G": 1e-4, "HG": 0.0, "HGr": 0.0}, {"H": 3e-5, "G": 1e-4, "HG": 0.0, "HGr": 0.0}]
    assert not tab._readiness_issues()

    tab._switch_hypothesis(0)
    assert "HGr" not in tab.model_opt_plots.mechanism_text()
    assert [d.y0 for d in tab._datasets][0] == {"H": 5e-5, "G": 1e-4, "HG": 0.0}

    cfg = tmp_path / "hyp.json"
    tab.save_config_to(str(cfg))
    other = KineticsTab()
    try:
        other.open_config(str(cfg))
        assert [h["name"] for h in other._hypotheses] == ["1:1 binding", "Binding + reorganization"]
        other._switch_hypothesis(1)
        assert "HG <-> HGr" in other.model_opt_plots.mechanism_text()
        assert other._datasets[1].y0 == {"H": 3e-5, "G": 1e-4, "HG": 0.0, "HGr": 0.0}
    finally:
        other.deleteLater()


# ---- fitted curves ------------------------------------------------------------------
def test_dense_prediction_is_the_model_prediction():
    from types import SimpleNamespace

    from hmfit_gui_qt.plots.kinetics_sources import evaluate_dense_prediction

    model = KineticsModel(parse_mechanism(ABC))
    t = np.linspace(0, 300, 13)
    y0 = {"A": 1.0, "B": 0.0, "C": 0.0}
    params = {"k1": 0.04, "k2": 0.01}
    A = np.array([[1.0, 0.2], [0.3, 1.0], [0.0, 0.5]])
    D_hat = model.solve_concentrations(t, y0, params) @ A
    ds = SimpleNamespace(t=t, y0=y0, fit_A=A, fit_D_hat=D_hat, efa_enabled=False, channel_parents=[],
                         fixed_conc={}, temperature=None)
    grid, C, pred = evaluate_dense_prediction(model, ds, params)
    assert grid.size > 300 and np.all(np.isin(t, grid))
    np.testing.assert_allclose(pred[np.searchsorted(grid, t)], D_hat, atol=1e-9)
    # a fit result that the model does not reproduce is never redrawn
    ds.fit_D_hat = D_hat + 0.05
    assert evaluate_dense_prediction(model, ds, params) is None


def test_observed_markers_and_fit_lines_with_a_key(qapp):
    from matplotlib.colors import to_hex

    from hmfit_gui_qt.plots.plot_registry import PlotBuildResult, PlotSeries
    from hmfit_gui_qt.style.plots import FIT_LINEWIDTH, fit_color
    from hmfit_gui_qt.style.theme import apply_theme, current_tokens
    from hmfit_gui_qt.tabs.nmr_tab import NMRTab

    for mode in ("light", "dark"):
        apply_theme(qapp, mode)
        tab = NMRTab()
        try:
            x = [0.0, 1.0, 2.0, 3.0]
            build = PlotBuildResult(series=[
                PlotSeries(x=x, y=[0, 1, 2, 2.5], label="H1 obs", mode="markers", style={}),
                PlotSeries(x=x, y=[0.1, 1.0, 1.9, 2.6], label="H1 fit", mode="lines", style={}),
            ], title="Isotherm", x_label="[G]", y_label="Δδ")
            tab._plot_controller._draw_plot(build)
            obs, fit = tab.canvas_main.ax.get_lines()[:2]
            assert obs.get_linestyle() == "None"
            assert fit.get_linestyle() == "--" and fit.get_marker() in ("None", None, "")
            assert fit.get_linewidth() == pytest.approx(FIT_LINEWIDTH)
            assert to_hex(fit.get_color()) == fit_color(obs.get_markeredgecolor(), current_tokens())
            np.testing.assert_array_equal(obs.get_ydata(), [0, 1, 2, 2.5])   # never smoothed
            texts = [t.get_text() for t in tab.canvas_main.ax.get_legend().get_texts()]
            assert texts == ["H1", "Observed", "Fit"]
        finally:
            tab.deleteLater()
    apply_theme(qapp, "light")


def test_equivalent_solutions_note_beside_the_table(qapp, tab):
    html = tab._equivalence_html(
        {"diagnostics": {"equivalent_solutions": [{"a": "k1", "b": "k2", "value_a": 0.04, "value_b": 0.01, "ssq_ratio": 1.0}]}},
        {"k1": "s⁻¹", "k2": "s⁻¹"})
    assert "Both assignments of the constants to the steps reproduce the data with the same quality" in html
    assert "The intervals shown correspond to the assignment presented" in html
    assert tab._equivalence_html({}, {}) == ""
