"""Kinetics workflow redesign: readiness guidance, data preview, complete configurations."""
import json

import numpy as np
import pytest

pytest.importorskip("PySide6.QtWidgets")

from hmfit.kinetics.data.fit_dataset import KineticsFitDataset  # noqa: E402
from hmfit.kinetics.mechanism_editor.parser import parse_mechanism  # noqa: E402
from hmfit.kinetics.model.kinetics_model import KineticsModel  # noqa: E402

MECH = "species: A, B, C\nA -> B ; k1\nB -> C ; k2\n"


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def tab(qapp):
    from hmfit_gui_qt.tabs.kinetics_tab import KineticsTab

    w = KineticsTab()
    w.resize(1366, 700)
    yield w
    w.deleteLater()


def _run1_csv(path):
    model = KineticsModel(parse_mechanism(MECH))
    t = np.linspace(0.0, 600.0, 40)
    C = model.solve_concentrations(t, {"A": 1e-3, "B": 0.0, "C": 0.0}, {"k1": 0.05, "k2": 0.004})
    rng = np.random.default_rng(3)
    D = C @ ((rng.random((3, 6)) + 0.2) * 1000.0) + rng.normal(0.0, 2e-3, (40, 6))
    with open(path, "w", encoding="utf-8") as f:
        f.write("time,320,360,400,440,480,520\n")
        for i in range(t.size):
            f.write(f"{t[i]:.6g}," + ",".join(f"{v:.6f}" for v in D[i]) + "\n")
    return t, D


def _dataset(path, **kw):
    from hmfit.kinetics.data.loaders import load_matrix_file

    t, D, x, labels = load_matrix_file(str(path))
    return KineticsFitDataset(
        t=t, y0=kw.pop("y0", None), D=D, x=x, channel_labels=labels, name="run1", x_unit="nm",
        signal_unit="a.u.", concentration_unit="M", source_path=str(path),
        channel_indices=list(range(len(labels))), loader_kind="matrix", **kw,
    )


def _steps(tab):
    return [i.step for i in tab._readiness_issues()]


def test_readiness_names_each_missing_piece_in_order(tab, tmp_path):
    path = tmp_path / "run1.csv"
    _run1_csv(path)
    assert _steps(tab)[:2] == ["data", "mechanism"]
    assert not tab.btn_process.isEnabled()
    assert tab.banner.isVisibleTo(tab) and "import a data file" in tab.banner.lbl_message.text()

    tab._add_datasets([_dataset(path)])
    assert _steps(tab) == ["mechanism"]
    # the plot shows the experimental data as soon as a dataset exists
    assert tab._plot_controller.active_plot_id() == "kinetics_data"
    assert tab._plot_buttons["kinetics_data"].isVisibleTo(tab)

    tab.model_opt_plots.set_mechanism_text(MECH)
    issues = tab._readiness_issues()
    assert [i.step for i in issues] == ["mechanism"] and issues[0].action_text == "Validate now"
    issues[0].action()  # validates
    issues = tab._readiness_issues()
    assert [i.step for i in issues] == ["conditions"]
    assert "run1" in issues[0].message

    tab.model_opt_plots.y0_table.cellWidget(0, 1).setValue(1e-3)
    assert _steps(tab) == []
    assert tab.btn_process.isEnabled()
    assert not tab.banner.isVisibleTo(tab)
    assert tab._datasets[0].y0 == {"A": 1e-3, "B": 0.0, "C": 0.0}


def test_all_zero_concentrations_block_the_fit(tab, tmp_path):
    path = tmp_path / "run1.csv"
    _run1_csv(path)
    tab.model_opt_plots.set_mechanism_text(MECH)
    tab._on_validate_mechanism()
    tab._add_datasets([_dataset(path, y0={"A": 0.0, "B": 0.0, "C": 0.0})])
    assert _steps(tab) == ["conditions"]  # keys present but every concentration is zero


def test_editing_the_mechanism_requires_validation_again(tab, tmp_path):
    path = tmp_path / "run1.csv"
    _run1_csv(path)
    tab.model_opt_plots.set_mechanism_text(MECH)
    tab._on_validate_mechanism()
    tab._add_datasets([_dataset(path, y0={"A": 1e-3, "B": 0.0, "C": 0.0})])
    assert tab.btn_process.isEnabled()
    tab.model_opt_plots.set_mechanism_text(MECH + "# edited\n")
    assert not tab.btn_process.isEnabled()  # the old model would be fitted silently
    assert _steps(tab) == ["mechanism"]
    tab._on_validate_mechanism()
    assert tab.btn_process.isEnabled()


def test_parse_error_is_named_and_points_to_the_editor(tab):
    tab.model_opt_plots.set_mechanism_text("species: A, B\nA -> ; k1\n")
    tab._on_validate_mechanism()
    issues = [i for i in tab._readiness_issues() if i.step == "mechanism"]
    assert issues and issues[0].action_text == "Fix mechanism"


def test_complete_config_round_trip_restores_datasets(qapp, tab, tmp_path):
    from hmfit_gui_qt.tabs.kinetics_tab import KineticsTab

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    path = data_dir / "run1.csv"
    _run1_csv(path)
    tab.model_opt_plots.set_mechanism_text(MECH)
    tab._on_validate_mechanism()
    tab._add_datasets([_dataset(path, y0={"A": 1e-3, "B": 0.0, "C": 0.0})])
    tab._datasets[0].channel_indices = [0, 2, 4]  # as if three channels were selected
    tab._datasets[0].D = tab._datasets[0].D[:, [0, 2, 4]]
    cfg_path = tmp_path / "run1_kinetics.json"
    assert tab.save_config_to(str(cfg_path))
    cfg = json.loads(cfg_path.read_text())
    assert cfg["datasets"][0]["source"]["path"] == "data/run1.csv"

    other = KineticsTab()
    try:
        assert other.open_config(str(cfg_path))
        assert len(other._datasets) == 1
        ds = other._datasets[0]
        assert ds.D.shape == (40, 3) and ds.channel_labels == ["320", "400", "480"]
        assert ds.y0 == {"A": 1e-3, "B": 0.0, "C": 0.0} and ds.concentration_unit == "M"
        assert other._readiness_issues() == []
        assert other.btn_process.isEnabled()
    finally:
        other.deleteLater()


def test_config_without_file_keeps_values_inline(qapp, tab):
    from hmfit_gui_qt.tabs.kinetics_tab import KineticsTab

    t = np.linspace(0, 10, 5)
    tab.model_opt_plots.set_mechanism_text("species: A, B\nA -> B ; k1\n")
    tab._on_validate_mechanism()
    tab._datasets = [KineticsFitDataset(t=t, y0={"A": 1.0, "B": 0.0}, D=np.ones((5, 2)), name="mem")]
    tab._refresh_dataset_list()
    cfg = tab._collect_config()
    assert "data" in cfg["datasets"][0] and "source" not in cfg["datasets"][0]
    other = KineticsTab()
    try:
        other._apply_config(json.loads(json.dumps(cfg)))
        assert np.allclose(other._datasets[0].t, t) and other._datasets[0].D.shape == (5, 2)
    finally:
        other.deleteLater()


def test_legacy_config_concentrations_reach_the_loaded_dataset(tab, tmp_path):
    path = tmp_path / "run1.csv"
    _run1_csv(path)
    tab._add_datasets([_dataset(path)])
    tab._apply_config({"mechanism_text": MECH, "y0": {"A": 2e-3, "B": 0.0, "C": 0.0}})
    assert tab._datasets[0].y0 == {"A": 2e-3, "B": 0.0, "C": 0.0}
    assert tab._readiness_issues() == []


def test_current_dataset_survives_a_metadata_edit(tab, tmp_path):
    path = tmp_path / "run1.csv"
    _run1_csv(path)
    tab.model_opt_plots.set_mechanism_text(MECH)
    tab._on_validate_mechanism()
    tab._add_datasets([_dataset(path), _dataset(path)])
    tab._dataset_list.setCurrentRow(0)
    tab.model_opt_plots.y0_table.cellWidget(0, 1).setValue(1e-3)  # rebuilds the list
    assert tab._selected_dataset() is tab._datasets[0]


def test_single_dataset_selector_is_one_line(tab, tmp_path):
    path = tmp_path / "run1.csv"
    _run1_csv(path)
    tab._add_datasets([_dataset(path)])
    assert tab.lbl_dataset_single.isVisibleTo(tab) and not tab._dataset_list.isVisibleTo(tab)
    assert "40 times" in tab.lbl_dataset_single.text() and "run1.csv" in tab.lbl_dataset_single.text()
    assert "Fit: 6 of 6 channels" in tab.lbl_channels.text() and "Showing: all" in tab.lbl_channels.text()
    tab._add_datasets([_dataset(path)])
    # Several runs: a compact list, and the details of the run on screen below it.
    assert tab._dataset_list.isVisibleTo(tab) and tab.lbl_dataset_single.isVisibleTo(tab)
    assert [ds.name for ds in tab._datasets] == ["run1", "run1 (2)"]   # never two runs with one name


def test_fit_result_shows_warnings_beside_the_result(tab, tmp_path):
    from hmfit_gui_qt.tabs.kinetics_tab import _run_kinetics_fit

    path = tmp_path / "run1.csv"
    _run1_csv(path)
    tab.model_opt_plots.set_mechanism_text(MECH)
    tab._on_validate_mechanism()
    tab._add_datasets([_dataset(path, y0={"A": 1e-3, "B": 0.0, "C": 0.0})])
    result = _run_kinetics_fit(tab._collect_fit_config(tab._datasets))
    tab._on_fit_result(result)
    assert tab._plot_controller.active_plot_id() == "kinetics_d_fit"
    assert tab.table_fit_summary.rowCount() == 2
    units = tab.table_fit_summary.item(0, tab._summary_columns.index("Units")).text()
    assert "s⁻¹" in units
    if result["diagnostics"]["warnings"]:
        assert tab.frame_result_warnings.isVisibleTo(tab)
        assert tab.lbl_result_warnings.text()
    tab._show_plot("kinetics_residuals")
    assert tab._plot_buttons["kinetics_residuals"].isChecked()
