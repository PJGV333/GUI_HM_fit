"""Drive the real HM fit window (Qt offscreen) through one small fit per module.

For each module (Spectroscopy, NMR, Acid-base / Potentiometry, Kinetics) it loads a small
synthetic data set, runs the fit through the tab's own Process button and the analytical
uncertainty through the Errors panel, and records

* screenshots of the main window at the requested sizes (initial, model, optimization,
  plots, errors, running);
* the configuration each tab hands to the core (captured at ``FitWorker``), the result
  returned and the Errors output, serialized in a JSON-safe, binary-faithful form
  (floats as ``float.hex``) so that before/after runs can be compared exactly;
* the enabled state of the main actions in each state.

No network (the update check is disabled), no user settings (a temporary QSettings
scope), no message boxes (recorded instead).

    QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 nice -n 10 \
      python -m tools.ui_audit.phase4_capture OUT_DIR [--sizes 1366x768,1920x1080]
          [--theme default|light|dark] [--details]

``--theme``: ``light``/``dark`` use the application's theme (``hmfit_gui_qt.style``) when
it exists; before it existed, ``dark`` applies a generic dark desktop palette to show how
the interface looked under a dark system theme. ``--details`` also saves close-ups of the
console, the Errors panel and the Optimization tab after the fit, and records whether the
left panel needs a horizontal scroll bar at each size.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ACTIONS = ("btn_import", "btn_export", "btn_reset", "btn_process", "btn_cancel", "btn_save", "btn_render_graphs")


# --------------------------------------------------------------------------- serialization
def jsafe(obj: Any, depth: int = 0) -> Any:
    """JSON-safe, binary-faithful copy: floats as hex strings, arrays as nested lists."""
    if depth > 40:
        return "<depth>"
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj).hex()
    if isinstance(obj, str):
        return obj
    if obj is None:
        return None
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in "fc" or obj.dtype.kind in "iub":
            return {"__nd__": str(obj.dtype), "shape": list(obj.shape), "v": jsafe(obj.ravel().tolist(), depth + 1)}
        return jsafe(obj.tolist(), depth + 1)
    if isinstance(obj, pd.DataFrame):
        return {"__df__": [str(c) for c in obj.columns], "index": jsafe(list(obj.index), depth + 1),
                "v": jsafe(obj.to_numpy().tolist(), depth + 1)}
    if isinstance(obj, pd.Series):
        return jsafe(obj.to_list(), depth + 1)
    if isinstance(obj, dict):
        return {str(k): jsafe(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsafe(v, depth + 1) for v in obj]
    if hasattr(obj, "__dataclass_fields__"):
        return {"__dc__": type(obj).__name__, **{k: jsafe(getattr(obj, k), depth + 1) for k in obj.__dataclass_fields__}}
    if callable(obj):
        return f"<callable {getattr(obj, '__name__', type(obj).__name__)}>"
    return f"<{type(obj).__name__}>"


# Keys that hold rendered figures or wall-clock times (not scientific output).
VOLATILE = {"graphs", "legacy_graphs", "figures", "seconds", "elapsed", "elapsed_s", "timing", "timings",
            "runtime_s", "wall_time", "duration_s", "completed_at", "started_at", "timestamp"}


def strip_volatile(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: strip_volatile(v) for k, v in obj.items() if k not in VOLATILE}
    if isinstance(obj, list):
        return [strip_volatile(v) for v in obj]
    return obj


# --------------------------------------------------------------------------- data
def make_inputs(td: Path) -> dict[str, Any]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
    from phase1_cases import _spectro_cfg, _spectro_dataset  # type: ignore

    from hmfit_core.solvers import NewtonRaphson

    m11 = [[1, 0], [0, 1], [1, 1]]
    spath = td / "spectro.xlsx"
    _spectro_dataset(str(spath), [3.0], m11)
    spectro = _spectro_cfg(spath, m11, [2.5], [{"min": 0.0, "max": 6.0}])

    # NMR 1:1, two host signals
    n = 12
    H, G = np.full(n, 1e-3), np.linspace(0.0, 5e-3, n)
    solver = NewtonRaphson(np.column_stack([H, G]), np.asarray(m11, float).T, nas=[1], model_sett="Free")
    _, Co = solver.concentraciones(np.array([3.2]))
    frac = Co[:, 2] / H
    rng = np.random.default_rng(4)
    s1 = 7.0 + 0.6 * frac + rng.normal(0, 2e-3, n)
    s2 = 8.0 - 0.5 * frac + rng.normal(0, 2e-3, n)
    npath = td / "nmr.xlsx"
    pd.DataFrame({"H": H, "G": G, "s1": s1, "s2": s2}).to_excel(npath, index=False, sheet_name="S")
    nmr = {
        "file_path": str(npath), "nmr_sheet": "S", "conc_sheet": "S", "column_names": ["H", "G"],
        "signal_names": ["s1", "s2"], "signal_data": [{"col_name": "s1", "parent": "H"}, {"col_name": "s2", "parent": "H"}],
        "receptor_label": "H", "guest_label": "G", "modelo": m11, "non_abs_species": [1],
        "algorithm": "Newton-Raphson", "model_settings": "Free", "optimizer": "powell",
        "initial_k": [2.5], "bounds": [{"min": None, "max": None}], "fixed_mask": [False],
        "multi_start_runs": 1, "weights_mode": "unit",
    }

    # Potentiometry, monoprotic acid titrated with base
    from hmfit_core.acid_base import make_simple_acid_base_system
    from hmfit_core.potentiometry import PotentiometryExperiment, simulate_pH_titration

    system = make_simple_acid_base_system(analytical_concentration=1.0e-2, pka=[5.0], base_charge=-1)
    vols = np.linspace(0.0, 18.0, 30)
    exp = PotentiometryExperiment(initial_volume=10.0, titrant_volumes=vols, analyte_concentration=1.0e-2,
                                  titrant_concentration=1.0e-2, titrant_type="base")
    pH = simulate_pH_titration(exp, system) + np.random.default_rng(1).normal(0, 2e-3, vols.size)
    apath = td / "pot.xlsx"
    pd.DataFrame({"volume_mL": vols, "pH": pH}).to_excel(apath, index=False, sheet_name="Pot")
    acid = {"file_path": str(apath), "sheet_name": "Pot", "data_type": "potentiometry", "pka_initial": "4.2",
            "analyte_concentration": 1.0e-2, "titrant_concentration": 1.0e-2, "initial_volume": 10.0,
            "titrant_type": "base"}
    return {"spectro": spectro, "nmr": nmr, "acid": acid}


def kinetics_datasets():
    from hmfit.kinetics.data.fit_dataset import KineticsFitDataset
    from hmfit.kinetics.mechanism_editor.parser import parse_mechanism
    from hmfit.kinetics.model.kinetics_model import KineticsModel

    mech = "species: A, B, C\nA -> B ; k1\nB -> C ; k2\n"
    t = np.linspace(0.0, 600.0, 40)
    y0 = {"A": 1e-3, "B": 0.0, "C": 0.0}
    model = KineticsModel(parse_mechanism(mech))
    C = model.solve_concentrations(t, y0, {"k1": 0.05, "k2": 0.004})
    rng = np.random.default_rng(3)
    D = C @ ((rng.random((3, 6)) + 0.2) * 1000.0) + rng.normal(0.0, 2e-3, (40, 6))
    return mech, [KineticsFitDataset(t=t, y0=dict(y0), D=D, name="run1")]


# --------------------------------------------------------------------------- driver
def apply_theme(app, theme: str) -> str:
    """Theme for the run; returns how it was applied (recorded in the snapshot)."""
    if theme == "default":
        return "default"
    try:
        from hmfit_gui_qt.style import theme as app_theme
    except ImportError:
        app_theme = None
    if app_theme is not None:
        app_theme.apply_theme(app, theme)
        return f"application theme: {theme}"
    if theme == "dark":
        from PySide6.QtGui import QColor, QPalette

        pal = QPalette()
        for role, color in ((QPalette.ColorRole.Window, "#2b2b2b"), (QPalette.ColorRole.WindowText, "#e6e6e6"),
                            (QPalette.ColorRole.Base, "#1e1e1e"), (QPalette.ColorRole.AlternateBase, "#262626"),
                            (QPalette.ColorRole.Text, "#e6e6e6"), (QPalette.ColorRole.Button, "#333333"),
                            (QPalette.ColorRole.ButtonText, "#e6e6e6"), (QPalette.ColorRole.Highlight, "#3d6fb4"),
                            (QPalette.ColorRole.HighlightedText, "#ffffff"), (QPalette.ColorRole.ToolTipBase, "#333333"),
                            (QPalette.ColorRole.ToolTipText, "#e6e6e6")):
            pal.setColor(role, QColor(color))
        app.setStyle("Fusion")
        app.setPalette(pal)
        return "generic dark desktop palette (no application theme yet)"
    return "default"


def left_panel_metrics(tab) -> dict[str, Any]:
    """Horizontal scroll bar of the module's left panel (the first scroll area in the splitter)."""
    from PySide6.QtWidgets import QScrollArea, QSplitter

    for splitter in tab.findChildren(QSplitter):
        if splitter.orientation().name == "Horizontal" and splitter.count() >= 2:
            first = splitter.widget(0)
            if first is not None and not isinstance(first, QScrollArea):
                first = first.findChild(QScrollArea)
            if isinstance(first, QScrollArea):
                bar = first.horizontalScrollBar()
                content = first.widget()
                return {"hscroll": bool(bar.isVisible() and bar.maximum() > 0),
                        "panel_width": first.width(),
                        "content_min_width": content.minimumSizeHint().width() if content else None,
                        "splitter_sizes": splitter.sizes()}
    return {}


class Driver:
    def __init__(self, out: Path, sizes: list[tuple[int, int]], theme: str = "default", details: bool = False):
        from PySide6.QtCore import QCoreApplication, QSettings
        from PySide6.QtWidgets import QApplication, QMessageBox

        QCoreApplication.setOrganizationName("HMFitUIAudit")
        QCoreApplication.setApplicationName("HMFitUIAudit")
        self.settings_dir = tempfile.mkdtemp()
        QSettings.setPath(QSettings.Format.NativeFormat, QSettings.Scope.UserScope, self.settings_dir)
        self.app = QApplication.instance() or QApplication([])
        self.theme_applied = apply_theme(self.app, theme)
        self.out, self.sizes, self.details = out, sizes, details
        self.out.mkdir(parents=True, exist_ok=True)
        self.messages: list[dict[str, str]] = []
        self.worker_configs: list[Any] = []

        def record(kind):
            def box(parent, title, text, *a, **k):
                self.messages.append({"kind": kind, "title": str(title), "text": str(text)})
                return QMessageBox.StandardButton.Ok
            return staticmethod(box)

        for kind in ("warning", "critical", "information", "question"):
            setattr(QMessageBox, kind, record(kind))

        from hmfit_gui_qt.workers import fit_worker

        orig_init = fit_worker.FitWorker.__init__
        configs = self.worker_configs

        def init(this, fn, *a, config=None, **k):
            configs.append({"fn": getattr(fn, "__name__", str(fn)), "config": config})
            orig_init(this, fn, *a, config=config, **k)

        fit_worker.FitWorker.__init__ = init

        from hmfit_gui_qt import main_window

        main_window.MainWindow.check_for_updates_on_startup = lambda self: None
        if theme != "default":
            # The window must not override the theme of the run from (temporary) settings.
            from PySide6.QtCore import QSettings as _QS

            _QS().setValue("ui/theme", theme)
        self.win = main_window.MainWindow()
        self.win.show()
        self.tabs = self.win.centralWidget()
        self.pump(0.3)

    def pump(self, seconds: float = 0.05) -> None:
        end = time.monotonic() + seconds
        while True:
            self.app.processEvents()
            if time.monotonic() >= end:
                break
            time.sleep(0.01)

    def wait(self, cond, timeout: float = 300.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.app.processEvents()
            if cond():
                self.pump(0.1)
                return True
            time.sleep(0.02)
        return False

    def shot(self, name: str, size: tuple[int, int]) -> str:
        self.win.resize(*size)
        self.pump(0.15)
        path = self.out / f"{name}_{size[0]}x{size[1]}.png"
        self.win.grab().save(str(path))
        return path.name

    def shots(self, name: str) -> list[str]:
        return [self.shot(name, s) for s in self.sizes]

    @staticmethod
    def action_states(tab) -> dict[str, Any]:
        holders = [tab, getattr(tab, "model_opt_plots", None)]
        out = {}
        for attr in ACTIONS:
            for h in holders:
                b = getattr(h, attr, None) if h is not None else None
                if b is not None:
                    out[attr] = {"text": b.text(), "enabled": b.isEnabled(), "visible": b.isVisibleTo(tab)}
                    break
        return out


def errors_panel(tab):
    mop = getattr(tab, "model_opt_plots", None)
    for cand in (getattr(tab, "errors_panel", None), getattr(mop, "errors_panel", None), mop):
        if cand is not None and hasattr(cand, "btn_error_compute"):
            return cand
    return None


def sub_tabs(tab):
    mop = getattr(tab, "model_opt_plots", None)
    return getattr(mop, "tabs", None) or getattr(tab, "model_opt_tabs", None)


def run_module(d: Driver, index: int, key: str, setup, record: dict[str, Any]) -> None:
    tab = d.tabs.widget(index)
    d.tabs.setCurrentIndex(index)
    d.pump(0.2)
    rec: dict[str, Any] = {"tab_title": d.tabs.tabText(index), "screenshots": {}, "states": {}}
    st = sub_tabs(tab)
    rec["sub_tabs"] = [st.tabText(i) for i in range(st.count())] if st is not None else []
    rec["states"]["initial"] = d.action_states(tab)
    rec["screenshots"]["initial"] = d.shots(f"{key}_01_initial")
    n_cfg = len(d.worker_configs)
    setup(tab)
    d.pump(0.3)
    rec["states"]["loaded"] = d.action_states(tab)
    if d.details:
        rec["left_panel"] = {}
        for size in d.sizes:
            d.win.resize(*size)
            d.pump(0.2)
            rec["left_panel"][f"{size[0]}x{size[1]}"] = left_panel_metrics(tab)
    for i, label in enumerate(rec["sub_tabs"]):
        st.setCurrentIndex(i)
        d.pump(0.1)
        if label in ("Model", "Optimization"):
            rec["screenshots"][f"loaded_{label}"] = d.shots(f"{key}_02_loaded_{label.lower()}")
    st.setCurrentIndex(rec["sub_tabs"].index("Optimization") if "Optimization" in rec["sub_tabs"] else 0)
    # Run the fit through the tab's own button.
    btn = getattr(tab, "btn_process", None) or tab.model_opt_plots.btn_process
    btn.click()
    rec["states"]["running"] = d.action_states(tab)
    rec["screenshots"]["running"] = [d.shot(f"{key}_03_running", d.sizes[-1])]
    ok = d.wait(lambda: getattr(tab, "_worker", None) is None)
    rec["fit_finished"] = ok
    rec["states"]["finished"] = d.action_states(tab)
    rec["core_configs"] = [jsafe(c) for c in d.worker_configs[n_cfg:]]
    result = getattr(tab, "_last_result", None)
    rec["result"] = jsafe(strip_volatile(result)) if isinstance(result, dict) else None
    rec["log_text"] = tab.log.toPlainText() if hasattr(tab, "log") else ""
    rec["stability_label"] = tab.lbl_stability_light.text() if hasattr(tab, "lbl_stability_light") else None
    for i, label in enumerate(rec["sub_tabs"]):
        st.setCurrentIndex(i)
        d.pump(0.2)
        if label == "Plots":
            rec["screenshots"]["result_plots"] = d.shots(f"{key}_04_result_plots")
    # Errors: analytical covariance through the panel.
    panel = errors_panel(tab)
    d.wait(lambda: getattr(panel, "_errors_worker", None) is None, 120)
    combo = panel.combo_error_method
    combo.setCurrentIndex(combo.findData("analytic"))
    if panel.btn_error_compute.isEnabled():
        panel.btn_error_compute.click()
        d.pump(0.1)
        d.wait(lambda: getattr(panel, "_errors_worker", None) is None, 120)
    rec["errors_methods"] = [{"label": combo.itemText(i), "data": combo.itemData(i),
                              "enabled": combo.model().item(i).isEnabled() if hasattr(combo.model(), "item") else True}
                             for i in range(combo.count())]
    out = getattr(panel, "_errors_last_output", None)
    rec["errors_output"] = jsafe(strip_volatile({k: v for k, v in (out or {}).items() if k != "export_frames"}))
    rec["errors_summary"] = panel.text_error_summary.toPlainText()
    if "Errors" in rec["sub_tabs"]:
        st.setCurrentIndex(rec["sub_tabs"].index("Errors"))
        d.pump(0.2)
        rec["screenshots"]["errors"] = d.shots(f"{key}_05_errors")
    if d.details:
        size = d.sizes[-1]
        d.win.resize(*size)
        d.pump(0.2)
        details = {}
        diag = getattr(tab, "diagnostics", None)
        if diag is not None:
            details["console"] = diag
        details["errors_panel"] = panel
        if "Optimization" in rec["sub_tabs"]:
            st.setCurrentIndex(rec["sub_tabs"].index("Optimization"))
            d.pump(0.2)
            details["optimization"] = st.currentWidget()
        names = []
        for i, (name, widget) in enumerate(details.items()):
            if name == "errors_panel" and "Errors" in rec["sub_tabs"]:
                st.setCurrentIndex(rec["sub_tabs"].index("Errors"))
                d.pump(0.2)
            elif name == "optimization":
                st.setCurrentIndex(rec["sub_tabs"].index("Optimization"))
                d.pump(0.2)
            path = d.out / f"{key}_{6 + i:02d}_detail_{name}.png"
            widget.grab().save(str(path))
            names.append(path.name)
        rec["screenshots"]["details"] = names
    record[key] = rec


def setup_config(inputs, key):
    def setup(tab):
        tab.load_config(inputs[key])
        if key == "acid":
            # A config without "acid_base_model" (core format, not a GUI export) keeps the
            # model suggested from the data: set the analyte and the start through the UI.
            tab.spin_analyte_conc.setValue(1.0e-2)
            tab._set_parameter_value("pKa1", "4.2")
    return setup


def setup_kinetics(tab):
    mech, datasets = kinetics_datasets()
    tab.model_opt_plots.set_mechanism_text(mech)
    tab._on_validate_mechanism()
    tab._datasets.extend(datasets)
    tab._refresh_dataset_list()
    tab._dataset_list.setCurrentRow(0)
    from hmfit_gui_qt.widgets.kinetics_model_opt_plots import KineticsParamState

    tab.model_opt_plots.set_params_state(KineticsParamState(
        param_names=["k1", "k2"], values=[0.03, 0.006], bounds=[(0.0, None), (0.0, None)],
        fixed_mask=[False, False], log_mask=[False, False]))
    tab._update_fit_state()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--sizes", default="1366x768,1920x1080")
    ap.add_argument("--modules", default="spectro,nmr,acid,kinetics")
    ap.add_argument("--theme", default="default", choices=("default", "light", "dark"))
    ap.add_argument("--details", action="store_true")
    a = ap.parse_args(argv)
    sizes = [tuple(int(v) for v in s.split("x")) for s in a.sizes.split(",")]
    with tempfile.TemporaryDirectory() as td:
        with contextlib.redirect_stdout(io.StringIO()):
            inputs = make_inputs(Path(td))
        d = Driver(a.out, sizes, theme=a.theme, details=a.details)
        order = {"spectro": 0, "nmr": 1, "acid": 2, "kinetics": 3}
        record: dict[str, Any] = {"sizes": [list(s) for s in sizes],
                                  "tabs": [d.tabs.tabText(i) for i in range(d.tabs.count())],
                                  "theme": d.theme_applied}
        for key in a.modules.split(","):
            setup = setup_kinetics if key == "kinetics" else setup_config(inputs, key)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    run_module(d, order[key], key, setup, record)
            except Exception as exc:  # recorded, never hidden
                import traceback
                record[key] = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        record["message_boxes"] = d.messages
        # paths in configs point to the temporary directory: normalise them for comparison
        text = json.dumps(record, indent=1, sort_keys=True).replace(td, "<TMP>")
        (a.out / "snapshot.json").write_text(text + "\n", encoding="utf-8")
    for key in a.modules.split(","):
        r = record.get(key, {})
        print(key, "ERROR " + r["error"] if "error" in r else
              f"fit_finished={r.get('fit_finished')} configs={len(r.get('core_configs') or [])} "
              f"errors={'ok' if r.get('errors_output') else 'none'} shots={sum(len(v) for v in r['screenshots'].values())}")
    print("message boxes:", record["message_boxes"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
