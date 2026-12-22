# SPDX-License-Identifier: GPL-3.0-or-later
"""Check of a packaged copy: ``HMFit --self-test report.json``.

It drives the real window through one short calculation of each module, saves a workbook, opens it
again and repeats the fit. Data and expected values are those of the tutorials included with the
manual. It does not touch the user's settings nor the network, and never opens a browser. The result
is a JSON file, because the Windows program has no console. Exit code: 0 passed, 1 failed.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

EXPECTED = {"nmr": 2.467044, "spectroscopy": 3.580212, "acid_base": 6.79987, "kinetics": 0.415898}


class _Session:
    def __init__(self, work: Path):
        from PySide6.QtCore import QCoreApplication, QSettings
        from PySide6.QtWidgets import QApplication, QMessageBox

        QCoreApplication.setOrganizationName("HMFitSelfTest")
        QCoreApplication.setApplicationName("HMFitSelfTest")
        QSettings.setPath(QSettings.Format.NativeFormat, QSettings.Scope.UserScope, str(work / "settings"))
        self.app = QApplication.instance() or QApplication([sys.argv[0]])
        self.messages: list[str] = []
        for kind in ("warning", "critical", "information", "question"):
            setattr(QMessageBox, kind, staticmethod(self._box(kind, QMessageBox.StandardButton.Ok)))
        from hmfit_gui_qt import main_window

        main_window.MainWindow.check_for_updates_on_startup = lambda self: None
        self.new_window = main_window.MainWindow
        self.win = self.new_window()
        self.win.show()
        self.pump(0.3)

    def _box(self, kind, answer):
        def box(_parent, title, text, *_a, **_k):
            self.messages.append(f"{kind}: {title}: {text}")
            return answer
        return box

    def pump(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.005)

    def module(self, index: int):
        self.win._tabs.setCurrentIndex(index)
        self.pump(0.1)
        return self.win._tabs.widget(index)

    def fit(self, tab, timeout: float = 120) -> None:
        self.messages.clear()
        if not tab.btn_process.isEnabled():
            raise RuntimeError(f"Process Data is disabled: {tab.btn_process.toolTip()}")
        tab.btn_process.click()
        self.pump(0.2)
        t0 = time.monotonic()
        while getattr(tab, "_worker", None) is not None or getattr(tab, "_is_running", False):
            if time.monotonic() - t0 > timeout:
                raise TimeoutError("the fit did not finish")
            self.pump(0.05)
        self.pump(0.4)
        bad = [m for m in self.messages if m.startswith(("warning", "critical"))]
        if bad:
            raise RuntimeError("; ".join(bad))

    def save(self, tab, path: Path) -> dict:
        import openpyxl

        tab._ask_results_save_path = lambda *a, **k: (str(path), "Excel (*.xlsx)")
        tab.btn_save.click()
        self.pump(0.3)
        rows = list(openpyxl.load_workbook(path, data_only=True)["Parameters"].iter_rows(values_only=True))
        head = next(i for i, r in enumerate(rows) if r[0] == "Parameter ID")
        return dict(zip(rows[head], rows[head + 1]))


def _equilibrium(file: Path, signals=None) -> dict:
    cfg = {"file_path": str(file), "conc_sheet": "C", "column_names": ["H", "G"], "receptor_label": "H", "guest_label": "G",
           "modelo": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], "non_abs_species": [], "algorithm": "Newton-Raphson", "model_settings": "Free",
           "optimizer": "trf", "initial_k": [3.0], "bounds": [{"min": -2.0, "max": 15.0}], "fixed_mask": [False], "multi_start_runs": 1}
    if signals:
        cfg.update(nmr_sheet="D", weights_mode="unit", signal_names=signals, signal_data=[{"col_name": s, "parent": "H"} for s in signals])
    else:
        cfg.update(spectra_sheet="D", channels_mode="all", channels_raw="All", eps_solver_mode="unconstrained", weighting_mode="none")
    return cfg


def run(report_path: str) -> int:
    from hmfit_gui_qt.version import BUILD_COMMIT, VERSION

    report = {"version": VERSION, "commit": BUILD_COMMIT, "frozen": bool(getattr(sys, "frozen", False)), "python": platform.python_version(),
              "platform": platform.platform(terse=True), "steps": []}
    work = Path(tempfile.mkdtemp(prefix="hmfit-self-test-"))
    state: dict = {}

    def write():
        Path(report_path).write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8")

    def step(name, function):
        t0 = time.monotonic()
        try:
            detail, ok = function(), True
        except Exception as exc:
            detail, ok = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}", False
        report["steps"].append({"step": name, "ok": ok, "detail": detail, "seconds": round(time.monotonic() - t0, 2)})
        write()                                            # after every step: a hang shows where it was
        return ok

    def close_to(value, expected):
        value = float(value)
        if abs(value - expected) > 1e-4:
            raise AssertionError(f"{value} instead of {expected}")
        return value

    def start():
        state["s"] = _Session(work)
        return f"platform {state['s'].app.platformName()}, {state['s'].win._tabs.count()} modules"

    def manual():
        from hmfit_gui_qt import manual_help as h

        folder = h.manual_dir()
        if folder is None:
            raise FileNotFoundError("no manual in this copy")
        missing = [p for p in [*h.PAGES.values(), h.PDF_NAME] if not (folder / p).is_file()]
        if missing:
            raise FileNotFoundError(str(missing))
        for f in folder.glob("_downloads/*/T*"):
            shutil.copy(f, work / f.name)
        opened = []
        original, h._open = h._open, lambda p: opened.append(p.name) or p.is_file()
        try:
            for action in (state["s"].win._help_menu.actions()):
                if action.text().replace("&", "").startswith(("User Manual", "Quick Start", "Tutorials", "Scientific", "Troubleshooting", "Help on")):
                    action.trigger()
        finally:
            h._open = original
        if len(opened) != 7:
            raise AssertionError(f"menu entries that opened a page: {opened}")
        return opened

    def nmr():
        s = state["s"]
        t = s.module(1)
        t.load_config(_equilibrium(work / "T03_nmr_musketeer_H1.xlsx", ["NH", "ArH 1", "ArH 2"]))
        s.pump(0.3)
        s.fit(t)
        state["first"] = s.save(t, work / "result.xlsx")
        return close_to(state["first"]["Refined value"], EXPECTED["nmr"])

    def plot():
        s = state["s"]
        picture = s.win.grab()
        if picture.isNull() or not picture.save(str(work / "window.png")):
            raise RuntimeError("the window could not be drawn")
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

        axes = [a for c in s.module(1).findChildren(FigureCanvasQTAgg) for a in c.figure.axes]
        if not any(a.lines or a.collections for a in axes):
            raise RuntimeError("no curve in the plots")
        return f"{len(axes)} axes"

    def spectroscopy():
        s = state["s"]
        t = s.module(0)
        t.load_config(_equilibrium(work / "T01_uvvis_musketeer.xlsx"))
        s.pump(0.3)
        s.fit(t)
        return close_to(s.save(t, work / "uv.xlsx")["Refined value"], EXPECTED["spectroscopy"])

    def acid_base():
        s = state["s"]
        t = s.module(2)
        t.btn_start_uvvis.click()
        t.load_known_ph_file("uvvis", str(work / "T07_pka_uvvis.csv"))
        t._go_to_step("chemistry")
        t.use_template("monoprotic")
        t._go_to_step("parameters")
        t.table_eq.item(0, 1).setText("6.0")
        s.pump(0.2)
        s.fit(t)
        return close_to(s.save(t, work / "pka.xlsx")["Refined value"], EXPECTED["acid_base"])

    def kinetics():
        import pandas as pd

        from hmfit.kinetics.data.fit_dataset import KineticsFitDataset

        s = state["s"]
        t = s.module(3)
        d = pd.read_csv(work / "T10_soil_S03.csv")
        t.model_opt_plots.set_mechanism_text("species: A, B\nA -> B ; k1\n")
        t._on_validate_mechanism()
        t._add_datasets([KineticsFitDataset(t=d.iloc[:, 0].to_numpy(float), y0={"A": 1.0, "B": 0.0}, D=d.iloc[:, 1:].to_numpy(float), technique="scalar",
                                            channel_labels=list(d.columns[1:]), name="T10", time_unit="day", loader_kind="matrix",
                                            observation_mode="common", observed_species=["A"])])
        t._update_fit_state()
        s.fit(t)
        return close_to(s.save(t, work / "kin.xlsx")["Refined value"], EXPECTED["kinetics"])

    def reopen():
        s = state["s"]
        (work / "T03_nmr_musketeer_H1.xlsx").unlink()
        s.win.close()
        s.win = s.new_window()                             # a window without the previous calculation
        s.win.show()
        s.pump(0.3)
        t = s.module(1)
        t._ask_config_or_results_path = lambda *a, **k: str(work / "result.xlsx")
        t.btn_import.click()
        s.pump(0.6)
        s.fit(t)
        again = s.save(t, work / "again.xlsx")
        for key in ("Refined value", "SE (refined scale)"):
            if again[key] != state["first"][key]:
                raise AssertionError(f"{key}: {again[key]!r} instead of {state['first'][key]!r}")
        return "identical constant and error without the data file"

    def workers():
        """Processes of the bootstrap: a packaged program must be able to start them."""
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context

        with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
            return sorted(pool.map(abs, [-1, -2, -3]))

    def run_info():
        import openpyxl

        rows = {str(r[1]): r[2] for r in openpyxl.load_workbook(work / "result.xlsx", read_only=True)["Run_Info"].iter_rows(values_only=True) if len(r) > 2}
        if rows.get("HM Fit version") != VERSION or (BUILD_COMMIT and rows.get("Version: commit") != BUILD_COMMIT):
            raise AssertionError(str({k: v for k, v in rows.items() if "ersion" in k}))
        return {k: rows[k] for k in ("HM Fit version", "Version: commit", "Version: numpy", "Version: scipy") if k in rows}

    def close():
        state["s"].win.close()
        state["s"].pump(0.3)
        return "closed"

    try:
        if step("start", start) and step("manual", manual):
            for name, f in (("nmr", nmr), ("plot", plot), ("run_info", run_info), ("spectroscopy", spectroscopy), ("acid_base", acid_base),
                            ("kinetics", kinetics), ("reopen", reopen), ("workers", workers)):
                step(name, f)
        if "s" in state:
            step("close", close)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    report["ok"] = len(report["steps"]) == 11 and all(s["ok"] for s in report["steps"])
    write()
    return 0 if report["ok"] else 1
