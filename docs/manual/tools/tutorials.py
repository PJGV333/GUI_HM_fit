#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Runs every tutorial of the manual in the real window: pictures, workbook and numbers.

    python docs/manual/tools/tutorials.py            # all, one process per tutorial
    python docs/manual/tools/tutorials.py T03 T04    # some

Writes images/gui/Tnn_*.png, data/results/Tnn_result.xlsx and data/results/Tnn.json. The text of
the manual quotes the numbers of the json files; tools/check_manual.py compares both.
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from gui import MANUAL, WORK, App, equilibrium

RES = MANUAL / "data/results"
H11 = [("NH", "H"), ("ArH 1", "H"), ("ArH 2", "H")]


def workbook_numbers(path):
    import openpyxl

    wb = openpyxl.load_workbook(path, data_only=True)
    out = {}
    for name in ("Parameters", "Statistics"):
        rows = [[c for c in r] for r in wb[name].iter_rows(values_only=True)]
        head = next(i for i, r in enumerate(rows) if r[0] in ("Parameter ID", "Statistic"))
        cols = [str(c) for c in rows[head] if c is not None]
        out[name] = [dict(zip(cols, r)) for r in rows[head + 1:] if r[0] is not None and any(c is not None for c in r[1:])]
    out["sheets"] = wb.sheetnames
    return out


def finish(a, tab, tag, note=""):
    path = RES / f"{tag}_result.xlsx"
    a.save(tab, path)
    d = workbook_numbers(path)
    d["note"] = note
    (RES / f"{tag}.json").write_text(json.dumps(d, indent=1, ensure_ascii=False, default=str))
    for p in d["Parameters"]:
        print(tag, {k: v for k, v in p.items() if k in ("Parameter ID", "Refined value", "Linear value", "SE (refined scale)", "Relative SE of linear value (%)", "Status")})
    print(tag, {s["Statistic"]: s["Value"] for s in d["Statistics"][:9]})


def filled(base, w):
    """Rectangle of a table without its empty part, in the coordinates of ``base``."""
    from PySide6.QtCore import QPoint, QRect

    r = QRect(w.mapTo(base, QPoint(0, 0)), w.size())
    if hasattr(w, "rowCount"):
        h = w.horizontalHeader().height() + sum(w.rowHeight(i) for i in range(w.rowCount())) + 4
        r.setHeight(min(h, w.height()))
    return r


def to(base, below):
    """Rectangle of the top of ``base`` down to the bottom of ``below``."""
    from PySide6.QtCore import QRect

    return QRect(0, 0, base.width(), filled(base, below).bottom() + 9)


def eq_tutorial(tag, module, cfg, extra=()):
    """Data, model, parameters and Process Data in one figure; the result in another."""
    a = App((1180, 1900))
    t = a.module(module)
    t.load_config(cfg)
    a.pump(0.6)
    m = t.model_opt_plots
    g = t._data_group
    nmr = module == 1
    marks = [t.btn_choose_file, t.combo_conc_sheet, t.combo_shift_sheet, t._columns_scroll, t.channel_spec_widget, t.combo_weights] if nmr else \
            [t.btn_choose_file, t.combo_spectra_sheet, t.combo_conc_sheet, t._columns_scroll]
    marks += [getattr(t, n) for n in extra]
    data = a.grab(g, marks=marks, crop=[to(g, marks[-1] if extra else t.combo_weights if nmr else t._columns_scroll)])
    n = len(marks) + 1
    m.tabs.setCurrentIndex(0)
    a.pump()
    model = a.grab(m, marks=[m.spin_n_species, filled(m, m.model_table)], start=n, crop=[to(m, m.model_table)])
    m.tabs.setCurrentIndex(1)
    a.pump()
    par = a.grab(m, marks=[filled(m, m.params_table)], start=n + 2, crop=[to(m, m.params_table)])
    bar = a.grab(t.actions_bar, marks=[t.btn_process], start=n + 3)
    a.sheet(f"{tag}_steps", [data, bar], [model, par], back=True)
    a.run(t)
    a.result(f"{tag}_result", t)
    finish(a, t, tag)
    return a, t


def T01():
    eq_tutorial("T01", 0, equilibrium("T01_uvvis_musketeer.xlsx", ["H", "G"], [[1, 1]], [3.0]))


def T02():
    eq_tutorial("T02", 0, equilibrium("T02_uvvis_1_2.xlsx", ["H", "G"], [[1, 1], [1, 2]], [4.0, 8.0], silent=[1]))


def T03():
    eq_tutorial("T03", 1, equilibrium("T03_nmr_musketeer_H1.xlsx", ["H", "G"], [[1, 1]], [3.0], signals=H11))


def T04():
    eq_tutorial("T04", 1, equilibrium("T03_nmr_musketeer_H1.xlsx", ["H", "G"], [[1, 1], [1, 2]], [3.0, 4.0], signals=H11))


def T04b():
    eq_tutorial("T04b", 1, equilibrium("T04_nmr_musketeer_P31.xlsx", ["H", "G"], [[1, 1], [1, 2]], [3.0, 4.0], signals=[("31P ppm", "H")]))


def T05():
    eq_tutorial("T05", 1, equilibrium("T05_nmr_2_1.xlsx", ["H", "G"], [[1, 1], [2, 1]], [3.0, 6.0], signals=[("NH", "H"), ("ArH", "H")]))


def T06():
    eq_tutorial("T06", 1, equilibrium("T06_nmr_competition.xlsx", ["H", "G", "X"], [[1, 1, 0], [1, 0, 1]], [3.5, 2.5],
                                      signals=[("H_NH", "H"), ("X_CH3", "X")]))


def T06b():
    """The same fit with 10 starts."""
    eq_tutorial("T06b", 1, equilibrium("T06_nmr_competition.xlsx", ["H", "G", "X"], [[1, 1, 0], [1, 0, 1]], [3.5, 2.5],
                                       signals=[("H_NH", "H"), ("X_CH3", "X")], bounds=[{"min": 0.0, "max": 8.0}] * 2,
                                       multi_start_runs=10))


def known_ph(tag, file, template, start, kind="uvvis", dilution=None):
    from hmfit_gui_qt.widgets.known_ph_data import KnownPHDataPanel

    a = App((1180, 1900))
    ws = a.module(2)
    (ws.btn_start_uvvis if kind == "uvvis" else ws.btn_start_nmr).click()
    a.pump()
    ws.load_known_ph_file(kind, str(WORK / file))
    a.pump(0.4)
    k = ws.findChildren(KnownPHDataPanel)[0]
    if dilution:
        dilution(a, ws, k)
    ws._go_to_step("data")
    a.pump(0.3)
    marks = [k.btn_import, k.combo_scale, k.table_columns, k.btn_concentrations, k.table_samples]
    data = a.grab(k, marks=marks, crop=[to(k, k.table_samples)])
    ws._go_to_step("chemistry")
    ws.use_template(template)
    a.pump(0.3)
    tab = ws.sections
    eq = a.grab(tab, marks=[ws.btn_template, filled(tab, ws.table_eq)], start=6, crop=[to(tab, ws.table_eq)])
    ws._go_to_step("parameters")
    for row, v in enumerate(start):
        ws.table_eq.item(row, 1).setText(str(v))
    a.pump(0.3)
    par = a.grab(tab, marks=[filled(tab, ws.table_params)], start=8, crop=[to(tab, ws.table_params)])
    bar = a.grab(ws.actions_bar, marks=[ws.btn_process], start=9)
    a.sheet(f"{tag}_steps", [data], [eq, par, bar])
    a.run(ws)
    a.result(f"{tag}_result", ws)
    ws.show_view("species")
    a.result(f"{tag}_species", ws, height=560, plot=560)
    finish(a, ws, tag)
    return a, ws


def T07():
    known_ph("T07", "T07_pka_uvvis.csv", "monoprotic", [6.0])


def T08():
    known_ph("T08", "T08_pka_diprotic.csv", "diprotic", [5.0, 9.0])


def T09():
    """Germanic acid with 0.0326 M excess of strong base, titrated with 0.5022 M strong acid."""
    a = App((1180, 1900))
    ws = a.module(2)
    ws.btn_start_titration.click()
    a.pump()
    ws.load_data_file(str(WORK / "T09_germanic_acid.csv"))
    ws.use_template("monoprotic")
    ws.sections.setCurrentIndex(0)
    ws.spin_v0.setValue(114.0)
    for edit, v in ((ws.edit_conc, "0.00842053"), (ws.edit_strong_acid, "-0.0326422"), (ws.edit_titrant_conc, "0.5022")):
        edit.setText(v)
        edit.editingFinished.emit()
    ws.combo_titrant.setCurrentIndex(1)
    ws.combo_titrant.activated.emit(1)
    ws.spin_pkw.setValue(13.78)
    a.pump(0.4)
    tab = ws.sections
    cond = a.grab(tab, marks=[ws.spin_v0, ws.edit_conc, ws.edit_strong_acid, ws.combo_titrant, ws.edit_titrant_conc, ws.spin_pkw], start=2, crop=[to(tab, ws.spin_pkw)])
    data = a.grab(ws._left_panel, marks=[ws.btn_import_data], crop=[to(ws._left_panel, ws.lbl_data_summary)]) if hasattr(ws, "btn_import_data") and hasattr(ws, "lbl_data_summary") else None
    ws._go_to_step("parameters")
    ws.table_eq.item(0, 1).setText("9.5")
    a.pump(0.3)
    par = a.grab(tab, marks=[filled(tab, ws.table_params)], start=8, crop=[to(tab, ws.table_params)])
    bar = a.grab(ws.actions_bar, marks=[ws.btn_process], start=9)
    a.sheet("T09_steps", [i for i in (data, cond) if i], [par, bar])
    a.run(ws)
    a.result("T09_result", ws, height=960)
    finish(a, ws, "T09")


def kin(tag, file, mech, y0, unit, time_unit, technique="scalar", observed=None, assignment=None, start=None, weights=None,
        signal_unit="", fixed=()):
    import pandas as pd

    from hmfit.kinetics.data.fit_dataset import KineticsFitDataset

    runs = []
    for f, assign in zip([file] if isinstance(file, str) else file, assignment if isinstance(file, (list, tuple)) else [assignment]):
        df = pd.read_csv(WORK / f)
        kw = {}
        if observed:
            kw.update(observation_mode="common", observed_species=observed)
        if assign:
            kw.update(observation_mode="per_channel", signal_assignment=assign)
        runs.append(KineticsFitDataset(t=df.iloc[:, 0].to_numpy(float), y0=dict(y0), D=df.iloc[:, 1:].to_numpy(float), technique=technique,
                                       channel_labels=list(df.columns[1:]), name=Path(f).stem, time_unit=time_unit, concentration_unit=unit,
                                       signal_unit=signal_unit, source_path=str(WORK / f), loader_kind="matrix", **kw))
    a = App((1180, 1700))
    t = a.module(3)
    m = t.model_opt_plots
    m.set_mechanism_text(mech)
    t._on_validate_mechanism()
    t._add_datasets(runs)
    t._update_fit_state()
    a.pump(0.4)
    bld = m.mechanism_builder if hasattr(m, "mechanism_builder") else m.builder
    left = a.grab(t._input_split, marks=[t.btn_import_dataset, t.btn_signal_species, bld.btn_view_text, bld.btn_validate], crop=[to(t._input_split, bld.interpretation)])
    t.workflow.step_button("parameters").click()
    if start:
        set_params(m, start, fixed)
    a.pump(0.3)
    par = a.grab(m, marks=[filled(m, m.params_table)], start=5, crop=[to(m, m.params_table)])
    bar = a.grab(t.actions_bar, marks=[t.btn_process], start=6)
    a.sheet(f"{tag}_steps", [left], [par, bar])
    a.run(t)
    a.result(f"{tag}_result", t)
    finish(a, t, tag)
    return a, t


def set_params(m, start, fixed=()):
    tb = m.params_table
    head = [tb.horizontalHeaderItem(c).text() for c in range(tb.columnCount())]
    for r in range(tb.rowCount()):
        name = tb.item(r, head.index("Name")).text()
        if name in fixed:
            box = tb.cellWidget(r, head.index("Fixed"))
            if box is not None:
                (box if hasattr(box, "setChecked") else box.findChild(__import__("PySide6.QtWidgets", fromlist=["QCheckBox"]).QCheckBox)).setChecked(True)
            else:
                from PySide6.QtCore import Qt

                tb.item(r, head.index("Fixed")).setCheckState(Qt.CheckState.Checked)
        if name in start:
            cell = tb.cellWidget(r, head.index("Value"))
            if cell is not None:
                cell.setValue(start[name])
            else:
                tb.item(r, head.index("Value")).setText(str(start[name]))


def known(sp):
    return {"species": [sp], "mode": "known", "coefficients": [1.0]}


def T10():
    kin("T10", "T10_soil_S03.csv", "species: A, B\nA -> B ; k1\n", {"A": 1.0, "B": 0.0}, "", "day", observed=["A"], start={"k1": 0.5}, signal_unit="% applied")


def T11():
    kin("T11", "T11_consecutive.csv", "species: A, B, C\nA -> B ; k1\nB -> C ; k2\n", {"A": 1e-3, "B": 0.0, "C": 0.0}, "M", "s",
        technique="spec_channels", start={"k1": 0.1, "k2": 0.01})


Y12 = {"An": 21.57, "Ac": 4.42}                       # initial values of the authors' own fit


def T12():
    """First-order hydrolysis: a model that these data reject."""
    kin("T12", "T12_anhydride_nmr.csv", "species: An, Ac\nAn -> 2 Ac ; k1\n", Y12, "mM", "min", technique="nmr_integrals",
        assignment=[known("An"), known("Ac")], start={"k1": 0.005}, signal_unit="mM")


def T12b():
    """The carboxylate reverses the first step through a silent intermediate I; k3 only sets the time scale of I."""
    kin("T12b", "T12_anhydride_nmr.csv", "species: An, Ac, I\nAn -> Ac + I ; k1\nI + Ac -> An ; kr\nI -> Ac ; k3\n", {**Y12, "I": 0.0}, "mM", "min",
        technique="nmr_integrals", assignment=[known("An"), known("Ac")], start={"k1": 0.005, "kr": 10.0, "k3": 100.0}, fixed=["k3"], signal_unit="mM")


def T13():
    kin("T13", ["T13_focus_D_parent.csv", "T13_focus_D_m1.csv"], "species: P, M, S\nP -> M ; k1\nP -> S ; k2\nM -> S ; k3\n", {"P": 100.75, "M": 0.0, "S": 0.0}, "", "day",
        assignment=[[known("P")], [known("M")]], start={"k1": 0.05, "k2": 0.05, "k3": 0.01}, signal_unit="% applied")


def T14():
    """Errors tab: bootstrap with a full refit of every replicate, on the fit of T03."""
    a = App()
    t = a.module(1)
    t.load_config(equilibrium("T03_nmr_musketeer_H1.xlsx", ["H", "G"], [[1, 1]], [3.0], signals=H11))
    a.run(t)
    m = t.model_opt_plots
    m.tabs.setCurrentIndex(3)
    e = m.errors_panel if hasattr(m, "errors_panel") else m
    from PySide6.QtWidgets import QComboBox, QLineEdit, QSpinBox

    method = next(c for c in m.findChildren(QComboBox) if c.findText("Bootstrap (full refit, audit)") >= 0)
    method.setCurrentIndex(method.findText("Bootstrap (full refit, audit)"))
    a.pump()
    next(c for c in m.findChildren(QLineEdit) if c.placeholderText() == "optional").setText("1")
    a.shot("T14_1_settings", widget=m, marks=[method, e.spin_error_b, e.edit_error_seed, e.combo_error_block, e.btn_error_compute])
    btn = e.btn_error_compute
    btn.click()
    a.pump(1)
    import time

    t0 = time.monotonic()
    while (e._errors_worker is not None or e._errors_last_output is None) and time.monotonic() - t0 < 120:
        a.pump(0.2)
    a.pump(0.5)
    m.tabs.setCurrentIndex(3)
    print("T14", a.messages[-2:], e.lbl_error_progress.text() if hasattr(e, "lbl_error_progress") else "")
    a.win.resize(1440, 1400)
    a.pump(0.5)
    from PySide6.QtWidgets import QScrollArea

    p = e.table_error_results
    while p is not None:
        p = p.parentWidget()
        if isinstance(p, QScrollArea):
            p.ensureWidgetVisible(e.table_error_corr)
    a.shot("T14_2_result", widget=m)
    finish(a, t, "T14")
    tb = e.table_error_results
    row = {tb.horizontalHeaderItem(c).text(): tb.item(0, c).text() for c in range(tb.columnCount()) if tb.item(0, c)}
    d = json.loads((RES / "T14.json").read_text())
    d["bootstrap"] = row
    (RES / "T14.json").write_text(json.dumps(d, indent=1, ensure_ascii=False, default=str))
    print("T14", row)


def T16():
    """Reopen the workbook of T04 in a new session, without the data file, and repeat the fit."""
    a = App()
    t = a.module(1)
    (WORK / "T03_nmr_musketeer_H1.xlsx").unlink()
    src = RES / "T04_result.xlsx"
    t._ask_config_or_results_path = lambda *x, **k: str(src)
    t.btn_import.click()
    a.pump(1)
    a.result("T16_reopened", t)
    a.run(t)
    a.result("T16_recomputed", t)
    finish(a, t, "T16")
    print("T16", a.messages)


def T17():
    """The data and model of T04 with stepwise constants."""
    eq_tutorial("T17", 1, equilibrium("T03_nmr_musketeer_H1.xlsx", ["H", "G"], [[1, 1], [1, 2]], [3.0, 1.0], signals=H11, setting="Step by step"))


def T17n():
    eq_tutorial("T17n", 1, equilibrium("T03_nmr_musketeer_H1.xlsx", ["H", "G"], [[1, 1], [1, 2]], [2.5], signals=H11, setting="Non-cooperative"))


def T17m():
    """The same model from another start: the fit ends in the other minimum."""
    eq_tutorial("T17m", 1, equilibrium("T03_nmr_musketeer_H1.xlsx", ["H", "G"], [[1, 1], [1, 2]], [3.0], signals=H11, setting="Non-cooperative"))


def T17f():
    """log b11 fixed at the value of the 1:1 model."""
    eq_tutorial("T17f", 1, equilibrium("T03_nmr_musketeer_H1.xlsx", ["H", "G"], [[1, 1], [1, 2]], [2.467, 4.0], signals=H11, fixed_mask=[True, False]))


def T18():
    """The signals of T03 assigned to the wrong component."""
    eq_tutorial("T18", 1, equilibrium("T03_nmr_musketeer_H1.xlsx", ["H", "G"], [[1, 1]], [3.0], signals=[(s, "G") for s, _ in H11]))


def f01(tag, estimator, mu=0.01):
    eq_tutorial(tag, 0, equilibrium("F01_fluorescence.xlsx", ["H", "G"], [[1, 1]], [4.0], silent=[1], estimator=estimator, mu=mu, alpha_smooth=0.0), extra=["combo_eps_solver_mode"])


def T19():
    f01("T19", "unconstrained")


def T19p():
    f01("T19p", "soft_penalty")


def T19n():
    f01("T19n", "nnls_hard")


def T20():
    """T02 reconstructed with two singular values, one less than the absorbing species."""
    eq_tutorial("T20", 0, equilibrium("T02_uvvis_1_2.xlsx", ["H", "G"], [[1, 1], [1, 2]], [4.0, 8.0], silent=[1], efa_enabled=True, efa_eigenvalues=2), extra=["chk_efa", "spin_efa_eigen"])


def T20c():
    eq_tutorial("T20c", 0, equilibrium("T02_uvvis_1_2.xlsx", ["H", "G"], [[1, 1], [1, 2]], [4.0, 8.0], silent=[1], efa_enabled=True, efa_eigenvalues=3), extra=["chk_efa", "spin_efa_eigen"])


def T21():
    """Two parallel losses of P when only P is measured."""
    kin("T21", "T13_focus_D_parent.csv", "species: P, M, S\nP -> M ; k1\nP -> S ; k2\n", {"P": 100.75, "M": 0.0, "S": 0.0}, "", "day",
        assignment=[known("P")], start={"k1": 0.05, "k2": 0.05}, signal_unit="% applied")


def T22():
    """pKa of samples that were diluted by the titrant: without and with the volumes."""
    from hmfit_gui_qt.widgets.sample_concentrations import SampleConcentrationsDialog

    known_ph("T22u", "T22_pka_dilution.csv", "monoprotic", [7.0])
    spec = {}

    def dilution(a, ws, k):
        import pandas as pd

        v = pd.read_csv(WORK / "T22_pka_dilution.csv").volume_mL.tolist()
        spec.update(mode="volumes", initial_volume=2.0, added_volume=v, initial={"Compound": 1e-4}, titrant={"Compound": 0.0})
        d = SampleConcentrationsDialog(k.measurement.sample_names, ["Compound"], spec, a.win, pH=k.measurement.pH, file_columns={"volume_mL": v}, volume_hint="volume_mL")
        d.show()
        a.pump(0.4)
        a.shot("T22_dialog", widget=d, marks=[d.combo_mode, d.edit_v0, d.table_stock, d.combo_fill, d.table])
        k.measurement.sample_concentrations = d.spec()
        d.close()
        k.refresh()
        k.changed.emit("data")
        a.pump(0.4)

    known_ph("T22", "T22_pka_dilution.csv", "monoprotic", [7.0], dilution=dilution)


def T24():
    """One component only: a dye that dimerizes."""
    c = equilibrium("T24_dimer.xlsx", ["D", "-"], [[1, 1]], [4.0])
    c.update(column_names=["D"], modelo=[[1.0], [2.0]], receptor_label="D", guest_label="")
    eq_tutorial("T24", 0, c)


ALL = {k: v for k, v in globals().items() if k[0] == "T" and k[1:3].isdigit()}

if __name__ == "__main__":
    RES.mkdir(parents=True, exist_ok=True)
    want = sys.argv[1:] or list(ALL)
    if len(want) == 1:
        ALL[want[0]]()
        sys.stdout.flush()
        os._exit(0)
    call = lambda k: (k, subprocess.run([sys.executable, __file__, k], capture_output=True, text=True, timeout=600))
    bad = 0
    with ThreadPoolExecutor(4) as pool:
        # T16 deletes the working copy of a data file: it runs alone, after the others
        first = [k for k in want if k != "T16"]
        for k, r in [*pool.map(call, first), *map(call, [k for k in want if k == "T16"])]:
            print(r.stdout, end="")
            if r.returncode or not r.stdout:
                bad += 1
                print(f"{k} FAILED\n{r.stderr[-1500:]}")
    sys.exit(bool(bad))
