# SPDX-License-Identifier: GPL-3.0-or-later
"""Lazy plotting measurements (docs/LAZY_PLOTTING.md).

Usage: QT_QPA_PLATFORM=offscreen python validation/lazy_plotting_benchmark.py OUT.json

Per module: time to numeric results with eager PNG rendering (the previous GUI path) and without
(the GUI path now); acid-base: first display of a deferred page, reopening it (cached), and the
Excel export; spectroscopy: native drawing of the main page and of the first opened secondary page
in the tab's plot controller (offscreen canvas).
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))


def _med(fn, reps=5):
    ts = []
    out = None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), out


def main(out_path):
    from test_gui_core_consistency import _write_minimal_nmr_workbook
    from test_lazy_plotting import _ab_cfg
    from test_runtime_optimizations import _base_spectro_config, _build_spectro_dataset

    from hmfit_core import run_nmr, run_spectroscopy
    from hmfit_core.exports import write_results_xlsx
    from hmfit_core.run_acid_base import graph_png, run_acid_base

    res = {}
    with tempfile.TemporaryDirectory() as td:
        book = Path(td) / "s.xlsx"
        _build_spectro_dataset(book)
        cfg = dict(_base_spectro_config(book), efa_enabled=True, efa_eigenvalues=3)
        q = io.StringIO()
        with contextlib.redirect_stdout(q):
            run_spectroscopy(dict(cfg, render_graphs=True))       # warm-up
            t_e, _ = _med(lambda: run_spectroscopy(dict(cfg, render_graphs=True)))
            t_l, r_l = _med(lambda: run_spectroscopy(dict(cfg, render_graphs=False)))
        res["spectroscopy"] = {"time_to_results_eager_png_s": t_e, "time_to_results_lazy_s": t_l,
                               "pages": [p["id"] for p in r_l["availablePlots"]]}
        # native drawing in the GUI controller (offscreen)
        try:
            from PySide6.QtWidgets import QApplication

            from hmfit_gui_qt.tabs.spectroscopy_tab import SpectroscopyTab
            app = QApplication.instance() or QApplication([])  # noqa: F841
            tab = SpectroscopyTab()
            tab._last_result = r_l
            t0 = time.perf_counter()
            tab._build_plot_state_from_result(r_l)
            tab._render_current_plot()
            tab.canvas_main.draw()
            res["spectroscopy"]["main_page_native_draw_s"] = time.perf_counter() - t0
            ctrl = tab._plot_controller if hasattr(tab, "_plot_controller") else None
            if ctrl is not None:
                ctrl._plot_state.active_plot_index = 2
                t0 = time.perf_counter()
                ctrl.render_current_plot()
                tab.canvas_main.draw()
                res["spectroscopy"]["first_secondary_open_s"] = time.perf_counter() - t0
                t0 = time.perf_counter()
                ctrl.render_current_plot()
                tab.canvas_main.draw()
                res["spectroscopy"]["secondary_reopen_s"] = time.perf_counter() - t0
        except Exception as exc:  # GUI not available
            res["spectroscopy"]["gui_error"] = repr(exc)

        nbook = Path(td) / "n.ods"
        _write_minimal_nmr_workbook(nbook)
        ncfg = {"file_path": str(nbook), "nmr_sheet": "NMR", "conc_sheet": "Conc", "column_names": ["H (M)", "G (M)"],
                "signal_names": ["sig (H)"], "receptor_label": "H (M)", "guest_label": "G (M)",
                "modelo": [[1, 0], [0, 1], [1, 1]], "initial_k": [3.0], "bounds": [(0.0, 10.0)],
                "algorithm": "Newton-Raphson", "optimizer": "powell", "model_settings": "Free", "non_abs_species": [],
                "signal_parents": ["H (M)"]}
        with contextlib.redirect_stdout(q):
            run_nmr(dict(ncfg))
            t_e, _ = _med(lambda: run_nmr(dict(ncfg, render_graphs=True)))
            t_l, _ = _med(lambda: run_nmr(dict(ncfg, render_graphs=False)))
        res["nmr"] = {"time_to_results_eager_png_s": t_e, "time_to_results_lazy_s": t_l}

    t_e, _ = _med(lambda: run_acid_base(_ab_cfg(), progress_cb=lambda m: None))
    t_l, r = _med(lambda: run_acid_base(_ab_cfg(defer_graphs=True), progress_cb=lambda m: None))
    t0 = time.perf_counter()
    graph_png(r, "fit")
    t_open = time.perf_counter() - t0
    t0 = time.perf_counter()
    graph_png(r, "fit")
    t_reopen = time.perf_counter() - t0
    with tempfile.TemporaryDirectory() as td:
        t0 = time.perf_counter()
        write_results_xlsx(Path(td) / "ab.xlsx", constants=r.get("constants"), statistics=r.get("statistics"),
                           export_data=r.get("export_data"))
        t_x = time.perf_counter() - t0
    res["acid_base_spectroscopy"] = {"time_to_results_eager_png_s": t_e, "time_to_results_lazy_s": t_l,
                                     "first_open_fit_page_s": t_open, "reopen_cached_s": t_reopen,
                                     "excel_export_s": t_x}
    Path(out_path).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
