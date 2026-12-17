# SPDX-License-Identifier: GPL-3.0-or-later
"""What a module needs to use the results workspace and reproducible reports.

``ResultsWorkspaceMixin`` gives a module tab, with a few lines in each module:

* the run snapshot (``_results_project_snapshot``): configuration to restore and the
  embedded input files, taken when the run starts;
* the export arguments of the run whose results are on screen (``_results_export_kwargs``);
* opening a results workbook (``_open_results_file``) with the module's own ``load_config``;
* "Use fitted values as initial estimates" for stored results.

``wire_module`` (called by ``decorate_module``) adds what every module shares: the layout
controller (persistence, maximize/restore), relaxed combo widths, hidden pages that do not
widen the panel and the link between the Errors tab and the run it belongs to.
"""
from __future__ import annotations

import copy
from typing import Any

from PySide6.QtWidgets import QFileDialog, QMessageBox, QSplitter, QTabWidget, QWidget

MODULE_KEYS = {"SpectroscopyTab": "spectroscopy", "NMRTab": "nmr", "AcidBaseTab": "acid_base",
               "AcidBaseWorkspace": "acid_base", "KineticsTab": "kinetics"}


class ResultsWorkspaceMixin:
    RESULTS_MODULE = ""

    # ---- set up ----
    def _setup_results_workspace(self, *, extra_widget: QWidget | None = None, result_adapter=None) -> None:
        self.diagnostics.configure(module=self.RESULTS_MODULE, project_provider=self._results_project_snapshot,
                                   result_adapter=result_adapter,
                                   on_save=getattr(self, "_on_save_results_clicked", None) or self._on_save_results,
                                   extra_widget=extra_widget)
        self.diagnostics.set_use_fitted_handler(self._use_fitted_as_initial)

    # ---- snapshot of a run ----
    def _results_project_snapshot(self, config: dict[str, Any]) -> dict[str, Any]:
        from hmfit_core.reporting.project import embed_inputs

        project_config, inputs = embed_inputs(config)
        return {"project_config": project_config, "inputs": inputs}

    # ---- export ----
    def _results_record(self):
        return self.diagnostics.record_for(getattr(self, "_last_result", None))

    def _results_export_kwargs(self) -> dict[str, Any]:
        rec = self._results_record()
        if rec is None:
            return {}
        return {"record": rec, "project_config": rec.project_config, "inputs": rec.inputs,
                "export_mode": getattr(self, "_results_export_mode", "required")}

    def _ask_results_save_path(self, title: str = "Save results", extra_filters: tuple[str, ...] = ()) -> tuple[str, str]:
        """Save results dialog. When the source workbook has worksheets the calculation does
        not use, the file type offers the two export modes (required data only is the default);
        the choice is kept in ``_results_export_mode``. Returns (path, selected filter)."""
        from PySide6.QtWidgets import QFileDialog

        from hmfit_core.reporting.project import export_choices

        filters = ["Excel (*.xlsx)"]
        rec = self._results_record()
        all_filter = ""
        if rec is not None and rec.project_config is not None:
            try:
                ch = export_choices(rec.project_config, rec.inputs)
            except Exception:
                ch = {"differs": False}
            if ch.get("differs"):
                names = ch["required"]
                shown = ", ".join(names[:6]) + (", …" if len(names) > 6 else "")
                all_filter = f"Excel, all source worksheets: {ch['total']} of {ch['total']} (*.xlsx)"
                filters = [f"Excel, required data only (recommended): {ch['n_required']} of {ch['total']} source "
                           f"worksheets - {shown} (*.xlsx)", all_filter]
        path, selected = QFileDialog.getSaveFileName(self, title, self._default_results_name(),
                                                     ";;".join(filters + list(extra_filters)))
        self._results_export_mode = "all" if (all_filter and selected == all_filter) else "required"
        return path, selected or ""

    def _default_results_name(self) -> str:
        rec = self._results_record()
        return f"hmfit_{self.RESULTS_MODULE}_{rec.run_id}.xlsx" if rec is not None else "hmfit_results.xlsx"

    def _report_saved(self, path: str, info: Any) -> None:
        if isinstance(info, dict):
            state = "reproducible project included" if info.get("reproducible") else "NOT reproducible (see Summary)"
            self.log.info(f"Results saved to {path} ({state}).")
        else:
            self.log.info(f"Results saved to {path}")

    # ---- import ----
    def _open_results_file(self, path: str, *, quiet: bool = False) -> bool | None:
        from hmfit_gui_qt.widgets.project_import import open_results_workbook

        return open_results_workbook(self, path, module=self.RESULTS_MODULE, apply_config=self._apply_project_config,
                                     workspace=self.diagnostics, log=self.log, quiet=quiet)

    def _apply_project_config(self, config: dict[str, Any]) -> None:
        self.load_config(config)
        self._project_config_loaded = copy.deepcopy(config)

    def _import_config_or_results(self, path: str) -> bool:
        """Shared Import Config: JSON configuration, or an HM Fit results workbook."""
        if str(path).lower().endswith((".xlsx", ".xlsm")):
            opened = self._open_results_file(path)
            if opened is None:
                QMessageBox.information(self, "Open HM Fit results",
                                        "This workbook is not an HM Fit results file. To use it as experimental data, "
                                        "choose it as the data file instead.")
                return False
            return bool(opened)
        return False

    def _ask_config_or_results_path(self, title: str = "Import config or open HM Fit results") -> str:
        from hmfit_gui_qt.widgets.project_import import PROJECT_FILTER

        path, _ = QFileDialog.getOpenFileName(self, title, "", PROJECT_FILTER)
        return path

    # ---- stored results ----
    def _initial_values_config(self, config: dict[str, Any], record) -> dict[str, Any]:
        """Default for equilibrium modules: ``initial_k`` = the stored fitted log values."""
        values = [p.get("value") for p in record.parameters if not p.get("derived")]
        cfg = copy.deepcopy(config)
        current = list(cfg.get("initial_k") or [])
        if not values or any(v is None for v in values) or len(values) != len(current):
            raise ValueError("The stored parameters do not match the initial values of this configuration.")
        cfg["initial_k"] = [float(v) for v in values]
        return cfg

    def _use_fitted_as_initial(self, record) -> None:
        base = getattr(self, "_project_config_loaded", None)
        if not base:
            return
        try:
            self.load_config(self._initial_values_config(base, record))
        except Exception as exc:
            QMessageBox.warning(self, "Initial estimates", str(exc))
            return
        self.diagnostics.show_record(record)
        self.log.info(f"Initial estimates set to the fitted values of run {record.run_id}.")


def wire_module(tab: QWidget) -> None:
    """Layout controller, relaxed widths and Errors-tab run link for one module tab."""
    from hmfit_gui_qt.widgets.layout_utils import ModuleLayout, fit_hidden_pages, relax_combos

    key = MODULE_KEYS.get(type(tab).__name__, type(tab).__name__.lower())
    ws = getattr(tab, "diagnostics", None)
    main = getattr(tab, "_main_split", None)
    if isinstance(main, QSplitter) and getattr(tab, "_module_layout", None) is None:
        right = getattr(tab, "_right_split", None)
        if not isinstance(right, QSplitter):
            right = main.widget(main.count() - 1) if main.count() else None
            right = right if isinstance(right, QSplitter) and right.orientation().name == "Vertical" else None
        layout_key = key if type(tab).__name__ != "AcidBaseTab" else "acid_base_classic"
        tab._module_layout = ModuleLayout(tab, layout_key, main, right)
        if ws is not None and hasattr(ws, "set_layout_controller"):
            ws.set_layout_controller(tab._module_layout)
    scroll = getattr(tab, "_left_scroll", None)
    if scroll is not None and scroll.widget() is not None:
        relax_combos(scroll.widget())
        from hmfit_gui_qt.widgets.adaptive_panels import pin_wrapped_labels

        pin_wrapped_labels(scroll.widget())
        for tabs in scroll.widget().findChildren(QTabWidget):
            fit_hidden_pages(tabs)
    if ws is not None and hasattr(ws, "attach_error_output"):
        mop = getattr(tab, "model_opt_plots", None)
        for panel in {id(p): p for p in (getattr(mop, "errors_panel", None), getattr(tab, "errors_panel", None))
                      if p is not None}.values():
            if getattr(panel, "_hm_run_link", False):
                continue
            panel._hm_run_link = True
            panel.run_id_provider = lambda ws=ws: ws.current_record.run_id if ws.current_record is not None else None
            panel.output_ready.connect(ws.attach_error_output)


__all__ = ["ResultsWorkspaceMixin", "wire_module", "MODULE_KEYS"]
