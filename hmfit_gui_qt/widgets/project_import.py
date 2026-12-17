# SPDX-License-Identifier: GPL-3.0-or-later
"""Open an HM Fit results workbook as a reproducible project (shared by the modules).

``open_results_workbook`` recognises three kinds of XLSX:

* a reproducible HM Fit project (``HMFit_Project`` sheet): validated, the embedded input
  files are written to a per-run cache folder, the module's configuration is restored with
  the *original* initial values, and the stored results are shown as "Stored results"
  (nothing is recalculated until Process Data);
* an older HM Fit results workbook: refused with the exact list of what is missing;
* an ordinary experimental workbook: returns ``None`` so the caller treats it as data.

Everything that can fail (reading, decoding, integrity, materializing the inputs) is done
before the module is touched, so a failed import leaves the active work unchanged.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable

from PySide6.QtWidgets import QMessageBox, QWidget

from hmfit_core.reporting import project as P
from hmfit_core.reporting.run_record import MODULE_TITLES, RunRecord

PROJECT_FILTER = "HM Fit configuration or results (*.json *.xlsx);;JSON (*.json);;HM Fit results (*.xlsx)"


def reproduction_folder(run_id: str) -> Path:
    from PySide6.QtCore import QStandardPaths

    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation) or str(
        Path.home() / ".hmfit")
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(run_id))[:80] or "run"
    return Path(base) / "reproduced_inputs" / safe


def open_results_workbook(parent: QWidget, path: str, *, module: str,
                          apply_config: Callable[[dict[str, Any]], None],
                          workspace=None, log=None, quiet: bool = False) -> bool | None:
    """True: project opened; False: refused (message shown); None: not an HM Fit results file."""
    def warn(title: str, text: str) -> None:
        if log is not None:
            log.warning(f"{title}: {text}")
        if not quiet:
            QMessageBox.warning(parent, title, text)

    info = P.classify_workbook(path)
    if info["kind"] == "data":
        return None
    if info["kind"] == "unreadable":
        warn("Open HM Fit results", f"The file cannot be read as an XLSX workbook:\n{info.get('error')}")
        return False
    if info["kind"] == "legacy_report":
        warn("Open HM Fit results",
             "This is a results workbook written by an earlier HM Fit version. It cannot reproduce the "
             "calculation because it does not contain:\n• " + "\n• ".join(info.get("missing") or []) +
             "\n\nOpen the original data and configuration (JSON) instead, then save the results again to "
             "obtain a reproducible workbook.")
        return False
    try:
        payload = P.read_project_sheet(path)
    except P.ProjectError as exc:
        warn("Open HM Fit results", f"The project in this workbook cannot be used:\n{exc}")
        return False
    if payload["module"] != module:
        warn("Open HM Fit results", f"This workbook was produced by the {MODULE_TITLES.get(payload['module'])} "
                                    f"module. Open it from that module.")
        return False
    notes: list[str] = []
    try:
        diffs = P.compare_visible_inputs(path, payload)
    except Exception as exc:  # the visible copy is informative only
        diffs = [f"visible data sheets could not be compared ({exc})"]
    if diffs:
        notes.append("The visible experimental sheets differ from the data embedded in the project; the embedded "
                     "data (the data actually fitted) are used:\n• " + "\n• ".join(diffs[:5]))
    missing = list((payload.get("inputs") or {}).get("missing") or [])
    try:
        folder = reproduction_folder(payload["run_id"])
        config = P.materialize_inputs(payload["config"], payload["inputs"], folder)
    except Exception as exc:
        warn("Open HM Fit results", f"The embedded data could not be restored:\n{exc}")
        return False
    stored = RunRecord.from_dict(payload["stored_results"], config=payload["config"], inputs=payload["inputs"])
    stored.project_config = copy.deepcopy(payload["config"])
    try:
        apply_config(copy.deepcopy(config))
    except Exception as exc:
        warn("Open HM Fit results", f"The configuration of the stored run could not be applied:\n{exc}")
        return False
    if workspace is not None:
        workspace.show_stored(stored)
    if log is not None:
        log.info(f"HM Fit results opened: run {payload['run_id']} ({payload.get('technique') or module}), "
                 f"HM Fit {payload.get('hmfit_version')}. The original initial values and settings are restored; "
                 "the stored results are shown. Process Data repeats the calculation.")
        if missing:
            log.warning("Input files not embedded at export (the calculation cannot be repeated): "
                        + ", ".join(missing))
    for n in notes:
        warn("Open HM Fit results", n)
    return True


__all__ = ["open_results_workbook", "reproduction_folder", "PROJECT_FILTER"]
