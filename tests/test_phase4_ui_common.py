"""Phase 4.1: components shared by the four module tabs (Qt offscreen)."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_actions_bar_order_and_state_rule(qapp):
    from hmfit_gui_qt.widgets.module_panels import ActionsBar

    bar = ActionsBar(extra=[("btn_render_graphs", "Render graphs")])
    texts = [b.text() for b in bar.buttons_in_order()]
    # files on the left, calculation on the right (Phase 4.2)
    assert texts == ["Import Config", "Export Config", "Save results", "Reset Calculation", "Process Data",
                     "Cancel", "Render graphs"]

    def state():
        return {n: getattr(bar, n).isEnabled() for n in ("btn_import", "btn_export", "btn_reset", "btn_process",
                                                         "btn_cancel", "btn_save")}

    bar.update_states(running=False, can_process=False)          # no data
    assert state() == dict(btn_import=True, btn_export=True, btn_reset=True, btn_process=False,
                           btn_cancel=False, btn_save=False)
    assert bar.btn_process.toolTip()
    bar.update_states(running=False, can_process=True)           # ready
    assert state()["btn_process"] and not state()["btn_save"]
    bar.update_states(running=True, can_process=True)            # running
    assert state() == dict(btn_import=False, btn_export=False, btn_reset=False, btn_process=False,
                           btn_cancel=True, btn_save=False)
    assert bar.btn_process.text() == "Processing..."
    bar.update_states(running=False, can_process=True, has_result=True, result_ok=True)   # finished
    assert state()["btn_save"] and bar.btn_process.text() == "Process Data"
    bar.update_states(running=False, can_process=True, has_result=True, result_ok=False)  # failed
    assert not state()["btn_save"]


def test_fit_status_never_claims_convergence():
    from hmfit_gui_qt.widgets.fit_status import FAILED, FINISHED, WARNINGS, summarize_fit

    ok = summarize_fit({"success": True, "stability_indicator": {"status": "excellent"}})
    assert ok["status"] == FINISHED and "converg" not in ok["label"].lower()
    assert "available checks" in ok["label"]
    assert summarize_fit({"success": False, "message": "x"})["status"] == FAILED
    assert summarize_fit(None)["status"] == FAILED
    w = summarize_fit({"success": True, "warnings": ["residuals correlated"],
                       "diagnostics": {"convergence_warnings": ["max nfev"], "warnings": ["max nfev"]}})
    assert w["status"] == WARNINGS and w["warnings"] == ["residuals correlated", "max nfev"]
    local = summarize_fit({"success": True, "export_data": {"local_optimality": {"status": "improvement_found"}}})
    assert local["status"] == WARNINGS
    unstable = summarize_fit({"success": True, "stability_indicator": {"status": "critical", "label": "Ill-conditioned"}})
    assert unstable["warnings"] == ["Stability: Ill-conditioned"]
    notes = summarize_fit({"success": True, "export_data": {"uncertainty_notes": ["conditional on weights"]}})
    assert notes["status"] == FINISHED and notes["notes"] == ["conditional on weights"]


def test_log_console_records_message_kinds_without_changing_text(qapp):
    from hmfit_gui_qt.widgets.log_console import LogConsole, MessageKind

    log = LogConsole()
    log.info("Ready.")
    log.progress("Run 1/1...")
    log.result("Fit complete.")
    log.diagnostic("[UI] buffering")
    log.append_text("ERROR: bad file")
    log.append_text("Warning: first volume is zero")
    assert [k for k, _ in log.entries()] == [MessageKind.INFO, MessageKind.PROGRESS, MessageKind.RESULT,
                                            MessageKind.DIAGNOSTIC, MessageKind.ERROR, MessageKind.WARNING]
    texts = ["Ready.", "Run 1/1...", "Fit complete.", "[UI] buffering", "ERROR: bad file",
             "Warning: first volume is zero"]
    assert log.messages_text().splitlines() == texts            # the record keeps the text as written
    view = log.toPlainText().splitlines()                        # the view adds time + a readable tag
    assert [line.split(None, 2)[1] for line in view] == ["INFO", "RUN", "RESULT", "DIAG", "ERROR", "WARN"]
    assert [line.split(None, 2)[2] for line in view] == texts
    log.clear()
    assert log.entries() == [] and log.toPlainText() == ""


def test_diagnostics_panel_status_lifecycle(qapp):
    from hmfit_gui_qt.widgets.module_panels import DiagnosticsPanel

    panel = DiagnosticsPanel(stability_toggle=False)
    assert panel.chk_show_diag.isHidden()
    panel.set_running_status()
    assert panel.lbl_fit_status.text() == "Fit: running..." and panel.lbl_stability_light.text() == "Stability: -"
    panel.show_result_status({"success": True, "warnings": ["w"],
                              "stability_indicator": {"label": "Stable", "icon": "", "cond": 1.0, "max_abs_corr": 0.0}})
    assert "1 warning" in panel.lbl_fit_status.text() and "- w" in panel.lbl_fit_status.toolTip()
    # the core's icon (a green check for "Stable") is not shown: conditioning is not validity
    assert panel.lbl_stability_light.text().startswith("Stability: Stable (cond=1.00e+00")
    panel.set_failed_status("boom")
    assert panel.lbl_fit_status.text() == "Fit: failed" and panel.lbl_stability_light.text() == "Stability: -"
