# SPDX-License-Identifier: GPL-3.0-or-later
"""Help menu: the local manual opens offline, and a missing manual never stops HM Fit."""
import sys

import pytest

pytest.importorskip("PySide6")
from hmfit_gui_qt import manual_help as mh  # noqa: E402


@pytest.fixture
def manual(tmp_path, monkeypatch):
    root = tmp_path / "manual"
    for name in {*mh.PAGES.values(), mh.PDF_NAME}:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("x")
    monkeypatch.setenv("HMFIT_MANUAL_DIR", str(root))
    opened = []
    monkeypatch.setattr(mh, "_open", lambda p: opened.append(p) or True)
    return root, opened


def test_every_topic_opens_its_page(manual):
    root, opened = manual
    for topic, page in mh.PAGES.items():
        assert mh.open_manual(topic) == ""
        assert opened[-1] == root / page
    assert mh.open_manual_pdf() == "" and opened[-1].name == mh.PDF_NAME


def test_missing_manual_is_a_message(monkeypatch, tmp_path):
    monkeypatch.delenv("HMFIT_MANUAL_DIR", raising=False)
    monkeypatch.setattr(mh, "__file__", str(tmp_path / "a/b/c.py"))
    assert mh.manual_dir() is None
    assert "not included" in mh.open_manual() and "not included" in mh.open_manual_pdf()


def test_one_file_program_opens_a_lasting_copy(manual, monkeypatch, tmp_path):
    root, opened = manual
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path / "_MEI1"), raising=False)
    monkeypatch.setattr(mh.QStandardPaths, "writableLocation", staticmethod(lambda _w: str(tmp_path / "cache")))
    for _ in range(2):
        assert mh.open_manual("nmr") == ""
        assert (tmp_path / "cache") in opened[-1].parents and opened[-1].is_file()
    assert len(list((tmp_path / "cache").iterdir())) == 1


def test_menu_and_f1(manual, monkeypatch):
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    from hmfit_gui_qt.main_window import MainWindow

    monkeypatch.setattr(MainWindow, "check_for_updates_on_startup", lambda self: None)
    win = MainWindow()
    try:
        root, opened = manual
        actions = {a.text(): a for a in win._help_menu.actions()}
        for label in ("User Manual", "Quick Start", "Tutorials", "Scientific Reference", "Troubleshooting"):
            actions[label].trigger()
        assert [str(p.relative_to(root)) for p in opened] == [mh.PAGES[k] for k in ("manual", "quick_start", "tutorials", "reference", "troubleshooting")]
        from hmfit_gui_qt import main_window as mw

        dialogs = []
        monkeypatch.setattr(mw.QMessageBox, "about", staticmethod(lambda _, title, body: dialogs.append((title, body))))
        action = actions[f"Current version: {mw.VERSION}"]
        assert action.isEnabled()
        with monkeypatch.context() as patch:
            for version in ("0.3.0-beta.1", "9.9.9"):
                patch.setattr(mw, "VERSION", version)
                action.trigger()
                title, body = dialogs[-1]
                assert title == "About HM Fit" and version in body
                assert 'href="https://doi.org/10.5281/zenodo.25546676"' in body
                assert ("10.5281/zenodo.25546677" in body) == (version == "0.3.0-beta.1")
        f1 = actions["Help on this module"]
        assert f1.shortcut().toString() == "F1"
        for i, topic in enumerate(("spectroscopy", "nmr", "acid_base", "kinetics")):
            win._tabs.setCurrentIndex(i)
            f1.trigger()
            assert opened[-1] == root / mh.PAGES[topic]
    finally:
        win.close()
