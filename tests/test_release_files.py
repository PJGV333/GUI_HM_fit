# SPDX-License-Identifier: GPL-3.0-or-later
"""What is published: the updater with a beta beside the stable version, the sandbox, the citation and the web pages."""
import importlib.util
import re
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

from hmfit_gui_qt.update_utils import (
    default_update_channel_for_version,
    is_newer_version,
    select_release_asset,
    select_release_for_channel,
)
from hmfit_gui_qt.version import VERSION

ROOT = Path(__file__).resolve().parents[1]
FILES = ["linux-x86_64.AppImage", "linux-x86_64.flatpak", "windows-x64-portable.exe", "windows-x64-setup.exe"]


def release(v, pre=False, draft=False):
    names = [f"HMFit-{v}-{f}" for f in FILES] + [f"HMFit_Manual_EN_{v}.pdf", f"HMFit_Tutorials_{v}.zip", "SHA256SUMS.txt"]
    return {"tag_name": f"v{v}", "prerelease": pre, "draft": draft, "published_at": "2026-12-22T00:00:00Z",
            "assets": [{"name": n, "browser_download_url": f"https://example.invalid/{n}"} for n in names]}


OLD = [release("0.2.0"), release("0.1.0-beta.2", True), release("0.1.0‑beta.1", True)]      # the first one has other hyphens
BETA = [release("0.3.0-beta.1", True), *OLD]
FINAL = [release("0.3.0"), *BETA]


def offered(releases, installed, channel=None):
    """Version offered to a copy of HM Fit, or None. The same steps as ReleaseCheckWorker."""
    r = select_release_for_channel(releases, channel or default_update_channel_for_version(installed))
    return r["tag_name"] if r and is_newer_version(r["tag_name"], installed) else None


def test_a_stable_copy_is_not_moved_to_the_beta():
    assert offered(BETA, "0.2.0") is None
    assert offered(BETA, "0.2.0", "beta") == "v0.3.0-beta.1"            # only when the person chose that channel


def test_the_beta_is_not_offered_an_older_version_nor_itself():
    assert offered(BETA, "0.3.0-beta.1") is None
    assert offered(BETA, "0.3.0-beta.1", "stable") is None
    assert offered(OLD, "0.3.0-beta.1", "stable") is None


def test_the_final_version_follows_its_beta_and_the_updates_end_there():
    for channel in ("beta", "stable"):
        assert offered(FINAL, "0.3.0-beta.1", channel) == "v0.3.0"
        assert offered(FINAL, "0.3.0", channel) is None
    assert offered([release("0.3.0-beta.10", True), *BETA], "0.3.0-beta.2") == "v0.3.0-beta.10"
    assert offered([release("0.3.0", draft=True), *BETA], "0.3.0-beta.1") is None


@pytest.mark.parametrize("system, kind, ending", [("linux", "appimage", ".AppImage"), ("linux", "flatpak", ".flatpak"),
                                                  ("windows", "windows-portable", "portable.exe"), ("windows", "windows-installer", "setup.exe")])
def test_each_package_finds_its_file_among_the_manuals(system, kind, ending):
    assert select_release_asset(BETA[0]["assets"], system, kind)["name"].endswith(ending)


def test_the_flatpak_cannot_leave_its_sandbox_and_opens_the_page_instead(monkeypatch):
    pytest.importorskip("PySide6")
    args = yaml.safe_load((ROOT / "org.hmfit.HMFit.yml").read_text())["finish-args"]
    assert not [a for a in args if "talk-name" in a or "own-name" in a or a in ("--filesystem=host", "--device=all")]
    from types import SimpleNamespace

    from PySide6.QtWidgets import QMessageBox

    from hmfit_gui_qt import main_window as mw

    opened, asked = [], []
    monkeypatch.setattr(mw.QDesktopServices, "openUrl", lambda u: opened.append(u.toString()) or True)
    monkeypatch.setattr(mw.QMessageBox, "question", staticmethod(lambda _p, _t, text, *a: asked.append(text) or QMessageBox.Yes))
    win = SimpleNamespace(_runtime_context=SimpleNamespace(package_kind="flatpak"), _update_channel="beta", _distribution_label=lambda: "Flatpak",
                          _start_update_download=lambda _r: pytest.fail("the Flatpak must not download"))
    win._update_action_text = lambda name="": mw.MainWindow._update_action_text(win, name)
    mw.MainWindow._on_update_available(win, {"tag_name": "v9.0.0", "asset_name": "HMFit-9.0.0-linux-x86_64.flatpak", "release_url": "https://example.invalid/r"})
    assert opened == ["https://example.invalid/r"]
    assert "flatpak install --user --or-update ./HMFit-9.0.0-linux-x86_64.flatpak" in asked[0]


def test_version_citation_and_notes_agree():
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert cff["version"] == VERSION and cff["repository-artifact"].endswith(f"/v{VERSION}")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert all(f"{a['given-names']} {a['family-names']}" in readme for a in cff["authors"])
    assert (ROOT / f"docs/releases/v{VERSION}.md").is_file()


@pytest.mark.parametrize("name", ["README.md", "README.es.md"])
def test_readme_files_and_version(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    for link in re.findall(r"\]\((?!https?:|#)([^)#]+)", text):
        assert (ROOT / link).exists(), link
    assert {v for v in re.findall(r"HMFit[-_][\w.-]*?(\d+\.\d+\.\d+(?:-\w+\.\d+)?)", text)} == {VERSION}


def test_the_web_pages_keep_every_version(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("build_site", ROOT / "docs/site/build_site.py")
    site = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(site)
    versions = ["0.3.0-beta.1", "0.3.0", "0.4.0-beta.1"]
    for v in versions:
        with zipfile.ZipFile(tmp_path / f"HMFit_Documentation_{v}.zip", "w") as z:
            for page in ("index.html", "es/index.html"):
                z.writestr(f"HMFit_Documentation_{v}/{page}", v)
    monkeypatch.setattr(sys, "argv", ["x", "--docs", str(tmp_path), "--out", str(tmp_path / "site")])
    site.main()
    for v in versions:
        assert (tmp_path / "site" / v / "es/index.html").read_text() == v
    page = (tmp_path / "site/index.html").read_text(encoding="utf-8")
    assert "{{" not in page
    assert page.index('id="v0.3.0"') < page.index('id="v0.4.0-beta.1"')      # the stable version first, then the newer beta
    assert 'id="v0.3.0-beta.1"' not in page and '0.3.0-beta.1/es/index.html' in page
