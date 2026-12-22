#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Copies the licence texts of what a package of HM Fit contains.

    python scripts/collect_licenses.py --out DIR [--path SITE_PACKAGES] [--system-libs LIST]

- the texts that each Python library installs with itself (every requirement of requirements_qt.txt, followed);
- the texts of packaging/licenses: the parts that install none (Qt, MathJax, Furo, Sphinx, PyInstaller);
- the licence of Python;
- with --system-libs, a text file with one shared library per line: the copyright file of the Debian or Ubuntu
  package of each one (the AppImage carries libraries of the system in which it was built).

A library without any text stops the build.
"""
import argparse
import re
import shutil
import subprocess
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = re.compile(r"(licen[cs]e|copying|notice|authors)", re.I)
IN_PACKAGING = {"pyside6", "pyside6-essentials", "pyside6-addons", "shiboken6"}      # Qt_…_LGPL-3.0.txt


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def installed(path):
    """The requirements of HM Fit and theirs, among the installed distributions."""
    dists = {canonical(d.metadata["Name"]): d for d in metadata.distributions(**({"path": [path]} if path else {}))}
    todo = [canonical(m[0]) for ln in (ROOT / "requirements_qt.txt").read_text().splitlines()
            if (m := re.match(r"[A-Za-z0-9._-]+", ln.strip()))]
    found = {}
    while todo:
        name = todo.pop()
        if name in found or name not in dists:
            continue
        found[name] = dists[name]
        for r in dists[name].requires or []:
            if "extra ==" not in r:
                todo.append(canonical(re.match(r"[A-Za-z0-9._-]+", r)[0]))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--path", help="site-packages to read (default: the ones of this Python)")
    ap.add_argument("--system-libs", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for p in (ROOT / "packaging/licenses").glob("*.txt"):
        shutil.copy(p, a.out / p.name)
    python = next((p for p in (Path(sysconfig.get_path("stdlib")) / "LICENSE.txt", Path(sys.base_prefix) / "LICENSE.txt",
                               Path(sys.base_prefix) / "share/licenses/python3/LICENSE") if p.is_file()), None)
    if python:
        shutil.copy(python, a.out / "Python_PSF-2.0.txt")
    missing = []
    dists = installed(a.path)
    for name, d in sorted(dists.items()):
        texts = [f for f in d.files or [] if ".dist-info" in f.parts[0] and TEXT.search(f.name) and f.locate().is_file()]
        for f in texts:
            target = a.out / f"{name}-{d.version}" / Path(*[p for p in f.parts[1:] if p != "licenses"])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f.locate(), target)
        if not texts and name not in IN_PACKAGING:
            missing.append(name)
    if a.system_libs:
        for lib in filter(None, map(str.strip, a.system_libs.read_text().splitlines())):
            r = subprocess.run(["dpkg", "-S", f"*/{lib}"], capture_output=True, text=True)
            for pkg in {ln.split(":")[0] for ln in r.stdout.splitlines()}:
                src = Path("/usr/share/doc") / pkg / "copyright"
                if src.is_file():
                    (a.out / "system").mkdir(exist_ok=True)
                    shutil.copy(src, a.out / "system" / f"{pkg}.txt")
    print(f"{len(dists)} libraries, {sum(p.is_file() for p in a.out.rglob('*'))} licence texts in {a.out}")
    if len(dists) < 10 or missing:
        sys.exit(f"No licence text for: {', '.join(missing) or 'too few libraries found'}")


if __name__ == "__main__":
    main()
