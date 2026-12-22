#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""The public web pages: one folder for each published version, and an entry page.

    python docs/site/build_site.py --docs DIR --out DIR

DIR of --docs holds the files HMFit_Documentation_<version>.zip of the releases. Each one becomes /<version>/, unchanged,
so the links to a version stay valid when a new one is published. The entry page shows the newest stable version and the
newest beta, whichever exist, and lists all of them.
"""
import argparse
import html
import json
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hmfit_gui_qt.update_utils import is_prerelease_version, version_key  # noqa: E402  (the order used by the program)

REPO = "https://github.com/PJGV333/GUI_HM_fit"


def card(v):
    e = html.escape(v)
    beta = is_prerelease_version(v)
    label = '<span class="tag beta">Beta</span>' if beta else '<span class="tag">Stable · Estable</span>'
    note = ('<p class="note">Test version: results and files may still change. <span lang="es">Versión de prueba: los resultados y los '
            'archivos todavía pueden cambiar.</span></p>') if beta else ""
    return f"""
<section aria-labelledby="v{e}">
  <h2 id="v{e}">HM Fit {e} {label}</h2>{note}
  <div class="cards">
    <article>
      <h3>English</h3>
      <p>Scientific and user manual: chemistry, modules, numerical methods, statistics and 24 tutorials.</p>
      <a class="main" href="{e}/index.html">Read the manual</a>
      <ul><li><a href="{e}/quick-start.html">Quick start</a></li><li><a href="{e}/tutorials/index.html">Tutorials</a></li>
      <li><a href="{e}/HMFit_Manual.pdf">PDF</a></li></ul>
    </article>
    <article lang="es">
      <h3>Español</h3>
      <p>Manual científico y de usuario: química, módulos, métodos numéricos, estadística y 24 tutoriales.</p>
      <a class="main" href="{e}/es/index.html">Leer el manual</a>
      <ul><li><a href="{e}/es/quick-start.html">Inicio rápido</a></li><li><a href="{e}/es/tutorials/index.html">Tutoriales</a></li>
      <li><a href="{e}/es/HMFit_Manual.pdf">PDF</a></li></ul>
    </article>
  </div>
  <p class="get"><a href="{REPO}/releases/tag/v{e}">Download HM Fit {e} for Windows and Linux · <span lang="es">Descargar para Windows y Linux</span></a></p>
</section>"""


def page(versions):
    stable = [v for v in versions if not is_prerelease_version(v)]
    shown = list(dict.fromkeys(stable[:1] + versions[:1]))
    rows = "".join(f'<li>{html.escape(v)}: <a href="{html.escape(v)}/index.html">English</a> · <a lang="es" href="{html.escape(v)}/es/index.html">Español</a></li>' for v in versions)
    return (Path(__file__).with_name("index.template.html").read_text(encoding="utf-8")
            .replace("{{cards}}", "".join(card(v) for v in shown)).replace("{{versions}}", rows).replace("{{repo}}", REPO))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    found = {}
    for z in a.docs.rglob("HMFit_Documentation_*.zip"):
        found[re.fullmatch(r"HMFit_Documentation_(.+)\.zip", z.name)[1]] = z
    if not found:
        sys.exit("No HMFit_Documentation_<version>.zip was found")
    versions = sorted(found, key=version_key, reverse=True)
    a.out.mkdir(parents=True, exist_ok=True)
    for v in versions:
        with tempfile.TemporaryDirectory(dir=a.out) as tmp:
            zipfile.ZipFile(found[v]).extractall(tmp)
            shutil.move(str(Path(tmp) / f"HMFit_Documentation_{v}"), a.out / v)
    (a.out / "index.html").write_text(page(versions), encoding="utf-8")
    (a.out / "versions.json").write_text(json.dumps(versions, indent=1), encoding="utf-8")
    (a.out / ".nojekyll").touch()
    shutil.copy(ROOT / "hmfit.svg", a.out / "hmfit.svg")
    shutil.copy(ROOT / "docs/images/window.png", a.out / "window.png")
    size = sum(f.stat().st_size for f in a.out.rglob("*") if f.is_file()) / 1e6
    print(f"{len(versions)} versions, {size:.0f} MB: {', '.join(versions)}")
    if size > 900:
        sys.exit("GitHub Pages admits 1 GB: older versions must be served in another way")


if __name__ == "__main__":
    main()
