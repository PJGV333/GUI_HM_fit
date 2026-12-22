#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""The manuals and the tutorial data as separate files of a release.

    python scripts/build_release_files.py --version 0.3.0-beta.1 --out DIR      # after building both editions and PDFs

HMFit_Manual_EN_<v>.pdf, HMFit_Manual_ES_<v>.pdf
HMFit_Tutorials_<v>.zip        data, templates and stored results. The local links of both PDFs work beside its folder data/
HMFit_Documentation_<v>.zip    both editions, web pages and PDF, complete. The public web pages are made from this file
"""
import argparse
import html
import re
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "docs/manual"
SITE = "https://pjgv333.github.io/GUI_HM_fit"


def title(page):
    h = re.search(r"<h1>(.*?)<a class=\"headerlink\"", page.read_text(encoding="utf-8"), re.S)[1]
    return html.unescape(re.sub(r"<[^>]+>", "", h)).strip()


def tutorials(built, es):
    """(title, files) of each tutorial, read from the built pages and the sources."""
    for src in sorted((M / "tutorials").glob("t[0-9]*.md")):
        files = list(dict.fromkeys(re.findall(r"\{download\}`[^`]*<\.\./data/([^>]+)>`", src.read_text(encoding="utf-8"))))
        page = built / ("es/" if es else "") / "tutorials" / f"{src.stem}.html"
        yield title(page), files


def readme(built, version, es):
    rows = "\n".join(f"| {t} | {'<br>'.join(f'`data/{f}`' for f in fs) or '—'} |" for t, fs in tutorials(built, es))
    if es:
        return f"""# Datos de los tutoriales de HM Fit {version}

Datos, plantillas y resultados de los 24 tutoriales del manual.

1. Instale HM Fit {version}: https://github.com/PJGV333/GUI_HM_fit/releases/tag/v{version}
2. Abra un tutorial: en el programa, *Help → Tutorials*, o en {SITE}/{version}/es/tutorials/index.html
3. Cargue el archivo indicado en la tabla y siga los pasos. Los valores esperados están en el tutorial.

- `data/tutorials/`: datos. Unos son experimentales y otros **simulados**; `data/PROVENANCE.md` dice cuáles, su origen y su licencia.
- `data/templates/`: plantillas con números inventados, para copiar en ellas sus datos.
- `data/results/`: resultados guardados por HM Fit. Se abren con *Import Config* y se recalculan con *Process Data*.

Si guarda aquí el PDF del manual, junto a la carpeta `data`, sus enlaces «copia local» abren estos archivos.

| Tutorial | Archivos |
|---|---|
{rows}

Los archivos propios de HM Fit están bajo GPL-3.0-or-later (`LICENSE`). Los de terceros conservan su licencia (`data/PROVENANCE.md`).
"""
    return f"""# Tutorial data of HM Fit {version}

Data, templates and results of the 24 tutorials of the manual.

1. Install HM Fit {version}: https://github.com/PJGV333/GUI_HM_fit/releases/tag/v{version}
2. Open a tutorial: in the program, *Help → Tutorials*, or at {SITE}/{version}/tutorials/index.html
3. Load the file named in the table and follow the steps. The expected values are in the tutorial.

- `data/tutorials/`: data. Some are experimental and some are **simulated**; `data/PROVENANCE.md` says which, with origin and licence.
- `data/templates/`: templates with invented numbers, to copy your own data into.
- `data/results/`: results saved by HM Fit. Open them with *Import Config* and repeat the calculation with *Process Data*.

If you save the PDF of the manual here, beside the folder `data`, its links "local copy" open these files.

| Tutorial | Files |
|---|---|
{rows}

The files made by HM Fit are under GPL-3.0-or-later (`LICENSE`). Those of third parties keep their licence (`data/PROVENANCE.md`).
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--built", type=Path, default=M / "_build/html")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    v = a.version
    shutil.copy(a.built / "HMFit_Manual.pdf", a.out / f"HMFit_Manual_EN_{v}.pdf")
    shutil.copy(a.built / "es/HMFit_Manual.pdf", a.out / f"HMFit_Manual_ES_{v}.pdf")
    with tempfile.TemporaryDirectory() as tmp:
        name = f"HMFit_Tutorials_{v}"
        root = Path(tmp) / name
        shutil.copytree(a.built / "data", root / "data")
        for f in root.rglob("*"):
            assert f.is_dir() or f.read_bytes() == (M / f.relative_to(root)).read_bytes(), f"{f} is not the one of the sources"
        shutil.copy(ROOT / "LICENSE", root / "LICENSE")
        (root / "README.md").write_text(readme(a.built, v, False), encoding="utf-8")
        (root / "LEEME.md").write_text(readme(a.built, v, True), encoding="utf-8")
        shutil.make_archive(str(a.out / name), "zip", tmp, name)
    with tempfile.TemporaryDirectory() as tmp:
        name = f"HMFit_Documentation_{v}"
        root = Path(tmp) / name
        shutil.copytree(a.built, root, ignore=shutil.ignore_patterns(".buildinfo*", ".doctrees", "objects.inv"))
        shutil.copy(ROOT / "LICENSE", root / "LICENSE")
        shutil.copy(ROOT / "THIRD_PARTY_LICENSES.md", root / "THIRD_PARTY_LICENSES.md")
        shutil.copytree(ROOT / "packaging/licenses", root / "third-party-licenses")
        shutil.make_archive(str(a.out / name), "zip", tmp, name)
    for f in sorted(a.out.iterdir()):
        print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
