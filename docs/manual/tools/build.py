#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Builds the manual.

    pip install -r docs/manual/requirements-docs.txt
    python docs/manual/tools/build.py html            # _build/html   (what HM Fit opens)
    python docs/manual/tools/build.py pdf             # _build/html/HMFit_Manual.pdf, needs Chromium or Chrome
    python docs/manual/tools/build.py gettext         # texts to translate -> locale/
    options: --lang es, --strict (warnings are errors)

The Spanish edition goes to _build/html/es. Build it before the English one: the English pages link to
it only when it exists. After a change of the English text run `gettext` and translate the new entries of
locale/es; an entry without translation appears in English.

The PDF is printed twice: the first print tells the page of every heading and figure, the second
carries those numbers in the lists and in the index.
"""
import argparse
import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

M = Path(__file__).resolve().parents[1]
B = M / "_build"


def sphinx(builder, out, lang, *extra):
    cmd = [sys.executable, "-m", "sphinx", "-b", builder, "-d", str(B / f"doctrees-{lang}{'-gettext' if builder == 'gettext' else ''}"), "-D", f"language={lang}", *extra, str(M), str(out)]
    subprocess.run(cmd, check=True)


def browser():
    for name in (os.getenv("CHROME") or "", "chromium", "chromium-browser", "google-chrome", "google-chrome-stable", "chrome", "msedge"):
        if name and shutil.which(name):
            return shutil.which(name)
    sys.exit("The PDF needs Chromium or Chrome (or the variable CHROME with its path).")


def print_pdf(page, pdf):
    with tempfile.TemporaryDirectory() as profile:
        r = subprocess.run([browser(), "--headless=new", "--disable-gpu", f"--user-data-dir={profile}", "--no-first-run", "--disable-background-networking",
                            "--no-pdf-header-footer", "--generate-pdf-document-outline", "--virtual-time-budget=60000", "--run-all-compositor-stages-before-draw",
                            f"--print-to-pdf={pdf}", page.as_uri()], capture_output=True, text=True, timeout=400)
        if r.returncode or not Path(pdf).is_file():
            sys.exit(f"The browser could not print the PDF:\n{r.stderr[-3000:]}")


def pages_of(pdf):
    from pypdf import PdfReader

    r = PdfReader(pdf)
    return {k.lstrip("/"): r.get_destination_page_number(d) + 1 for k, d in r.named_destinations.items()}, len(r.pages)


REPO = "https://github.com/PJGV333/GUI_HM_fit"
LOCAL = "https://local.invalid/"             # Chromium makes every relative link absolute: these are made relative afterwards


def data_ref():
    """Tag or commit of the public links to the data: HMFIT_MANUAL_REF, the tag being built, or the last commit that changed the data."""
    if os.getenv("HMFIT_MANUAL_REF"):
        return os.environ["HMFIT_MANUAL_REF"]
    if os.getenv("GITHUB_REF_TYPE") == "tag":
        return os.environ["GITHUB_REF_NAME"]
    r = subprocess.run(["git", "log", "-1", "--format=%H", "--", str(M / "data")], cwd=M, capture_output=True, text=True)
    return r.stdout.strip() or "main"


def data_files():
    """Files offered to the reader: name -> path inside docs/manual."""
    files = {}
    for p in sorted((M / "data").rglob("*")):
        if p.is_file() and p.suffix in (".xlsx", ".csv", ".md"):
            assert p.name not in files, f"two data files are called {p.name}"
            files[p.name] = p.relative_to(M).as_posix()
    return files


def copy_data(root):
    """The folder data/ beside the pages and the PDF, for the links that need no network."""
    shutil.rmtree(root / "data", ignore_errors=True)
    for rel in data_files().values():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(M / rel, root / rel)


def portable_links(body, es):
    """Pictures lose their link. A data file gets two: the public copy of this version and the copy in the folder data/."""
    body = re.sub(r'<a class="[^"]*image-reference[^"]*"[^>]*>(.*?)</a>', r"\1", body, flags=re.S)
    files, ref = data_files(), data_ref()

    def two(m):
        rel = files[html.unescape(re.search(r'href="([^"]+)"', m[1])[1]).rsplit("/", 1)[1]]
        label = "copia local" if es else "local copy"
        return f'<a href="{REPO}/raw/{ref}/docs/manual/{rel}">{m[2]}</a> [<a href="{LOCAL}{rel}">{label}</a>]'
    body = re.sub(r'<a (class="reference download internal"[^>]*)>(.*?)</a>', two, body, flags=re.S)
    left = [u for u in re.findall(r'href="([^"]+)"', body) if not re.match(r"#|https?://|mailto:", u)]
    assert not left, f"links that would point to this computer: {left[:4]}"
    return body


def finish_pdf(path, lang, title):
    """Local links made relative to the PDF, data files attached, title and language."""
    from pypdf import PdfWriter
    from pypdf.generic import NameObject, TextStringObject

    w = PdfWriter(clone_from=str(path))
    used = set()
    for page in w.pages:
        for a in page.get("/Annots") or []:
            act = a.get_object().get("/A")
            uri = act and act.get_object().get("/URI")
            if uri and str(uri).startswith(LOCAL):
                used.add(str(uri)[len(LOCAL):])
                act.get_object()[NameObject("/URI")] = TextStringObject(str(uri)[len(LOCAL):])
    for rel in sorted(used):
        w.add_attachment(rel.rsplit("/", 1)[1], (M / rel).read_bytes())
    w.add_metadata({"/Title": title, "/Author": "The HM Fit authors"})
    w.root_object[NameObject("/Lang")] = TextStringObject(lang)
    w.write(str(path))


def pdf(lang, out):
    single = B / f"single-{lang}"
    sphinx("singlehtml", single, lang)
    src = (single / "index.html").read_text()
    body = re.search(r'<article[^>]*role="main"[^>]*>(.*)</article>', src, re.S).group(1)
    version = re.search(r'VERSION\s*=\s*"([^"]+)"', (M.parents[1] / "hmfit_gui_qt/version.py").read_text()).group(1)
    version = os.getenv("HMFIT_MANUAL_VERSION") or version
    es = lang == "es"
    # Every document repeats ids such as "data" or "index-0": the document name is put before them
    parts = re.split(r'(<span id="document-[^"]+"></span>)', body)
    chunks = [("index", parts[0])] + [(re.search(r'document-([^"]+)', parts[i])[1], parts[i + 1]) for i in range(1, len(parts), 2)]
    toc, body = [], ""
    for doc, t in chunks:
        slug = lambda d: d.replace("/", "-")
        t = re.sub(r'(?<=\sid=")([^"]+)(?=")', lambda m: f"{slug(doc)}--{m[1]}", t)

        def target(m):
            d, _, frag = m[1].partition("#")
            if d.startswith("document-"):
                return f'href="#{slug(d[9:])}{"--" + frag if frag else ""}"'
            return f'href="#{slug(doc)}--{d}"'
        t = re.sub(r'href="#([^"]+)"', target, t)
        t = re.sub(r"<table class=\"((?:(?!</table>).)*)</table>", lambda m: ('<table class="keep ' if m[0].count("<tr") < 9 else '<table class="') + m[1] + "</table>", t, flags=re.S)
        if doc != "index":                                  # the parts are the first level on paper
            t = re.sub(r"(</?h)([2-6])>", lambda m: f"{m[1]}{int(m[2]) - 1}>", t)
        if doc.startswith("tutorials/t"):
            t = re.sub(r"<section class=\"", '<section class="tutorial ', t, count=1)
        # the anchor of a heading goes inside it: the section begins before the page break
        t = re.sub(r'(<section [^>]*id="([^"]+)">\s*(?:<span[^>]*></span>\s*)*<h([12]))>', r'\1 id="\2--h">', t)
        body += f'<span id="{slug(doc)}"></span>{t}'
        for m in re.finditer(r'<h([12]) id="([^"]+)">(.*?)</h\1>', t, re.S):
            title = re.sub(r'<a class="headerlink".*?</a>', "", m[3], flags=re.S)
            toc.append((m[2], int(m[1]), re.sub(r"<[^>]+>", "", title)))
    assert len(toc) > 50, "headings not found"
    body = portable_links(body, es)
    ids = set(re.findall(r'id="([^"]+)"', body))
    broken = {h for h in re.findall(r'href="#([^"]+)"', body) if h not in ids}
    assert not broken, sorted(broken)[:5]
    # one table of contents, made here with page numbers, replaces the ones of the web version
    body = re.sub(r'<div class="toctree-wrapper compound">\s*(<p class="caption".*?</p>)?\s*<ul>.*?</ul>\s*</div>', "", body, flags=re.S)
    head = f"""<!DOCTYPE html><html lang="{lang}"><head><meta charset="utf-8"><title>{'Manual de HM Fit' if es else 'HM Fit manual'}</title>
<style>{(M / "_static/manual.css").read_text().replace("@media print {", "@media all {", 1)}</style>
<style>
@page {{ @bottom-center {{ content: counter(page); font: 8pt "Noto Sans", sans-serif; color: #555; }} @top-right {{ content: "HM Fit {html.escape(version)}"; font: 7.5pt "Noto Sans", sans-serif; color: #777; }} }}
@page :first {{ @bottom-center {{ content: ""; }} @top-right {{ content: ""; }} }}
body.pdf {{ font-family: "Noto Sans", "DejaVu Sans", sans-serif; margin: 0; width: 174mm; }}
.toc p {{ display: flex; margin: .6mm 0; }} .toc .pg {{ margin-left: auto; padding-left: 4mm; }} .toc .l1 {{ font-weight: 700; margin-top: 2.2mm; break-after: avoid; }} .toc .l2 {{ padding-left: 6mm; }}
.toc p {{ break-inside: avoid; }} code, pre {{ font-family: "Noto Sans Mono", "DejaVu Sans Mono", monospace; }} code {{ font-size: .92em; }}
caption {{ font-size: 8.6pt; text-align: left; padding: 1.5mm 0; font-weight: 600; }} dt {{ margin-top: 2mm; break-after: avoid; }} dd {{ margin-left: 6mm; }} dd p, li p {{ margin: .8mm 0; }}
mjx-container svg {{ max-width: 100%; }} .math {{ overflow: visible; }} div.math {{ break-inside: avoid; }} span.eqno {{ float: right; }}
body.pdf table p {{ margin: 0; }} table.keep {{ break-inside: avoid; }} .tutorial {{ break-before: page; }}
ul.listof {{ margin: 0; font-size: 8.8pt; }} ul.listof li {{ display: block; margin: 0; break-inside: avoid; }} ul.listof li p {{ display: flex; gap: 3mm; margin: .4mm 0; }}
ul.listof.index {{ columns: 3; column-gap: 7mm; font-size: 8pt; line-height: 1.3; }}
</style>
<script>{(M / "tools/float.js").read_text()}</script>
<script>const loaded=new Promise(r=>addEventListener("load",r));
window.MathJax={{startup:{{pageReady:()=>MathJax.startup.defaultPageReady().then(()=>loaded).then(()=>document.fonts.ready).then(floatFigures)}},svg:{{fontCache:"global"}},options:{{enableMenu:false,processHtmlClass:"math",ignoreHtmlClass:"pdf"}}}};</script>
<script src="_static/tex-svg.js"></script></head><body class="pdf">
<div class="cover"><div class="t">HM Fit</div><div class="s">{'Manual científico y de usuario' if es else 'Scientific and user manual'}</div><p>{'Versión' if es else 'Version'} {html.escape(version)}</p>
<p>{'Equilibrio químico, pKa y cinética a partir de datos experimentales' if es else 'Chemical equilibria, pKa values and kinetics from experimental data'}</p></div>"""

    def compose(pages):
        pg = lambda a: str(pages.get(a, ""))
        t = "".join(f'<p class="l{lv}"><a href="#{i}">{x}</a><span class="pg">{pg(i)}</span></p>' for i, lv, x in toc if i in ids)
        b = re.sub(r'(<a class="[^"]*pgref[^"]*" href="(?:[^"#]*)#([^"]+)">).*?</a>', lambda m: f"{m[1]}{pg(m[2]) or '·'}</a>", body, flags=re.S)
        # the same page only once in each entry of the index
        def once(m):
            seen, keep = set(), []
            for a in re.findall(r"<a .*?</a>", m[2], re.S):
                n = re.sub(r"<[^>]+>", "", a)
                if n not in seen or not pages:              # in the first print no number is known
                    seen.add(n)
                    keep.append(a)
            return m[1] + ", ".join(keep) + "</span>"
        b = re.sub(r'(<span class="pg">)((?:(?!</span></p>).)*)</span>(?=</p>)', once, b, flags=re.S)
        return f'{head}<h1>{"Contenido" if es else "Contents"}</h1><div class="toc">{t}</div>{b}</body></html>'

    page = single / "print.html"
    tmp = B / f"pass-{lang}.pdf"
    page.write_text(compose({}))
    print_pdf(page, tmp)
    pages, n1 = pages_of(tmp)
    page.write_text(compose(pages))
    print_pdf(page, out)
    pages2, n = pages_of(out)
    moved = {k for k in pages if pages2.get(k) != pages[k]}
    if moved:                                               # numbers changed the layout: once more
        page.write_text(compose(pages2))
        print_pdf(page, out)
        pages3, n = pages_of(out)
        assert pages3 == pages2, "page numbers do not settle"
    finish_pdf(out, lang, "Manual de HM Fit" if es else "HM Fit manual")
    copy_data(out.parent)
    missing = [t for t in toc if t[0] not in pages] + re.findall(r'<a class="[^"]*pgref[^"]*" href="[^"]*">·</a>', page.read_text())
    assert not missing, missing[:3]
    print(f"{out}: {n} pages, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["html", "pdf", "gettext"])
    ap.add_argument("--lang", default="en")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    root = B / "html" if a.lang == "en" else B / "html" / a.lang
    if a.what == "gettext":
        sphinx("gettext", B / "gettext", "en")
        subprocess.run([sys.executable, "-m", "sphinx_intl", "update", "-p", str(B / "gettext"), "-d", str(M / "locale"), "-l", a.lang if a.lang != "en" else "es"], check=True)
    elif a.what == "html":
        sphinx("html", root, a.lang, *(["-W", "--keep-going"] if a.strict else []))
        copy_data(root)
    else:
        root.mkdir(parents=True, exist_ok=True)
        pdf(a.lang, root / "HMFit_Manual.pdf")
