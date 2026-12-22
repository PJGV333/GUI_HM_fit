#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Checks of the finished PDF files, as a reader receives them. Needs pypdf.

    python docs/manual/tools/check_pdf.py [--online] [file.pdf ...]      # default: both editions in _build/html

- no link and no text with a folder of the computer that built it
- every internal link, entry of the outline and named destination leads to a page of the file
- every relative link finds its file beside the PDF, equal to the one of the sources and to the one attached
- every public link to the data names a file of the repository (--online: and it can be downloaded)
- equations are drawn, not left as TeX; the version of the cover is the expected one; no page is almost empty
"""
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote

from pypdf import PdfReader
from pypdf.generic import ArrayObject, IndirectObject

M = Path(__file__).resolve().parents[1]
LOCAL = re.compile(r"file:|/home/|/mnt/|/Users/|/tmp/(?!HMFit)|/runner/|_build|[A-Za-z]:\\\\|local\.invalid|localhost", re.I)
RAW = re.compile(r"https://github\.com/PJGV333/GUI_HM_fit/raw/([^/]+)/docs/manual/(.+)")


def check(path, online=False):
    bad, n = [], 0

    def ok(cond, text):
        nonlocal n
        n += 1
        if not cond:
            bad.append(text)

    r = PdfReader(path)
    pages = {p.indirect_reference.idnum: i for i, p in enumerate(r.pages, 1)}
    names = {k.lstrip("/"): d for k, d in r.named_destinations.items()}

    def page_of(dest):
        if isinstance(dest, IndirectObject):
            dest = dest.get_object()
        if isinstance(dest, ArrayObject):
            return pages.get(getattr(dest[0], "idnum", None)) if len(dest) else None
        d = names.get(str(dest).lstrip("/"))
        return None if d is None else r.get_destination_page_number(d) + 1 or None

    attached = {k: v for k, v in r.attachments.items()}
    files = {"public": set(), "relative": set()}
    count = {"internal": 0, "public": 0, "relative": 0, "web": 0}
    web = set()
    for i, page in enumerate(r.pages, 1):
        for a in page.get("/Annots") or []:
            a = a.get_object()
            if a.get("/Subtype") != "/Link":
                continue
            act = a.get("/A")
            act = act.get_object() if act is not None else {}
            uri = act.get("/URI")
            if uri is None:
                dest = a.get("/Dest", act.get("/D"))
                count["internal"] += 1
                ok(dest is not None and page_of(dest), f"page {i}: internal link without destination {dest}")
                continue
            uri = str(uri)
            ok(not LOCAL.search(uri), f"page {i}: link to the computer that built the file: {uri}")
            m = RAW.fullmatch(uri)
            if m:
                count["public"] += 1
                files["public"].add(Path(unquote(m[2])).name)
                ok((M / unquote(m[2])).is_file(), f"page {i}: the repository has no {m[2]}")
                web.add(uri)
            elif re.match(r"https?://|mailto:", uri):
                count["web"] += 1
            else:
                count["relative"] += 1
                files["relative"].add(Path(unquote(uri)).name)
                q, src = Path(path).parent / unquote(uri), M / unquote(uri)
                same = q.is_file() and src.is_file() and q.read_bytes() == src.read_bytes()
                ok(same, f"page {i}: no file {uri} beside the PDF, or it is not the one of the sources")
                ok(attached.get(q.name, [b""])[0] == (src.read_bytes() if src.is_file() else None), f"page {i}: {q.name} is not attached")
    ok(files["public"] == files["relative"] and len(files["public"]) > 20, f"links to data files: {files['public'] ^ files['relative']}")   # a link over two lines counts twice
    ok(count["internal"] > 300, f"few internal links: {count}")

    def outline(items):
        for it in items:
            if isinstance(it, list):
                yield from outline(it)
            else:
                yield it
    marks = list(outline(r.outline))
    ok(len(marks) > 100, f"outline with {len(marks)} entries")
    for it in marks:
        ok(r.get_destination_page_number(it) >= 0, f"outline: {it.title} has no page")
    for k, d in names.items():
        ok(r.get_destination_page_number(d) >= 0, f"destination {k} has no page")

    texts = [p.extract_text() for p in r.pages]
    for i, t in enumerate(texts, 1):
        ok(not re.search(r"/home/|/mnt/|/runner/|_build/", t), f"page {i}: folder of the computer that built the file")
        ok(not re.search(r"\\\\(mathrm|frac|sum|begin|lVert|partial)|\$\S+\$", t), f"page {i}: equation left as TeX")
        ok(not re.search(r"</?(sub|sup|em)>|\{(numref|ref|eq|index)\}", t), f"page {i}: markup in the text")
    want = os.getenv("HMFIT_MANUAL_VERSION") or re.search(r'VERSION\s*=\s*"([^"]+)"', (M.parents[1] / "hmfit_gui_qt/version.py").read_text())[1]
    ok(want in texts[0], f"the cover does not say {want}")
    ok(r.metadata.title and r.root_object.get("/Lang"), "no title or language")
    if online:
        def get(u):
            try:
                with urllib.request.urlopen(urllib.request.Request(u, method="HEAD", headers={"User-Agent": "link-check"}), timeout=30) as q:
                    return u, q.status
            except Exception as exc:
                return u, exc
        with ThreadPoolExecutor(6) as pool:
            for u, s in pool.map(get, sorted(web)):
                ok(s == 200, f"{u}: {s}")
    print(f"{path}: {len(r.pages)} pages, {len(names)} destinations, {len(attached)} attached files, links {count}: {n} checks, {len(bad)} failures")
    for b in bad[:25]:
        print("  ", b)
    return not bad


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--online"] or [str(p) for p in (M / "_build/html/HMFit_Manual.pdf", M / "_build/html/es/HMFit_Manual.pdf") if p.exists()]
    assert args, "no PDF was built"
    sys.exit(not all([check(a, "--online" in sys.argv) for a in args]))
