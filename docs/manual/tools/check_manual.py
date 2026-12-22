#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Checks of the manual that a build cannot make. Needs only the standard library (NumPy for the matrices).

    python docs/manual/tools/check_manual.py

- pictures: all exist, none is left over, all have a caption and an alternative text
- numbers quoted in the text agree with data/results/*.json
- worked examples are recalculated
- names of controls (cells "Control" of the tables of Part IV) exist in the program
- no unfinished marks nor personal folders; every tutorial has its sections
- if _build/html exists: local links and anchors, and nothing loaded from the network
"""
import json
import math
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

M = Path(__file__).resolve().parents[1]
R = M / "data/results"
bad, n = [], 0


def check(ok, text):
    global n
    n += 1
    if not ok:
        bad.append(text)


SKIP = {"README.md", "READINESS_AUDIT.md", "RELEASE_CHECKLIST.md", "VALIDATION_PROTOCOL.md", "MANUAL_TEST_CHECKLIST.md"}
pages = {p.relative_to(M).as_posix(): p.read_text() for p in [*M.glob("*.md"), *M.glob("tutorials/*.md")] if p.name not in SKIP}

# pictures
used = set()
for f, t in pages.items():
    for m in re.finditer(r"```\{figure\} (\S+)\n(.*?)\n```", t, re.S):
        img = (M / f).parent / m[1]
        used.add(img.resolve())
        check(img.exists(), f"{f}: {m[1]} does not exist")
        check(":alt:" in m[2] and ":name:" in m[2], f"{f}: {m[1]} without alt or name")
        check(len(m[2].split("\n\n", 1)[-1].strip()) > 10, f"{f}: {m[1]} without caption")
    check(not re.search(r"TODO|TBD|FIXME|XXX|/home/|/mnt/|lorem", t), f"{f}: unfinished mark or personal folder")
left = [p.name for p in M.glob("images/*/*") if p.resolve() not in used]

# numbers of the text: (page, text, value, half unit of the last digit)
res = {p.stem: json.loads(p.read_text()) for p in R.glob("T*.json")}


def par(t, i, what="Refined value"):
    return float(res[t]["Parameters"][i][what])


def stat(t, name):
    return float(next(s["Value"] for s in res[t]["Statistics"] if s["Statistic"].startswith(name)))


SE, V = "SE (refined scale)", "Refined value"
ev = json.loads((R / "evidence.json").read_text())
quoted = [
    ("quick-start.md", "2.4670", par("T03", 0)), ("quick-start.md", "0.0101", par("T03", 0, SE)),
    ("05-spectroscopy.md", "3.5802", par("T01", 0)), ("05-spectroscopy.md", "0.0027", par("T01", 0, SE)),
    ("06-nmr.md", "2.5164", par("T04", 0)), ("06-nmr.md", "0.0371", par("T04", 0, SE)), ("06-nmr.md", "4.5411", par("T04", 1)), ("06-nmr.md", "0.1302", par("T04", 1, SE)),
    ("06-nmr.md", "0.00515", stat("T03", "RMS")), ("06-nmr.md", "0.00157", stat("T04", "RMS")), ("06-nmr.md", "4.890", par("T04b", 0)), ("06-nmr.md", "5.739", par("T04b", 1)),
    ("07-acid-base.md", "9.40", ev["out_of_range"]["pH 2-9"]["pKa"]), ("07-acid-base.md", "10.395", ev["out_of_range"]["pH 5-12"]["pKa"]),
    ("08-kinetics.md", "0.416", ev["S03"]["A only"]["k1"]), ("08-kinetics.md", "0.457", ev["S03"]["all species"]["k1"]),
    ("08-kinetics.md", "97.3", ev["S03"]["A only"]["SSQ"]), ("08-kinetics.md", "72.0", ev["S03"]["all species"]["SSQ"]),
    ("03-data.md", "0.533", -ev["units"]["mM"]["logK"][0]),
    ("10-statistics.md", "1.0337×10⁻³", stat("T03", "RSS")), ("10-statistics.md", "9.593×10⁻⁵", stat("T04", "RSS")),
    ("10-statistics.md", "0.0184", float(res["T14"]["bootstrap"]["SE (log10K)"])),
    ("tutorials/t06.md", "3.198×10⁻⁵", stat("T06", "RSS")), ("tutorials/t06.md", "2.785×10⁻⁵", stat("T06b", "RSS")), ("tutorials/t06.md", "3.81", par("T06", 0)),
    ("tutorials/t06.md", "2.08", par("T06", 1)), ("tutorials/t06.md", "4.30", par("T06b", 0)), ("tutorials/t06.md", "3.14", par("T06b", 1)),
    ("tutorials/t08.md", "8.0975", next(float(p[V]) for p in res["T08"]["Parameters"] if abs(float(p[V]) - 8.1) < .01)),
    ("tutorials/t09.md", "9.112", next(float(p[V]) for p in res["T09"]["Parameters"])),
    ("tutorials/t10.md", "0.416", par("T10", 0)), ("tutorials/t10.md", "0.035", par("T10", 0, SE)),
    ("tutorials/t12.md", "12.73", stat("T12", "RSS")), ("tutorials/t12.md", "2.09", stat("T12b", "RSS")),
    ("tutorials/t13.md", "0.1015", par("T13", 0) + par("T13", 1)), ("tutorials/t13.md", "0.521", par("T13", 0) / (par("T13", 0) + par("T13", 1))),
    ("tutorials/t14.md", "2.4341", float(res["T14"]["bootstrap"]["CI 2.5"])), ("tutorials/t14.md", "2.4973", float(res["T14"]["bootstrap"]["CI 97.5"])),
    ("tutorials/t15.md", "1.034×10⁻³", stat("T03", "RSS")), ("tutorials/t15.md", "9.59×10⁻⁵", stat("T04", "RSS")),
]
for k, w in (("independent, constant", "96.0"), ("independent, growing with [G]", "97.8"), ("correlated along the titration", "63.8")):
    quoted.append(("10-statistics.md", w, 100 * ev["coverage"][k]["coverage"]))
exp = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")
for f, s, v in quoted:
    check(s in pages[f], f"{f}: the text no longer says {s}")
    mant, _, e = s.partition("×10")
    scale = 10.0 ** int(e.translate(exp)) if e else 1.0
    d = len(mant.partition(".")[2])
    check(abs(float(mant) * scale - v) <= 0.501 * 10**-d * scale, f"{f}: says {s}, the result is {v:.6g}")

# worked examples
def near(text, a, b, tol):
    check(abs(a - b) <= tol, f"example: {text}: {a} against {b}")


K = 10**2.3781
near("K", K, 238.8, .05); near("SE(K)", math.log(10) * K * .1179, 64.8, .05); near("relative", 100 * math.log(10) * .1179, 27.1, .06)
near("lower", 10 ** (2.3781 - 1.96 * .1179), 140, .5); near("upper", 10 ** (2.3781 + 1.96 * .1179), 407, .5)
near("SE log K2", math.sqrt(.0371**2 + .1302**2 - 2 * .976 * .0371 * .1302), .094, .0005)
near("F", (1.0337e-3 - 9.593e-5) / 4 / (9.593e-5 / 28), 68.4, .1)
x = .1
for want in (.0833, .08441):
    x -= (x + 20 * x / (1 + 10 * x) - 1) / (1 + 20 / (1 + 10 * x) ** 2)
    near("Newton", x, want, 2e-5 + 1e-4 * (want == .0833))
near("1:1 complex", (3.1 - math.sqrt(9.61 - 8)) / 2, .916, .0005)
near("second binding", 1.0 - .916, .08443, .0005)
near("half-life", math.log(2) / .416, 1.67, .005)
near("maximum of B", math.log(.0501 / .00397) / (.0501 - .00397), 55, .5)

# controls of Part IV (two rows describe a control without a label of its own, or with a composed one)
src = " ".join(p.read_text(errors="ignore") for d in ("hmfit_gui_qt", "hmfit_core", "hmfit") for p in (M.parents[1] / d).rglob("*.py")).replace("&", "")
src = re.sub(r"\s+", " ", src).lower()
for t in re.finditer(r"\| No\. \| Control .*?\n\|[-|]+\n((?:\|.*\n)+)", pages["04-interface.md"]):
    for row in t[1].splitlines():
        name = row.split("|")[2].strip()
        for part in re.split(r", | and ", re.sub(r"\(.*?\)|[*`…]", "", name)):
            part = part.strip().lower()
            check(len(part) < 4 or part in src or part.startswith("the ") or part in ("channel list", "chemical shifts  & parent assignment"), f"04-interface.md: control '{part}' is not in the program")

for i in range(1, 17):
    t = pages[f"tutorials/t{i:02d}.md"]
    for h in ("Objective", "## Chemistry", "## Data", "{download}", "## Model", "## Settings in the program", "## Run", "## Expected results", "## Interpretation", "## Frequent errors", "## Exercise"):
        check(h in t, f"tutorial {i}: no {h}")

# built pages
H = M / "_build/html"


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.ids, self.links, self.load = set(), [], []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get("id"):
            self.ids.add(a["id"])
        if tag == "a" and a.get("href"):
            self.links.append(a["href"])
        for k in ("src",) + (("href",) if tag == "link" else ()):
            if a.get(k):
                self.load.append(a[k])


if (H / "index.html").exists():
    built = {p.resolve(): Page(p.read_text()) for p in H.rglob("*.html")}
    for p, d in built.items():
        name = p.relative_to(H.resolve())
        for u in d.load:
            check(not re.match(r"(https?:)?//", u), f"{name}: loads {u}")
        for u in d.links + d.load:
            if re.match(r"\w+:|//", u) or u in ("#", ""):
                continue
            path, _, frag = u.partition("#")
            q = (p.parent / unquote(path.split("?")[0])).resolve() if path else p
            check(q.exists(), f"{name}: broken link {u}")
            if frag and q in built:
                check(unquote(frag) in built[q].ids, f"{name}: no anchor {u}")
else:
    print("(no HTML built: links not checked)")

if left:
    print("Pictures without use:", ", ".join(sorted(left)))
print("\n".join(bad))
print(f"{n} checks, {len(bad)} failures")
sys.exit(bool(bad))
