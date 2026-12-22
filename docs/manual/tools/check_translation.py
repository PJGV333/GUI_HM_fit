"""Check the Spanish texts without building the manual.

    python docs/manual/tools/check_translation.py

It fails if a text has no translation or one marked as doubtful, if a number, a formula or the target of a link
differs between the two languages, if a formula in a block was translated (Sphinx loses it), or if a heading is
still in English. The .po files must be up to date: run `build.py gettext` first; `--fresh` checks that too.
"""
import re
import sys
from pathlib import Path

from babel.messages.pofile import read_po

M = Path(__file__).resolve().parents[1]
L = M / "locale/es/LC_MESSAGES"
SAME = {"Newton–Raphson", "Trust-region reflective", "Bootstrap", "Windows", "Linux", "HM Fit"}      # headings equal in both languages
bad, n = [], 0


def targets(s):
    out = re.findall(r"\]\(([^)]*)\)", s)
    out += re.findall(r"\{(?:ref|numref|eq|doc|download)\}`(?:[^`<]*<([^>`]*)>|([^`]*))`", s)
    return sorted(str(x) for x in out)


def numbers(s):
    return sorted(re.findall(r"\d+(?:\.\d+)?", re.sub(r"\$[^$]*\$", "", s)))


def fail(f, m, why):
    bad.append(f"{f.relative_to(L)}: {why}: {str(m.id)[:90]!r}")


ui = "\n".join(p.read_text(encoding="utf-8") for d in ("hmfit_gui_qt", "hmfit") for p in (M.parents[1] / d).rglob("*.py"))
for f in sorted(L.rglob("*.po")):
    md = M / f.relative_to(L).with_suffix(".md")
    source = md.read_text(encoding="utf-8") if md.exists() else ""
    headings = {re.sub(r"[*`]", "", h).strip() for h in re.findall(r"^#+ (.*)$", source, re.M)}
    blocks = {b.strip() for b in re.findall(r"^\$\$(.+?)\$\$", source, re.M | re.S)}
    fresh = set()
    pot = M / "_build/gettext" / f.relative_to(L).with_suffix(".pot")
    if "--fresh" in sys.argv:
        if pot.exists():
            fresh = {m.id for m in read_po(pot.open("rb")) if m.id}
        elif f.name != "manual.po":
            bad.append(f"{f.relative_to(L)}: no text of this name in the manual; run build.py gettext")
    have = set()
    for m in read_po(f.open("rb")):
        if not m.id:
            continue
        n += 1
        have.add(m.id)
        s, t = str(m.id), str(m.string)
        if not t or m.fuzzy:
            fail(f, m, "not translated")
            continue
        if targets(s) != targets(t):
            fail(f, m, f"other links {set(targets(s)) ^ set(targets(t))}")
        if numbers(s) != numbers(t):
            fail(f, m, f"other numbers {set(numbers(s)) ^ set(numbers(t))}")
        if sorted(re.findall(r"\$([^$]+)\$", s)) != sorted(re.findall(r"\$([^$]+)\$", t)):
            fail(f, m, "other formulas")
        if s != t and s.strip() in blocks:
            fail(f, m, "translated block formula; write it without words")
        if s == t and s in headings and s not in SAME and not re.fullmatch(r"Tutorial \d+", s) and re.search(r"[A-Za-z]{4,}", s) and f'"{s}"' not in ui.replace("'", '"') * (f.stem[:2] in ("04", "11", "12")):
            fail(f, m, "heading in English")
    for x in fresh - have:
        bad.append(f"{f.relative_to(L)}: new text without entry: {str(x)[:90]!r}")
print("\n".join(bad[:60]))
print(f"{n} texts, {len(bad)} failures")
sys.exit(bool(bad))
