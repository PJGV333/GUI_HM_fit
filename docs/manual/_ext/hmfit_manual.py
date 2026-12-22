"""Directives of the HM Fit manual.

{results} Tnn          table of the constants and statistics of data/results/Tnn.json, so the numbers
                       are always those of the last run of tools/tutorials.py
{listof} figure|table|index
"""
import json
import re
import unicodedata
from pathlib import Path

from docutils import nodes
from docutils.parsers.rst import Directive, directives
from sphinx import addnodes
from sphinx.locale import get_translation

_ = get_translation("manual")
SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def fmt(v, digits=4):
    if v is None or v == "":
        return "—"
    v = float(v)
    if v == 0:
        return "0"
    if 1e-4 <= abs(v) < 0.1:
        return f"{v:.{max(digits - 1, 3)}g}"
    if abs(v) >= 1e6 or abs(v) < 1e-4:
        m, e = f"{v:.3e}".split("e")
        return f"{m}·10{str(int(e)).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))}"
    return f"{v:.{digits}f}" if abs(v) < 1000 else f"{v:.1f}"


def table(rows, head, cls, caption=None):
    t = nodes.table(classes=[cls])
    if caption:
        t += nodes.title(caption, caption)
    g = nodes.tgroup(cols=len(head))
    t += g
    for _c in head:
        g += nodes.colspec(colwidth=1)
    for part, data in ((nodes.thead(), [head]), (nodes.tbody(), rows)):
        for r in data:
            row = nodes.row()
            for c in r:
                e = nodes.entry()
                e += nodes.paragraph(str(c), str(c))
                row += e
            part += row
        g += part
    return t


def plain(word):
    """Key of the alphabetical order: á goes with a."""
    return "".join(c for c in unicodedata.normalize("NFD", word.lower()) if not unicodedata.combining(c))


class Results(Directive):
    required_arguments = 1
    option_spec = {"digits": directives.nonnegative_int}

    def run(self):
        env = self.state.document.settings.env
        tag = self.arguments[0]
        path = Path(env.srcdir) / f"data/results/{tag}.json"
        env.note_dependency(str(path))
        d = json.loads(path.read_text())
        dg = self.options.get("digits", 4)
        rows = []
        for p in d["Parameters"]:
            scale = str(p.get("Scale of refined value") or "")
            free = str(p.get("Status")) == "Free"
            logs = "log" in scale
            name = str(p.get("Parameter name") or p["Parameter ID"])
            rows.append([name, scale, fmt(p.get("Refined value"), dg), fmt(p.get("SE (refined scale)"), dg) if free else _("fixed") if str(p.get("Status")) == "Fixed" else _("derived"),
                         fmt(p.get("Linear value"), 2) if logs else "—", fmt(p.get("Relative SE of linear value (%)"), 2) if free else "—"])
        out = [table(rows, [_("Parameter"), _("Scale"), _("Value"), _("Standard error"), _("Linear value"), _("Relative SE (%)")], "results-table")]
        want = {"RMS (unweighted residuals)": "RMS", "RMS (experimental spectra, unweighted)": "RMS", "RMS (residuals)": "RMS", "RSS (SSQ)": "RSS", "RSS (unweighted)": "RSS", "RSS": "RSS", "SSR": "RSS", "Number of observations": "observations", "Degrees of freedom": "degrees of freedom"}   # this sentence is translated whole, like the text
        txt = []
        for s in d["Statistics"]:
            label = want.get(s["Statistic"])
            if label and not any(t.startswith(label + " ") for t in txt):
                v = s["Value"]
                u = str(s.get("Unit") or "")
                txt.append(f"{label} = {v if isinstance(v, int) else (int(v) if float(v).is_integer() else fmt(v, 5))}{' ' + u if u else ''}")
        out.append(nodes.paragraph("", "; ".join(txt) + "."))
        return out


class listof(nodes.General, nodes.Element):
    pass


class ListOf(Directive):
    required_arguments = 1

    def run(self):
        n = listof()
        n["kind"] = self.arguments[0]
        return [n]


def fill(app, doctree, fromdoc):
    env, builder = app.env, app.builder
    for node in list(doctree.findall(listof)):
        kind = node["kind"]
        ul = nodes.bullet_list(classes=["listof", kind])

        def item(label, targets):
            li = nodes.list_item()
            p = nodes.paragraph()
            lab = nodes.inline()
            lab += label if isinstance(label, list) else [nodes.Text(label)]
            p += lab
            sp = nodes.inline(classes=["pg"])
            for i, (doc, anchor, text) in enumerate(targets):
                if i:
                    sp += nodes.Text(", ")
                try:
                    uri = builder.get_relative_uri(fromdoc, doc)
                except Exception:
                    continue
                uri += "#" + anchor          # singlehtml: #document-x#anchor, resolved by tools/build.py
                sp += nodes.reference("", text, internal=True, refuri=uri, classes=["pgref"])
            p += sp
            li += p
            nonlocal_ul.append(li)

        nonlocal_ul = ul
        if kind in ("figure", "table"):
            order = [d for d in walk(env, env.config.root_doc)]
            nums = {}
            for doc in order:
                for ident, num in env.toc_fignumbers.get(doc, {}).get(kind, {}).items():
                    nums[(doc, ident)] = num
            for doc in order:
                tree = env.get_doctree(doc)
                cls = nodes.figure if kind == "figure" else nodes.table
                for f in tree.findall(cls):
                    cap = next((c for c in f.children if isinstance(c, (nodes.caption, nodes.title))), None)
                    ident = next((i for i in f["ids"] if (doc, i) in nums), None)
                    if cap is None or ident is None:
                        continue
                    num = ".".join(map(str, nums[(doc, ident)]))
                    item([nodes.Text(f"{num}  "), *first_sentence(cap)], [(doc, ident, "→")])
        else:
            terms = {}
            for doc in walk(env, env.config.root_doc):
                for n in env.get_doctree(doc).findall(addnodes.index):
                    for e in n["entries"]:
                        for term in str(e[1]).split(";") if e[0] == "pair" else [str(e[1])]:
                            terms.setdefault(term.strip(), []).append((doc, e[2]))
            merged = {}                                      # "Convergence" of the glossary and "convergence"
            for term, where in terms.items():
                merged.setdefault(term.lower(), [term, []])[1].extend(where)
                merged[term.lower()][0] = min(merged[term.lower()][0], term, key=lambda t: t[:1].isupper())
            for term, where in sorted(merged.values(), key=lambda t: plain(t[0])):
                seen = list(dict.fromkeys(where))
                item(term, [(d, a, env.titles[d].astext().split("·")[0].strip()[:28] if len(seen) else "→") for d, a in seen])
        node.replace_self(ul)


def first_sentence(caption):
    """Inline nodes of the caption up to the first full stop."""
    out = []
    for c in caption.children:
        if isinstance(c, nodes.Text):
            m = re.search(r"(?<!Fig)\.(?=\s+[(0-9A-ZÁÉÍÓÚ]|\s*$)", str(c))
            out.append(nodes.Text(str(c)[: m.start()] if m else str(c)))
            if m:
                break
        elif isinstance(c, (nodes.math, nodes.emphasis, nodes.subscript, nodes.superscript, nodes.raw)):
            out.append(c.deepcopy())
        else:
            out.append(nodes.Text(c.astext()))
    return out


def walk(env, doc, seen=None):
    seen = seen if seen is not None else []
    if doc in seen:
        return seen
    seen.append(doc)
    for child in env.toctree_includes.get(doc, []):
        walk(env, child, seen)
    return seen


def other_edition(app, pagename, templatename, context, doctree):
    """Link at the top of each page to the same page in the other language."""
    if app.builder.name != "html" or "body" not in context:
        return
    es = app.config.language == "es"
    if not es and not (Path(app.outdir) / "es/index.html").is_file():      # the Spanish edition is built first
        return
    up = "../" * (pagename.count("/") + es)
    label = "This page in English" if es else "Esta página en español"
    lang = "en" if es else "es"
    context["body"] = f'<p class="other-edition"><a href="{up}{"" if es else "es/"}{pagename}.html" lang="{lang}">{label}</a></p>{context["body"]}'


def link_dois(app, doctree, docname):
    """Make each DOI of the bibliography a link to the publisher's page."""
    if docname != "bibliography" and not app.builder.name.startswith("single"):
        return
    for t in list(doctree.findall(nodes.Text)):
        s = str(t)
        if "doi 10." not in s or isinstance(t.parent, nodes.reference):
            continue
        new, last = [], 0
        for m in re.finditer(r"doi (10\.\S+?)(?=[.,]?(?:\s|$))", s):
            new += [nodes.Text(s[last:m.start()] + "doi "), nodes.reference("", m[1], refuri="https://doi.org/" + m[1], internal=False)]
            last = m.end()
        t.parent.replace(t, new + [nodes.Text(s[last:])])


def setup(app):
    app.add_directive("results", Results)
    app.add_directive("listof", ListOf)
    app.add_node(listof)
    app.connect("doctree-resolved", fill)
    app.connect("doctree-resolved", link_dois)
    app.connect("html-page-context", other_edition)
    app.add_message_catalog("manual", str(Path(__file__).resolve().parents[1] / "locale"))
    return {"version": "3", "env_version": 2, "parallel_read_safe": True, "parallel_write_safe": False}
