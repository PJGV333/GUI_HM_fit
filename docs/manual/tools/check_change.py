"""Has a change of the program changed the manual too?

    python docs/manual/tools/check_change.py [BASE]        # BASE: origin/main by default

Compares the current commit with BASE. If the change touches the source files of a function listed in
traceability.yml, or adds a control to the window, the pages of the manual must change as well, in English and in
Spanish. If the manual needs no change, say why, in the description of the pull request or in a commit message:

    Manual-Not-Needed: the change only renames an internal variable

The reason stays in the history and is reviewed with the code. Building the manual again is not a change of it.
"""
import os
import re
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path

import yaml

M = Path(__file__).resolve().parents[1]
ROOT = M.parents[1]


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def new_controls(base, files):
    """Visible words that the change adds to the window and that the manual does not contain."""
    text = "\n".join(p.read_text(encoding="utf-8") for p in [*M.glob("*.md"), *M.glob("tutorials/*.md")])
    text = re.sub(r"[*`_]", "", text)
    out = set()
    for f in files:
        if not re.match(r"hmfit(_gui_qt|/kinetics/gui)/", f):
            continue
        for line in git("diff", "-U0", f"{base}...HEAD", "--", f).splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                for s in re.findall(r"""(?:Q(?:PushButton|CheckBox|RadioButton|GroupBox|Action|Label)|addTab|addAction|addItem|addRow)\((?:[\w.]+, *)?["']([^"'{]{3,60})["']""", line):
                    word = s.replace("&", "").strip(" :…")
                    if re.search(r"[A-Za-z]{3}", word) and word not in text:
                        out.add(word)
    return sorted(out)


def judge(changed, table, reasons, controls=()):
    """Return (problems, notes). Kept free of git so that the tests can call it."""
    hit = {}
    for name, d in table["functions"].items():
        files = [f for f in changed if any(fnmatch(f, g) for g in d["source"])]
        if files:
            hit[name] = files
    pages = [f for f in changed if re.fullmatch(r"docs/manual/(tutorials/)?[\w-]+\.md", f)
             and Path(f).name not in ("README.md", "READINESS_AUDIT.md", "RELEASE_CHECKLIST.md", "coverage.md")]
    spanish = [f for f in changed if f.startswith("docs/manual/locale/es/")]
    notes = [f"{n}: {', '.join(f)}" + (f"; tutorials {', '.join(map(str, table['functions'][n]['tutorials']))}" if table["functions"][n]["tutorials"] else "")
             for n, f in hit.items()]
    problems = []
    if pages and not spanish:
        problems.append("the English pages changed and the Spanish texts did not (build.py gettext, then translate)")
    if (hit or controls) and not pages and not reasons:
        problems.append("documented functions changed, but no page of the manual did")
    if controls and not reasons:
        problems.append("new controls that the manual does not name: " + ", ".join(controls))
    return problems, notes


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "origin/main"
    changed = git("diff", "--name-only", f"{base}...HEAD").split("\n")
    changed = [f for f in changed if f]
    table = yaml.safe_load((M / "traceability.yml").read_text(encoding="utf-8"))
    said = git("log", "--format=%B", f"{base}..HEAD") + "\n" + os.environ.get("PR_BODY", "")
    reasons = [r.strip() for r in re.findall(r"^\s*Manual-Not-Needed:[ \t]*(.*)$", said, re.M) if len(r.split()) >= 4]
    problems, notes = judge(changed, table, reasons, new_controls(base, changed))
    print(f"{len(changed)} files changed since {base}")
    if notes:
        print("Documented functions touched:\n  " + "\n  ".join(notes))
    if reasons:
        print("Reasons given for not changing the manual (review them):\n  " + "\n  ".join(reasons))
    if problems:
        print("\nThe manual is part of the program (CONTRIBUTING.md):\n  - " + "\n  - ".join(problems))
        print("Change the manual, or write a line `Manual-Not-Needed: <reason>` of at least four words in the pull request.")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())
