"""Compare two phase4_capture snapshots: core configs, results and Errors outputs.

    python -m tools.ui_audit.compare_snapshots REFERENCE/snapshot.json NEW/snapshot.json
        [--modules spectro,nmr,acid,kinetics]

What "equal" means here: the scientific records serialized by ``phase4_capture`` (the
configuration each tab hands to the core, the result the core returns and the Errors
output; floats written exactly as ``float.hex``; volatile keys such as timings removed)
are equal value by value. It shows that the interface hands the same inputs to the core
and receives the same outputs on this machine and environment. It is not a claim of
universal binary identity across BLAS builds, platforms or library versions.

The comparison fails (exit code 1), and is never reported as a validation, when for
either snapshot a module is missing, the module recorded an error, the fit did not
finish, or the configuration, the result or the Errors output is absent: two absent
records are not "equal".
"""
from __future__ import annotations

import argparse
import json
import sys

FIELDS = ("core_configs", "result", "errors_output")
MODULES = ("spectro", "nmr", "acid", "kinetics")


def diff(a, b, path="", out=None, limit=60):
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k} (only in {'new' if k not in a else 'reference'})")
            else:
                diff(a[k], b[k], f"{path}/{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path} (length {len(a)} -> {len(b)})")
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out, limit)
    elif a != b:
        out.append(f"{path}: {str(a)[:80]!r} -> {str(b)[:80]!r}")
    return out


def completeness(snapshot: dict, module: str) -> list[str]:
    """Reasons why a module record cannot be used for a comparison (empty = usable)."""
    rec = snapshot.get(module)
    if not isinstance(rec, dict):
        return ["module missing"]
    if rec.get("error"):
        return [f"module recorded an error: {rec['error']}"]
    problems = []
    if rec.get("fit_finished") is not True:
        problems.append("fit did not finish")
    if not rec.get("core_configs"):
        problems.append("no core configuration captured")
    if not isinstance(rec.get("result"), dict) or not rec.get("result"):
        problems.append("no fit result")
    if not isinstance(rec.get("errors_output"), dict) or not rec.get("errors_output"):
        problems.append("no Errors output")
    return problems


def compare(reference: dict, new: dict, modules=MODULES) -> dict:
    rep = {}
    for m in modules:
        incomplete = {"reference": completeness(reference, m), "new": completeness(new, m)}
        fields = {}
        if not incomplete["reference"] and not incomplete["new"]:
            fields = {f: diff(reference[m].get(f), new[m].get(f)) for f in FIELDS}
        rep[m] = {"incomplete": incomplete, "fields": fields}
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("new")
    ap.add_argument("--modules", default=",".join(MODULES))
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    reference, new = (json.load(open(p, encoding="utf-8")) for p in (a.reference, a.new))
    rep = compare(reference, new, tuple(a.modules.split(",")))
    bad = 0
    for m, r in rep.items():
        for side, problems in r["incomplete"].items():
            for p in problems:
                print(f"{m:9s} INCOMPLETE ({side}): {p}")
                bad += 1
        for f, d in r["fields"].items():
            print(f"{m:9s} {f:14s} {'equal' if not d else f'{len(d)} differences'}")
            for line in d[:12]:
                print("     ", line)
            bad += bool(d)
    print("RESULT:", "FAIL" if bad else
          "PASS - serialized scientific records equal (configs, results, Errors; floats as float.hex)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
