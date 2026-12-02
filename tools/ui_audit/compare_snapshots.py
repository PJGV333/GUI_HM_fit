"""Compare two phase4_capture snapshots: core configs, results and Errors outputs (exact).

    python -m tools.ui_audit.compare_snapshots BEFORE/snapshot.json AFTER/snapshot.json
"""
from __future__ import annotations

import json
import sys

FIELDS = ("core_configs", "result", "errors_output")


def diff(a, b, path="", out=None, limit=60):
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k} (only in {'after' if k not in a else 'before'})")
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


def compare(before: dict, after: dict, modules=("spectro", "nmr", "acid", "kinetics")) -> dict:
    rep = {}
    for m in modules:
        rep[m] = {f: diff((before.get(m) or {}).get(f), (after.get(m) or {}).get(f)) for f in FIELDS}
    return rep


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    before, after = (json.load(open(p, encoding="utf-8")) for p in argv[:2])
    rep = compare(before, after)
    bad = 0
    for m, fields in rep.items():
        for f, d in fields.items():
            print(f"{m:9s} {f:14s} {'identical' if not d else f'{len(d)} differences'}")
            for line in d[:12]:
                print("     ", line)
            bad += bool(d)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
