"""Equivalence check between two provenances of the IRLS confirmatory campaign.

Compares, realization by realization, the rows of the original run (``d43fc7b``) with
the rows recomputed by a later commit for a set of realizations fixed *before* running
(``PLAN``: realizations 0-4 of every cell, 30 in total, design, B=199 and seeds unchanged
because they are part of the frozen campaign contract).

Every field of every row is compared in its binary representation (arrays and lists
element by element; floats by IEEE-754 bit pattern after the exact JSON round trip),
including bootstrap samples, constants, intervals, diagnostics and failure states.  The
only excluded fields are wall-clock timings: the key ``seconds`` at any depth.  Provenance
lives in each directory's manifest and is compared separately: each manifest must hold a
single provenance and the same campaign contract and cell contracts.

The report lists the *paths* of differing fields, never their values, so it can be run
without reading the scientific results.  Verdict ``equivalent`` requires every planned
realization to be present once in both directories and identical; anything else is
``reject`` (combination not allowed).

    python -m validation.irls_provenance_equivalence compare ORIG_RAW NEW_RAW --json OUT
"""
from __future__ import annotations

import argparse
import json
import struct
import subprocess
from pathlib import Path
from typing import Any

CELLS = ("p11-homo", "p11-hetero", "p12-homo", "p12-hetero", "c11-common", "c12-weak")
PLAN = tuple((cell, rep) for cell in CELLS for rep in range(5))
EXCLUDED_KEYS = frozenset({"seconds"})  # wall-clock time only
PRODUCTION_PATHS = ("hmfit_core", "hmfit", "validation/irls_refit_campaign.py",
                    "validation/nmr_irls_full_refit.py", "validation/coverage_campaign.py")


def _float_bits(x: float) -> bytes:
    return struct.pack("<d", float(x))


def diff_paths(a: Any, b: Any, path: str = "", out: list[str] | None = None) -> list[str]:
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in EXCLUDED_KEYS:
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k} (missing in {'original' if k not in a else 'new'})")
            else:
                diff_paths(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path} (length)")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                diff_paths(x, y, f"{path}[{i}]", out)
    elif isinstance(a, bool) or isinstance(b, bool):
        if type(a) is not type(b) or a != b:
            out.append(path)
    elif isinstance(a, float) or isinstance(b, float):
        if type(a) is not type(b) or _float_bits(a) != _float_bits(b):
            out.append(path)
    elif type(a) is not type(b) or a != b:
        out.append(path)
    return out


def _rows(raw: Path, cell: str) -> dict[int, list[dict[str, Any]]]:
    rows: dict[int, list[dict[str, Any]]] = {}
    path = raw / f"{cell}.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows.setdefault(int(r["rep"]), []).append(r)
    return rows


def _manifest(raw: Path) -> dict[str, Any]:
    entries = [json.loads(x) for x in (raw / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    provs = {json.dumps(e["provenance"], sort_keys=True) for e in entries}
    contracts = {e["contract"] for e in entries}
    cells: dict[str, Any] = {}
    consistent = len(provs) == 1 and len(contracts) == 1
    for e in entries:
        for cid, c in e.get("cells", {}).items():
            consistent &= cells.setdefault(cid, c) == c
    prov = entries[0]["provenance"] if entries else {}
    return {"entries": len(entries), "single_provenance": len(provs) == 1, "consistent": consistent,
            "contract": next(iter(contracts)) if len(contracts) == 1 else sorted(contracts),
            "commit": prov.get("commit"), "dirty": prov.get("dirty"), "cells": cells, "provenance": prov}


def production_changes(old: str, new: str, repo: Path) -> list[str]:
    try:
        out = subprocess.run(["git", "-C", str(repo), "diff", "--stat", f"{old}..{new}", "--", *PRODUCTION_PATHS],
                             capture_output=True, text=True, check=True).stdout
        return [line.strip() for line in out.splitlines() if line.strip()]
    except (OSError, subprocess.CalledProcessError) as exc:
        return [f"unavailable: {exc}"]


def compare(orig_raw: Path, new_raw: Path, plan=PLAN, repo: Path | None = None) -> dict[str, Any]:
    mo, mn = _manifest(orig_raw), _manifest(new_raw)
    report: dict[str, Any] = {
        "plan": [list(p) for p in plan], "excluded_keys": sorted(EXCLUDED_KEYS),
        "manifests": {"original": {k: v for k, v in mo.items() if k != "cells"},
                      "new": {k: v for k, v in mn.items() if k != "cells"}},
        "problems": [], "realizations": [],
    }
    if not (mo["consistent"] and mn["consistent"]):
        report["problems"].append("a manifest holds more than one provenance or inconsistent contracts")
    if mo["contract"] != mn["contract"]:
        report["problems"].append("campaign contract differs")
    for cid in sorted({c for c, _ in plan}):
        if mo["cells"].get(cid) != mn["cells"].get(cid):
            report["problems"].append(f"cell contract differs or is missing: {cid}")
    if repo is not None and mo["commit"] and mn["commit"]:
        report["production_changes"] = production_changes(mo["commit"], mn["commit"], repo)
    cache: dict[tuple[str, str], dict[int, list[dict[str, Any]]]] = {}
    for cid, rep in plan:
        ro = cache.setdefault(("o", cid), _rows(orig_raw, cid)).get(rep, [])
        rn = cache.setdefault(("n", cid), _rows(new_raw, cid)).get(rep, [])
        rec: dict[str, Any] = {"cell": cid, "rep": rep}
        if len(ro) != 1 or len(rn) != 1:
            rec["status"] = "missing_or_duplicated"
            rec["counts"] = [len(ro), len(rn)]
        else:
            paths = diff_paths(ro[0], rn[0])
            rec["status"] = "identical" if not paths else "different"
            if paths:
                rec["differing_paths"] = paths[:200]
                rec["n_differing_paths"] = len(paths)
        report["realizations"].append(rec)
    ok = not report["problems"] and all(r["status"] == "identical" for r in report["realizations"])
    report["verdict"] = "equivalent" if ok else "reject"
    report["summary"] = {s: sum(r["status"] == s for r in report["realizations"])
                         for s in ("identical", "different", "missing_or_duplicated")}
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("orig_raw", type=Path)
    c.add_argument("new_raw", type=Path)
    c.add_argument("--json", type=Path)
    c.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    sub.add_parser("plan")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        print(json.dumps({"plan": PLAN, "excluded_keys": sorted(EXCLUDED_KEYS)}))
        return 0
    rep = compare(a.orig_raw, a.new_raw, repo=a.repo)
    if a.json:
        a.json.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(f"verdict: {rep['verdict']}  {rep['summary']}  problems: {rep['problems']}")
    for r in rep["realizations"]:
        if r["status"] != "identical":
            print(f"  {r['cell']} rep {r['rep']}: {r['status']} {r.get('differing_paths', r.get('counts'))[:5]}")
    return 0 if rep["verdict"] == "equivalent" else 1


if __name__ == "__main__":
    raise SystemExit(main())
