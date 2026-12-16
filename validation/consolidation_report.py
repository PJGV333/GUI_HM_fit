"""Assemble the deliverables of the scientific consolidation from a definitive campaign directory.

    python -m validation.consolidation_report <campaign out dir> [--dest validation/results/scientific_consolidation]

Writes, in --dest: summary.json, execution_manifest.json, tracked_sha256.json, environment.txt,
scientific_consolidation.xlsx (16 sheets), raw/*.jsonl.gz (compressed raw rows of every
campaign), tables/*.json and figures/*.png. Reads only files produced by
validation/definitive_campaign.py.
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from validation import consolidation_analysis as CA

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "validation" / "results" / "scientific_consolidation"
SHEETS = ("Executive summary", "Provenance", "Baseline", "Jacobian validation", "Optimizer comparison",
          "Local optimality", "Threshold calibration", "Identifiability", "C15 profiles", "C15 experimental design",
          "C20 uncertainty", "Statistical coverage", "Bootstrap failures", "Golden acceptance", "Performance",
          "Regression tests")


def _j(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def _cell(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        arr = np.asarray(v, dtype=object).ravel()
        if arr.size <= 8 and all(isinstance(x, (int, float, np.floating, np.integer, bool)) or x is None for x in arr):
            return "/".join("-" if x is None else (f"{x:.4g}" if isinstance(x, (float, np.floating)) else str(x))
                            for x in arr)
        return json.dumps(v, default=CA._json_default)[:2000]
    if isinstance(v, dict):
        return json.dumps(v, default=CA._json_default)[:2000]
    return v


def redact_environment(text):
    """Public copy of environment.txt: the host name and the other users' processes are removed.

    The hardware, OS, libraries and thread settings are kept; the process list keeps only the
    load it represents (the unredacted file stays in the campaign directory).
    """
    import re
    out, section = [], None
    for line in text.splitlines():
        if line.startswith("===== "):
            section = line
            out.append(line)
            continue
        if section == "===== uname":
            parts = line.split()
            if len(parts) > 2:
                parts[1] = "<host>"
            line = " ".join(parts)
        elif section and section.startswith("===== processes"):
            m = re.match(r"\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\S+)", line)
            if m:
                line = f"  {float(m.group(2)):5.1f} %CPU  {float(m.group(3)):4.1f} %MEM  <process>"
        out.append(line)
    return "\n".join(out) + "\n"


def _df(rows):
    import pandas as pd
    if isinstance(rows, dict):
        rows = [{"key": k, "value": v} for k, v in rows.items()]
    return pd.DataFrame([{k: _cell(v) for k, v in r.items()} for r in rows]) if rows else pd.DataFrame(
        {"note": ["not available"]})


def junit(path):
    if not Path(path).exists():
        return None
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root)
    tot = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    tot["time_s"] = round(sum(float(s.get("time", 0)) for s in suites), 1)
    tot["failed_cases"] = [f"{c.get('classname')}::{c.get('name')}" for s in suites for c in s.iter("testcase")
                           if c.find("failure") is not None or c.find("error") is not None]
    return tot


def build(src, dest, executive=None):
    src, dest = Path(src), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    state = _j(src / "state.json")
    sc, sci = src / "scientific_consolidation", src / "scientific_consolidation_independent"
    av, avi = src / "analytical_varpro", src / "analytical_varpro_independent"
    tables = {}
    for tag, d in (("reproduction", sc), ("independent", sci)):
        for ph in ("optcal", "optconf", "c20", "boot", "c15profiles", "c15design"):
            t = _j(d / "tables" / f"{ph}.json")
            if t is not None:
                tables[f"{tag}/{ph}"] = t
    av_sum, avi_sum = _j(av / "summary.json"), _j(avi / "summary.json")
    golden = {n: _j(src / "golden" / f"{n}.json") for n in ("main", "pre_fixes", "validated")}
    tests = {n: junit(src / "tests" / f"pytest_{n}.xml") for n in ("default", "gui", "slow", "acceptance")}
    manifest = {k: v for k, v in (state or {}).items() if k != "tracked_sha256"}
    (dest / "execution_manifest.json").write_text(json.dumps(manifest, indent=1))
    if state:
        (dest / "tracked_sha256.json").write_text(json.dumps(state["tracked_sha256"], indent=1))
    if (src / "environment.txt").exists():
        (dest / "environment.txt").write_text(redact_environment((src / "environment.txt").read_text()))
    # compressed raw rows and manifests of every campaign
    for d in (sc, sci, av, avi):
        if not (d / "raw").exists():
            continue
        out = dest / "raw" / d.name
        out.mkdir(parents=True, exist_ok=True)
        for f in sorted((d / "raw").iterdir()):
            if f.suffix == ".jsonl":
                (out / (f.name + ".gz")).write_bytes(gzip.compress(f.read_bytes(), mtime=0))
            elif f.name.endswith(".manifest.json"):
                shutil.copy(f, out / f.name)
    (dest / "tables").mkdir(exist_ok=True)
    for k, t in tables.items():
        (dest / "tables" / (k.replace("/", "_") + ".json")).write_text(json.dumps(t, default=CA._json_default,
                                                                                  indent=1))
    for d in (av, avi):
        for f in ("summary.json", "jacobian_validation.json", "m7a_diagnosis.json"):
            if (d / f).exists():
                shutil.copy(d / f, dest / "tables" / f"{d.name}_{f}")
    summary = dict(validated_sha=(state or {}).get("sha"), tests=tests, executive=executive or {},
                   tables={k: (t if k.endswith(("optcal", "optconf")) else None) for k, t in tables.items()},
                   golden={n: g and [dict(seed=c["seed"], ratio=c["ratio"], passed=c["passed"]) for c in g["cases"]]
                           for n, g in golden.items()},
                   analytical_varpro_confirm=(av_sum or {}).get("confirm", {}).get("overall"),
                   analytical_varpro_independent_confirm=(avi_sum or {}).get("confirm", {}).get("overall"))
    (dest / "summary.json").write_text(json.dumps(summary, default=CA._json_default, indent=1))
    write_xlsx(dest / "scientific_consolidation.xlsx", state, tables, av_sum, avi_sum, golden, tests, executive)
    return summary


def _opt_rows(t, tag):
    rows = []
    for lab in ("original", "amended"):
        rep = (t or {}).get(lab)
        if not rep:
            continue
        for variant, v in rep["variants"].items():
            for tau, d in v["table"].items():
                for reg, b in d["rates"].items():
                    rows.append(dict(set=tag, labels=lab, variant=variant, tau=tau, regime=reg, fp=b["fp"],
                                     not_converged=b["nc"], fn=b["fn"], converged=b["cv"],
                                     suboptimal_pass=b["sub_pass"], suboptimal=b["sub"], selected_tau=v["tau"],
                                     satisfies_rule=d["satisfies"] if reg == "pooled" else None))
    return rows


def write_xlsx(path, state, tables, av_sum, avi_sum, golden, tests, executive):
    import pandas as pd
    sh = {}
    sh["Executive summary"] = _df(executive or {"note": "see docs/SCIENTIFIC_VALIDATION_CONSOLIDATION.md"})
    st = state or {}
    sh["Provenance"] = _df([dict(item=k, value=st.get(k)) for k in ("sha", "branch", "started_utc", "finished_utc",
                                                                       "tracked_files", "workers", "python",
                                                                       "platform", "seed_bases", "thread_environment",
                                                                       "tree_unchanged", "git_status_at_start")]
                           + [dict(item=f"step {k}", value=v) for k, v in (st.get("steps") or {}).items()])
    base = ROOT / "validation" / "results" / "scientific_consolidation" / "baseline"
    brow = []
    for f in sorted(base.glob("*.json")) if base.exists() else []:
        d = _j(f)
        brow += [dict(file=f.name, key=k, value=v) for k, v in (d.items() if isinstance(d, dict) else [])]
    sh["Baseline"] = _df(brow)
    jac = (av_sum or {}).get("jacobian") or {}
    sh["Jacobian validation"] = _df((jac.get("points") or []) + [dict(r, quantity="regime")
                                                                 for r in (jac.get("regimes") or [])])
    conf, confi = (av_sum or {}).get("confirm") or {}, (avi_sum or {}).get("confirm") or {}
    sh["Optimizer comparison"] = _df([dict(r, campaign="reproduction (seed 7222615)") for r in conf.get("overall", [])]
                                     + [dict(r, campaign="independent (seed 7242617)") for r in confi.get("overall", [])]
                                     + [dict(r, campaign="production engine (dev)")
                                        for r in ((av_sum or {}).get("production") or [])])
    lo = []
    for k, t in tables.items():
        if k.endswith(("optcal", "optconf")):
            for lab in ("original", "amended"):
                rep = t.get(lab) or {}
                for reg, d in (rep.get("labels") or {}).items():
                    lo.append(dict(set=k, labels=lab, regime=reg, **d))
                for kind, d in (rep.get("production_pass") or {}).items():
                    lo.append(dict(set=k, labels=lab, regime="production pass rate", kind=kind, **d))
    sh["Local optimality"] = _df(lo)
    sh["Threshold calibration"] = _df([r for k, t in tables.items() if k.endswith(("optcal", "optconf"))
                                       for r in _opt_rows(t, k)])
    ident = []
    for k, t in tables.items():
        if k.endswith("c15profiles"):
            for nz, d in t["noises"].items():
                ident.append(dict(source=k, noise=nz, **{kk: vv for kk, vv in d.items() if kk != "features"}))
    ident += [dict(r, source="analytical_varpro confirm") for r in conf.get("identifiability", [])]
    sh["Identifiability"] = _df(ident)
    sh["C15 profiles"] = _df([dict(source=k, noise=nz, feature=f, value=v) for k, t in tables.items()
                              if k.endswith("c15profiles") for nz, d in t["noises"].items()
                              for f, v in d["features"].items()])
    sh["C15 experimental design"] = _df([c for k, t in tables.items() if k.endswith("c15design") for c in t["cells"]])
    c20 = []
    cov = []
    for k, t in tables.items():
        if k.endswith("c20"):
            for nz, d in t["noises"].items():
                for name, m in d["methods"].items():
                    c20.append(dict(source=k, noise=nz, method=name, **{kk: vv for kk, vv in m.items()
                                                                       if "coverage" not in kk and "simultaneous" not in kk}))
                    cov.append(dict(source=k, noise=nz, method=name, **{kk: vv for kk, vv in m.items()
                                                                       if "coverage" in kk or "simultaneous" in kk}))
                c20.append(dict(source=k, noise=nz, method="truth recovery (max |z| <= 3)", **d["truth_recovery"]))
        if k.endswith("boot"):
            for g, d in t["groups"].items():
                for name, m in d.items():
                    cov.append(dict(source=k, noise=g, method=f"bootstrap {name}", **m["coverage"]))
        if k.endswith("c15profiles"):
            for nz, d in t["noises"].items():
                cov.append(dict(source=k, noise=nz, method="C15 profile vs linearized 95 %",
                                profile=d["features"]["truth_in_profile_ci"], linear=d["features"]["truth_in_linear_ci"]))
    sh["C20 uncertainty"] = _df(c20)
    sh["Statistical coverage"] = _df(cov)
    sh["Bootstrap failures"] = _df([dict(source=k, group=g, refit=name, **{kk: vv for kk, vv in m.items()
                                                                          if kk != "coverage"})
                                    for k, t in tables.items() if k.endswith("boot")
                                    for g, d in t["groups"].items() for name, m in d.items()])
    sh["Golden acceptance"] = _df([dict(tree=n, sha=g["sha"], test=c["test"], seed=c["seed"],
                                        tail_noise=c["tail_noise"], k_basic=c["basic"]["k"], rms_basic=c["basic"]["RMS"],
                                        k_advanced=c["advanced"]["k"], rms_advanced=c["advanced"]["RMS"],
                                        expected=c["expected"], ratio=c["ratio"], abs_difference=c["abs_difference"],
                                        rel_difference=c["rel_difference"], passed=c["passed"],
                                        advanced_validation=c["advanced"]["convergence"])
                                   for n, g in golden.items() if g for c in g["cases"]])
    perf = (av_sum or {}).get("perf")
    sh["Performance"] = _df(perf if isinstance(perf, list) else [perf] if perf else [])
    sh["Regression tests"] = _df([dict(selection=n, **(t or {"note": "not run"})) for n, t in tests.items()])
    assert tuple(sh) == SHEETS, tuple(sh)
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        for name in SHEETS:
            sh[name].to_excel(w, sheet_name=name[:31], index=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--dest", default=str(DEST))
    ap.add_argument("--executive", default=None, help="JSON file with the executive summary rows")
    a = ap.parse_args(argv)
    ex = _j(a.executive) if a.executive else None
    s = build(a.src, a.dest, ex)
    print(json.dumps({k: s[k] for k in ("validated_sha", "tests", "golden")}, indent=1, default=str))


if __name__ == "__main__":
    main()
