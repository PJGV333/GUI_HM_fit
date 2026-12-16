"""Analysis of the scientific-consolidation campaigns (validation/scientific_consolidation.py).

Reads the raw JSONL rows of a campaign directory and produces the tables of the documents in
docs/ (LOCAL_OPTIMALITY_CALIBRATION, PRACTICAL_IDENTIFIABILITY_C15, HETEROSCEDASTICITY_C20,
SCIENTIFIC_VALIDATION_CONSOLIDATION). Run:

    python -m validation.consolidation_analysis <phase> [--out DIR]

The decision rules applied here are the ones registered in docs/LOCAL_OPTIMALITY_CALIBRATION.md
section 1 before the campaigns ran.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path(os.environ.get("HMFIT_CONSOLIDATION_OUT",
                                  ROOT / "validation" / "results" / "scientific_consolidation"))
EPS = float(np.finfo(float).eps)
TAUS = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
ROUNDOFF_C = (1e3, 1e6, 1e9)
CONVERGED, GREY, NOT_CONVERGED = 1e-3, 1e-2, 1e-2
NOISEFREE = "R10 noise-free"


def rows(out_dir, phase):
    path = Path(out_dir) / "raw" / f"{phase}.jsonl"
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ---------------------------------------------------------------------------- Phase 2
def label_point(p, dof, regime):
    """Reference label of one point: converged / grey / not_converged / unresolved / error."""
    if "error" in p:
        return "error", None
    if not (p.get("first_ok") and p.get("second_ok")):
        return "unresolved", None
    if regime == NOISEFREE:
        d = float(np.max(np.abs(np.asarray(p["theta"]) - np.asarray(p["theta_loc"]))))
        return ("converged" if d <= 1e-6 else "not_converged" if d > 1e-4 else "grey"), d
    rss_loc = p["rss_loc"]
    if not (dof and dof > 0 and rss_loc > 0):
        return "unresolved", None
    d = (p["rss"] - rss_loc) / (rss_loc / dof)
    return ("converged" if d <= CONVERGED else "not_converged" if d > NOT_CONVERGED else "grey"), d


def test_passes(p, tau, c, variant):
    rn = p.get("rnorm_rel")
    if rn is not None and rn <= c * EPS:
        return True
    g = p.get("gn_bounded" if variant == "bounded" else "gn")
    if g is None:
        return None                       # dof <= 0: not assessed
    return g <= tau


BALL_RADIUS = 0.1


def label_ball(p, b, dof, regime):
    """Amendment 2 (section 1.7): label from the reference restricted to the 0.1 ball."""
    if "error" in b:
        return "error", None
    if not (b.get("first_ok") and b.get("second_ok")):
        return "unresolved", None
    edge = bool(b.get("on_ball_edge"))
    if regime == NOISEFREE:
        d = float(np.max(np.abs(np.asarray(p["theta"]) - np.asarray(b["theta_loc"]))))
        if edge:
            return ("not_converged" if d > 1e-4 else "grey"), d
        return ("converged" if d <= 1e-6 else "not_converged" if d > 1e-4 else "grey"), d
    rss_b = b["rss_loc"]
    if not (dof and dof > 0 and rss_b > 0):
        return "unresolved", None
    d = (p["rss"] - rss_b) / (rss_b / dof)
    if edge:
        return ("not_converged" if d > NOT_CONVERGED else "grey"), d
    return ("converged" if d <= CONVERGED else "not_converged" if d > NOT_CONVERGED else "grey"), d


def _ball_rows(out_dir, phase):
    path = Path(out_dir) / "raw" / f"{phase}ball.jsonl"
    if not path.exists():
        return None
    out = {}
    for row in rows(out_dir, f"{phase}ball"):
        src_key = row["key"].replace(f"{phase}ball/", f"{phase}/", 1)
        out[src_key] = {b["index"]: b for b in row.get("points", [])}
    return out


def opt_points(out_dir, phase, amended=True):
    """Points with their reference label; amended=True applies amendment 2 (section 1.7) when
    the ball reference is available (raw/<phase>ball.jsonl)."""
    ball = _ball_rows(out_dir, phase) if amended else None
    if amended and ball is None:
        raise FileNotFoundError(f"amended labels need raw/{phase}ball.jsonl")
    pts = []
    for row in rows(out_dir, phase):
        key = row.get("key", "")
        regime = key.split("/")[1] if "/" in key else row.get("regime")
        res = row.get("result", row)
        dof = res.get("dof")
        bref = (ball or {}).get(key, {})
        for k, p in enumerate(res.get("points", [])):
            lab, d = label_point(p, dof, regime)
            orig = lab
            far = ("theta_loc" in p and "error" not in p and
                   float(np.max(np.abs(np.asarray(p["theta"]) - np.asarray(p["theta_loc"])))) > BALL_RADIUS)
            if ball is not None and far:
                if k not in bref:
                    raise KeyError(f"{key} point {k}: missing ball reference")
                lab, d = label_ball(p, bref[k], dof, regime)
            pts.append(dict(regime=regime, kind=p.get("kind", ""), label=lab, label_original=orig, dchi2_loc=d,
                            p=p, suboptimal=p.get("kind", "").startswith("suboptimal"),
                            production=bool(p.get("production")), dataset=key))
    return pts


def opt_rates(pts, tau, c, variant):
    by = defaultdict(lambda: dict(fp=0, nc=0, fn=0, cv=0, sub_pass=0, sub=0, na=0))
    for q in pts:
        if q["label"] not in ("converged", "not_converged"):
            continue
        ok = test_passes(q["p"], tau, c, variant)
        for key in (q["regime"], "pooled"):
            b = by[key]
            if ok is None:
                b["na"] += 1
                continue
            if q["suboptimal"]:
                if q["label"] == "converged":
                    b["sub"] += 1
                    b["sub_pass"] += bool(ok)
                continue
            if q["label"] == "not_converged":
                b["nc"] += 1
                b["fp"] += bool(ok)
            else:
                b["cv"] += 1
                b["fn"] += (not ok)
    return dict(by)


def select_tau(pts, variant, c):
    """Registered rule (section 1.5): the largest tau with pooled FP <= 1 %, FP <= 2 % in every
    regime with >= 50 not-converged points, and suboptimal minima passing >= 99 %."""
    table = {}
    chosen = None
    for tau in TAUS:
        r = opt_rates(pts, tau, c, variant)
        pooled = r["pooled"]
        fp = pooled["fp"] / pooled["nc"] if pooled["nc"] else 0.0
        reg_ok = all(b["fp"] / b["nc"] <= 0.02 for k, b in r.items() if k != "pooled" and b["nc"] >= 50)
        sub = pooled["sub_pass"] / pooled["sub"] if pooled["sub"] else 1.0
        ok = fp <= 0.01 and reg_ok and sub >= 0.99
        table[tau] = dict(rates=r, fp=fp, fn=pooled["fn"] / pooled["cv"] if pooled["cv"] else 0.0,
                          sub_pass=sub, regimes_ok=reg_ok, satisfies=ok)
        if ok and chosen is None:
            chosen = tau
    return chosen, table


def select_c(pts, tau, variant):
    nf = [q for q in pts if q["regime"] == NOISEFREE]
    out = {}
    chosen = None
    for c in ROUNDOFF_C:
        r = opt_rates(nf, tau, c, variant).get("pooled", dict(fp=0, nc=0, fn=0, cv=0))
        fp = r["fp"] / r["nc"] if r["nc"] else 0.0
        fn = r["fn"] / r["cv"] if r["cv"] else 0.0
        out[c] = dict(fp=fp, fn=fn, n_nc=r["nc"], n_cv=r["cv"])
        if chosen is None and fn <= 0.05 and fp <= 0.01:
            chosen = c
    return chosen, out


def opt_report(out_dir, phase, amended=True):
    pts = opt_points(out_dir, phase, amended=amended)
    labels = defaultdict(lambda: defaultdict(int))
    for q in pts:
        labels[q["regime"]][q["label"]] += 1
        labels["pooled"][q["label"]] += 1
    rep = dict(phase=phase, amended_labels=amended, n_points=len(pts),
               labels={k: dict(v) for k, v in labels.items()}, variants={})
    if amended:
        moves = defaultdict(int)
        for q in pts:
            if q["label"] != q["label_original"]:
                moves[f"{q['label_original']} -> {q['label']}"] += 1
        rep["relabelled"] = dict(moves)
    for variant in ("heuristic", "bounded"):
        c_sel, c_tab = select_c(pts, 1e-3, variant)
        c_use = c_sel or 1e3
        tau, table = select_tau(pts, variant, c_use)
        rep["variants"][variant] = dict(tau=tau, c=c_sel, c_table=c_tab, table=table)
        if tau is not None and tau != 1e-3:
            c_sel2, c_tab2 = select_c(pts, tau, variant)
            rep["variants"][variant].update(c_at_tau=c_sel2, c_table_at_tau=c_tab2)
    # production pass rates and GN prediction accuracy
    prod = defaultdict(lambda: [0, 0])
    ratio = []
    for q in pts:
        if q["production"] and q["label"] in ("converged", "grey", "not_converged"):
            ok = test_passes(q["p"], 1e-3, 1e6, "heuristic")
            if ok is not None:
                k = q["kind"].split("|")[0]
                prod[k][0] += bool(ok)
                prod[k][1] += 1
        g = q["p"].get("gn")
        if q["label"] in ("not_converged", "grey") and q["regime"] != NOISEFREE and g and g > 1e-8:
            ratio.append(q["dchi2_loc"] / g)
    rep["production_pass"] = {k: dict(passed=v[0], n=v[1]) for k, v in prod.items()}
    if ratio:
        rq = np.percentile(ratio, [5, 25, 50, 75, 95])
        rep["gn_ratio_percentiles_5_25_50_75_95"] = rq.tolist()
    return rep


def fmt_opt(rep):
    lines = [f"## {rep['phase']} ({'amended labels, section 1.7' if rep.get('amended_labels') else 'original labels'})"
             f": {rep['n_points']} points"]
    if rep.get("relabelled"):
        lines.append("relabelled by the ball reference: " + json.dumps(rep["relabelled"]))
    lines.append("labels: " + json.dumps(rep["labels"]["pooled"]))
    lines.append("| regime | converged | grey | not converged | unresolved | error |")
    lines.append("|---|---|---|---|---|---|")
    for reg, d in sorted(rep["labels"].items()):
        lines.append(f"| {reg} | {d.get('converged', 0)} | {d.get('grey', 0)} | {d.get('not_converged', 0)} | "
                     f"{d.get('unresolved', 0)} | {d.get('error', 0)} |")
    for variant, v in rep["variants"].items():
        lines.append(f"\n### variant {variant}: selected tau = {v['tau']}, round-off c = {v['c']}")
        lines.append("| tau | FP pooled | FN pooled | suboptimal pass | regimes FP<=2% | satisfies |")
        lines.append("|---|---|---|---|---|---|")
        for tau, t in v["table"].items():
            pooled = t["rates"]["pooled"]
            lo, hi = wilson(pooled["fp"], pooled["nc"])
            lines.append(f"| {tau:g} | {pooled['fp']}/{pooled['nc']} = {100 * t['fp']:.2f}% "
                         f"[{100 * (lo or 0):.2f}, {100 * (hi or 0):.2f}] | {pooled['fn']}/{pooled['cv']} = "
                         f"{100 * t['fn']:.2f}% | {pooled['sub_pass']}/{pooled['sub']} | {t['regimes_ok']} | "
                         f"{t['satisfies']} |")
        lines.append("round-off factor: " + json.dumps({f"{c:g}": d for c, d in v["c_table"].items()}))
        t = v["table"].get(1e-3)
        if t:
            lines.append("per regime at tau = 1e-3: FP / not converged, FN / converged, suboptimal pass")
            for reg, b in sorted(t["rates"].items()):
                lines.append(f"  {reg}: FP {b['fp']}/{b['nc']}, FN {b['fn']}/{b['cv']}, sub {b['sub_pass']}/{b['sub']}"
                             f", n/a {b['na']}")
    lines.append("\nproduction pass rates (tau 1e-3, c 1e6, heuristic): " + json.dumps(rep["production_pass"]))
    if "gn_ratio_percentiles_5_25_50_75_95" in rep:
        lines.append("dchi2_loc / dchi2_GN percentiles 5/25/50/75/95: "
                     + ", ".join(f"{x:.3g}" for x in rep["gn_ratio_percentiles_5_25_50_75_95"]))
    return "\n".join(lines)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    if args.phase in ("optcal", "optconf"):
        rep = dict(original=opt_report(args.out, args.phase, amended=False),
                   amended=opt_report(args.out, args.phase, amended=True))
        print(fmt_opt(rep["original"]))
        print()
        print(fmt_opt(rep["amended"]))
    else:
        rep = ANALYSES[args.phase](args.out)
        print(FORMATS[args.phase](rep))
    dest = Path(args.out) / "tables"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{args.phase}.json").write_text(json.dumps(rep, default=_json_default, indent=1))


ANALYSES, FORMATS = {}, {}

if __name__ == "__main__":
    main(sys.argv[1:])
