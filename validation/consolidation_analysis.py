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
Z = {"68": 0.994457883209753, "95": 1.959963984540054, "99": 2.5758293035489}
CHI2_2 = {"68": 2.27886856637673, "95": 5.991464547107979, "99": 9.21034037197618}   # chi^2_2 quantiles


def _ok_rows(out_dir, phase):
    good, bad = [], []
    for row in rows(out_dir, phase):
        (bad if "task_error" in row else good).append(row)
    return good, bad


# ---------------------------------------------------------------------------- Phase 4: C20
def c20_report(out_dir):
    good, bad = _ok_rows(out_dir, "c20")
    rep = dict(n_rows=len(good), task_errors=len(bad), noises={})
    for nz in sorted({r["key"].split("/")[1] for r in good}):
        rr = [r for r in good if r["key"].split("/")[1] == nz]
        truth = np.asarray(rr[0]["truth"], float)
        p = truth.size
        methods = {}
        for name in rr[0]["methods"]:
            th = np.array([r["methods"][name]["theta"] for r in rr], float)
            se = np.array([r["methods"][name]["se"] for r in rr], float)
            cov = np.array([r["methods"][name]["cov"] for r in rr], float)
            ok = np.all(np.isfinite(th), axis=1) & np.all(np.isfinite(se), axis=1)
            th, se, cov = th[ok], se[ok], cov[ok]
            err = th - truth
            sd = th.std(axis=0, ddof=1)
            m = dict(n=int(ok.sum()), failures=int((~ok).sum()), bias=err.mean(axis=0), rmse=np.sqrt((err ** 2).mean(axis=0)),
                     sd=sd, mean_se=se.mean(axis=0), se_over_sd=se.mean(axis=0) / sd,
                     seconds=float(np.mean([r["methods"][name]["seconds"] for r in rr])))
            for q, z in Z.items():
                m[f"coverage{q}"] = (np.abs(err) <= z * se).mean(axis=0)
                d2 = np.array([e @ np.linalg.pinv(c) @ e for e, c in zip(err, cov)])
                m[f"simultaneous{q}"] = float((d2 <= CHI2_2[q]).mean())
            if "pct" in rr[0]["methods"][name]:
                for q in Z:
                    lo = np.array([r["methods"][name]["pct"][q][0] for r in rr], float)[ok]
                    hi = np.array([r["methods"][name]["pct"][q][1] for r in rr], float)[ok]
                    # percentile interval of theta*: the basic (reflected) interval is 2 theta_hat - [hi, lo]
                    m[f"percentile_coverage{q}"] = ((truth >= lo) & (truth <= hi)).mean(axis=0)
                    m[f"basic_coverage{q}"] = ((truth >= 2 * th - hi) & (truth <= 2 * th - lo)).mean(axis=0)
                m["boot_failures"] = int(sum(r["methods"][name].get("boot_failures", 0) for r in rr))
            if "se_production" in rr[0]["methods"][name]:
                sp = np.array([r["methods"][name]["se_production"] for r in rr], float)[ok]
                m["production_se_over_this_se"] = np.median(sp / se, axis=0)
            methods[name] = m
        # truth recovery max|theta - truth| / SE_pred <= 3 under three SE_pred definitions
        rec = {}
        for pred in ("se_pred_nominal", "se_pred_ols_true_omega", "se_pred_wls_known"):
            spred = np.array([r[pred] for r in rr], float)
            for name in ("OLS homoscedastic (production)", "WLS true variances (known)"):
                th = np.array([r["methods"][name]["theta"] for r in rr], float)
                rec[f"{name} / {pred}"] = int(np.sum(np.max(np.abs(th - truth) / spred, axis=1) <= 3))
        rep["noises"][nz] = dict(n=len(rr), methods=methods, truth_recovery=rec,
                                 se_pred_nominal=np.mean([r["se_pred_nominal"] for r in rr], axis=0),
                                 se_pred_ols_true_omega=np.mean([r["se_pred_ols_true_omega"] for r in rr], axis=0),
                                 se_pred_wls_known=np.mean([r["se_pred_wls_known"] for r in rr], axis=0))
    return rep


def _f(v, d=3):
    v = np.atleast_1d(np.asarray(v, float))
    return "/".join(f"{x:.{d}g}" for x in v)


def c20_format(rep):
    lines = [f"## C20 heteroscedastic: {rep['n_rows']} data sets, {rep['task_errors']} task errors"]
    for nz, d in rep["noises"].items():
        lines.append(f"\n### noise {nz} (n = {d['n']}); SE_pred nominal {_f(d['se_pred_nominal'])}, OLS true-Omega "
                     f"{_f(d['se_pred_ols_true_omega'])}, WLS known {_f(d['se_pred_wls_known'])}")
        lines.append("| method | bias | RMSE | SD | mean SE | SE/SD | cov68 | cov95 | cov99 | simult. 68/95/99 | s |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for name, m in d["methods"].items():
            lines.append(f"| {name} | {_f(m['bias'])} | {_f(m['rmse'])} | {_f(m['sd'])} | {_f(m['mean_se'])} | "
                         f"{_f(m['se_over_sd'])} | {_f(m['coverage68'])} | {_f(m['coverage95'])} | {_f(m['coverage99'])} | "
                         f"{m['simultaneous68']:.3f}/{m['simultaneous95']:.3f}/{m['simultaneous99']:.3f} | {m['seconds']:.2f} |")
            if "percentile_coverage95" in m:
                lines.append(f"|  percentile intervals | | | | | | {_f(m['percentile_coverage68'])} | "
                             f"{_f(m['percentile_coverage95'])} | {_f(m['percentile_coverage99'])} | basic 95: "
                             f"{_f(m['basic_coverage95'])}; failed refits {m['boot_failures']} | |")
            if "production_se_over_this_se" in m:
                lines.append(f"|  production SE / this SE (median) | {_f(m['production_se_over_this_se'], 4)} | | | | | | | | | |")
        lines.append("truth recovery (max |z| <= 3): " + json.dumps(d["truth_recovery"]))
    return "\n".join(lines)


ANALYSES["c20"], FORMATS["c20"] = c20_report, c20_format


# ---------------------------------------------------------------------------- Phase 6: bootstrap
def boot_report(out_dir):
    good, bad = _ok_rows(out_dir, "boot")
    rep = dict(n_rows=len(good), task_errors=len(bad), groups={})
    for g in sorted({tuple(r["key"].split("/")[1:3]) for r in good}):
        rr = [r for r in good if tuple(r["key"].split("/")[1:3]) == g]
        out = {}
        for name in rr[0]["methods"]:
            ms = [r["methods"][name] for r in rr]
            B = ms[0]["n_valid"] + ms[0]["n_failed"]
            fails = np.array([m["n_failed"] for m in ms])
            reasons = defaultdict(int)
            for m in ms:
                for k, v in m["reasons"].items():
                    reasons[k] += v
            conc = sum(any(t["concentrated"] for t in m["side_test"]) for m in ms)
            tested = sum(bool(m["side_test"]) for m in ms)
            cov = {}
            for tag in ("valid", "all"):
                for q in ("95", "68"):
                    hits = [((np.asarray(r["truth"]) >= np.asarray(m[f"pct{q}_{tag}"])[0])
                             & (np.asarray(r["truth"]) <= np.asarray(m[f"pct{q}_{tag}"])[1]))
                            for r, m in zip(rr, ms) if f"pct{q}_{tag}" in m]
                    cov[f"percentile{q}_{tag}"] = np.mean(hits, axis=0) if hits else None
            sd_ratio = [np.asarray(m["sd_valid"]) / np.asarray(m["sd_all"]) for m in ms
                        if "sd_valid" in m and "sd_all" in m and m["n_failed"]]
            out[name] = dict(n_sets=len(ms), B=B, failure_rate=float(fails.sum() / (B * len(ms))),
                             sets_with_failures=int((fails > 0).sum()), max_failures=int(fails.max()),
                             reasons=dict(reasons), side_test_sets=tested, side_concentrated_sets=conc,
                             coverage=cov, sd_valid_over_all=np.median(sd_ratio, axis=0) if sd_ratio else None,
                             worse_than_full=int(sum(m.get("n_worse_than_full_dchi2_gt1", 0) for m in ms)),
                             seconds=float(np.mean([m["seconds"] for m in ms])))
        rep["groups"]["/".join(g)] = out
    return rep


def boot_format(rep):
    lines = [f"## Bootstrap refits: {rep['n_rows']} data sets, {rep['task_errors']} task errors"]
    lines.append("| scenario/noise | refit | failure % | sets with failures | side-concentrated | pct95 valid | "
                 "pct95 all | SD valid/all | worse than full (dchi2>1) | s/set |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for g, d in rep["groups"].items():
        for name, m in d.items():
            c = m["coverage"]
            lines.append(f"| {g} | {name} | {100 * m['failure_rate']:.2f} | {m['sets_with_failures']}/{m['n_sets']} | "
                         f"{m['side_concentrated_sets']}/{m['side_test_sets']} | {_f(c['percentile95_valid'])} | "
                         f"{_f(c['percentile95_all'])} | {_f(m['sd_valid_over_all']) if m['sd_valid_over_all'] is not None else '-'} | "
                         f"{m['worse_than_full']} | {m['seconds']:.0f} |")
        for name, m in d.items():
            if m["reasons"]:
                lines.append(f"  {g} {name} reasons: {json.dumps(m['reasons'])}")
    return "\n".join(lines)


ANALYSES["boot"], FORMATS["boot"] = boot_report, boot_format


# ---------------------------------------------------------------------------- Phase 3: C15
def c15prof_report(out_dir):
    good, bad = _ok_rows(out_dir, "c15profiles")
    rep = dict(n_rows=len(good), task_errors=len(bad), noises={})
    for nz in sorted({r["key"].split("/")[1] for r in good}):
        rr = [r for r in good if r["key"].split("/")[1] == nz]
        p = len(rr[0]["profiles"])
        feat = {k: np.mean([[pr[k] for pr in r["profiles"]] for r in rr], axis=0)
                for k in ("open_low", "open_high", "flat", "asymmetric", "multimodal", "at_box_edge",
                          "truth_in_profile_ci", "truth_in_linear_ci")}
        bounded = np.mean([[not (pr["open_low"] or pr["open_high"]) for pr in r["profiles"]] for r in rr], axis=0)
        width_prof, width_lin = [], []
        for r in rr:
            for j, pr in enumerate(r["profiles"]):
                if pr["ci95_low"] is not None and pr["ci95_high"] is not None:
                    width_prof.append((j, pr["ci95_high"] - pr["ci95_low"], pr["linear_ci"][1] - pr["linear_ci"][0]))
        ratio = {j: float(np.median([w / l for jj, w, l in width_prof if jj == j]))
                 for j in range(p) if any(jj == j for jj, _, _ in width_prof)}
        rec_hat = np.mean([np.all(np.abs(np.asarray(r["theta_hat"]) - np.asarray(r["theta_true"]))
                                  / np.asarray(r["lin_true"]["se"]) <= 3) for r in rr])
        rep["noises"][nz] = dict(
            n=len(rr), features=feat, both_sides_closed=bounded, profile_over_linear_width=ratio,
            alt_within_1=float(np.mean([r["n_alt_within_1"] > 0 for r in rr])),
            alt_within_95=float(np.mean([r["n_alt_within_95"] > 0 for r in rr])),
            median_alt_within_95=float(np.median([r["n_alt_within_95"] for r in rr])),
            cond_scaled_truth=float(np.median([r["lin_true"]["cond_scaled"] for r in rr])),
            cond_scaled_hat=float(np.median([r["lin_hat"]["cond_scaled"] for r in rr])),
            se_pred_truth=np.median([r["lin_true"]["se"] for r in rr], axis=0),
            se_hat=np.median([r["lin_hat"]["se"] for r in rr], axis=0),
            corr_truth=np.median([np.asarray(r["lin_true"]["corr"]) for r in rr], axis=0),
            weakest_direction_truth=np.median([np.abs(r["lin_true"]["weakest_direction"]) for r in rr], axis=0),
            column_sensitivity_truth=np.median([r["lin_true"]["column_sensitivity"] for r in rr], axis=0),
            best_minimum_recovers_truth=float(rec_hat))
    return rep


def c15prof_format(rep):
    lines = [f"## C15 profiles: {rep['n_rows']} data sets, {rep['task_errors']} task errors"]
    for nz, d in rep["noises"].items():
        lines.append(f"\n### noise {nz} (n = {d['n']})")
        for k, v in d["features"].items():
            lines.append(f"- {k}: {_f(v)}")
        lines.append(f"- both sides closed: {_f(d['both_sides_closed'])}; profile/linear 95 % width (closed "
                     f"profiles, median): {json.dumps(d['profile_over_linear_width'])}")
        lines.append(f"- alternative minima within dchi2 < 1: {d['alt_within_1']:.3f} of data sets; < 3.84: "
                     f"{d['alt_within_95']:.3f} (median count {d['median_alt_within_95']})")
        lines.append(f"- scaled condition number at truth {d['cond_scaled_truth']:.3g}, at the best minimum "
                     f"{d['cond_scaled_hat']:.3g}; SE_pred(truth) {_f(d['se_pred_truth'])}; SE at the best minimum "
                     f"{_f(d['se_hat'])}")
        lines.append(f"- correlation at truth: {np.round(d['corr_truth'], 3).tolist()}; weakest direction "
                     f"|v| {_f(d['weakest_direction_truth'])}; column sensitivity {_f(d['column_sensitivity_truth'])}")
        lines.append(f"- best minimum within 3 SE_pred of the truth: {d['best_minimum_recovers_truth']:.3f}")
    return "\n".join(lines)


ANALYSES["c15profiles"], FORMATS["c15profiles"] = c15prof_report, c15prof_format


def c15design_report(out_dir):
    good, bad = _ok_rows(out_dir, "c15design")
    cells = defaultdict(list)
    for r in good:
        _, n, e, sp, nz, _rep = r["key"].split("/")
        cells[(int(n), float(e), sp, nz)].append(r)
    table = []
    for (n, e, sp, nz), rr in sorted(cells.items()):
        prof = [pr for r in rr for pr in r.get("profiles", [])]
        table.append(dict(
            n=n, equiv=e, spacing=sp, noise=nz, reps=len(rr),
            cond=float(np.median([r["cond_scaled_true"] for r in rr])),
            se_pred=np.median([r["se_pred"] for r in rr], axis=0),
            max_abs_corr=float(np.median([np.max(np.abs(np.asarray(r["corr_true"]) - np.eye(len(r["se_pred"]))))
                                          for r in rr])),
            single_recovered=float(np.mean([r["single"]["truth_recovered"] for r in rr])),
            multi5_recovered=float(np.mean([r["multi5"]["truth_recovered"] for r in rr])),
            single_acceptable=float(np.mean([r["single"]["acceptable"] for r in rr])),
            multi5_acceptable=float(np.mean([r["multi5"]["acceptable"] for r in rr])),
            alt_within_95=float(np.mean([r["n_minima_within_95"] > 1 for r in rr])),
            profiles_closed=float(np.mean([not (p_["open_low"] or p_["open_high"]) for p_ in prof])) if prof else None,
            profile_truth_coverage=float(np.mean([p_["truth_in_profile_ci"] for p_ in prof])) if prof else None))
    return dict(n_rows=len(good), task_errors=len(bad), cells=table)


def _o(x):
    return "-" if x is None else f"{x:.2f}"


def c15design_format(rep):
    lines = [f"## C15 design: {rep['n_rows']} data sets, {rep['task_errors']} task errors",
             "| n | equiv | spacing | noise | cond | SE_pred | max|corr| | recovered single/multi5 | "
             "acceptable single/multi5 | alt. minima <3.84 | profiles closed | profile coverage |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in rep["cells"]:
        lines.append(f"| {c['n']} | {c['equiv']:g} | {c['spacing']} | {c['noise']} | {c['cond']:.3g} | {_f(c['se_pred'], 2)} | "
                     f"{c['max_abs_corr']:.3f} | {c['single_recovered']:.2f}/{c['multi5_recovered']:.2f} | "
                     f"{c['single_acceptable']:.2f}/{c['multi5_acceptable']:.2f} | {c['alt_within_95']:.2f} | "
                     f"{_o(c['profiles_closed'])} | {_o(c['profile_truth_coverage'])} |")
    return "\n".join(lines)


ANALYSES["c15design"], FORMATS["c15design"] = c15design_report, c15design_format

if __name__ == "__main__":
    main(sys.argv[1:])
