"""Summaries of the analytical VarPro campaigns (tables, CSV, XLSX). See analytical_varpro.py."""
from __future__ import annotations

import collections
import math

import numpy as np

from validation import analytical_varpro as V


def rate_ci(k, n, a=0.05):
    from scipy.stats import beta
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def q(v, p):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.quantile(v, p)) if v else float("nan")


def best_known(ref_F, ref_theta, fits):
    cand = [(ref_F, ref_theta)] + [(f["F"], f["theta"]) for f in fits.values()
                                   if f.get("F") is not None and np.isfinite(f["F"])]
    return min(cand, key=lambda c: c[0])


def summarize_fits(rows, ref_lookup, group_key=lambda t: t["scenario"]):
    """{method|start: counters} with acceptable/strict/truth, evaluations and seconds."""
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if "task_error" in r:
            continue
        t = r["task"]
        refF, refth, dof, truth = ref_lookup(r)
        Fb, thb = best_known(refF, refth, r["fits"])
        for k, f in r["fits"].items():
            c = V.classify(f.get("F"), f.get("theta"), Fb, thb, dof)
            o = out[k]
            o["n"].append(1)
            o["acceptable"].append(c["acceptable_objective"])
            o["strict"].append(c["strict_parameter_agreement"])
            o["dchi2"].append(c["dchi2"])
            o["evals"].append(f.get("residual_evaluations", f.get("nfev", f.get("calls"))))
            o["seconds"].append(f.get("seconds"))
            o["group_fail"].append(group_key(t) if not c["acceptable_objective"] else None)
            o["truth_err"].append(float(np.max(np.abs(np.asarray(f["theta"]) - np.asarray(truth))))
                                  if f.get("theta") is not None and truth is not None else None)
            o["success_flag"].append(f.get("success"))
    table = []
    for k, o in sorted(out.items(), key=lambda kv: (kv[0].split("|")[-1], kv[0])):
        n = len(o["n"])
        ka = int(np.sum(o["acceptable"]))
        ks = int(np.sum(o["strict"]))
        lo, hi = rate_ci(ka, n)
        fails = collections.Counter(g for g in o["group_fail"] if g)
        false_success = sum(1 for a, s in zip(o["acceptable"], o["success_flag"]) if (not a) and s)
        table.append({"method": k.rsplit("|", 1)[0], "start": k.rsplit("|", 1)[-1], "n": n,
                      "acceptable": ka, "acceptable_rate": ka / n, "ci95_lo": lo, "ci95_hi": hi,
                      "strict": ks, "false_success": false_success,
                      "evals_p50": q(o["evals"], .5), "evals_p95": q(o["evals"], .95),
                      "seconds_p05": q(o["seconds"], .05), "seconds_p50": q(o["seconds"], .5),
                      "seconds_p95": q(o["seconds"], .95),
                      "failures_by_group": dict(fails)})
    return table


def print_table(table, cols=("method", "start", "n", "acceptable", "strict", "false_success", "evals_p50",
                             "seconds_p50", "failures_by_group")):
    for row in table:
        print("  ".join(f"{row[c]:.3g}" if isinstance(row[c], float) else str(row[c]) for c in cols))


def dev_ref_lookup():
    refs = V.dev_refs()

    def f(r):
        t = r["task"]
        ref = refs[(t["scenario"], t["noise"], t["rep"])]
        return ref["ref_F"], ref["ref_theta"], ref["identifiability_truth"]["dof"], \
            V.A.SCENARIOS[t["scenario"]]["log_beta"]
    return f


def own_ref_lookup(r):
    return r["ref_F"], r["ref_theta"], r["dof"], V.A.SCENARIOS[r["task"]["scenario"]]["log_beta"] \
        if r["task"].get("scenario") in V.A.SCENARIOS else r.get("truth")


# ---------------------------------------------------------------------------
# Full summary: summary.json + analytical_varpro_summary.xlsx (14 sheets)
# python -m validation.analytical_varpro_report
# ---------------------------------------------------------------------------
def _table_rows(table, extra=None):
    out = []
    for r in table:
        row = dict(extra or {})
        row.update({k: (v if not isinstance(v, dict) else "; ".join(f"{a}: {b}" for a, b in v.items()))
                    for k, v in r.items()})
        out.append(row)
    return out


def _start_split(rows, starts=("random", "guided")):
    """fits keyed 'method|start' -> tables per start (production / refmodel / hparams layout)."""
    return rows


def summary_refmodel():
    rows = V.load("refmodel")
    for r in rows:
        r["fits"] = {k: dict(v, residual_evaluations=v.get("calls")) for k, v in r["fits"].items()}
    return summarize_fits(rows, dev_ref_lookup())


def summary_production():
    return summarize_fits(V.load("production"), dev_ref_lookup())


def summary_hparams():
    rows = V.load("hparams")
    return summarize_fits(rows, lambda r: (r["ref_F"], r["ref_theta"], r["dof"],
                                           V.A.SCENARIOS[r["task"]["scenario"]]["log_beta"]))


def summary_strategies():
    rows = V.load("strategies")
    md = [r for r in rows if r["task"]["family"] == "md" and "task_error" not in r]
    for r in md:
        r["fits"] = {k: dict(v, residual_evaluations=v["evals"]) for k, v in r["strategies"].items()}
    md_table = summarize_fits(md, dev_ref_lookup())
    auto_paths = collections.Counter(r["strategies"]["Auto(TRF)"]["flags"].get("auto_path") for r in md)
    d1 = [r for r in rows if r["task"]["family"] == "1d" and "task_error" not in r]
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in d1:
        noisy = r["task"]["rep"] is not None
        grp = ("noisy" if noisy else "noise-free") + " box " + str(tuple(r["task"]["box"]))
        Fb = min([r["ref_F"]] + [w["F"] for w in r["strategies"].values() if w.get("F") is not None])
        for k, v in r["strategies"].items():
            if Fb > 1e-20:
                ok = (v["F"] - Fb) / (Fb / r["dof"]) < 1
            else:
                ok = abs(v["theta"][0] - r["ref_theta"][0]) < 1e-4
            a = acc[(grp, k)]
            a["ok"].append(bool(ok))
            a["evals"].append(v["evals"])
            a["seconds"].append(v["seconds"])
    one_d = [{"group": g, "method": k, "n": len(a["ok"]), "acceptable": int(sum(a["ok"])),
              "evals_p50": q(a["evals"], .5), "evals_p95": q(a["evals"], .95), "seconds_p50": q(a["seconds"], .5)}
             for (g, k), a in sorted(acc.items())]
    return {"multi_parameter": md_table, "auto_paths": dict(auto_paths), "one_parameter": one_d}


def _confirm_lookup(r):
    ref = r["ref"]
    return ref["ref_F"], ref["ref_theta"], ref["dof"], r["truth"]


def summary_confirm():
    rows = [r for r in V.load("confirm") if r["task"]["fn"] == "t_confirm"]
    errors = [r for r in rows if "task_error" in r]
    ok_rows = [r for r in rows if "task_error" not in r]
    for r in ok_rows:
        r["fits"] = {k: dict(v, residual_evaluations=v.get("evals")) for k, v in r["fits"].items()}
    overall = summarize_fits(ok_rows, _confirm_lookup)
    by_scen = []
    for sc in V.CONFIRM_SCENARIOS:
        for nz in V.CONFIRM_NOISES:
            sub = [r for r in ok_rows if r["task"]["scenario"] == sc and r["task"]["noise"] == nz]
            if sub:
                by_scen += _table_rows(summarize_fits(sub, _confirm_lookup), {"scenario": sc, "noise": nz})
    # truth recovery (registered: max |theta - truth| / SE_pred(truth) <= 3) and identifiability
    rec = collections.defaultdict(list)
    ident = []
    for r in ok_rows:
        se = np.asarray(r["ref"]["se_truth"], float)
        tr = np.asarray(r["truth"], float)
        for k, f in r["fits"].items():
            if f.get("theta") is None:
                continue
            use = np.isfinite(se) & (se > 0)          # fixed constants have no SE and are not estimated
            z = np.max(np.abs(np.asarray(f["theta"])[use] - tr[use]) / se[use]) if use.any() else np.inf
            rec[(r["task"]["scenario"], k)].append(bool(z <= 3))
    recovery = [{"scenario": sc, "method": k, "n": len(v), "truth_recovered": int(sum(v))}
                for (sc, k), v in sorted(rec.items())]
    for sc in V.CONFIRM_SCENARIOS:
        sub = [r for r in ok_rows if r["task"]["scenario"] == sc]
        if sub:
            cond = [float(r["ref"]["jac_cond_truth"]) for r in sub]
            nmin = [r["ref"]["n_distinct_ref_minima"] for r in sub]
            ident.append({"scenario": sc, "n": len(sub), "jac_cond_truth_p50": q(cond, .5),
                          "se_truth_max_p50": q([float(np.max(np.asarray(r["ref"]["se_truth"], float))) for r in sub], .5),
                          "datasets_with_several_reference_minima": int(sum(1 for m in nmin if m > 1)),
                          "guided_coincides_with_truth": int(sum(r["guided_coincides_with_truth"] for r in sub))})
    det = [r for r in V.load("confirm") if r["task"]["fn"] == "t_confirm_det" and "task_error" not in r]
    det_acc = collections.defaultdict(lambda: collections.Counter())
    for r in det:
        ref = r.get("ref") or {}
        Fb = min([ref.get("ref_F", np.inf)] + [f["F"] for f in r["fits"].values() if f.get("F") is not None])
        for k, f in r["fits"].items():
            c = det_acc[(r["task"]["scenario"], k)]
            c["n"] += 1
            if f.get("F") is not None and (Fb <= 1e-24 and f["F"] <= 1e-20 or
                                           Fb > 1e-24 and (f["F"] - Fb) / (Fb / max(ref.get("dof", 1), 1)) < 1):
                c["acceptable"] += 1
            if f.get("theta") is not None and np.max(np.abs(np.asarray(f["theta"]) - np.asarray(r["truth"]))) <= 1e-3:
                c["truth_1e-3"] += 1
    deterministic = [{"scenario": sc, "method": k, **dict(c)} for (sc, k), c in sorted(det_acc.items())]
    return {"n_datasets": len(rows), "task_errors": len(errors), "overall": overall, "by_scenario": by_scen,
            "truth_recovery": recovery, "identifiability": ident, "deterministic": deterministic}


def summary_perf():
    rows = [r for r in V.load("perf") if "task_error" not in r]
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        key = (r["n_params"], r["n_wl"])
        pc = r["per_call"]
        a = acc[key]
        for k in ("residual", "speciation", "analytic_jacobian", "fd_jacobian_central"):
            a[k].append(pc[k])
        for k, v in pc["analytic_breakdown"].items():
            a["breakdown_" + k].append(v)
        for m, f in r["fits"].items():
            a[m + "_seconds"].append(f.get("seconds"))
            a[m + "_evals"].append(f.get("residual_evaluations"))
            a[m + "_to_dchi2_0.01"].append(f.get("seconds_to_dchi2_0.01"))
            a[m + "_reached"].append(f.get("evals_to_dchi2_0.01") is not None)
    out = []
    for (p, n), a in sorted(acc.items()):
        row = {"free_constants": p, "channels": n, "n": len(a["residual"])}
        for k, v in a.items():
            if k.endswith("_reached"):
                row[k] = int(sum(v))
            else:
                row[k + "_p50"] = q(v, .5)
                if k.endswith("_seconds") or k.endswith("0.01"):
                    row[k + "_p05"] = q(v, .05)
                    row[k + "_p95"] = q(v, .95)
        out.append(row)
    return out


def summary_jacobian():
    d = __import__("json").loads((V.OUT / "jacobian_validation.json").read_text())
    pts = d["points"]
    for p in pts:
        sw = p.get("sweep") or {}
        errs = [e for e in (sw.get("rel_err") or []) if isinstance(e, (int, float))]
        p["directional_fd_best_rel"] = min(errs) if errs else None
    keys = ("vs_independent_rel", "same_C_algebra_rel", "sensitivity_vs_independent_rel",
            "historical_profile_fdC_vs_analytic_rel", "kaufman_vs_full_rel", "directional_fd_best_rel",
            "residual_vs_independent_rel")
    stats = []
    for k in keys:
        v = [p.get(k) for p in pts if isinstance(p.get(k), (int, float)) and np.isfinite(p.get(k))]
        if v:
            stats.append({"quantity": k, "n": len(v), "min": min(v), "p50": q(v, .5), "p95": q(v, .95),
                          "max": max(v)})
    return {"points": stats, "decimal_reference": d["decimal_reference"],
            "regimes": [{k: v for k, v in r.items() if k != "sweep"} for r in d["regimes"]]}


def summary_m7a():
    d = __import__("json").loads((V.OUT / "m7a_diagnosis.json").read_text())
    s = d["summary"]
    out = collections.defaultdict(list)
    for r in s:
        out[r["start"]].append(r)
    res = []
    for st, rs in out.items():
        res.append({"start": st, "n": len(rs), "lm_fails_dchi2_gt_1": sum(r["lm_dchi2"] > 1 for r in rs),
                    "lm_at_lower_bound_theta4": sum(bool(r["lm_at_bound"][3]) for r in rs),
                    "lm_reason": dict(collections.Counter(r["lm_reason"] for r in rs)),
                    "lm_with_running_max_scaling_fails": sum(r.get("lm_fixed_dchi2", 0) >= 1 for r in rs),
                    "trf_fails": sum(r["trf_dchi2"] > 1 for r in rs),
                    "stop_cond_p50": q([r["lm_stop_cond"] for r in rs], .5),
                    "stop_scaled_grad_p50": q([r["lm_stop_scaled_grad"] for r in rs], .5),
                    "clipped_steps_p50": q([r["lm_clipped_steps"] for r in rs], .5)})
    return res


def _df(rows):
    import pandas as pd
    if isinstance(rows, dict):
        rows = [{"key": k, "value": v if not isinstance(v, (list, dict)) else str(v)} for k, v in rows.items()]
    return pd.DataFrame([{k: (v if not isinstance(v, (list, dict)) else str(v)) for k, v in r.items()}
                         for r in rows])


def main():
    import json
    import pandas as pd
    S = {"provenance": V.provenance(), "protocol": V.CONFIRM_PROTOCOL}
    for name, fn in (("refmodel", summary_refmodel), ("production", summary_production),
                     ("hparams", summary_hparams), ("strategies", summary_strategies),
                     ("confirm", summary_confirm), ("perf", summary_perf), ("jacobian", summary_jacobian),
                     ("m7a", summary_m7a)):
        try:
            S[name] = fn()
        except FileNotFoundError as exc:
            S[name] = {"missing": str(exc)}
    V.write_json("summary.json", S)
    sel = lambda tab, pred: [r for r in tab if pred(r)]  # noqa: E731
    conf = S["confirm"] if isinstance(S.get("confirm"), dict) and "overall" in S["confirm"] else {}
    sheets = {
        "Experimental configuration": _df({**{k: v for k, v in S["provenance"].items()},
                                          **{"protocol." + k: v for k, v in S["protocol"].items()},
                                          "development data": "480 = 8 scenarios x 2 noise levels x 30 reps "
                                          "(previous audit, seed base 7212614)",
                                          "hyperparameter split": "160 of the 480 (seed word 10)",
                                          "confirmatory data": "20 scenarios x 2 noise x 100 reps, new seed base",
                                          "regression data": "golden and unit test fixtures (unchanged)"}),
        "Jacobian validation": _df(S["jacobian"]["points"] + [dict(r, quantity="decimal reference")
                                                              for r in S["jacobian"]["decimal_reference"]]
                                   + [dict(r, quantity="regime") for r in S["jacobian"]["regimes"]]),
        "Historical LM": _df(_table_rows(sel(S["refmodel"], lambda r: r["method"] == "LM-hist"), {"engine": "RefModel"})
                             + _table_rows(sel(S["production"], lambda r: r["method"] == "LM-hist-analytic"),
                                           {"engine": "production"})
                             + [dict(r, engine="M7a diagnosis") for r in S["m7a"]]),
        "Improved LM": _df(_table_rows(sel(S["refmodel"], lambda r: r["method"].startswith("LMi")),
                                       {"engine": "RefModel"})
                           + _table_rows(sel(S["production"], lambda r: r["method"] == "LMi-analytic"),
                                         {"engine": "production"})),
        "TRF": _df(_table_rows(S["hparams"], {"phase": "hyperparameters (tune split)"})
                   + _table_rows(sel(S["production"], lambda r: r["method"].startswith("TRF")),
                                 {"phase": "production engine"})
                   + _table_rows(sel(conf.get("overall", []), lambda r: "TRF" in r["method"]),
                                 {"phase": "confirmatory"})),
        "Powell": _df(_table_rows(sel(S["production"], lambda r: r["method"] in ("powell", "nelder-mead")),
                                  {"phase": "production engine"})
                      + _table_rows(sel(conf.get("overall", []), lambda r: r["method"].startswith("Powell")),
                                    {"phase": "confirmatory"})
                      + [dict(r, phase="one free constant") for r in S["strategies"]["one_parameter"]
                         if r["method"].startswith("Powell")]),
        "Initialization": _df(_table_rows(S["production"], {"phase": "production engine"})
                              + _table_rows(conf.get("overall", []), {"phase": "confirmatory"})),
        "Multi-start": _df(_table_rows(S["strategies"]["multi_parameter"], {"family": "multi-parameter (dev)"})
                           + [dict(r, family="one free constant") for r in S["strategies"]["one_parameter"]]),
        "Performance": _df(S["perf"] if isinstance(S["perf"], list) else [S["perf"]]),
        "Parameter recovery": _df(conf.get("truth_recovery", [])),
        "Identifiability": _df(conf.get("identifiability", [])),
        "Failure analysis": _df(conf.get("by_scenario", []) + [dict(r, phase="deterministic, 20 starts")
                                                               for r in conf.get("deterministic", [])]),
        "Auto strategy": _df(_table_rows(sel(conf.get("overall", []), lambda r: r["method"].startswith("Auto")),
                                         {"phase": "confirmatory"})
                             + [{"phase": "development", "auto_path": k, "n": v}
                                for k, v in S["strategies"]["auto_paths"].items()]),
        "Final recommendations": _df(RECOMMENDATIONS),
    }
    path = V.OUT / "analytical_varpro_summary.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name[:31], index=False)
    print(f"wrote {V.OUT / 'summary.json'} and {path}")
    return S


RECOMMENDATIONS = [
    {"topic": "Outer optimizer", "recommendation": "TRF (SciPy least_squares, bounded) with the analytic VarPro "
     "Jacobian as the recommended local optimizer; Powell remains the default until the author decides."},
    {"topic": "Historical explicit LM", "recommendation": "Not reinstated: no measurable advantage over TRF; its "
     "failure mode (M7a) is current-column-norm damping with bound clipping. Kept in validation/ only."},
    {"topic": "Jacobian", "recommendation": "Analytic Golub-Pereyra (full form); Kaufman only as an experiment."},
    {"topic": "Search", "recommendation": "Guided + user start local refinement; profile search for one free "
     "constant; multi-start/global on demand; Auto stays experimental and is never the default."},
    {"topic": "Bootstrap", "recommendation": "Full refit with the main fit's optimizer, no substitute optimizer."},
]


if __name__ == "__main__":
    main()
