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
