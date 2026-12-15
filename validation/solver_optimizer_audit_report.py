"""Tables, classification, figures and the XLSX summary of the solver/optimizer audit.

    python -m validation.solver_optimizer_audit_report

Reads validation/results/solver_optimizer_audit/{*.json, raw/*.jsonl[.gz]} and writes
summary.json, summary.xlsx, CSV tables and figures/*.png in the same folder.
Classification rules (stated once, used everywhere):

* 1:1 noise-free: recovered if |log beta - 4| <= 1e-4; false local minimum if
  within 0.01 of 2.1254; returned start if the result equals x0 bit for bit.
* noisy / multi-parameter: compared with the best known solution of the same
  data set (independent VarPro multi-start and every production result,
  re-evaluated with the independent objective F = SSR). With s2 = F_best / dof,
  dchi2 = (F - F_best) / s2:
      same      max|theta - theta_best| <= 0.01 and dchi2 < 0.01
      close     dchi2 < 1 (statistically indistinguishable, imprecise stop)
      worse     dchi2 >= 1 (local minimum, premature stop or boundary)
  Noise-free multi-parameter data: same if max|theta - truth| <= 1e-3.
* false success: the optimizer reported success (and HM Fit would show
  'valid' or 'valid_with_warnings' without an error) for a 'worse' result.
"""
from __future__ import annotations

import collections
import json
import math
from pathlib import Path

import numpy as np

from validation import solver_optimizer_audit as A

OUT = A.OUT
FIG = OUT / "figures"
LOCAL_MIN_1D = 2.12537924


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def rate(k, n):
    return {"k": int(k), "n": int(n), "rate": (k / n) if n else float("nan"), "ci95": clopper(k, n)}


def clopper(k, n, a=0.05):
    from scipy.stats import beta
    if n == 0:
        return [float("nan"), float("nan")]
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return [lo, hi]


def smax(v):
    v = [_f(x) for x in v]
    if not v:
        return None
    return float("inf") if any(math.isinf(x) or math.isnan(x) for x in v) else max(v)


def q(v, p):
    v = [x for x in v if x is not None and math.isfinite(x)]
    return float(np.quantile(v, p)) if v else float("nan")


# ---------------------------------------------------------------------------
# Phase 3
# ---------------------------------------------------------------------------
def summarize_speciation():
    rows = A.load("speciation")
    by = collections.defaultdict(lambda: collections.Counter())
    err = collections.defaultdict(list)
    iters = collections.defaultdict(list)
    lin = collections.defaultdict(list)
    sec = collections.defaultdict(list)
    sec_first = collections.defaultdict(list)
    cache_hit = []
    peak = collections.defaultdict(list)
    bitwise = collections.defaultdict(list)
    maxdiff = []
    fam = collections.defaultdict(lambda: collections.Counter())
    eq = collections.defaultdict(list)
    bal = collections.defaultdict(list)
    for r in rows:
        if "task_error" in r:
            by["TASK_ERROR"]["x"] += 1
            continue
        for x in r["results"]:
            s = x["solver"]
            if "status" in x:
                by[s][x["status"]] += 1
                fam[(s, r["family"], r["regime"])][x["status"]] += 1
                if x["status"] in ("ok", "wrong"):
                    err[s].append(_f(x["max_species_rel_error"]))
                    eq[s].append(_f(x.get("max_equilibrium_log_error", 0.0)))
                    bal[s].append(_f(x.get("max_rel_balance_error", 0.0)))
                if x.get("points"):
                    iters[s].append(x["iterations"] / x["points"])
                    lin[s].append(x["linear_solves"] / x["points"])
                if "seconds_median" in x:
                    sec[s].append(x["seconds_median"])
                if "seconds_first" in x:
                    sec_first[s].append(x["seconds_first"])
                if "seconds_cache_hit" in x:
                    cache_hit.append(x["seconds_cache_hit"])
                if "peak_bytes" in x:
                    peak[s].append(x["peak_bytes"])
            elif s in ("NR_vs_LM", "NR_fast_vs_reference_path"):
                bitwise[s].append(x["bitwise_equal_fraction"])
                if s == "NR_vs_LM":
                    maxdiff.append(x["max_rel_diff"])
    solvers = {}
    for s in by:
        if s == "TASK_ERROR":
            continue
        solvers[s] = {"status": dict(by[s]), "max_species_rel_error": smax(err[s]),
                      "max_equilibrium_log_error": smax(eq[s]),
                      "max_rel_balance_error": smax(bal[s]),
                      "iterations_per_point_median": q(iters[s], .5), "iterations_per_point_p95": q(iters[s], .95),
                      "linear_solves_per_point_median": q(lin[s], .5), "linear_solves_per_point_p95": q(lin[s], .95),
                      "seconds_per_problem_p5_p50_p95": [q(sec[s], .05), q(sec[s], .5), q(sec[s], .95)],
                      "seconds_first_call_median": q(sec_first[s], .5),
                      "peak_bytes_median": q(peak[s], .5)}
    nr_it = []
    lm_it = []
    for r in rows:
        if "task_error" in r:
            continue
        d = {(x["unit"], x["solver"]): x for x in r["results"]}
        for u in (0, 3, 6):
            a, b = d.get((u, "NR")), d.get((u, "LM"))
            if a and b and a.get("points") and b.get("points"):
                nr_it.append(a["iterations"])
                lm_it.append(b["iterations"])
    nr_it, lm_it = np.array(nr_it), np.array(lm_it)
    paired = {"lm_more_iterations_fraction": float(np.mean(lm_it > nr_it)), "equal_iterations_fraction": float(np.mean(lm_it == nr_it)),
              "lm_fewer_iterations_fraction": float(np.mean(lm_it < nr_it)),
              "lm_over_nr_time_median": q([b / a for a, b in zip(
                  [x["seconds_median"] for r in rows if "results" in r for x in r["results"] if x["solver"] == "NR" and "seconds_median" in x],
                  [x["seconds_median"] for r in rows if "results" in r for x in r["results"] if x["solver"] == "LM" and "seconds_median" in x])], .5)}
    per_family = {f"{k[0]}|{k[1]}|{k[2]}": dict(v) for k, v in sorted(fam.items()) if k[0] in ("NR", "LM", "ALT-hybrd")}
    return {"n_problems": len(rows), "n_problem_units": 3 * len(rows), "solvers": solvers, "nr_vs_lm_bitwise_fraction_median": q(bitwise["NR_vs_LM"], .5),
            "nr_vs_lm_bitwise_fraction_min": min(bitwise["NR_vs_LM"]) if bitwise["NR_vs_LM"] else None,
            "nr_vs_lm_max_rel_diff": max(maxdiff) if maxdiff else None,
            "nr_fast_vs_reference_bitwise_min": min(bitwise["NR_fast_vs_reference_path"]) if bitwise["NR_fast_vs_reference_path"] else None,
            "cache_hit_seconds_median": q(cache_hit, .5), "paired_iterations": paired,
            "start_sensitivity_max_rel": max(_f(r.get("start_sensitivity_max_rel")) for r in rows if "task_error" not in r),
            "start_sensitivity_n": sum(int(r.get("start_sensitivity_n", 0)) for r in rows if "task_error" not in r),
            "per_family_regime": per_family}


# ---------------------------------------------------------------------------
# Phase 5
# ---------------------------------------------------------------------------
def classify_1d(r, ref_glob, ref_loc, box, noisy):
    if not r.get("hm_ok"):
        return "error"
    th = r["theta"][0]
    x0 = r["x0"]
    tol = 0.01 if noisy else 1e-4
    if abs(th - ref_glob) <= tol:
        return "global"
    if th == x0:
        return "returned_start"
    lo, hi = (-np.inf, np.inf) if box[0] is None else box
    if min(abs(th - lo), abs(th - hi)) <= 1e-4:
        return "boundary"
    if ref_loc is not None and abs(th - ref_loc) <= (0.05 if noisy else 0.01):
        return "local_minimum"
    return "premature_or_other"


def summarize_p5():
    rows = A.load("powell1d")
    refs = {r["task"]["rep"]: r for r in rows if r["task"]["fn"] == "t_p5_ref"}
    out = collections.defaultdict(lambda: collections.Counter())
    extra = collections.defaultdict(lambda: collections.defaultdict(list))
    table = []
    for r in rows:
        t = r["task"]
        if t["fn"] != "t_p5":
            continue
        noisy = t["rep"] is not None
        rf = refs[t["rep"]]
        glob = rf["-1,9"]["log_beta"]
        locs = [m[0] for m in rf["local_minima"] if abs(m[0] - glob) > 0.1]
        loc = locs[0] if locs else None
        box = tuple(t["box"]) if t["box"][0] is not None else (None, None)
        cls = classify_1d(r, glob, loc, box, noisy)
        key = ("noisy" if noisy else "noise-free", t["alg"], t["opt"], str(list(box)))
        c = out[key]
        c["n"] += 1
        c[cls] += 1
        if r.get("hm_ok"):
            raw_fun, fx0 = _f(r.get("raw_fun")), _f(r.get("f_x0"))
            raw_worse = bool(math.isfinite(raw_fun) and raw_fun > fx0 * (1 + 1e-12))
            c["raw_worse_than_start"] += raw_worse
            c["hm_replaced_raw"] += bool(r.get("raw_theta") is not None and r["raw_theta"] != r["theta"])
            c["optimizer_success"] += bool(r.get("optimizer_success"))
            c["status_valid"] += r.get("scientific_status") == "valid"
            c["false_success"] += (cls != "global") and bool(r.get("optimizer_success")) and r.get("scientific_status") in ("valid", "valid_with_warnings")
            c["false_valid"] += (cls != "global") and r.get("scientific_status") == "valid"
            c["bounds_ignored_warning"] += any("cannot handle bounds" in w for w in (r.get("python_warnings") or []))
            if box[0] is not None:
                c["outside_box"] += not (box[0] - 1e-12 <= r["theta"][0] <= box[1] + 1e-12)
            extra[key]["evals"].append(r.get("objective_calls"))
            extra[key]["seconds"].append(r.get("seconds_total"))
            extra[key]["abs_err_vs_ref"].append(abs(r["theta"][0] - glob))
            extra[key]["rms_gap"].append((r["rms"] - rf["-1,9"]["rms"]) / rf["-1,9"]["rms"] if noisy else r["rms"])
        else:
            c["errors_text:" + str(r.get("hm_error"))[:60]] += 1
        if not noisy:
            table.append({"alg": t["alg"], "optimizer": t["opt"], "box": str(list(box)), "start": t["s"], "x0": r.get("x0"),
                          "theta": (r.get("theta") or [None])[0], "err": ((r.get("theta") or [np.nan])[0] - 4.0) if r.get("hm_ok") else None,
                          "rms": r.get("rms"), "f_x0": r.get("f_x0"), "raw_theta": (r.get("raw_theta") or [None])[0],
                          "raw_fun": r.get("raw_fun"), "best_evaluated_rms": r.get("best_evaluated_rms"),
                          "evals": r.get("objective_calls"), "seconds": r.get("seconds_total"),
                          "optimizer_message": r.get("optimizer_message") or r.get("raw_message"),
                          "optimizer_success": r.get("optimizer_success"), "hm_status": r.get("scientific_status"),
                          "class": cls, "better_known": cls != "global", "error": r.get("hm_error")})
    summ = {}
    for k, c in out.items():
        e = extra[k]
        summ["|".join(k)] = dict(c, evals_median=q(e["evals"], .5), seconds_p50=q(e["seconds"], .5),
                                 seconds_p95=q(e["seconds"], .95),
                                 recovered=rate(c["global"], c["n"]))
    ref_summary = {"noise_free_local_minima": refs[None]["local_minima"],
                   "noisy_global_minus_truth_sd": float(np.std([refs[i]["-1,9"]["log_beta"] - 4 for i in refs if i is not None], ddof=1)),
                   "noisy_ref_boxes_agree": int(sum(abs(refs[i]["-1,9"]["log_beta"] - refs[i]["0,6"]["log_beta"]) < 1e-8
                                                    for i in refs if i is not None)),
                   "noisy_with_interior_local_min": int(sum(len(refs[i]["local_minima"]) > 1 for i in refs if i is not None))}
    return {"by_case": summ, "reference": ref_summary}, table


# ---------------------------------------------------------------------------
# Phase 6
# ---------------------------------------------------------------------------
def dataset_best(ref_row, fits):
    cand = []
    if ref_row and ref_row.get("ref_theta") is not None:
        cand.append((ref_row["ref_F"], ref_row["ref_theta"]))
    for r in fits:
        F = _f(r.get("ref_F_at_theta"))
        if math.isfinite(F) and r.get("ok"):
            cand.append((F, r["theta"]))
    return min(cand, key=lambda c: c[0]) if cand else (float("nan"), None)


def classify_md(r, F_best, th_best, ref_row, truth, sigma):
    if not r.get("ok") or r.get("task_error"):
        return "error", float("nan")
    F = _f(r.get("ref_F_at_theta"))
    th = np.asarray(r["theta"], float)
    if sigma == 0:
        if np.max(np.abs(th - truth)) <= 1e-3:
            return "same", 0.0
        return ("close" if F <= 1e-14 * ref_row["n_obs"] else "worse"), float("nan")
    s2 = F_best / max(ref_row["dof"], 1)
    dchi = (F - F_best) / s2 if s2 > 0 else float("inf")
    if np.max(np.abs(th - np.asarray(th_best))) <= 0.01 and dchi < 0.01:
        return "same", dchi
    if dchi < 1.0:
        return "close", dchi
    return "worse", dchi


def summarize_models(phase):
    rows = A.load(phase)
    refs = {}
    fits = collections.defaultdict(list)
    for r in rows:
        t = r["task"]
        key = (t["scenario"], t["noise"], t["rep"])
        if t["fn"] == "t_model_ref":
            if "task_error" not in r:
                r["dof"] = r["identifiability_truth"]["dof"]
                refs[key] = r
        else:
            fits[key].append(r)
    out = collections.defaultdict(lambda: collections.Counter())
    ext = collections.defaultdict(lambda: collections.defaultdict(list))
    detail = []
    for key, fl in fits.items():
        ref = refs.get(key)
        if ref is None:
            continue
        F_best, th_best = dataset_best(ref, fl)
        sc, noise, rep = key
        truth = np.asarray(A.SCENARIOS[sc]["log_beta"], float)
        sigma = A.NOISE[noise]
        for r in fl:
            t = r["task"]
            cls, dchi = classify_md(r, F_best, th_best, ref, truth, sigma)
            k = (sc, noise, t["opt"])
            c = out[k]
            c["n"] += 1
            c[cls] += 1
            succ = bool(r.get("success"))
            c["false_success"] += (cls == "worse") and succ
            c["optimizer_success"] += succ
            c["at_bound"] += any(r.get("at_bound") or [])
            c["hm_replaced_raw"] += bool(r.get("hm_replaced_raw"))
            c["returned_start"] += bool(r.get("ok") and r.get("theta") == r.get("x0"))
            ext[k]["evals"].append(r.get("objective_calls"))
            ext[k]["seconds"].append(r.get("seconds"))
            if r.get("ok") and th_best is not None:
                ext[k]["err_vs_best"].append(float(np.max(np.abs(np.asarray(r["theta"]) - th_best))))
            detail.append({"scenario": sc, "noise": noise, "rep": rep, "optimizer": t["opt"], "start": t.get("start"),
                           "x0": r.get("x0"), "theta": r.get("theta"), "rms": r.get("rms"), "f_x0": r.get("f_x0"),
                           "best_known_theta": th_best, "F": r.get("ref_F_at_theta"), "F_best": F_best, "dchi2": dchi,
                           "class": cls, "success": succ, "message": (r.get("message") or "")[:80],
                           "evals": r.get("objective_calls"), "seconds": r.get("seconds"), "error": r.get("error") or r.get("task_error")})
    summ = {}
    for k, c in out.items():
        e = ext[k]
        summ["|".join(k)] = dict(c, same_rate=rate(c["same"], c["n"]), same_or_close=rate(c["same"] + c["close"], c["n"]),
                                 evals_median=q(e["evals"], .5), seconds_p5=q(e["seconds"], .05),
                                 seconds_p50=q(e["seconds"], .5), seconds_p95=q(e["seconds"], .95),
                                 err_vs_best_median=q(e["err_vs_best"], .5))
    ident = {f"{k[0]}|{k[1]}": {"jac_cond": v["identifiability_truth"]["jac_cond"],
                                 "predicted_se_at_truth": v["identifiability_truth"]["predicted_se"],
                                 "ref_theta": v["ref_theta"], "n_distinct_ref_solutions": _n_distinct(v["ref_solutions"], v["ref_F"])}
             for k, v in refs.items() if k[2] == 0}
    return {"by_case": summ, "identifiability": ident}, detail


def _n_distinct(sols, F_best):
    pts = [np.asarray(s[0]) for s in sols if s[1] <= F_best * 1.001 + 1e-30]
    groups = []
    for p in pts:
        if not any(np.max(np.abs(p - g)) < 0.01 for g in groups):
            groups.append(p)
    return len(groups)


# ---------------------------------------------------------------------------
# Phase 7
# ---------------------------------------------------------------------------
def summarize_strategies():
    rows = A.load("strategies")
    refs = {}
    p5 = {r["task"]["rep"]: r for r in A.load("powell1d") if r["task"]["fn"] == "t_p5_ref"}
    for r in rows:
        if r["task"]["fn"] == "t_model_ref" and "task_error" not in r:
            t = r["task"]
            r["dof"] = r["identifiability_truth"]["dof"]
            refs[(t["scenario"], t["noise"], t["rep"])] = r
    out = collections.defaultdict(lambda: collections.Counter())
    ext = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        t = r["task"]
        if t["fn"] != "t_strategies" or "task_error" in r:
            continue
        if t["family"] == "1d":
            if t["lb"] == 4.0:
                group = f"1d-lb4-{'noisy' if t['rep'] is not None else 'noise-free'}|{t['box']}"
                glob = 4.0 if t["rep"] is None else p5[t["rep"]]["-1,9"]["log_beta"]
            else:
                group = f"1d-lb3-noisy|{t['box']}"
                glob = None
            tol = 1e-4 if t["rep"] is None else 0.01
            best_rms = min(v["rms"] for v in r["strategies"].values() if "rms" in v)
            for name, v in r["strategies"].items():
                if "theta" not in v or v["theta"] is None:
                    ok = False
                elif glob is not None:
                    ok = abs(v["theta"][0] - glob) <= tol
                else:
                    ok = v["rms"] <= best_rms * (1 + 1e-6)
                k = (group, name)
                out[k]["n"] += 1
                out[k]["success"] += ok
                ext[k]["evals"].append(v.get("evals"))
                ext[k]["seconds"].append(v.get("seconds"))
        else:
            ref = refs.get((t["scenario"], t["noise"], t["rep"]))
            if ref is None:
                continue
            Fs = [ref["ref_F"]]
            ref_model = None
            data = None
            vals = {}
            for name, v in r["strategies"].items():
                if v.get("theta") is None:
                    continue
                vals[name] = v
            # independent objective of each strategy's answer
            data = A.model_dataset(t["scenario"], t["noise"], t["rep"])
            ref_model = A.RefModel(data)
            Fmap = {name: ref_model.F(v["theta"]) for name, v in vals.items()}
            F_best = min([ref["ref_F"]] + list(Fmap.values()))
            th_best = ref["ref_theta"] if ref["ref_F"] <= F_best * (1 + 1e-9) else vals[min(Fmap, key=Fmap.get)]["theta"]
            s2 = F_best / max(ref["dof"], 1)
            group = f"md-{t['noise']}|{t['scenario']}"
            for name, v in r["strategies"].items():
                k = (group, name)
                out[k]["n"] += 1
                if name in Fmap:
                    dchi = (Fmap[name] - F_best) / s2
                    out[k]["success"] += dchi < 1.0
                    out[k]["same"] += dchi < 0.01 and np.max(np.abs(np.asarray(v["theta"]) - th_best)) <= 0.01
                    ext[k]["evals"].append(v.get("evals"))
                    ext[k]["seconds"].append(v.get("seconds"))
                    if name == "AUTO":
                        fl = (v.get("info") or {}).get("flags", {})
                        out[k]["auto_alternatives_reported"] += bool(fl.get("alternative_solutions"))
                        out[k]["auto_improved_over_single"] += bool(fl.get("improved_over_single_start"))
    summ = {}
    for k, c in out.items():
        e = ext[k]
        summ["|".join(k)] = dict(c, success_rate=rate(c["success"], c["n"]), evals_median=q(e["evals"], .5),
                                 evals_p95=q(e["evals"], .95), seconds_median=q(e["seconds"], .5),
                                 seconds_p95=q(e["seconds"], .95))
    return summ


# ---------------------------------------------------------------------------
# Phase 11
# ---------------------------------------------------------------------------
def summarize_modules():
    rows = A.load("modules")
    nmr = collections.defaultdict(lambda: collections.Counter())
    ab = collections.defaultdict(list)
    kin = collections.defaultdict(list)
    for r in rows:
        t = r["task"]
        if "task_error" in r:
            continue
        if t["fn"] == "t_nmr":
            k = ("noise-free" if t["sigma"] == 0 else "noisy", t["opt"], str(t["box"]))
            nmr[k]["n"] += 1
            if not r.get("ok"):
                nmr[k]["error"] += 1
                continue
            tol = 1e-4 if t["sigma"] == 0 else 0.05
            good = abs(r["theta"][0] - 4.0) <= tol
            nmr[k]["recovered"] += good
            nmr[k]["false_valid"] += (not good) and r.get("scientific_status") == "valid"
            nmr[k]["near_local_2.13"] += abs(r["theta"][0] - LOCAL_MIN_1D) < 0.2
            lo = r.get("local_optimality") or {}
            nmr[k]["local_check_improvement_found"] += lo.get("status") == "improvement_found"
            nmr[k]["returned_start"] += r["theta"][0] == r["x0"]
        elif t["fn"] == "t_acid_base":
            ab[(t["scen"], t["rep"])].append(r)
        elif t["fn"] == "t_kinetics":
            kin[t["rep"]].append(r)
    ab_s = collections.defaultdict(lambda: collections.Counter())
    for (sc, rep), lst in ab.items():
        ok = [r for r in lst if r.get("ok") and r.get("ssq") is not None]
        if not ok:
            continue
        best = min(r["ssq"] for r in ok)
        for r in lst:
            ab_s[sc]["n"] += 1
            if not r.get("ok") or r.get("ssq") is None:
                ab_s[sc]["error"] += 1
                continue
            ab_s[sc]["at_best"] += r["ssq"] <= best * (1 + 1e-6)
            ab_s[sc]["worse_but_success"] += (r["ssq"] > best * (1 + 1e-3)) and bool(r.get("success"))
    kin_s = collections.Counter()
    swap_ssq = []
    for rep, lst in kin.items():
        ok = [r for r in lst if r.get("ok")]
        best = min(r["ssq"] for r in ok)
        for r in ok:
            kin_s["n"] += 1
            th = r["theta"]
            same_basin = abs(th[0] - 1.2) < 0.2 and abs(th[1] - 0.4) < 0.1
            swapped = abs(th[0] - 0.4) < 0.1 and abs(th[1] - 1.2) < 0.2
            kin_s["true_labelling"] += same_basin
            kin_s["swapped_labelling"] += swapped
            kin_s["other"] += not (same_basin or swapped)
            kin_s["at_best_ssq"] += r["ssq"] <= best * (1 + 1e-6)
            if swapped:
                swap_ssq.append(r["ssq"] / best - 1.0)
    return {"nmr": {"|".join(k): dict(v) for k, v in nmr.items()}, "acid_base": {k: dict(v) for k, v in ab_s.items()},
            "kinetics": dict(kin_s), "kinetics_swapped_rel_ssq_excess_max": max(swap_ssq) if swap_ssq else None}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def figures(p5, models, strat, spec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    boxes = ["[-1.0, 9.0]", "[0.0, 6.0]", "[0.0, 9.0]", "[-1.0, 7.0]", "[2.0, 6.0]", "[None, None]"]
    # 1. noise-free heat map
    M = np.full((len(A.OPTIMIZERS), len(boxes)), np.nan)
    for i, o in enumerate(A.OPTIMIZERS):
        for j, b in enumerate(boxes):
            c = p5["by_case"].get(f"noise-free|Newton-Raphson|{o}|{b}")
            if c and c.get("error", 0) < c["n"]:
                M[i, j] = c.get("global", 0) / c["n"]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(boxes)), ["[-1,9]", "[0,6]", "[0,9]", "[-1,7]", "[2,6]", "none"])
    ax.set_yticks(range(len(A.OPTIMIZERS)), A.OPTIMIZERS)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, "n/a" if np.isnan(M[i, j]) else f"{M[i, j] * 8:.0f}/8", ha="center", va="center",
                    color="white" if (np.isnan(M[i, j]) or M[i, j] < .6) else "black", fontsize=8)
    ax.set_title("1:1, log beta 4, noise-free: global minimum recovered (8 starts)")
    fig.colorbar(im, ax=ax, fraction=.04)
    fig.tight_layout()
    fig.savefig(FIG / "p5_noise_free_recovery.png", dpi=110)
    plt.close(fig)
    # 2. noisy bars
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = .38
    for j, b in enumerate(["[-1.0, 9.0]", "[0.0, 6.0]"]):
        v = [p5["by_case"].get(f"noisy|Newton-Raphson|{o}|{b}", {}).get("global", 0) / 300 for o in A.OPTIMIZERS]
        ax.bar(np.arange(len(A.OPTIMIZERS)) + (j - .5) * w, v, w, label=f"box {b}")
    ax.set_xticks(range(len(A.OPTIMIZERS)), A.OPTIMIZERS, rotation=40, ha="right")
    ax.set_ylabel("fraction within 0.01 of reference")
    ax.set_title("1:1, log beta 4, sigma 2e-4, 300 realizations (same data for every optimizer)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "p5_noisy_recovery.png", dpi=110)
    plt.close(fig)
    # 3. profile + trajectories
    sf = json.loads((OUT / "surfaces.json").read_text()) if (OUT / "surfaces.json").exists() else None
    if sf:
        fig, axs = plt.subplots(2, 1, figsize=(9, 7.5), gridspec_kw={"height_ratios": [1, 1.3]})
        x = np.array(sf["profile_1d"]["x"])
        y = np.array(sf["profile_1d"]["rms"])
        axs[0].semilogy(x, np.maximum(y, 1e-16))
        axs[0].set_xlabel("log beta")
        axs[0].set_ylabel("RMS (production objective)")
        axs[0].set_title("Noise-free profile: false local minimum at 2.125, global at 4")
        for i, (name, tr) in enumerate(sf["trajectories_1d"].items()):
            c = np.array(tr["calls"])
            axs[1].plot(c[:, 0], np.full(len(c), i) + np.linspace(-.3, .3, len(c)), ".", ms=2)
            axs[1].plot([tr["theta"][0]], [i], "k*", ms=9)
            axs[1].plot([tr["x0"]], [i], "rx", ms=7)
        axs[1].set_yticks(range(len(sf["trajectories_1d"])), list(sf["trajectories_1d"]))
        axs[1].set_xlabel("log beta evaluated (dots, in call order bottom-to-top); x = start, * = HM Fit result")
        axs[1].axvline(4.0, color="g", lw=.8)
        axs[1].axvline(LOCAL_MIN_1D, color="r", lw=.8)
        fig.tight_layout()
        fig.savefig(FIG / "p9_profile_trajectories_1d.png", dpi=110)
        plt.close(fig)
        # 4. 2-D surfaces
        s2d = sf["surfaces_2d"]
        fig, axs = plt.subplots(1, len(s2d), figsize=(4.2 * len(s2d), 4.2))
        for ax, (sc, d) in zip(np.atleast_1d(axs), s2d.items()):
            Z = np.log10(np.maximum(np.array(d["rms"]), 1e-12))
            ax.contourf(d["x"], d["y"], Z, levels=30, cmap="viridis")
            for name, tr in d["trajectories"].items():
                c = np.array(tr["calls"])
                if c.ndim == 2 and c.shape[1] == 2:
                    ax.plot(c[:, 0], c[:, 1], "-", lw=.5, alpha=.6)
                    ax.plot(tr["theta"][0], tr["theta"][1], "w.", ms=5)
            ax.plot(*d["ref_theta"], "r*", ms=10)
            ax.set_xlim(d["x"][0], d["x"][-1])
            ax.set_ylim(d["y"][0], d["y"][-1])
            ax.set_title(f"{sc} (log10 RMS)", fontsize=9)
            ax.set_xlabel("log beta1")
            ax.set_ylabel("log beta2")
        fig.tight_layout()
        fig.savefig(FIG / "p9_surfaces_2d.png", dpi=110)
        plt.close(fig)
        # 5. slices vs profiles
        pn = sf["profiles_nd"]
        fig, axs = plt.subplots(len(pn), 4, figsize=(13, 3.2 * len(pn)), squeeze=False)
        for i, (sc, d) in enumerate(pn.items()):
            for j, (pi, pr) in enumerate(d["params"].items()):
                ax = axs[i, j]
                ax.semilogy(pr["t"], np.array(pr["slice_F"]) - d["F_ref"] + 1e-12, label="slice (others fixed)")
                ax.semilogy(pr["t"], np.array(pr["profile_F"]) - d["F_ref"] + 1e-12, label="profile (others re-optimized)")
                ax.set_title(f"{sc}: parameter {int(pi) + 1}", fontsize=9)
                ax.set_xlabel("log beta")
                if j == 0:
                    ax.set_ylabel("F - F_min")
            for j in range(len(d["params"]), 4):
                axs[i, j].axis("off")
        axs[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "p9_slices_vs_profiles.png", dpi=110)
        plt.close(fig)
    # 6. models heat map (low noise, same-or-close rate)
    if models:
        scen = [s for s in A.SCEN_LIST]
        for noise in ("none", "low", "moderate"):
            M = np.full((len(A.OPTIMIZERS), len(scen)), np.nan)
            for i, o in enumerate(A.OPTIMIZERS):
                for j, s in enumerate(scen):
                    c = models["by_case"].get(f"{s}|{noise}|{o}")
                    if c:
                        M[i, j] = (c.get("same", 0) + c.get("close", 0)) / c["n"]
            fig, ax = plt.subplots(figsize=(12, 5.5))
            im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="auto")
            ax.set_xticks(range(len(scen)), scen, rotation=50, ha="right", fontsize=8)
            ax.set_yticks(range(len(A.OPTIMIZERS)), A.OPTIMIZERS)
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if not np.isnan(M[i, j]):
                        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6,
                                color="white" if M[i, j] < .6 else "black")
            ax.set_title(f"Pilot, noise '{noise}': fraction of starts at the best known minimum (same or dchi2<1)")
            fig.colorbar(im, ax=ax, fraction=.03)
            fig.tight_layout()
            fig.savefig(FIG / f"p6_models_pilot_{noise}.png", dpi=110)
            plt.close(fig)
    # 7. strategies Pareto
    if strat:
        groups = sorted({k.split("|")[0] + "|" + k.split("|")[1] for k in strat})
        sel = [g for g in groups if g.startswith("1d-lb4-noisy")] + [g for g in groups if g.startswith("md-low")]
        fig, axs = plt.subplots(1, 2, figsize=(13, 5))
        for ax, pref in zip(axs, ("1d-lb4-noisy|[-1.0, 9.0]", "md-low")):
            agg = collections.defaultdict(lambda: [0, 0, []])
            for k, v in strat.items():
                g, name = k.rsplit("|", 1)
                if not g.startswith(pref):
                    continue
                agg[name][0] += v["success"]
                agg[name][1] += v["n"]
                agg[name][2].append(v["evals_median"])
            for name, (s_, n_, ev) in agg.items():
                ax.plot(np.nanmedian(ev), s_ / max(n_, 1), "o")
                ax.annotate(name, (np.nanmedian(ev), s_ / max(n_, 1)), fontsize=6)
            ax.set_xscale("log")
            ax.set_xlabel("median objective evaluations")
            ax.set_ylabel("success rate")
            ax.set_title(pref)
        fig.tight_layout()
        fig.savefig(FIG / "p7_strategies_pareto.png", dpi=110)
        plt.close(fig)
    # 8. speciation iterations
    if spec:
        rows = A.load("speciation")
        it = collections.defaultdict(list)
        tm = collections.defaultdict(list)
        for r in rows:
            for x in r.get("results", []):
                if x.get("points"):
                    it[x["solver"]].append(x["iterations"] / x["points"])
                if "seconds_median" in x and x["solver"] in ("NR", "NR-reference-path", "LM", "INDEP-newton"):
                    tm[x["solver"]].append(x["seconds_median"] * 1e3)
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        axs[0].hist([it["NR"], it["LM"]], bins=40, label=["NR", "LM"], log=True)
        axs[0].set_xlabel("iterations per titration point")
        axs[0].legend()
        axs[1].boxplot([tm[k] for k in tm], tick_labels=list(tm), showfliers=False)
        axs[1].set_ylabel("ms per problem (6 points)")
        axs[1].set_title("speciation time (median of 5 calls)")
        fig.tight_layout()
        fig.savefig(FIG / "p3_speciation.png", dpi=110)
        plt.close(fig)


# ---------------------------------------------------------------------------
# XLSX / CSV
# ---------------------------------------------------------------------------
def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and k not in ("ci95",):
            out.update(_flat(v, f"{prefix}{k}."))
        elif isinstance(v, list):
            out[prefix + k] = json.dumps(v)
        else:
            out[prefix + k] = v
    return out


def write_tables(summary, p5_table, md_detail):
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(p5_table).to_csv(OUT / "p5_noise_free_runs.csv", index=False)
    if md_detail:
        pd.DataFrame(md_detail).to_csv(OUT / "p6_models_runs.csv.gz", index=False, compression="gzip")
    sheets = {}
    sheets["Configuration"] = pd.DataFrame(
        [("branch / head", f"{summary['provenance']['git_branch']} {summary['provenance']['git_head']}")]
        + [(k, str(v)) for k, v in summary["provenance"].items()]
        + [("OLS spectroscopy payload", json.dumps({k: str(v) for k, v in A.OLS_SPECTRO.items()}))]
        + [("seed base", A.SEED_BASE)], columns=["field", "value"])
    sp = summary.get("speciation") or {}
    sheets["Solver comparison"] = pd.DataFrame([dict(solver=k, **_flat(v)) for k, v in (sp.get("solvers") or {}).items()])
    inv = json.loads((OUT / "inventory.json").read_text()) if (OUT / "inventory.json").exists() else {}
    sheets["Optimizer comparison"] = pd.DataFrame(inv.get("optimizers") or [])
    sheets["Optimizer comparison (1to1)"] = pd.DataFrame([dict(case=k, **_flat(v)) for k, v in summary["p5"]["by_case"].items()])
    if summary.get("strategies"):
        sheets["Search strategies"] = pd.DataFrame([dict(case=k, **_flat(v)) for k, v in summary["strategies"].items()])
    if summary.get("models_pilot"):
        sheets["Chemical models"] = pd.DataFrame([dict(case=k, **_flat(v)) for k, v in summary["models_pilot"]["by_case"].items()])
    if summary.get("models_confirm"):
        sheets["Accuracy"] = pd.DataFrame([dict(case=k, **_flat(v)) for k, v in summary["models_confirm"]["by_case"].items()])
    if summary.get("precision"):
        sheets["Precision"] = pd.DataFrame(summary["precision"])
    perf = json.loads((OUT / "performance.json").read_text()) if (OUT / "performance.json").exists() else None
    if perf:
        sheets["Performance"] = pd.DataFrame(perf["runs"]).drop(columns=["options"], errors="ignore")
        sheets["Performance per eval"] = pd.DataFrame(perf["per_eval"])
    fc = [dict(case=k, n=v["n"], false_success=v.get("false_success", 0), false_valid=v.get("false_valid", 0),
               returned_start=v.get("returned_start", 0), raw_worse_than_start=v.get("raw_worse_than_start", 0),
               hm_replaced_raw=v.get("hm_replaced_raw", 0))
          for k, v in summary["p5"]["by_case"].items()]
    if summary.get("models_confirm"):
        fc += [dict(case="models|" + k, n=v["n"], false_success=v.get("false_success", 0), returned_start=v.get("returned_start", 0),
                    hm_replaced_raw=v.get("hm_replaced_raw", 0)) for k, v in summary["models_confirm"]["by_case"].items()]
    sheets["False convergence"] = pd.DataFrame(fc)
    if summary.get("strategies"):
        pd.DataFrame([dict(case=k, **_flat(v)) for k, v in summary["strategies"].items()]).to_csv(OUT / "strategies.csv", index=False)
    if summary.get("modules"):
        mrows = []
        for mod, v in summary["modules"].items():
            if isinstance(v, dict):
                for case, c in v.items():
                    mrows.append(dict(module=mod, case=case, **(c if isinstance(c, dict) else {"value": c})))
            else:
                mrows.append(dict(module=mod, case="", value=v))
        pd.DataFrame(mrows).to_csv(OUT / "modules.csv", index=False)
        sheets["Other modules"] = pd.DataFrame(mrows)
    if summary.get("trf_probe"):
        sheets["TRF probe"] = pd.DataFrame(summary["trf_probe"])
        pd.DataFrame(summary["trf_probe"]).to_csv(OUT / "trf_probe.csv", index=False)
    for name in ("confirm_rates", "pilot_rates", "minima_clusters", "pilot_start_effect", "precision"):
        if summary.get(name):
            pd.DataFrame(summary[name]).to_csv(OUT / f"{name}.csv", index=False)
    if summary.get("minima_clusters"):
        sheets["Minima clusters"] = pd.DataFrame(summary["minima_clusters"])
    if summary.get("confirm_rates"):
        sheets["Accuracy (rates, CI95)"] = pd.DataFrame(summary["confirm_rates"])
    sheets["Condition cards"] = pd.DataFrame(CONDITION_CARDS, columns=["campaign", "held fixed", "varied", "why", "size"])
    sheets["Recommendations"] = pd.DataFrame(RECOMMENDATIONS, columns=["algorithm", "advantages", "limitations", "use case",
                                                                       "category", "recommendation"])
    with pd.ExcelWriter(OUT / "summary.xlsx", engine="openpyxl") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name[:31], index=False)


# Condition card per campaign: what is held fixed, what varies, and why (Phase 15).
CONDITION_CARDS = [
    ("speciation (Phase 3)", "engine b613159; 50-digit reference; convergence settings of the production core",
     "family (9), regime, totals 1e-9..1e-1 M, points 1..20, unit (M/mM/uM), solver (NR, NR reference path, LM, INDEP-newton, ALT-hybrd)",
     "isolate the solver: the same problem is given to every solver", "2160 problems x 3 units"),
    ("objective (Phase 2)", "dataset, theta, OLS reference configuration", "implementation (production vs independent VarPro), solver, optimizer",
     "prove every optimizer minimizes the same function", "18 scenarios"),
    ("powell1d (Phase 5)", "1:1 design A, log beta 4, OLS configuration, SciPy defaults, previous-audit seeds",
     "optimizer (13), solver (NR/LM), box (6), start (8), noise realization (300 at sigma 2e-4)",
     "reproduce the bounded-Powell defect and test whether other optimizers share it", "9949 fits"),
    ("models_pilot (Phase 6)", "OLS configuration, SciPy defaults, realization 0 per scenario/noise",
     "scenario (18), noise (0, 2e-4, 2e-3), optimizer (13), start (12 labelled starts)", "screen optimizer x start x model", "6480 fits"),
    ("models_confirm (Phase 6)", "OLS configuration, SciPy defaults, 8 main scenarios",
     "noise realization (100; 30 for DA/BH), independent uniform start per realization, optimizer seed",
     "confirm pilot rates with >=100 realizations", "9928 tasks"),
    ("strategies (Phase 7)", "production objective, same start per realization for every strategy, Budget counter",
     "strategy (S0-S6, AUTO), grid step 0.5/0.25/0.1/0.05, scenario, noise, realization",
     "compare search strategies at equal information", "1676 tasks"),
    ("trf_probe (Phase 7 follow-up)", "same data and starts as S0 in strategies", "local method (TRF analytic / FD Jacobian vs S0)",
     "test whether the least-squares structure explains the S6 result", "480 fits"),
    ("modules (Phase 11)", "module defaults; NMR unit weights", "module, optimizer (NMR), box, start, noise realization",
     "check whether findings generalize", "808 tasks"),
    ("performance (Phase 8)", "realization 0, 3 starts (manual, conc-guided, random0), box; run ALONE (1 process)",
     "optimizer, options (default / tight / budget)", "separate algorithm from default tolerances", "324 fits + per-evaluation timings"),
    ("scaling (Phase 10)", "dataset, start, optimizer defaults", "absorbance unit x1e-3 / x1 / x1e3",
     "detect absolute-tolerance dependence", "117 cases x 3 scales = 351 fits"),
    ("surfaces (Phase 9)", "realization 0, low noise", "grid over 1 or 2 parameters; profiles vs slices for M4, M7a",
     "describe minima, plateaus and identifiability", "5 2-D surfaces, 2 profile sets"),
]

# Same table as docs/OPTIMIZATION_SIMPLIFICATION_PROPOSAL.md section 3 (keep both in step).
RECOMMENDATIONS = [
    ("NR (speciation)", "6480/6480 correct vs 50-digit reference; fastest; bit-identical fast path; cache", "-",
     "always", "A (only visible solver)", "Keep as the solver; label 'Speciation solver: log-Newton (automatic)'"),
    ("LM (speciation)", "same core + Marquardt damping; 6480/6480 correct",
     "~1.5x slower, more iterations in 85.5% of problems, no fast path/cache, never solved a case NR did not",
     "historical projects", "D visible / C internal", "Remove from the main menu; read old projects unchanged; insufficient evidence to delete code"),
    ("powell", "derivative-free; robust inside a reasonable box ([0,6]: 300/300)",
     "bounded line search spans the whole box: [-1,9] 0/8 noise-free, 2/300 noisy, start returned as 'valid'; fixed 1e-4 tolerances",
     "default local optimizer AFTER fixing", "A (conditional on the fix)", "Fix the bounded line search and never accept a result worse than the start"),
    ("nelder-mead", "derivative-free, simple, good local for 1-3 parameters", "degrades with >=4 parameters (M7a); start-dependent",
     "refinement; optimality check", "B", "Advanced; internal optimality check"),
    ("trust-constr", "most robust local optimizer in the campaign; respects bounds", "more evaluations/time",
     "smooth problems with >=3 parameters", "B", "Advanced"),
    ("l-bfgs-b", "fast; respects bounds", "absolute gtol on an RMS objective: early stops on plateaus, depends on absorbance scale",
     "fast refinement from a good point", "B", "Advanced; internal DE polish"),
    ("tnc", "respects bounds", "dominated by trust-constr and L-BFGS-B", "none shown", "D", "Hide"),
    ("cobyla", "derivative-free; fine for 1-2 parameters", "fails with >=4 parameters (M7a/M7b ~0%)",
     "none NM/Powell does not cover", "D", "Hide"),
    ("cg", "-", "DROPS user bounds (result outside [Min,Max])", "none", "E", "Remove from the menu"),
    ("bfgs", "-", "DROPS user bounds; declares success outside the box", "none", "E", "Remove from the menu"),
    ("slsqp", "-", "absolute ftol=1e-6 on RMS: stops at the start with success (2 evaluations); up to 99% false success",
     "none", "E", "Remove from the menu"),
    ("differential_evolution", "recovers the global minimum in 94-100% of identifiable scenarios; reproducible with a seed",
     "5-50x a local fit; needs finite bounds; seed=None by default", "global search", "A (as 'Global')",
     "Global search strategy with a fixed, recorded seed"),
    ("global_local", "short DE + L-BFGS-B: nearly DE reliability at ~60% of the cost", "needs finite bounds",
     "cheaper global search", "A (implementation of 'Global')", "Merge with DE as a single Global strategy (DE + local refinement)"),
    ("dual_annealing", "very reliable", "ignores the start; ~5-10x the cost of DE; seed=None", "none DE does not cover",
     "D", "Hide or remove from the menu"),
    ("basinhopping", "-", "less reliable than DE (23-97%) at the highest cost; hops ignore the box", "none", "E",
     "Remove from the menu"),
    ("Multi-start (current, uniform)", "raises success probability", "uniform starts, seed=None (not reproducible); alternatives not reported",
     "-", "B, replaced", "Replace with Sobol (seeded) + concentration-guided start"),
    ("Profile scan (S4)", "1 parameter: recovers every hard case with ~60-120 evaluations", "single free constant only",
     "1 free constant", "A (inside Auto)", "Implement (prototype validated)"),
    ("Concentration-guided start (S3)", "as good as a chemist's manual start (~85% vs ~40% for random starts)",
     "scale heuristic, not thermodynamics", "default start; multi-start seed", "A (inside Auto)",
     "Implement as a suggested start, never a constraint"),
    ("Least-squares TRF on the VarPro residual vector (probe)",
     "single start: 456/480 with analytic Jacobian vs 154-295 for scalar local optimizers, 25-120 evaluations; Powell->TRF 480/480",
     "preliminary (one design, 60 realizations per scenario); analytic Jacobian needs speciation derivatives; not tested with weights/regularization",
     "default local optimizer IF confirmed", "B -> candidate A", "Dedicated confirmatory campaign before adoption"),
    ("Cross-validation between optimizers (S6)", "detects early stops/false minima at ~1 local fit", "does not detect an isolated local minimum shared by both",
     "optimality check", "C", "Internal (Auto and status)"),
]


def rates_table(detail):
    """Recovered (same+close) and false-success rates with Clopper-Pearson 95% intervals, per case."""
    by = collections.defaultdict(list)
    for d in detail:
        by[(d["scenario"], d["noise"], d["optimizer"])].append(d)
    rows = []
    for (sc, noise, opt), ds in sorted(by.items()):
        n = len(ds)
        k = sum(d["class"] in ("same", "close") for d in ds)
        fs = sum(d["class"] == "worse" and bool(d.get("success")) for d in ds)
        lo, hi = clopper(k, n)
        flo, fhi = clopper(fs, n)
        rows.append({"scenario": sc, "noise": noise, "optimizer": opt, "n": n, "recovered": k,
                     "recovered_rate": k / n if n else float("nan"), "recovered_ci95_lo": lo, "recovered_ci95_hi": hi,
                     "false_success": fs, "false_success_ci95_lo": flo, "false_success_ci95_hi": fhi,
                     "evals_p50": q([d["evals"] for d in ds], .5), "seconds_p50": q([d["seconds"] for d in ds], .5)})
    return rows


def minima_clusters(detail, tol_theta=0.05):
    """Phase 9 clustering: per realization, group the end points of all optimizers (|dtheta|_inf <= tol)."""
    by = collections.defaultdict(list)
    for d in detail:
        if d["theta"] is not None and np.isfinite(d.get("dchi2", np.nan)):
            by[(d["scenario"], d["noise"], d["rep"])].append(d)
    per_scen = collections.defaultdict(lambda: collections.Counter())
    for (sc, noise, rep), ds in by.items():
        cents = []
        for d in sorted(ds, key=lambda x: x["dchi2"]):
            th = np.asarray(d["theta"])
            for c in cents:
                if np.max(np.abs(th - c["theta"])) <= tol_theta:
                    c["n"] += 1
                    break
            else:
                cents.append({"theta": th, "dchi2": d["dchi2"], "n": 1})
        near = sum(c["dchi2"] < 4 for c in cents)
        far = sum(c["dchi2"] > 1e3 for c in cents)
        key = (sc, noise)
        per_scen[key]["realizations"] += 1
        per_scen[key]["clusters_total"] += len(cents)
        per_scen[key]["realizations_with_comparable_alternative"] += near > 1
        per_scen[key]["clusters_far_dchi2_gt_1e3"] += far
    return [dict(scenario=k[0], noise=k[1], **v) for k, v in sorted(per_scen.items())]


def start_effect(detail):
    """Pilot: recovered fraction by start label (local optimizers, identifiable scenarios)."""
    by = collections.defaultdict(lambda: [0, 0])
    for d in detail:
        if "poor" in d["scenario"] or d["optimizer"] not in A.LOCAL_OPT:
            continue
        k = (d["noise"], d["start"])
        by[k][1] += 1
        by[k][0] += d["class"] in ("same", "close")
    return [{"noise": k[0], "start": k[1], "recovered": v[0], "n": v[1], "rate": v[0] / v[1]} for k, v in sorted(by.items())]


def precision_table(detail):
    """Optimizer-induced deviation from the best known minimum, among recovered fits (same/close)."""
    by = collections.defaultdict(list)
    for d in detail:
        if d["noise"] == "none" or d["best_known_theta"] is None or d["theta"] is None:
            continue
        if d["class"] not in ("same", "close"):
            continue
        by[(d["scenario"], d["noise"], d["optimizer"])].append(np.asarray(d["theta"]) - np.asarray(d["best_known_theta"]))
    rows = []
    for (sc, noise, opt), errs in sorted(by.items()):
        E = np.abs(np.vstack(errs))
        rows.append({"scenario": sc, "noise": noise, "optimizer": opt, "n": len(errs),
                     "median_abs_dev_from_best": float(np.median(E)), "p95_abs_dev_from_best": float(np.quantile(E, .95)),
                     "max_abs_dev_from_best": float(E.max())})
    return rows


def summarize_trf_probe(rows):
    """Single-start TRF on the VarPro residual vector vs the S0 scalar optimizers (same starts); success = dchi2 < 1."""
    c = collections.defaultdict(lambda: collections.Counter())
    ev = collections.defaultdict(list)
    for r in rows:
        s2 = r["F_ref"] / max(r["dof"], 1)
        cand = {"trf_analytic": r["trf_analytic"]["F"], "trf_fd": r["trf_fd"]["F"], **r["F_S0"]}
        Fb = min([r["F_ref"]] + list(cand.values()))
        for name, F in cand.items():
            c[(r["scenario"], name)]["n"] += 1
            c[(r["scenario"], name)]["success"] += (F - Fb) / s2 < 1
        ev[(r["scenario"], "trf_analytic")].append(r["trf_analytic"]["nfev"])
        ev[(r["scenario"], "trf_fd")].append(r["trf_fd"]["nfev"])
    return [{"scenario": k[0], "method": k[1], "n": v["n"], "success": v["success"],
             "evals_p50": q(ev.get(k, []), .5) if ev.get(k) else None} for k, v in sorted(c.items())]


def main():
    import validation.solver_optimizer_audit as AA
    summary = {"provenance": AA.provenance()}
    summary["speciation"] = summarize_speciation() if (A.RAW / "speciation.jsonl").exists() or (A.RAW / "speciation.jsonl.gz").exists() else None
    p5, p5_table = summarize_p5()
    summary["p5"] = p5
    md_detail = []
    for ph in ("models_pilot", "models_confirm"):
        if (A.RAW / f"{ph}.jsonl").exists() or (A.RAW / f"{ph}.jsonl.gz").exists():
            summary[ph], det = summarize_models(ph)
            if ph == "models_confirm":
                summary["precision"] = precision_table(det)
                summary["confirm_rates"] = rates_table(det)
                summary["minima_clusters"] = minima_clusters(det)
            if ph == "models_pilot":
                summary["pilot_rates"] = rates_table(det)
                summary["pilot_start_effect"] = start_effect(det)
            md_detail += [dict(d, phase=ph) for d in det]
    if (A.RAW / "strategies.jsonl").exists() or (A.RAW / "strategies.jsonl.gz").exists():
        summary["strategies"] = summarize_strategies()
    if (A.RAW / "modules.jsonl").exists() or (A.RAW / "modules.jsonl.gz").exists():
        summary["modules"] = summarize_modules()
    for name in ("objective", "scaling", "performance", "inventory"):
        pth = OUT / f"{name}.json"
        if pth.exists() and name == "scaling":
            d = json.loads(pth.read_text())
            agg = collections.defaultdict(list)
            for r in d["rows"]:
                agg[r["optimizer"]].append(r["max_theta_spread"])
            summary["scaling"] = {k: {"max_theta_spread": max(v), "median": float(np.median(v))} for k, v in agg.items()}
    pth = OUT / "trf_probe.json"
    if pth.exists():
        summary["trf_probe"] = summarize_trf_probe(json.loads(pth.read_text())["rows"])
    summary["condition_cards"] = [dict(zip(["campaign", "held fixed", "varied", "why", "size"], c)) for c in CONDITION_CARDS]
    A.write_json("summary.json", summary)
    write_tables(summary, p5_table, md_detail)
    figures(p5, summary.get("models_pilot"), summary.get("strategies"), summary.get("speciation"))
    print("written", OUT)


if __name__ == "__main__":
    main()
