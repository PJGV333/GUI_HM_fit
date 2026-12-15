"""Statistics, tables and figures of the unprocessed-spectroscopy audit.

Reads validation/results/unprocessed_spectroscopy/{audit,e0,xlsx}.json and
raw/*.jsonl; writes summary.json, CSV files, summary.xlsx, experiment_cards
and figures/ in the same directory. No fit is run here except the
reconstruction of fitted spectra for two figures (closed-form C at the
log beta HM Fit returned, SVD least squares: the same linear solve).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from validation import unprocessed_spectroscopy as U

OUT = U.OUT
FIG = OUT / "figures"
LEVELS = (0.68, 0.90, 0.95, 0.99)


def cp_interval(k, n, conf=0.95):
    if n == 0:
        return [float("nan"), float("nan")]
    ci = stats.binomtest(int(k), int(n)).proportion_ci(confidence_level=conf, method="exact")
    return [float(ci.low), float(ci.high)]


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return x


def converged(r):
    return bool(r.get("hm_ok") and r.get("optimizer_success") and not r.get("at_bound")
                and math.isfinite(_f(r.get("se"))))


def estimator_stats(rows, truth_key="log_beta_true", est="log_beta", se_key="se", dof=216):
    """Accuracy, precision and coverage over a set of fits (all given rows are 'converged')."""
    if not rows:
        return {"n": 0}
    est_v = np.array([_f(r[est]) for r in rows])
    truth = np.array([_f(r.get(truth_key, r.get("log_beta_true"))) for r in rows])
    err = est_v - truth
    se = np.array([_f(r.get(se_key)) for r in rows])
    n = err.size
    # SD of the errors (= SD of the estimates for a common truth; also valid
    # when the truth differs between rows, e.g. by concentration unit)
    sd = float(np.std(err, ddof=1)) if n > 1 else float("nan")
    tq = stats.t.ppf(0.975, n - 1) if n > 1 else float("nan")
    out = {"n": int(n), "bias": float(err.mean()),
           "bias_ci95": [float(err.mean() - tq * sd / math.sqrt(n)), float(err.mean() + tq * sd / math.sqrt(n))],
           "sd": sd,
           "sd_ci95": [float(sd * math.sqrt((n - 1) / stats.chi2.ppf(0.975, n - 1))),
                       float(sd * math.sqrt((n - 1) / stats.chi2.ppf(0.025, n - 1)))] if n > 2 else None,
           "rmse": float(np.sqrt(np.mean(err ** 2))), "median_err": float(np.median(err)),
           "mean_abs_err": float(np.mean(np.abs(err))),
           "frac_above": float(np.mean(err > 0)), "frac_below": float(np.mean(err < 0))}
    good = np.isfinite(se) & (se > 0)
    if good.any():
        z = err[good] / se[good]
        out.update({"se_mean": float(se[good].mean()), "se_median": float(np.median(se[good])),
                    "se_mean_over_sd": float(se[good].mean() / sd) if sd > 0 else float("nan"),
                    "rms_se_over_sd": float(np.sqrt(np.mean(se[good] ** 2)) / sd) if sd > 0 else float("nan"),
                    "z_mean": float(z.mean()), "z_sd": float(np.std(z, ddof=1)) if z.size > 1 else float("nan"),
                    "z_skew": float(stats.skew(z)), "z_excess_kurtosis": float(stats.kurtosis(z)),
                    "z_ks_vs_t_pvalue": float(stats.kstest(z, stats.t(dof).cdf).pvalue) if z.size > 7 else None,
                    "coverage_dof": dof})
        cov = {}
        for lev in LEVELS:
            mult = float(stats.t.ppf(0.5 + lev / 2, dof))
            k = int(np.sum(np.abs(z) <= mult))
            cov[f"{int(lev * 100)}"] = {"multiplier_t": mult, "covered": k, "n": int(z.size),
                                        "coverage": k / z.size, "ci95": cp_interval(k, z.size)}
        k2 = int(np.sum(np.abs(z) <= 2.0))
        cov["pm2SE"] = {"multiplier_t": 2.0, "covered": k2, "n": int(z.size), "coverage": k2 / z.size,
                        "ci95": cp_interval(k2, z.size),
                        "nominal_t_dof": float(2 * stats.t.cdf(2.0, dof) - 1)}
        out["coverage"] = cov
    return out


def attempts_summary(rows):
    n = len(rows)
    ok = [r for r in rows if r.get("hm_ok")]
    return {"attempts": n, "hm_errors": n - len(ok),
            "optimizer_not_success": int(sum(1 for r in ok if not r.get("optimizer_success"))),
            "at_bound": int(sum(1 for r in ok if r.get("at_bound"))),
            "se_not_finite": int(sum(1 for r in ok if not math.isfinite(_f(r.get("se"))))),
            "converged": int(sum(1 for r in rows if converged(r)))}


def coverage_all_attempts(rows, lev=0.95, dof=216):
    """Coverage over every attempt: a failed / at-bound / SE-less fit counts as not covered."""
    mult = stats.t.ppf(0.5 + lev / 2, dof)
    k = sum(1 for r in rows if converged(r) and abs(_f(r["err"])) <= mult * _f(r["se"]))
    return {"covered": int(k), "n": len(rows), "coverage": k / max(len(rows), 1), "ci95": cp_interval(k, len(rows))}


def hm_vs_ref(rows):
    d = np.array([_f(r["log_beta"]) - _f(r["ref_log_beta"]) for r in rows
                  if r.get("hm_ok") and "ref_log_beta" in r])
    sr = np.array([_f(r["se"]) / _f(r["ref_se_full"]) for r in rows
                   if r.get("hm_ok") and "ref_se_full" in r and _f(r["ref_se_full"]) > 0 and math.isfinite(_f(r["se"]))])
    if d.size == 0:
        return {}
    return {"n": int(d.size), "max_abs_logbeta_diff": float(np.max(np.abs(d))),
            "median_abs_logbeta_diff": float(np.median(np.abs(d))),
            "p99_abs_logbeta_diff": float(np.quantile(np.abs(d), 0.99)),
            "se_hm_over_ref_full_median": float(np.median(sr)) if sr.size else None,
            "se_hm_over_ref_full_range": [float(sr.min()), float(sr.max())] if sr.size else None}


# ---------------------------------------------------------------------------
def summarize_noise(rows):
    out = {}
    for sig in U.NOISE_LEVELS:
        rs = [r for r in rows if abs(_f(r["sigma"]) - sig) < 1e-15]
        conv = [r for r in rs if converged(r)]
        refrows = [dict(r, log_beta=r["ref_log_beta"], se=r["ref_se_full"]) for r in rs
                   if "ref_log_beta" in r and not r.get("ref_at_bound")]
        refk = [dict(r, log_beta=r["ref_log_beta"], se=r["ref_se_kaufman"]) for r in rs
                if "ref_log_beta" in r and not r.get("ref_at_bound")]
        e = np.array([_f(r["E_rel_err"]) for r in conv])
        out[f"{sig:g}"] = {
            "sigma": sig, "attempts": attempts_summary(rs),
            "hmfit_converged": estimator_stats(conv),
            "hmfit_all_attempts_coverage95": coverage_all_attempts(rs),
            "reference_full_jacobian": estimator_stats(refrows),
            "reference_kaufman_jacobian": estimator_stats(refk),
            "hm_vs_reference": hm_vs_ref(rs),
            "E_rel_err_median": float(np.median(e)) if e.size else None,
            "E_rel_err_p95": float(np.quantile(e, 0.95)) if e.size else None,
            "rms_over_sigma_median": float(np.median([_f(r["rms_reported"]) for r in conv]) / sig) if conv else None,
            "expected_rms_over_sigma": math.sqrt(216 / 310),
            "dof_reference": sorted({int(r["ref_dof"]) for r in rs if "ref_dof" in r}),
            "joint_rank_reference": sorted({int(r["ref_joint_rank"]) for r in rs if "ref_joint_rank" in r}),
            "seconds_median": float(np.median([_f(r["hm_seconds"]) for r in rs if r.get("hm_ok")])),
            "nfev_median": float(np.median([_f(r["nfev"]) for r in rs if r.get("hm_ok")])),
        }
    return out


def summarize_multistart(rows, noise_rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["sigma"], r["rep"]), []).append(r)
    single = {(r["sigma"], r["rep"]): r for r in noise_rows}
    out = {}
    for sig in U.NOISE_LEVELS:
        spreads, fails, vs_single, vs_ref = [], 0, [], []
        for (s, rep), rs in groups.items():
            if abs(s - sig) > 1e-15:
                continue
            ks = np.array([_f(r["log_beta"]) for r in rs if converged(r)])
            fails += sum(1 for r in rs if not converged(r))
            if ks.size:
                spreads.append(float(ks.max() - ks.min()))
                base = single.get((s, rep))
                if base and base.get("hm_ok"):
                    vs_single.append(float(np.max(np.abs(ks - _f(base["log_beta"])))))
                    if "ref_log_beta" in base:
                        vs_ref.append(float(np.max(np.abs(ks - _f(base["ref_log_beta"])))))
        if not spreads:
            continue
        sp = np.array(spreads)
        out[f"{sig:g}"] = {"datasets": len(sp), "fits": len(sp) * len(U.E0_STARTS), "not_converged": fails,
                           "spread_max": float(sp.max()), "spread_median": float(np.median(sp)),
                           "max_dev_from_single_start_fit": float(max(vs_single)) if vs_single else None,
                           "max_dev_from_reference": float(max(vs_ref)) if vs_ref else None,
                           "datasets_spread_gt_1e-6": int(np.sum(sp > 1e-6)),
                           "datasets_spread_gt_1e-3": int(np.sum(sp > 1e-3))}
    return out


def summarize_bootstrap(rows):
    rs = [r for r in rows if r.get("hm_ok") and "boot_sd" in r]
    if not rs:
        return {}
    bsd = np.array([_f(r["boot_sd"]) for r in rs])
    bsd_ref = np.array([_f(r["boot_sd_ref"]) for r in rs])
    se = np.array([_f(r["se"]) for r in rs])
    err = np.array([_f(r["err"]) for r in rs])
    emp_sd = float(np.std([_f(r["log_beta"]) for r in rs], ddof=1))
    q = np.array([r["boot_q"] for r in rs])   # 0.5, 2.5, 5, 16, 84, 95, 97.5, 99.5 %
    lb = np.array([_f(r["log_beta"]) for r in rs])
    truth = U.LOG_BETA_TRUE

    def basic_cov(lo_i, hi_i):
        # basic (reverse percentile) interval: [2 k - q_hi, 2 k - q_lo]
        lo = 2 * lb - q[:, hi_i]
        hi = 2 * lb - q[:, lo_i]
        k = int(np.sum((truth >= lo) & (truth <= hi)))
        return {"covered": k, "n": len(rs), "coverage": k / len(rs), "ci95": cp_interval(k, len(rs))}

    def pct_cov(lo_i, hi_i):
        k = int(np.sum((truth >= q[:, lo_i]) & (truth <= q[:, hi_i])))
        return {"covered": k, "n": len(rs), "coverage": k / len(rs), "ci95": cp_interval(k, len(rs))}

    zb = err / bsd
    return {"datasets": len(rs), "B": U.BOOT_B, "failed_refits_total": int(sum(r["boot_fail"] for r in rs)),
            "boot_sd_median": float(np.median(bsd)), "boot_sd_ref_median": float(np.median(bsd_ref)),
            "boot_sd_hm_vs_ref_max_rel_diff": float(np.max(np.abs(bsd / bsd_ref - 1))),
            "se_analytic_median": float(np.median(se)), "empirical_sd_of_these_datasets": emp_sd,
            "boot_sd_over_se_median": float(np.median(bsd / se)),
            "coverage_95_percentile": pct_cov(1, 6), "coverage_95_basic": basic_cov(1, 6),
            "coverage_68_percentile": pct_cov(3, 4), "coverage_99_percentile": pct_cov(0, 7),
            "coverage_95_t_with_boot_sd": {
                "covered": int(np.sum(np.abs(zb) <= stats.t.ppf(0.975, 216))), "n": len(rs),
                "coverage": float(np.mean(np.abs(zb) <= stats.t.ppf(0.975, 216))),
                "ci95": cp_interval(int(np.sum(np.abs(zb) <= stats.t.ppf(0.975, 216))), len(rs))}}


def summarize_dependence(rows):
    out = {}
    for design in ("A", "B", "B-SNR"):
        for lb in U.DEP_LOGB:
            key = f"{design}/{lb:g}"
            nl = [r for r in rows if r["design"] == design and r["data_spec"]["log_beta"] == lb
                  and "noiseless" in r["key"]]
            ny = [r for r in rows if r["design"] == design and r["data_spec"]["log_beta"] == lb
                  and "noisy" in r["key"]]
            if not (nl or ny):
                continue
            d = {"design": design, "log_beta_true": lb}
            h, g = U.design_totals(design, lb)
            d["H_tot_M"] = float(h[0])
            C = U.conc_1to1(h, g, lb)
            d["max_absorbance"] = float(np.max(C @ U.true_eps()))
            d["sigma"] = float(ny[0]["sigma"]) if ny else None
            if nl:
                errs = np.array([_f(r["err"]) for r in nl if r.get("hm_ok")])
                d["noiseless"] = {
                    "starts": len(nl), "hm_max_abs_err": float(np.max(np.abs(errs))) if errs.size else None,
                    "hm_at_bound": int(sum(1 for r in nl if r.get("at_bound"))),
                    "hm_not_success": int(sum(1 for r in nl if not r.get("optimizer_success"))),
                    "ref_err": _f(nl[0].get("ref_err")),
                    "ref_interior_grid_minima": nl[0].get("ref_grid_interior_minima"),
                    "ref_F_lo_over_F_hi": [_f(nl[0].get("ref_F_lo")), _f(nl[0].get("ref_F_hi"))],
                    "cond_C": _f(nl[0].get("ref_cond_C")), "joint_rank": nl[0].get("ref_joint_rank"),
                    "joint_cond": _f(nl[0].get("ref_joint_cond")),
                    "sensitivity": _f(nl[0].get("ref_sensitivity_full")),
                    "E_rel_err_max": float(max(_f(r["E_rel_err"]) for r in nl if r.get("hm_ok"))),
                    "x0": [_f(r["x0"]) for r in nl]}
                if d["sigma"]:
                    d["predicted_se_from_sensitivity"] = d["sigma"] / d["noiseless"]["sensitivity"] \
                        if d["noiseless"]["sensitivity"] else None
            if ny:
                conv = [r for r in ny if converged(r)]
                d["noisy"] = {"attempts": attempts_summary(ny), "hmfit_converged": estimator_stats(conv),
                              "hmfit_all_attempts_coverage95": coverage_all_attempts(ny),
                              "hm_vs_reference": hm_vs_ref(ny),
                              "ref_at_bound": int(sum(1 for r in ny if r.get("ref_at_bound"))),
                              "E_rel_err_median": float(np.median([_f(r["E_rel_err"]) for r in conv])) if conv else None,
                              "abs_err_le_0.05_fraction_all_attempts":
                                  float(np.mean([r.get("hm_ok") and abs(_f(r["err"])) <= 0.05 for r in ny]))}
                if "noiseless" not in d and design == "B-SNR":
                    pass
            out[key] = d
    return out


def summarize_compare(rows):
    hist = json.loads((U.ROOT / "validation/results/dimensionless_acceptance_confirmatory.json").read_text())["rows"]
    hist = {int(r["seed"]): r for r in hist if float(r.get("alpha", 0.0)) == 0.0}
    by = {}
    for r in rows:
        by.setdefault(r["component"], {})[int(r["seed"])] = r
    seeds = sorted(set(hist) & set(by.get("C0", {})))
    for s in seeds:
        h = hist[s]
        by.setdefault("C4", {})[s] = {"seed": s, "hm_ok": True, "optimizer_success": bool(h.get("optimizer_success")),
                                       "at_bound": bool(h.get("k_at_bound")), "log_beta": _f(h["log_beta"]),
                                       "log_beta_true": 3.0 - int(h["unit_power"]),
                                       "err": _f(h["log_beta_error"]), "se": _f(h["se_log10k"]),
                                       "spectral_rel_rmse_hist": _f(h.get("spectral_rel_rmse"))}
    comps = ["C0", "C1", "C2", "C3", "C4r", "C4"]
    out = {"seeds": seeds, "components": {}}
    for c in comps:
        rs = [by[c][s] for s in seeds if s in by.get(c, {})]
        conv = [r for r in rs if converged(r)]
        tail = [r for r in conv if int(r["seed"]) % 2 == 1]
        notail = [r for r in conv if int(r["seed"]) % 2 == 0]
        e = [_f(r.get("E_rel_err")) for r in conv if "E_rel_err" in r]
        ee = [_f(r.get("E_equiv_rel_err")) for r in conv if "E_equiv_rel_err" in r]
        out["components"][c] = {
            "attempts": attempts_summary(rs), "all": estimator_stats(conv),
            "tail_noise_sets": estimator_stats(tail), "no_tail_noise_sets": estimator_stats(notail),
            "abs_err_le_0.05_fraction": float(np.mean([abs(_f(r["err"])) <= 0.05 for r in conv])) if conv else None,
            "E_rel_err_median": float(np.median(e)) if e else None,
            "E_equiv_rel_err_median": float(np.median(ee)) if ee else None,
            "hm_vs_reference": hm_vs_ref(rs) if c not in ("C4", "C4r") else None,
            "rms_vs_noiseless_median": float(np.median([_f(r["rms_vs_noiseless"]) for r in conv]))
            if conv and "rms_vs_noiseless" in conv[0] else None,
        }
    pairs = {"C1-C0 (homogeneous noise)": ("C1", "C0"), "C2-C1 (tail noise)": ("C2", "C1"),
             "C3-C2 (drift)": ("C3", "C2"), "C4r-C3 (processing, same data & starts)": ("C4r", "C3"),
             "C4-C4r (historical start at truth vs independent start)": ("C4", "C4r")}
    out["paired"] = {}
    for name, (a, b) in pairs.items():
        d = np.array([_f(by[a][s]["log_beta"]) - _f(by[b][s]["log_beta"]) for s in seeds
                      if s in by.get(a, {}) and s in by.get(b, {}) and by[a][s].get("hm_ok") and by[b][s].get("hm_ok")])
        da = np.array([abs(_f(by[a][s]["err"])) - abs(_f(by[b][s]["err"])) for s in seeds
                       if s in by.get(a, {}) and s in by.get(b, {}) and by[a][s].get("hm_ok") and by[b][s].get("hm_ok")])
        out["paired"][name] = {"n": int(d.size), "mean_diff": float(d.mean()), "sd_diff": float(np.std(d, ddof=1)),
                               "max_abs_diff": float(np.max(np.abs(d))),
                               "mean_abs_err_change": float(da.mean()),
                               "wilcoxon_p_abs_err": float(stats.wilcoxon(da).pvalue) if np.any(da != 0) else None}
    return out


# ---------------------------------------------------------------------------
def experiment_cards(audit, e0):
    common = {
        "1_model": "H + G <-> HG; beta = [HG]/([H][G]); all three species absorb",
        "6_units": "M (C0-C4: 1e-0/1e-3/1e-6 M by seed % 3, as the confirmatory campaign)",
        "8_wavelengths": "240-600 nm, 12 nm, 31 channels",
        "9_absorptivities": "Gaussians: H 265 nm/1200/22; G 320 nm/800/26; HG 350 nm/1600/30 (M^-1 cm^-1, sigma nm)",
        "12_baseline": "requested off; effective off (baseline_vals = 0)",
        "13_weights": "requested none; effective 1 for every observation",
        "14_EFA": "disabled; A_exp_used == A_exp_raw",
        "15_constraints": "none: soft_penalty with mu = 0 is exact OLS; no lower bound; no clipping; negative absorptivities allowed",
        "16_penalties": "mu = 0, alpha_smooth = 0, delta off (effective values checked)",
        "17_regularization": "convention legacy, mu_eff = alpha_eff = 0",
        "18_algorithms": "speciation Newton-Raphson (HM Fit core); outer Powell (SciPy default options); linear solve SVD lstsq",
        "19_tolerances": "HM Fit defaults: speciation rtol 1e-10; Powell xtol = ftol = 1e-4 (SciPy defaults, not configurable)",
        "20_parameters": "refined: log10 beta; linear (profiled): 3 x 31 absorptivities; fixed: totals",
        "23_code_version": audit["provenance"],
    }
    cards = []

    def card(name, **kw):
        c = dict(common)
        c["experiment"] = name
        c.update(kw)
        cards.append(dict(sorted(c.items())))

    card("E0 noise-free recovery", **{
        "2_true_constants": "log beta = 3", "3_initial_constants": list(U.E0_STARTS), "4_bounds": "[0, 6]",
        "5_totals": "H 1e-3 M; G 0..2e-3 M, 10 equispaced points", "7_samples": 10,
        "10_noise": 0, "11_drift": 0, "21_seeds": "none (deterministic)",
        "22_convergence": "see e0.json rows", "24_changes_vs_previous": "first experiment",
        "25_justification": "establish exact recovery and numerical precision without any processing"})
    card("Noise campaign", **{
        "2_true_constants": "log beta = 3", "3_initial_constants": "uniform [0, 6] per realization (init seed)",
        "4_bounds": "[0, 6]", "5_totals": "as E0", "7_samples": 10,
        "10_noise": f"iid Gaussian, sigma in {list(U.NOISE_LEVELS)} AU; 1000 realizations at 2e-4, 300 otherwise",
        "11_drift": 0, "21_seeds": f"noise SeedSequence([{U.SEED_BASE}, 1, level, rep]); init SeedSequence([{U.SEED_BASE}, 2, level, rep])",
        "22_convergence": "see summary noise.attempts", "24_changes_vs_previous": "noise added (only change)",
        "25_justification": "accuracy, precision and calibration of SE under the model's own error assumptions"})
    card("Multistart subsample", **{
        "3_initial_constants": list(U.E0_STARTS), "10_noise": "as the noise campaign (same data sets)",
        "21_seeds": "first 50 data sets at 2e-4, first 20 at other levels",
        "24_changes_vs_previous": "12 starts per data set instead of 1",
        "25_justification": "separate optimizer/initialization effects from noise"})
    card("Bootstrap subsample", **{
        "10_noise": "2e-4, first 100 data sets of the noise campaign",
        "21_seeds": f"resampling SeedSequence([{U.SEED_BASE}, 3, rep]); B = {U.BOOT_B}",
        "24_changes_vs_previous": "residual bootstrap, full HM Fit refit from the data set's own start",
        "25_justification": "nonparametric check of the analytic SE"})
    card("Dependence on log beta", **{
        "2_true_constants": list(U.DEP_LOGB), "4_bounds": list(U.DEP_BOUNDS),
        "3_initial_constants": "uniform [-1, 9] (seeded); 8 starts noise-free, 1 per noisy realization",
        "5_totals": "A: H 1e-3, G 0..2e-3 M; B and B-SNR: H = 1/K, G 0..2H",
        "10_noise": "A and B: 2e-4 AU; B-SNR: 2e-4 x (H/1e-3) (constant SNR, mathematical control); 300 realizations",
        "21_seeds": f"SeedSequence([{U.SEED_BASE}, 4|5|6, design, log beta, rep])",
        "24_changes_vs_previous": "true constant and concentration design varied; wider common bounds",
        "25_justification": "identifiability versus binding regime; separate design from algorithm"})
    card("C0-C3 paired comparison with the confirmatory campaign", **{
        "2_true_constants": "log beta = 3 (M); 3 - p in unit 1e-p M",
        "3_initial_constants": f"uniform [0, 6] - p per seed (SeedSequence([{U.SEED_BASE}, 7, seed])); same for C0-C4r",
        "4_bounds": "[0 - p, 6 - p]", "5_totals": "H 1e-3, G 0..2e-3 M",
        "10_noise": "C0 none; C1 base 2e-4; C2 + tail 1.5e-3 at >= 450 nm on odd seeds; C3 = C2 + drift",
        "11_drift": "C3 only: linspace(0.020, -0.010) per spectrum, = C (20, -15, 5)",
        "21_seeds": "confirmatory seeds 1001-1060, same random draws and order as the golden generator",
        "24_changes_vs_previous": "one factor at a time C0 -> C3; C4r adds the historical processing to C3",
        "25_justification": "attribute the historical bias/coverage to noise, drift, processing or initialization"})
    card("C4r historical processing control", **{
        "12_baseline": "range 450-600 nm per spectrum", "13_weights": "std, normalized",
        "15_constraints": "soft_bound, relative delta 0.005", "16_penalties": "dimensionless_v1 mu~ = 1e-2, alpha~ = 0",
        "3_initial_constants": "same independent starts as C0-C3 (the historical runs started at the truth)",
        "24_changes_vs_previous": "processing of the confirmatory campaign on C3 data",
        "25_justification": "isolate processing (C4r vs C3) and initialization (C4 vs C4r)"})
    return cards


# ---------------------------------------------------------------------------
def figures(e0, noise_sum, noise_rows, dep_sum, cmp_rows, cmp_sum, boot_sum):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    blue, orange, green, grey = "#2a6fbb", "#d9822b", "#3c9a5f", "#777777"

    # 1 error vs start (E0)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    x0 = [r["x0"] for r in e0["rows"]]
    ax.semilogy(x0, [abs(r["err"]) for r in e0["rows"]], "o-", color=blue, label="HM Fit (OLS configuration)")
    ps = [s for s in e0["precision_study"] if s["variant"] == "powell_xtol1e-12_ftol1e-15"]
    ax.semilogy([s["x0"] for s in ps], [abs(s["err"]) for s in ps], "s--", color=orange,
                label="same objective, Powell xtol 1e-12")
    ps = [s for s in e0["precision_study"] if s["variant"] == "powell_tight_closed_form_C"]
    ax.semilogy([s["x0"] for s in ps], [max(abs(s["err"]), 1e-16) for s in ps], "^:", color=green,
                label="closed-form C, Powell xtol 1e-12")
    ax.axhline(abs(e0["reference"]["ref_err"]), color=grey, lw=1, label="independent reference")
    ax.axhline(1e-8, color="k", lw=0.8, ls="--")
    ax.set_xlabel("initial log β"); ax.set_ylabel("|log β − 3|"); ax.legend(fontsize=7); ax.set_title("E0: noise-free recovery")
    fig.tight_layout(); fig.savefig(FIG / "e0_error_vs_start.png", dpi=150); plt.close(fig)

    # 2 objective profiles
    pr = e0["profile"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    axs[0].semilogy(pr["grid"], np.maximum(pr["F_ref"], 1e-32), color=blue, label="reference")
    axs[0].semilogy(pr["grid"], np.maximum(pr["F_prod"], 1e-32), color=orange, ls="--", label="HM Fit objective")
    axs[0].set_xlabel("log β"); axs[0].set_ylabel("F = ||A − C E||²"); axs[0].legend(fontsize=7)
    axs[0].set_title("Full search interval")
    nr = np.array(pr["near"]) - 3.0
    axs[1].semilogy(nr, np.maximum(pr["F_ref_near"], 1e-32), color=blue, label="reference")
    axs[1].semilogy(nr, np.maximum(pr["F_prod_near"], 1e-32), color=orange, ls="--", label="HM Fit objective")
    axs[1].set_xlabel("log β − 3"); axs[1].set_title("Near the minimum")
    fig.tight_layout(); fig.savefig(FIG / "objective_profile_e0.png", dpi=150); plt.close(fig)

    # 3 bias / SD / RMSE vs noise; SE vs SD
    sig = np.array([v["sigma"] for v in noise_sum.values()])
    st = [v["hmfit_converged"] for v in noise_sum.values()]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    b = np.array([s["bias"] for s in st]); ci = np.array([s["bias_ci95"] for s in st])
    axs[0].errorbar(sig, b, yerr=[b - ci[:, 0], ci[:, 1] - b], fmt="o-", color=blue, capsize=3)
    axs[0].axhline(0, color="k", lw=0.8); axs[0].set_xscale("log")
    axs[0].set_xlabel("σ (AU)"); axs[0].set_ylabel("bias of log β (95 % CI)"); axs[0].set_title("Accuracy")
    axs[1].loglog(sig, [s["sd"] for s in st], "o-", color=blue, label="empirical SD")
    axs[1].loglog(sig, [s["rmse"] for s in st], "x:", color=grey, label="RMSE")
    axs[1].loglog(sig, [s["se_mean"] for s in st], "s--", color=orange, label="mean analytic SE (HM Fit)")
    axs[1].loglog(sig, [v["reference_full_jacobian"]["se_mean"] for v in noise_sum.values()], "^:", color=green,
                  label="mean SE, full VarPro Jacobian")
    axs[1].set_xlabel("σ (AU)"); axs[1].set_ylabel("log β"); axs[1].legend(fontsize=7); axs[1].set_title("Precision")
    fig.tight_layout(); fig.savefig(FIG / "noise_bias_precision.png", dpi=150); plt.close(fig)

    # 4 coverage vs noise
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    cols = {"68": blue, "90": green, "95": orange, "99": "#8e44ad"}
    for lev, c in cols.items():
        cov = np.array([s["coverage"][lev]["coverage"] for s in st])
        ci = np.array([s["coverage"][lev]["ci95"] for s in st])
        ax.errorbar(sig, cov, yerr=[cov - ci[:, 0], ci[:, 1] - cov], fmt="o-", color=c, capsize=3, label=f"{lev} %")
        ax.axhline(int(lev) / 100, color=c, lw=0.8, ls="--")
    ax.set_xscale("log"); ax.set_xlabel("σ (AU)"); ax.set_ylabel("observed coverage (Clopper–Pearson 95 %)")
    ax.set_title("Coverage of t(216) intervals with HM Fit SE"); ax.legend(fontsize=7, ncol=4)
    fig.tight_layout(); fig.savefig(FIG / "coverage_vs_noise.png", dpi=150); plt.close(fig)

    # 5 error histogram and standardized errors at 2e-4
    rs = [r for r in noise_rows if abs(r["sigma"] - 2e-4) < 1e-15 and converged(r)]
    err = np.array([r["err"] for r in rs]); z = err / np.array([r["se"] for r in rs])
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    axs[0].hist(err, bins=40, density=True, color=blue, alpha=0.7)
    xx = np.linspace(err.min(), err.max(), 200)
    axs[0].plot(xx, stats.norm(err.mean(), err.std(ddof=1)).pdf(xx), color="k", lw=1)
    axs[0].set_xlabel("log β − 3"); axs[0].set_title(f"Errors, σ = 2e-4 (n = {err.size})")
    axs[1].hist(z, bins=40, density=True, color=orange, alpha=0.7)
    zz = np.linspace(-4, 4, 200); axs[1].plot(zz, stats.t(216).pdf(zz), color="k", lw=1)
    axs[1].set_xlabel("(log β − 3) / SE"); axs[1].set_title("Standardized errors vs t(216)")
    stats.probplot(z, dist=stats.t(216), plot=axs[2]); axs[2].set_title("Q–Q vs t(216)")
    fig.tight_layout(); fig.savefig(FIG / "errors_hist_2e-4.png", dpi=150); plt.close(fig)

    # 6 spectra true vs recovered + residuals (noise-free E0 and one noisy fit)
    eps = U.true_eps()
    d0 = U.make_dataset(dict(kind="synthetic", design="A", log_beta=3.0, sigma=0.0, noise_seed=None))
    r1 = next(r for r in noise_rows if abs(r["sigma"] - 2e-4) < 1e-15 and r["rep"] == 0)
    d1 = U.make_dataset(r1["data_spec"])
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, d, k, title in ((axs[0], d0, e0["rows"][0]["log_beta"], "noise-free (start 0.10)"),
                            (axs[1], d1, r1["log_beta"], "σ = 2e-4, realization 0")):
        C, E, R = U.Reference(d["y"], d["c_tot"]).solve(k)
        for i, (lab, c) in enumerate(zip(("H", "G", "HG"), (blue, green, orange))):
            ax.plot(U.WL, eps[i], color=c, lw=1.5, label=f"{lab} true")
            ax.plot(U.WL, E[i], "o", color=c, ms=3, label=f"{lab} recovered")
        ax.set_xlabel("nm"); ax.set_ylabel("ε (M⁻¹ cm⁻¹)"); ax.set_title(title)
    axs[0].legend(fontsize=6, ncol=2)
    C, E, R = U.Reference(d1["y"], d1["c_tot"]).solve(r1["log_beta"])
    im = axs[2].imshow(R, aspect="auto", cmap="RdBu_r", vmin=-6e-4, vmax=6e-4,
                       extent=[U.WL[0], U.WL[-1], 10.5, 0.5])
    fig.colorbar(im, ax=axs[2]); axs[2].set_xlabel("nm"); axs[2].set_ylabel("point")
    axs[2].set_title("Residuals, σ = 2e-4 realization 0")
    fig.tight_layout(); fig.savefig(FIG / "spectra_and_residuals.png", dpi=150); plt.close(fig)

    # 7 dependence on log beta
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for design, c in (("A", blue), ("B", orange), ("B-SNR", green)):
        lbs, med, lo, hi, sds, ses, cov = [], [], [], [], [], [], []
        for lb in U.DEP_LOGB:
            d = dep_sum.get(f"{design}/{lb:g}")
            if not d or "noisy" not in d:
                continue
            s = d["noisy"]["hmfit_converged"]
            rows = d["noisy"]
            lbs.append(lb)
            if s.get("n", 0) > 1:
                med.append(lb + s["bias"]); sds.append(s["sd"]); ses.append(s.get("se_mean", np.nan))
                cov.append(s.get("coverage", {}).get("95", {}).get("coverage", np.nan))
            else:
                med.append(np.nan); sds.append(np.nan); ses.append(np.nan); cov.append(np.nan)
            del rows
        axs[0].errorbar(lbs, med, yerr=sds, fmt="o-", color=c, capsize=3, label=design)
        axs[1].semilogy(lbs, sds, "o-", color=c, label=f"{design} SD")
        axs[1].semilogy(lbs, ses, "s--", color=c, alpha=0.6, label=f"{design} mean SE")
        axs[2].plot(lbs, cov, "o-", color=c, label=design)
    axs[0].plot([1, 7], [1, 7], color="k", lw=0.8); axs[0].set_xlabel("true log β")
    axs[0].set_ylabel("mean recovered (± SD), converged fits"); axs[0].legend(fontsize=7)
    axs[1].set_xlabel("true log β"); axs[1].legend(fontsize=6, ncol=2); axs[1].set_title("SD and SE")
    axs[2].axhline(0.95, color="k", lw=0.8, ls="--"); axs[2].set_ylim(0, 1.02)
    axs[2].set_xlabel("true log β"); axs[2].set_title("95 % coverage (converged fits)")
    fig.tight_layout(); fig.savefig(FIG / "dependence_on_log_beta.png", dpi=150); plt.close(fig)

    # 8 noiseless profiles for the dependence systems
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, design in zip(axs, ("A", "B")):
        for lb in U.DEP_LOGB:
            h, g = U.design_totals(design, lb)
            d = dict(U.make_dataset(dict(kind="synthetic", design=design, log_beta=lb, sigma=0.0, noise_seed=None)))
            ref = U.Reference(d["y"], d["c_tot"])
            grid = np.linspace(-1, 9, 401)
            F = np.array([ref.F(x) for x in grid])
            ax.semilogy(grid, np.maximum(F / max(F.max(), 1e-300), 1e-30), label=f"log β = {lb:g}")
        ax.set_title(f"Design {design}: normalized noise-free profile"); ax.set_xlabel("log β")
    axs[0].set_ylabel("F / max F"); axs[1].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(FIG / "dependence_profiles.png", dpi=150); plt.close(fig)

    # 9 comparison with the previous campaign
    fig, ax = plt.subplots(figsize=(7, 3.6))
    comps = ["C0", "C1", "C2", "C3", "C4r", "C4"]
    data = []
    by = {}
    for r in cmp_rows:
        by.setdefault(r["component"], []).append(r)
    hist = json.loads((U.ROOT / "validation/results/dimensionless_acceptance_confirmatory.json").read_text())["rows"]
    for c in comps:
        if c == "C4":
            data.append([float(h["log_beta_error"]) for h in hist if float(h.get("alpha", 0)) == 0.0])
        else:
            data.append([r["err"] for r in by.get(c, []) if r.get("hm_ok")])
    ax.boxplot(data, tick_labels=comps, showfliers=True)
    ax.axhline(0, color="k", lw=0.8); ax.set_ylabel("log β error")
    ax.set_title("Seeds 1001–1060: C0 ideal → C3 raw; C4r/C4 historical processing")
    fig.tight_layout(); fig.savefig(FIG / "comparison_previous_campaign.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------------------
def flat(row, keys=None):
    out = {}
    for k, v in row.items():
        if k in ("data_spec", "A", "audit", "boot_q", "E_rel_err_per_species", "bounds", "init_seed", "boot_seed"):
            continue
        if isinstance(v, (list, dict)):
            v = json.dumps(v)
        out[k] = v
    return out


def main():
    import pandas as pd
    audit = json.loads((OUT / "audit.json").read_text())
    e0 = json.loads((OUT / "e0.json").read_text())
    xl = json.loads((OUT / "xlsx.json").read_text()) if (OUT / "xlsx.json").exists() else {}
    noise = U.load("noise")
    ms = U.load("multistart")
    boot = U.load("bootstrap")
    dep = U.load("dependence")
    cmp_ = U.load("compare")
    summary = {
        "provenance": U.provenance(),
        "counts": {"noise": len(noise), "multistart": len(ms), "bootstrap": len(boot), "dependence": len(dep),
                   "compare": len(cmp_)},
        "noise": summarize_noise(noise) if noise else {},
        "multistart": summarize_multistart(ms, noise) if ms else {},
        "bootstrap": summarize_bootstrap(boot) if boot else {},
        "dependence": summarize_dependence(dep) if dep else {},
        "compare": summarize_compare(cmp_) if cmp_ else {},
    }
    (OUT / "summary.json").write_text(json.dumps(U._clean(summary), indent=1))
    cards = experiment_cards(audit, e0)
    (OUT / "experiment_cards.json").write_text(json.dumps(U._clean(cards), indent=1))
    for name, rows in (("noise", noise), ("multistart", ms), ("bootstrap", boot), ("dependence", dep),
                       ("compare", cmp_), ("e0", e0["rows"])):
        if rows:
            big = len(rows) > 1000
            pd.DataFrame([flat(r) for r in rows]).to_csv(OUT / f"{name}.csv{'.gz' if big else ''}", index=False)
    with pd.ExcelWriter(OUT / "summary.xlsx", engine="openpyxl") as w:
        pd.DataFrame([{"field": k, **{c["experiment"]: c.get(k) for c in cards}}
                      for k in sorted({k for c in cards for k in c})]).astype(str) \
            .to_excel(w, sheet_name="experiment_cards", index=False)
        pd.DataFrame([flat(r) for r in e0["rows"]]).to_excel(w, sheet_name="E0", index=False)
        pd.DataFrame(e0["precision_study"]).to_excel(w, sheet_name="E0_precision", index=False)
        nrows = []
        for k, v in summary["noise"].items():
            s = v["hmfit_converged"]
            nrows.append({"sigma": v["sigma"], **v["attempts"], "bias": s["bias"], "bias_ci_lo": s["bias_ci95"][0],
                          "bias_ci_hi": s["bias_ci95"][1], "sd": s["sd"], "rmse": s["rmse"],
                          "se_mean": s["se_mean"], "se_median": s["se_median"], "se_mean_over_sd": s["se_mean_over_sd"],
                          **{f"cov{lev}": s["coverage"][lev]["coverage"] for lev in ("68", "90", "95", "99", "pm2SE")},
                          "cov95_all_attempts": v["hmfit_all_attempts_coverage95"]["coverage"],
                          "ref_full_se_mean": v["reference_full_jacobian"]["se_mean"],
                          "ref_full_cov95": v["reference_full_jacobian"]["coverage"]["95"]["coverage"],
                          "hm_vs_ref_max_abs_diff": v["hm_vs_reference"]["max_abs_logbeta_diff"],
                          "E_rel_err_median": v["E_rel_err_median"]})
        pd.DataFrame(nrows).to_excel(w, sheet_name="noise", index=False)
        drows = []
        for k, v in summary["dependence"].items():
            row = {"system": k, "H_tot_M": v["H_tot_M"], "max_absorbance": v["max_absorbance"], "sigma": v["sigma"]}
            if "noiseless" in v:
                row.update({f"nl_{a}": b for a, b in v["noiseless"].items() if not isinstance(b, list)})
            if "noisy" in v:
                s = v["noisy"]["hmfit_converged"]
                row.update({"at_bound": v["noisy"]["attempts"]["at_bound"],
                            "converged": v["noisy"]["attempts"]["converged"],
                            "bias": s.get("bias"), "sd": s.get("sd"), "rmse": s.get("rmse"), "se_mean": s.get("se_mean"),
                            "cov95": s.get("coverage", {}).get("95", {}).get("coverage"),
                            "cov95_all": v["noisy"]["hmfit_all_attempts_coverage95"]["coverage"]})
            drows.append(row)
        pd.DataFrame(drows).to_excel(w, sheet_name="dependence", index=False)
        crows = []
        for c, v in summary["compare"].get("components", {}).items():
            s = v["all"]
            crows.append({"component": c, **v["attempts"], "bias": s.get("bias"), "sd": s.get("sd"),
                          "rmse": s.get("rmse"), "se_mean": s.get("se_mean"),
                          "cov_pm2SE": s.get("coverage", {}).get("pm2SE", {}).get("coverage"),
                          "cov95_t": s.get("coverage", {}).get("95", {}).get("coverage"),
                          "abs_err_le_0.05": v["abs_err_le_0.05_fraction"],
                          "E_rel_err_median": v["E_rel_err_median"], "E_equiv_rel_err_median": v["E_equiv_rel_err_median"]})
        pd.DataFrame(crows).to_excel(w, sheet_name="compare", index=False)
        pd.DataFrame([{"pair": k, **v} for k, v in summary["compare"].get("paired", {}).items()]) \
            .to_excel(w, sheet_name="compare_paired", index=False)
        if summary["bootstrap"]:
            pd.DataFrame([{k: (json.dumps(v) if isinstance(v, dict) else v)
                           for k, v in summary["bootstrap"].items()}]).to_excel(w, sheet_name="bootstrap", index=False)
        if summary["multistart"]:
            pd.DataFrame([{"sigma": k, **v} for k, v in summary["multistart"].items()]) \
                .to_excel(w, sheet_name="multistart", index=False)
        if xl:
            pd.DataFrame([{"file": k, **{a: b for a, b in v["hmfit_from_start_1.0"].items() if not isinstance(b, (list, dict))}}
                          for k, v in xl.items()]).to_excel(w, sheet_name="gui_examples", index=False)
    figures(e0, summary["noise"], noise, summary["dependence"], cmp_, summary["compare"], summary["bootstrap"])
    print("report written to", OUT)


if __name__ == "__main__":
    main()
