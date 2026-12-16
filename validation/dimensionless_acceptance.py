"""P1.4 positive scientific acceptance of the dimensionless_v1 convention.

Pre-registered protocol (docs/SCIENTIFIC_ACCEPTANCE.md, committed before the
calibration and confirmatory phases were run). Three disjoint data sets from
the golden generator (1:1 host-guest, log beta 3, 10 points, 31 channels,
noise 2e-4, drift; validation/pre_thermo_spectro_ablation.generate):

  development   seeds 1, 2, 3 (the golden seeds; used while developing)
  calibration   seeds 101..140  -> chooses alpha~ by the pre-registered rule
  confirmatory  seeds 1001..1060 -> evaluated once, with the chosen alpha~

Estimator: the enhanced preprocessing (range baseline 450-600 nm, 'std'
weighting, soft_bound, relative delta 0.005) with
weight_regularization_mode = 'dimensionless_v1', mu~ = 1e-2.

    python -m validation.dimensionless_acceptance development
    python -m validation.dimensionless_acceptance calibration
    python -m validation.dimensionless_acceptance confirmatory

Each phase writes validation/results/dimensionless_acceptance_<phase>.json;
confirmatory reads alpha~ from the calibration result and refuses to run
without it.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from validation.pre_thermo_spectro_ablation import (  # noqa: E402
    ENHANCED, NOISE_SD, _quiet, base_config, generate, metrics, write_xlsx)
from hmfit_core import run_spectroscopy  # noqa: E402

RESULTS = ROOT / "validation" / "results"
MU_TILDE = 1e-2
ALPHA_GRID = [0.0, 1e-16, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-8]
SEEDS = {"development": [1, 2, 3],
         "calibration": list(range(101, 141)),
         "confirmatory": list(range(1001, 1061))}
TAIL_NOISE = 1.5e-3

# ---- pre-registered calibration rule --------------------------------------
# paired shift d = log beta(alpha~) - log beta(0) on the same data set
CAL_MAX_MEAN_SHIFT = 0.005
CAL_MAX_P95_SHIFT = 0.01

# ---- pre-registered confirmatory criteria ---------------------------------
# 'low noise' = data sets without the extra tail noise (well identified,
# noise 2e-4 everywhere): the 0.05 target of the brief applies to them only.
# Noise-normalized RMS uses the known noise RMS of each data set.
CRITERIA = {
    "1_low_noise_recovery_fraction_abs_err_le_0.05": 0.95,   # >=
    "2a_low_noise_abs_mean_err_le": 0.02,
    "2b_abs_mean_paired_shift_le": 0.005,               # regularization alone, all sets
    "2c_p95_abs_paired_shift_le": 0.01,
    "3_median_rms_vs_raw_over_noise_le": 1.5,
    "4_median_rms_vs_noiseless_over_noise_le": 1.0,
    "5_median_reported_rms_over_noise_le": 1.5,
    "6a_low_noise_median_spectral_rel_rmse_le": 0.02,
    "6b_median_paired_spectral_ratio_le": 1.05,
    "7_median_abs_residual_lag1_le": 0.4,
    "8_mass_balance_valid_fraction": 1.0,             # ==
    "9_constant_at_bound_fraction": 0.0,              # ==
    "10_inner_verified_fraction": 1.0,                # ==
    "11_identifiable_fraction": 1.0,                  # ==
    "12_no_unvalidated_uncertainty_claim_fraction": 1.0,  # ==
    "unit_invariance_max_abs_shift": 1e-6,
}


def noise_rms(data):
    tail = float(data.get("tail_noise", 0.0))
    frac = float(np.mean(data["tail"]))
    return float(np.sqrt(NOISE_SD ** 2 + frac * tail ** 2))


def dataset(seed):
    tail = TAIL_NOISE if seed % 2 else 0.0
    unit = (0, 3, 6)[seed % 3]
    return tail, unit


def fit(data, alpha, tmp):
    path = Path(tmp) / "case.xlsx"
    write_xlsx(data, path)
    cfg = base_config(path, data["unit_power"])
    cfg.update(ENHANCED)
    cfg.update(weight_regularization_mode="dimensionless_v1", mu=MU_TILDE, alpha_smooth=alpha)
    t0 = time.perf_counter()
    out = _quiet(run_spectroscopy, cfg)
    if not out.get("success"):
        return {"alpha": alpha, "error": str(out.get("error"))}
    cfg_eff = dict(cfg, mu=0.0, alpha_smooth=0.0)  # metrics() penalty terms are not used here
    row = metrics(out, data, cfg_eff)
    ed = out["export_data"]
    status = ed.get("scientific_status") or {}
    scale = ed.get("regularization_scale") or {}
    se = np.asarray(ed.get("SE_log10K", [np.nan]), float).ravel()
    row.update(
        alpha=alpha, seconds=time.perf_counter() - t0,
        mass_balance_valid=status.get("mass_balance_valid"),
        scientific_status=status.get("scientific_status"),
        uncertainty_status=status.get("uncertainty_status"),
        se_log10k=float(se[0]) if se.size else float("nan"),
        effective_rank=scale.get("effective_rank"), n_species=scale.get("n_species"),
        rho_alpha=scale.get("rho_alpha"), rho_alpha_weak=scale.get("rho_alpha_weak"),
        penalized_fit_change=scale.get("penalized_fit_change"),
        spectral_attenuation_species=scale.get("spectral_attenuation_species"),
        regularization=ed.get("regularization"),
    )
    return row


def run_phase(phase, alphas, tmp):
    rows = []
    for seed in SEEDS[phase]:
        tail, unit = dataset(seed)
        data = generate(seed, tail, unit_power=unit)
        data["tail_noise"] = tail
        for a in alphas:
            r = fit(data, a, tmp)
            r.update(seed=seed, tail_noise=tail, unit_power=unit, noise_rms=noise_rms(data))
            rows.append(r)
            print(f"{phase} seed {seed} unit {unit} alpha~ {a:g}: "
                  f"err {r.get('log_beta_error', float('nan')):+.4f} inner {r.get('inner_status')}",
                  flush=True)
    return rows


def _by(rows, alpha):
    return {r["seed"]: r for r in rows if r["alpha"] == alpha and "error" not in r}


def paired(rows, alpha):
    base, cur = _by(rows, 0.0), _by(rows, alpha)
    seeds = sorted(set(base) & set(cur))
    shift = np.array([cur[s]["log_beta"] - base[s]["log_beta"] for s in seeds])
    ratio = np.array([cur[s]["spectral_rel_rmse"] / base[s]["spectral_rel_rmse"] for s in seeds])
    return seeds, shift, ratio


def calibrate(rows):
    table = []
    admissible = []
    for a in ALPHA_GRID:
        seeds, shift, ratio = paired(rows, a)
        cur = _by(rows, a)
        failures = len(SEEDS["calibration"]) - len(cur)
        entry = {"alpha": a, "n": len(seeds), "fit_failures": failures,
                 "mean_shift": float(shift.mean()) if a else 0.0,
                 "p95_abs_shift": float(np.quantile(np.abs(shift), 0.95)) if a else 0.0,
                 "median_spectral_rel_rmse": float(np.median([cur[s]["spectral_rel_rmse"] for s in seeds])),
                 "median_spectral_ratio": float(np.median(ratio)) if a else 1.0,
                 "inner_verified": int(sum(cur[s]["inner_status"] == "verified" for s in seeds))}
        entry["admissible"] = bool(failures == 0 and abs(entry["mean_shift"]) <= CAL_MAX_MEAN_SHIFT
                                   and entry["p95_abs_shift"] <= CAL_MAX_P95_SHIFT)
        table.append(entry)
        if entry["admissible"]:
            admissible.append(entry)
    # minimum median spectral error among admissible; ties (within 1 %) -> smaller alpha
    best = min(e["median_spectral_rel_rmse"] for e in admissible)
    chosen = min(e["alpha"] for e in admissible if e["median_spectral_rel_rmse"] <= 1.01 * best)
    return table, chosen


def confirm(rows, alpha):
    cur = list(_by(rows, alpha).values())
    seeds, shift, ratio = paired(rows, alpha)
    n = len(cur)
    err = np.array([r["log_beta_error"] for r in cur])
    low = [r for r in cur if r["tail_noise"] == 0.0]
    err_low = np.array([r["log_beta_error"] for r in low])
    smoothing = alpha > 0
    values = {
        "1_low_noise_recovery_fraction_abs_err_le_0.05": float(np.mean(np.abs(err_low) <= 0.05)),
        "2a_low_noise_abs_mean_err_le": float(abs(err_low.mean())),
        "2b_abs_mean_paired_shift_le": float(abs(shift.mean())) if smoothing else 0.0,
        "2c_p95_abs_paired_shift_le": float(np.quantile(np.abs(shift), 0.95)) if smoothing else 0.0,
        "3_median_rms_vs_raw_over_noise_le": float(np.median([r["rms_vs_raw_data"] / r["noise_rms"] for r in cur])),
        "4_median_rms_vs_noiseless_over_noise_le": float(
            np.median([r["rms_vs_noiseless_signal"] / r["noise_rms"] for r in cur])),
        "5_median_reported_rms_over_noise_le": float(np.median([r["rms_reported"] / r["noise_rms"] for r in cur])),
        "6a_low_noise_median_spectral_rel_rmse_le": float(np.median([r["spectral_rel_rmse"] for r in low])),
        "6b_median_paired_spectral_ratio_le": float(np.median(ratio)) if smoothing else 1.0,
        "7_median_abs_residual_lag1_le": float(np.median([abs(r["residual_lag1"]) for r in cur])),
        "8_mass_balance_valid_fraction": float(np.mean([r["mass_balance_valid"] is True for r in cur])),
        "9_constant_at_bound_fraction": float(np.mean([bool(r["k_at_bound"]) for r in cur])),
        "10_inner_verified_fraction": float(np.mean([r["inner_status"] == "verified" for r in cur])),
        "11_identifiable_fraction": float(np.mean([r["effective_rank"] == r["n_species"]
                                                   and np.isfinite(r["se_log10k"]) for r in cur])),
        # the estimator is constrained (soft_bound): no fit may present the
        # analytic SE as validated
        "12_no_unvalidated_uncertainty_claim_fraction": float(np.mean([
            r["uncertainty_status"] in ("not_validated_for_constrained_smoothed_estimator", "not_available")
            for r in cur])),
    }
    passed = {}
    for key, limit in CRITERIA.items():
        if key == "unit_invariance_max_abs_shift":
            continue
        v = values[key]
        if key.startswith("1_low"):
            passed[key] = v >= limit
        elif key.endswith("_fraction") and not key.startswith("9_"):
            passed[key] = v == limit
        elif key.startswith("9_"):
            passed[key] = v == limit
        else:
            passed[key] = v <= limit
    informative = {
        "n_fits": n, "fit_failures": len(SEEDS["confirmatory"]) - n,
        "mean_err": float(err.mean()), "sd_err": float(err.std(ddof=1)),
        "tail_noise_mean_err": float(np.mean([r["log_beta_error"] for r in cur if r["tail_noise"] > 0])),
        "tail_noise_fraction_abs_err_le_0.05": float(np.mean([abs(r["log_beta_error"]) <= 0.05
                                                              for r in cur if r["tail_noise"] > 0])),
        "max_abs_err": float(np.abs(err).max()),
        "fraction_abs_err_le_2se": float(np.mean([abs(r["log_beta_error"]) <= 2 * r["se_log10k"] for r in cur])),
        "median_se": float(np.median([r["se_log10k"] for r in cur])),
        "uncertainty_status": sorted({str(r["uncertainty_status"]) for r in cur}),
        "scientific_status": sorted({str(r["scientific_status"]) for r in cur}),
    }
    return values, passed, informative


def unit_invariance(alpha, tmp, seeds=(1001, 1002, 1003, 1004)):
    shifts = []
    for seed in seeds:
        tail, _ = dataset(seed)
        ks = [fit(generate(seed, tail, unit_power=p), alpha, tmp)["log_beta"] + p for p in (0, 3, 6)]
        shifts.append(max(ks) - min(ks))
    return float(max(shifts))


def provenance():
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                    capture_output=True, text=True).stdout.strip())
    except Exception:
        rev, dirty = None, None
    return {"git_head": rev, "worktree_dirty": dirty, "python": platform.python_version(),
            "numpy": np.__version__}


def main(argv):
    phase = argv[1] if len(argv) > 1 else "development"
    if phase not in SEEDS:
        raise SystemExit(f"unknown phase {phase}")
    out = {"phase": phase, "protocol": "docs/SCIENTIFIC_ACCEPTANCE.md", "seeds": SEEDS[phase],
           "mu_tilde": MU_TILDE, "provenance": provenance()}
    with tempfile.TemporaryDirectory() as tmp:
        if phase in ("development", "calibration"):
            rows = run_phase(phase, ALPHA_GRID, tmp)
            out["rows"] = rows
            if phase == "calibration":
                table, chosen = calibrate(rows)
                out.update(alpha_grid=ALPHA_GRID, rule={"max_mean_shift": CAL_MAX_MEAN_SHIFT,
                                                       "max_p95_abs_shift": CAL_MAX_P95_SHIFT},
                           table=table, alpha_tilde_chosen=chosen)
                print(json.dumps(table, indent=1), "\nchosen alpha~", chosen)
        else:
            cal_path = RESULTS / "dimensionless_acceptance_calibration.json"
            if not cal_path.exists():
                raise SystemExit("run the calibration phase first")
            chosen = json.loads(cal_path.read_text())["alpha_tilde_chosen"]
            alphas = sorted({0.0, chosen})
            rows = run_phase(phase, alphas, tmp)
            values, passed, informative = confirm(rows, chosen)
            values["unit_invariance_max_abs_shift"] = unit_invariance(chosen, tmp)
            passed["unit_invariance_max_abs_shift"] = (
                values["unit_invariance_max_abs_shift"] <= CRITERIA["unit_invariance_max_abs_shift"])
            out.update(alpha_tilde=chosen, rows=rows, criteria=CRITERIA, values=values, passed=passed,
                       accepted=bool(all(passed.values())), informative=informative)
            print(json.dumps({"values": values, "passed": passed, "informative": informative}, indent=1))
            print("ACCEPTED" if out["accepted"] else "NOT ACCEPTED")
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"dimensionless_acceptance_{phase}.json"
    path.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv)
