"""Audit of the fundamental spectroscopic estimator without spectral processing.

Brief: docs/UNPROCESSED_SPECTROSCOPY_AUDIT.md. Diagnostic only: no production
code, tolerance, default, golden reference or acceptance test is changed.

HM Fit is run through its public entry point (``run_spectroscopy``) on GUI
compatible XLSX files, with the configuration that the audit established to
be ordinary least squares (``OLS_CONFIG``; see the 'audit' phase). The data
are generated independently of HM Fit's equilibrium engine (closed-form 1:1
speciation, checked against 50-digit arithmetic), and an independent
variable-projection reference estimator (closed-form C, SVD least squares, a
grid + Brent + Gauss-Newton 1-D minimization) is run on the same matrices.

The true constant is never used to start, bound, stop or select a fit; it is
used only to score finished fits.

Phases (each appends to validation/results/unprocessed_spectroscopy/raw/
<phase>.jsonl and resumes from it):

    audit        effective-condition audit of the OLS configuration (Phase 1)
    e0           noise-free recovery from 12 starts + precision study (3, 4)
    noise        7 noise levels, 1000/300 realizations (5)
    multistart   repeated starts on a subsample of 'noise' data sets (5)
    bootstrap    residual-bootstrap full refits on a subsample (5)
    dependence   log beta 1..7, designs A / B / B-SNR (6)
    compare      paired C0-C3 and C4 control on seeds 1001-1060 (7)
    xlsx         GUI example workbooks (8)
    report       tables, JSON/CSV/XLSX summaries and figures (9)

Run:  .venv/bin/python -m validation.unprocessed_spectroscopy all --workers 28
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "validation" / "results" / "unprocessed_spectroscopy"
RAW = OUT / "raw"

# ---------------------------------------------------------------------------
# System and configuration
# ---------------------------------------------------------------------------
WL = np.arange(240.0, 600.0 + 1e-9, 12.0)            # 31 channels, 12 nm
assert WL.size == 31
N_POINTS = 10
H_TOT = 1.0e-3
G_MAX = 2.0e-3
LOG_BETA_TRUE = 3.0
BANDS = ((265.0, 1200.0, 22.0), (320.0, 800.0, 26.0), (350.0, 1600.0, 30.0))
E0_STARTS = (0.10, 0.50, 1.00, 1.50, 2.00, 2.50, 3.50, 4.00, 4.50, 5.00, 5.50, 5.90)
NOISE_LEVELS = (1e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3)
NOISE_REPS = {2e-4: 1000}
NOISE_REPS_DEFAULT = 300
SEED_BASE = 7_202_612   # reserved for this audit; previous campaigns used 1..3, 101..140, 1001..1060
DEP_LOGB = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0)
DEP_BOUNDS = (-1.0, 9.0)
DEP_SIGMA = 2e-4
DEP_REPS = 300
DEP_NOISELESS_STARTS = 8
MS_SUBSAMPLE = {2e-4: 50}
MS_SUBSAMPLE_DEFAULT = 20
BOOT_DATASETS = 100
BOOT_B = 200
BOOT_SIGMA = 2e-4
CONFIRMATORY_SEEDS = tuple(range(1001, 1061))
DRIFT_COEF_M = np.array([20.0, -15.0, 5.0])         # drift = C @ coef (M units)

#: requested scientific configuration (Phase 1). Every option is explicit.
OLS_CONFIG = dict(
    baseline_mode="off", weighting_mode="none", weighting_normalize=True, weighting_power=1.0,
    efa_enabled=False, efa_eigenvalues=0,
    eps_solver_mode="soft_penalty", mu=0.0, delta_mode="off", delta_rel=0.01, alpha_smooth=0.0,
    weight_regularization_mode="legacy", weights_matrix=None,
    channels_raw="All", channels_mode="all", channels_resolved=[],
    multi_start_runs=1, multi_start_seeds=None,
    model_settings="Free", algorithm="Newton-Raphson", optimizer="powell",
    non_abs_species=[], show_stability_diagnostics=False, render_graphs=False,
)
#: the historical 'enhanced' estimator of the confirmatory campaign (C4 control)
HIST_CONFIG = dict(baseline_mode="range", baseline_start=450.0, baseline_end=600.0,
                   baseline_auto_quantile=0.20, weighting_mode="std", weighting_power=1.0,
                   weighting_normalize=True, eps_solver_mode="soft_bound", mu=1e-2,
                   delta_mode="relative", delta_rel=0.005, alpha_smooth=0.0,
                   weight_regularization_mode="dimensionless_v1")


def true_eps(wl=WL):
    return np.vstack([a * np.exp(-((wl - c) ** 2) / (2 * s ** 2)) for c, a, s in BANDS])


# ---------------------------------------------------------------------------
# Independent 1:1 speciation (no HM Fit code)
# ---------------------------------------------------------------------------
def conc_1to1(h_tot, g_tot, log_beta):
    """[H], [G], [HG] of H + G <-> HG; closed form, stable in every regime.

    HG = 2 Ht Gt / (S + sqrt(S^2 - 4 Ht Gt)), S = Ht + Gt + 1/K (no
    cancellation). The free concentrations come from their own quadratics,
    each with the sign-aware root (no cancellation), instead of Ht - HG when
    HG ~ Ht. Works with a complex log_beta (complex-step derivatives).
    """
    h_tot = np.asarray(h_tot, dtype=float)
    g_tot = np.asarray(g_tot, dtype=float)
    K = 10.0 ** log_beta
    S = h_tot + g_tot + 1.0 / K
    hg = 2.0 * h_tot * g_tot / (S + np.sqrt(S * S - 4.0 * h_tot * g_tot))

    def free(t_self, t_other):
        # K x^2 + b x - t_self = 0, b = 1 + K (t_other - t_self)
        b = 1.0 + K * (t_other - t_self)
        disc = np.sqrt(b * b + 4.0 * K * t_self)
        pos = np.real(b) >= 0
        with np.errstate(divide="ignore", invalid="ignore"):
            x_pos = 2.0 * t_self / (b + disc)
            x_neg = (disc - b) / (2.0 * K)
        return np.where(pos, x_pos, x_neg)

    h = free(h_tot, g_tot)
    g = free(g_tot, h_tot)
    h = np.where(h_tot == 0, 0.0, h)
    g = np.where(g_tot == 0, 0.0, g)
    return np.column_stack([h, g, hg])


def conc_mp(h_tot, g_tot, log_beta, dps=50):
    """50-digit reference of the same equilibrium (standard-library decimal)."""
    from decimal import Decimal as D, localcontext
    rows = []
    with localcontext() as ctx:
        ctx.prec = dps
        K = D(10) ** D(repr(float(log_beta)))
        for ht, gt in zip(h_tot, g_tot):
            ht, gt = D(repr(float(ht))), D(repr(float(gt)))
            S = ht + gt + 1 / K
            hg = 2 * ht * gt / (S + (S * S - 4 * ht * gt).sqrt())
            rows.append((ht - hg, gt - hg, hg))
    return rows


def mp_check(h_tot, g_tot, log_beta, C):
    """Max relative error of C against 50 digits, and max relative balance error."""
    from decimal import Decimal as D, localcontext
    ref = conc_mp(h_tot, g_tot, log_beta)
    err = 0.0
    with localcontext() as ctx:
        ctx.prec = 50
        for row, rrow in zip(C, ref):
            for x, r in zip(row, rrow):
                if r != 0:
                    err = max(err, float(abs((D(repr(float(x))) - r) / r)))
                elif x != 0:
                    err = float("inf")
    bal_h = np.abs(C[:, 0] + C[:, 2] - h_tot) / np.maximum(h_tot, 1e-300)
    bal_g = np.where(g_tot > 0, np.abs(C[:, 1] + C[:, 2] - g_tot) / np.maximum(g_tot, 1e-300), np.abs(C[:, 1] + C[:, 2]))
    return float(err), float(max(bal_h.max(), bal_g.max()))


# ---------------------------------------------------------------------------
# Data sets
# ---------------------------------------------------------------------------
def design_totals(design, log_beta):
    """Totals (M). 'A': fixed 1e-3 / 0..2e-3. 'B': K Htot = 1, same equivalents."""
    if design == "A":
        h = H_TOT
    elif design in ("B", "B-SNR"):
        h = 10.0 ** (-log_beta)
    else:
        raise ValueError(design)
    return np.full(N_POINTS, h), np.linspace(0.0, 2.0 * h, N_POINTS)


def make_dataset(spec):
    """Deterministic data set from a JSON-able spec.

    kind 'synthetic': design, log_beta, sigma, noise_seed (None -> noise-free).
    kind 'golden': seed, components (C0..C3), as the golden generator of
    validation/pre_thermo_spectro_ablation.generate (same random draws, same
    order), but with the closed-form speciation instead of HM Fit's solver.
    """
    eps = true_eps()
    if spec["kind"] == "synthetic":
        lb = float(spec["log_beta"])
        h, g = design_totals(spec["design"], lb)
        C = conc_1to1(h, g, lb)
        signal = C @ eps
        y = signal.copy()
        noise = np.zeros_like(y)
        if spec.get("noise_seed") is not None and float(spec["sigma"]) > 0:
            rng = np.random.default_rng(np.random.SeedSequence(spec["noise_seed"]))
            noise = rng.normal(scale=float(spec["sigma"]), size=y.shape)
            y = y + noise
        return dict(wl=WL, y=y, c_tot=np.column_stack([h, g]), c_true=C, eps=eps, signal=signal,
                    noise=noise, drift=np.zeros(N_POINTS), unit_power=0, log_beta=lb,
                    eps_equiv=eps.copy())
    if spec["kind"] == "golden":
        seed, comp, p = int(spec["seed"]), spec["component"], int(spec["unit_power"])
        tail_sd = float(spec["tail_noise"])
        rng = np.random.default_rng(seed)
        h = np.full(N_POINTS, 1.0e-3)
        g = np.linspace(0.0, 2.0e-3, N_POINTS)
        C = conc_1to1(h, g, 3.0)
        wl = np.linspace(240.0, 600.0, 31)
        assert np.array_equal(wl, WL)
        signal = C @ eps
        drift = np.linspace(0.020, -0.010, N_POINTS)
        base_noise = rng.normal(scale=2.0e-4, size=signal.shape)
        tail = wl >= 450.0
        tail_noise = np.zeros_like(signal)
        if tail_sd > 0:
            tail_noise[:, tail] = rng.normal(scale=tail_sd, size=(N_POINTS, int(tail.sum())))
        y = signal.copy()
        if comp in ("C1", "C2", "C3"):
            y = y + base_noise
        if comp in ("C2", "C3"):
            y = y + tail_noise
        if comp == "C3":
            y = y + drift[:, None]
        s = 10.0 ** p
        use_drift = comp == "C3"
        return dict(wl=wl, y=y, c_tot=np.column_stack([h, g]) * s, c_true=C * s, eps=eps / s,
                    signal=signal, noise=y - signal - (drift[:, None] if use_drift else 0.0),
                    drift=drift if use_drift else np.zeros(N_POINTS), unit_power=p,
                    log_beta=3.0 - p,
                    eps_equiv=(eps + (DRIFT_COEF_M[:, None] if use_drift else 0.0)) / s)
    raise ValueError(spec["kind"])


def write_xlsx(data, path, truth=False, notes=None):
    import pandas as pd
    m = data["y"].shape[0]
    spec = pd.DataFrame(data["y"].T, index=data["wl"], columns=[f"p{i + 1}" for i in range(m)])
    spec.index.name = "nm"
    conc = pd.DataFrame({"H": data["c_tot"][:, 0], "G": data["c_tot"][:, 1]})
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        spec.to_excel(writer, sheet_name="Spectra", index=True)
        conc.to_excel(writer, sheet_name="Conc", index=False)
        if truth:
            # evaluation only: HM Fit reads the sheets selected in the GUI
            pd.DataFrame(data["eps"].T, index=data["wl"], columns=["eps_H", "eps_G", "eps_HG"]) \
                .rename_axis("nm").to_excel(writer, sheet_name="TRUE_absorptivities")
            pd.DataFrame(data["eps_equiv"].T, index=data["wl"], columns=["eps_H", "eps_G", "eps_HG"]) \
                .rename_axis("nm").to_excel(writer, sheet_name="TRUE_equiv_absorptivities")
            pd.DataFrame(data["c_true"], columns=["H_free", "G_free", "HG"]) \
                .to_excel(writer, sheet_name="TRUE_equilibrium_conc", index=False)
            pd.DataFrame((data["c_true"] @ data["eps"]).T, index=data["wl"],
                         columns=[f"p{i + 1}" for i in range(m)]) \
                .rename_axis("nm").to_excel(writer, sheet_name="TRUE_noiseless_absorbance")
            pd.DataFrame(data["noise"].T, index=data["wl"], columns=[f"p{i + 1}" for i in range(m)]) \
                .rename_axis("nm").to_excel(writer, sheet_name="TRUE_noise")
            pd.DataFrame({"drift": data["drift"]}).to_excel(writer, sheet_name="TRUE_drift", index=False)
            rows = [("model", "H + G <-> HG, beta = [HG]/([H][G])"),
                    ("log10_beta_true", data["log_beta"]),
                    ("concentration_unit", f"1e-{data['unit_power']} M" if data["unit_power"] else "M"),
                    ("path_length_cm", 1.0)] + list((notes or {}).items())
            pd.DataFrame(rows, columns=["field", "value"]).to_excel(writer, sheet_name="TRUE_parameters",
                                                                    index=False)


# ---------------------------------------------------------------------------
# Independent variable-projection reference estimator
# ---------------------------------------------------------------------------
class Reference:
    """min_{log beta} min_E ||Y - C(log beta) E||_F^2 with closed-form C."""

    def __init__(self, y, c_tot, unit_power=0):
        self.y = np.asarray(y, float)
        self.h = c_tot[:, 0] / 10.0 ** unit_power      # work in M; shift log beta
        self.g = c_tot[:, 1] / 10.0 ** unit_power
        self.p = int(unit_power)

    def C(self, lb):
        s = 10.0 ** self.p
        return conc_1to1(self.h, self.g, lb + self.p) * s

    def dC(self, lb, h=1e-20):
        s = 10.0 ** self.p
        return np.imag(conc_1to1(self.h, self.g, complex(lb + self.p, h))) * s / h

    def solve(self, lb):
        C = self.C(lb)
        E = np.linalg.lstsq(C, self.y, rcond=None)[0]
        R = self.y - C @ E
        return C, E, R

    def F(self, lb):
        return float(np.sum(self.solve(lb)[2] ** 2))

    def jacobians(self, lb):
        """Golub-Pereyra (full) and Kaufman derivatives of the projected residual."""
        C, E, R = self.solve(lb)
        dC = self.dC(lb)
        Cp = np.linalg.pinv(C)
        P = np.eye(C.shape[0]) - C @ Cp
        J1 = -P @ dC @ E                  # Kaufman term
        J2 = -Cp.T @ dC.T @ R             # second Golub-Pereyra term
        return C, E, R, J1 + J2, J1

    def fit(self, lo, hi, n_grid=None):
        n_grid = n_grid or int(round((hi - lo) / 0.01)) + 1
        grid = np.linspace(lo, hi, n_grid)
        F = np.array([self.F(x) for x in grid])
        i = int(np.argmin(F))
        interior_minima = int(np.sum((F[1:-1] < F[:-2]) & (F[1:-1] < F[2:])))
        from scipy.optimize import minimize_scalar
        a, b = grid[max(i - 1, 0)], grid[min(i + 1, n_grid - 1)]
        res = minimize_scalar(self.F, bounds=(a, b), method="bounded",
                              options={"xatol": 1e-12, "maxiter": 500})
        x = float(res.x)
        fx = self.F(x)
        gn_steps = 0
        for _ in range(30):                               # Gauss-Newton polish
            _, _, R, J, _ = self.jacobians(x)
            jj = float(np.sum(J * J))
            if jj <= 0:
                break
            step = -float(np.sum(J * R)) / jj
            xn = min(max(x + step, lo), hi)
            fn = self.F(xn)
            if fn > fx * (1 + 1e-12) + 1e-300:
                break
            gn_steps += 1
            done = abs(xn - x) < 1e-15 * max(1.0, abs(x))
            x, fx = xn, fn
            if done:
                break
        C, E, R, J, Jk = self.jacobians(x)
        nobs = self.y.size
        rank_c = int(np.linalg.matrix_rank(C))
        dof = nobs - rank_c * self.y.shape[1] - 1
        s2 = fx / dof
        sv_c = np.linalg.svd(C, compute_uv=False)
        # joint Jacobian of vec(C E) wrt (log beta, E): rank / effective dof
        dCE = (self.dC(x) @ E).ravel(order="F")
        Jj = np.hstack([dCE[:, None], np.kron(np.eye(self.y.shape[1]), C)])
        sv_j = np.linalg.svd(Jj, compute_uv=False)
        rank_j = int(np.sum(sv_j > sv_j[0] * max(Jj.shape) * np.finfo(float).eps))
        return dict(
            log_beta=x, F=fx, rms=math.sqrt(fx / nobs), E=E, C=C, R=R,
            grid_argmin=float(grid[i]), grid_interior_minima=interior_minima,
            F_lo=float(F[0]), F_hi=float(F[-1]), F_grid_min=float(F[i]),
            at_bound=bool(abs(x - lo) < 1e-6 or abs(x - hi) < 1e-6),
            gn_steps=gn_steps, brent_nfev=int(res.nfev),
            se_full=math.sqrt(s2 / float(np.sum(J * J))) if fx > 0 else 0.0,
            se_kaufman=math.sqrt(s2 / float(np.sum(Jk * Jk))) if fx > 0 else 0.0,
            sensitivity_full=math.sqrt(float(np.sum(J * J))),
            sensitivity_kaufman=math.sqrt(float(np.sum(Jk * Jk))),
            dof=int(dof), rank_C=rank_c, cond_C=float(sv_c[0] / sv_c[-1]),
            joint_rank=rank_j, joint_params=int(Jj.shape[1]),
            joint_cond=float(sv_j[0] / sv_j[rank_j - 1]),
        )


# ---------------------------------------------------------------------------
# HM Fit run
# ---------------------------------------------------------------------------
def _quiet(f, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return f(*a, **kw)


def hm_config(path, x0, bounds, extra=None):
    cfg = {"file_path": str(path), "spectra_sheet": "Spectra", "conc_sheet": "Conc",
           "column_names": ["H", "G"], "receptor_label": "H", "guest_label": "G",
           "modelo": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
           "initial_k": [float(x0)], "bounds": [tuple(None if b is None else float(b) for b in bounds)]}
    cfg.update(OLS_CONFIG)
    if extra:
        cfg.update(extra)
    return cfg


def _points_by_lambda(a, n_lambda):
    a = np.asarray(a, float)
    return a.T if a.shape[0] == n_lambda else a


def _rel_fro(a, b):
    nb = float(np.linalg.norm(b))
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / nb) if nb > 0 else float("nan")


def run_hmfit(data, x0, bounds, workdir, extra=None, audit=False):
    from hmfit_core import run_spectroscopy
    path = Path(workdir) / "case.xlsx"
    write_xlsx(data, path)
    cfg = hm_config(path, x0, bounds, extra)
    t0 = time.perf_counter()
    try:
        out = _quiet(run_spectroscopy, cfg)
    except Exception as exc:  # recorded, never dropped
        return {"hm_ok": False, "hm_error": f"{type(exc).__name__}: {exc}", "hm_seconds": time.perf_counter() - t0}
    sec = time.perf_counter() - t0
    if not out.get("success"):
        return {"hm_ok": False, "hm_error": str(out.get("error")), "hm_seconds": sec}
    ed, st, opt = out["export_data"], out["statistics"], out.get("optimizer_result") or {}
    nl = len(ed["nm"])
    p = data["unit_power"]
    truth = data["log_beta"]
    k = float(np.ravel(ed["k"])[0])
    Y = _points_by_lambda(ed["Y"], nl)              # fitted matrix (points, lambda)
    Yraw = _points_by_lambda(ed["Y_raw"], nl)
    yfit = _points_by_lambda(ed["yfit"], nl)
    A = np.asarray(ed["A_solver"], float)           # (species, lambda)
    if A.shape[0] == nl:
        A = A.T
    Co = np.asarray(ed["Co"], float)
    Ctot = np.asarray(ed["C_T"], float)
    se = np.asarray(ed.get("SE_log10K", [np.nan]), float).ravel()
    status = ed.get("scientific_status") or {}
    inner = ed.get("inner_optimality") or {}
    R = yfit - Y
    M = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    bal = np.abs(Ctot[:, :2] - Co[:, :3] @ M.T)
    bal_rel = float(np.max(bal / np.maximum(np.abs(Ctot[:, :2]), np.max(np.abs(Ctot[:, :2])))))
    svc = np.linalg.svd(np.asarray(ed["C"], float), compute_uv=False)
    row = {
        "hm_ok": True, "hm_seconds": sec,
        "log_beta": k, "log_beta_repr": repr(k), "log_beta_true": truth, "x0": float(x0),
        "err": k - truth, "beta_rel_err": float(10.0 ** (k - truth) - 1.0),
        "rms_reported": float(st["RMS"]), "rms_recomputed": float(np.sqrt(np.mean(R ** 2))),
        "rms_vs_input": float(np.sqrt(np.mean((yfit - data["y"]) ** 2))),
        "max_abs_residual": float(np.max(np.abs(R))),
        "rms_vs_noiseless": float(np.sqrt(np.mean((yfit - (data["c_true"] @ data["eps_equiv"])) ** 2))),
        "C_rel_err": _rel_fro(Co[:, :3], data["c_true"]),
        "E_rel_err": _rel_fro(A, data["eps"]),
        "E_equiv_rel_err": _rel_fro(A, data["eps_equiv"]),
        "E_rel_err_per_species": [_rel_fro(A[i], data["eps"][i]) for i in range(3)],
        "mass_balance_max_rel": bal_rel,
        "nfev": int(opt.get("nfev") or 0), "objective_evaluations": int(opt.get("objective_evaluations") or 0),
        "nit": int(opt.get("iterations") or 0),
        "optimizer_success": bool(opt.get("success")), "optimizer_message": str(opt.get("message")),
        "at_bound": bool(any(ed.get("active_bound_mask") or [])),
        "se": float(se[0]) if se.size else float("nan"),
        "rank_C": int(np.sum(svc > svc[0] * max(np.shape(ed["C"])) * np.finfo(float).eps)),
        "cond_C": float(svc[0] / svc[-1]),
        "scientific_status": status.get("scientific_status"),
        "uncertainty_status": ed.get("uncertainty_status"),
        "inner_status": inner.get("status"),
        "A": A.tolist() if audit else None,
    }
    if audit:
        lst = np.linalg.lstsq(np.asarray(ed["C"], float), Y, rcond=None)[0]
        reg = ed.get("regularization") or {}
        row["audit"] = {
            "requested": {k2: v for k2, v in cfg.items() if k2 not in ("file_path",)},
            "effective": {
                "baseline_meta": ed.get("baseline_meta"),
                "baseline_vals_max_abs": float(np.max(np.abs(ed["baseline_vals"]))),
                "weighting_meta": ed.get("weighting_meta"),
                "weights_min": float(np.min(ed["weights"])), "weights_max": float(np.max(ed["weights"])),
                "eps_solver_mode": ed.get("eps_solver_mode"), "mu": ed.get("mu"),
                "delta_mode": ed.get("delta_mode"), "alpha_smooth": ed.get("alpha_smooth"),
                "lower_bound": ed.get("lower_bound"),
                "eps_constraint_active": ed.get("eps_constraint_active"),
                "regularization": {k2: reg.get(k2) for k2 in ("convention", "solver_mode", "mu_effective",
                                                                "alpha_effective", "operator")},
                "weight_regularization_mode": ed.get("weight_regularization_mode"),
                "n_channels_used": nl, "n_points": int(Y.shape[0]),
                "uncertainty_status": ed.get("uncertainty_status"),
                "inner_optimality_status": inner.get("status"),
            },
            "checks": {
                "Y_fit_equals_Y_raw": bool(np.array_equal(Y, Yraw)),
                "Y_raw_minus_input_max_abs": float(np.max(np.abs(Yraw - data["y"]))),
                "Y_raw_minus_input_max_rel": float(np.max(np.abs(Yraw - data["y"]) / np.maximum(np.abs(data["y"]), 1e-300))),
                "Y_raw_equal_input_fraction": float(np.mean(Yraw == data["y"])),
                "A_exp_used_equals_A_exp_raw": bool(np.array_equal(np.asarray(ed["A_exp_used"], float),
                                                                   np.asarray(ed["A_exp_raw"], float))),
                "all_channels": bool(nl == data["y"].shape[1] and np.allclose(np.asarray(ed["nm"], float), data["wl"])),
                "A_solver_vs_lstsq_max_rel": float(np.max(np.abs(A - lst)) / np.max(np.abs(lst))),
                "A_solver_negative_entries": int(np.sum(A < 0)),
                "lstsq_negative_columns": int(np.sum(np.any(lst < 0, axis=0))),
                "mu_penalty_term": float(float(ed.get("mu") or 0.0) * np.sum(np.minimum(A, 0) ** 2)),
                "rms_reported_minus_recomputed": float(st["RMS"]) - float(np.sqrt(np.mean(R ** 2))),
            },
        }
    return row


def _row_reference(data, lo, hi):
    ref = Reference(data["y"], data["c_tot"], data["unit_power"]).fit(lo, hi)
    out = {f"ref_{k}": v for k, v in ref.items() if k not in ("E", "C", "R")}
    out["ref_err"] = ref["log_beta"] - data["log_beta"]
    out["ref_log_beta_repr"] = repr(ref["log_beta"])
    out["ref_E_rel_err"] = _rel_fro(ref["E"], data["eps"])
    out["ref_E_equiv_rel_err"] = _rel_fro(ref["E"], data["eps_equiv"])
    out["ref_C_rel_err"] = _rel_fro(ref["C"], data["c_true"])
    return out, ref


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------
def _seed(*parts):
    return [SEED_BASE, *[int(p) for p in parts]]


def _uniform_start(seed_parts, lo, hi, truth):
    rng = np.random.default_rng(np.random.SeedSequence(seed_parts))
    while True:   # never exactly the truth (probability 0; recorded)
        x = float(rng.uniform(lo, hi))
        if x != truth:
            return x


def tasks_noise():
    out = []
    for li, sig in enumerate(NOISE_LEVELS):
        for r in range(NOISE_REPS.get(sig, NOISE_REPS_DEFAULT)):
            out.append(dict(phase="noise", key=f"noise/{sig:g}/{r}", sigma=sig, rep=r,
                            data=dict(kind="synthetic", design="A", log_beta=LOG_BETA_TRUE, sigma=sig,
                                      noise_seed=_seed(1, li, r)),
                            init_seed=_seed(2, li, r), bounds=(0.0, 6.0), reference=True))
    return out


def tasks_multistart():
    out = []
    for t in tasks_noise():
        sig, r = t["sigma"], t["rep"]
        if r < MS_SUBSAMPLE.get(sig, MS_SUBSAMPLE_DEFAULT):
            for x0 in E0_STARTS:
                out.append(dict(t, phase="multistart", key=f"ms/{sig:g}/{r}/{x0}", x0=x0, init_seed=None,
                                reference=False))
    return out


def tasks_bootstrap():
    out = []
    li = NOISE_LEVELS.index(BOOT_SIGMA)
    for r in range(BOOT_DATASETS):
        out.append(dict(phase="bootstrap", key=f"boot/{r}", rep=r, sigma=BOOT_SIGMA,
                        data=dict(kind="synthetic", design="A", log_beta=LOG_BETA_TRUE, sigma=BOOT_SIGMA,
                                  noise_seed=_seed(1, li, r)),
                        init_seed=_seed(2, li, r), boot_seed=_seed(3, r), bounds=(0.0, 6.0)))
    return out


def tasks_dependence():
    out = []
    for di, design in enumerate(("A", "B", "B-SNR")):
        for lb in DEP_LOGB:
            if design != "B-SNR":
                for s in range(DEP_NOISELESS_STARTS):
                    out.append(dict(phase="dependence", key=f"dep/{design}/{lb:g}/noiseless/{s}", design=design,
                                    log_beta=lb, sigma=0.0, rep=s,
                                    data=dict(kind="synthetic", design=design, log_beta=lb, sigma=0.0,
                                              noise_seed=None),
                                    init_seed=_seed(5, di, int(lb), s), bounds=DEP_BOUNDS, reference=True))
            sig = DEP_SIGMA * (10.0 ** (-lb) / H_TOT if design == "B-SNR" else 1.0)
            for r in range(DEP_REPS):
                out.append(dict(phase="dependence", key=f"dep/{design}/{lb:g}/noisy/{r}", design=design,
                                log_beta=lb, sigma=sig, rep=r,
                                data=dict(kind="synthetic", design=design, log_beta=lb, sigma=sig,
                                          noise_seed=_seed(4, di, int(lb), r)),
                                init_seed=_seed(6, di, int(lb), r), bounds=DEP_BOUNDS, reference=True))
    return out


def tasks_compare():
    out = []
    for seed in CONFIRMATORY_SEEDS:
        tail = 1.5e-3 if seed % 2 else 0.0
        p = (0, 3, 6)[seed % 3]
        for comp in ("C0", "C1", "C2", "C3", "C4r"):
            out.append(dict(phase="compare", key=f"cmp/{seed}/{comp}", seed=seed, component=comp,
                            data=dict(kind="golden", seed=seed, component="C3" if comp == "C4r" else comp,
                                      unit_power=p, tail_noise=tail),
                            init_seed=_seed(7, seed), bounds=(0.0 - p, 6.0 - p), reference=comp != "C4r",
                            extra=HIST_CONFIG if comp == "C4r" else None,
                            init_shift=-p))
    return out


def run_task(task):
    import warnings
    warnings.simplefilter("ignore")
    data = make_dataset(task["data"])
    lo, hi = task["bounds"]
    if task.get("x0") is not None:
        x0 = float(task["x0"])
    else:
        sh = float(task.get("init_shift", 0.0))
        x0 = _uniform_start(task["init_seed"], lo - sh, hi - sh, data["log_beta"] - sh) + sh
    row = {k: v for k, v in task.items() if k not in ("data", "extra")}
    row["data_spec"] = task["data"]
    with tempfile.TemporaryDirectory() as td:
        if task["phase"] == "bootstrap":
            return _bootstrap_task(task, data, x0, td, row)
        hm = run_hmfit(data, x0, (lo, hi), td, extra=task.get("extra"))
    row.update(hm)
    row["x0"] = x0
    if task.get("reference"):
        ref, _ = _row_reference(data, lo, hi)
        row.update(ref)
    if task["phase"] in ("noise", "dependence") and task.get("rep", 0) < 3 and task.get("sigma", 0) > 0:
        row["noise_rms_realized"] = float(np.sqrt(np.mean(data["noise"] ** 2)))
    return row


def _bootstrap_task(task, data, x0, td, row):
    lo, hi = task["bounds"]
    hm = run_hmfit(data, x0, (lo, hi), td)
    row.update(hm)
    row["x0"] = x0
    ref_row, ref = _row_reference(data, lo, hi)
    row.update(ref_row)
    # residual bootstrap around the HM Fit OLS fit; residuals rescaled for the
    # fitted parameters (N / dof); the start is the same truth-independent x0
    if not hm.get("hm_ok"):
        return row
    k_hat = hm["log_beta"]
    C, E, R = Reference(data["y"], data["c_tot"]).solve(k_hat)
    fit = C @ E
    nobs = R.size
    dof = nobs - 3 * R.shape[1] - 1
    res = (R - R.mean()).ravel() * math.sqrt(nobs / dof)
    rng = np.random.default_rng(np.random.SeedSequence(task["boot_seed"]))
    ks, ks_ref, fails = [], [], 0
    for b in range(BOOT_B):
        yb = fit + rng.choice(res, size=R.shape, replace=True)
        db = dict(data, y=yb)
        hb = run_hmfit(db, x0, (lo, hi), td)
        if hb.get("hm_ok") and hb.get("optimizer_success") and not hb.get("at_bound"):
            ks.append(hb["log_beta"])
        else:
            fails += 1
        ks_ref.append(Reference(yb, data["c_tot"]).fit(lo, hi, n_grid=121)["log_beta"])
    ks, ks_ref = np.array(ks), np.array(ks_ref)
    row.update(boot_n=int(ks.size), boot_fail=fails, boot_sd=float(np.std(ks, ddof=1)),
               boot_sd_ref=float(np.std(ks_ref, ddof=1)),
               boot_q=[float(q) for q in np.quantile(ks, [0.005, 0.025, 0.05, 0.16, 0.84, 0.95, 0.975, 0.995])],
               boot_mean=float(ks.mean()))
    return row


# ---------------------------------------------------------------------------
# Campaign runner with checkpoints
# ---------------------------------------------------------------------------
def _raw_lines(phase):
    """Rows of a phase: the compressed archive (as committed) plus any plain checkpoint."""
    import gzip
    lines = []
    gz = RAW / f"{phase}.jsonl.gz"
    if gz.exists():
        lines += gzip.decompress(gz.read_bytes()).decode().splitlines()
    plain = RAW / f"{phase}.jsonl"
    if plain.exists():
        lines += plain.read_text().splitlines()
    return [line for line in lines if line.strip()]


def _done_keys(phase):
    return {json.loads(line)["key"] for line in _raw_lines(phase)}


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and not math.isfinite(o):
        return repr(o)
    return o


def run_campaign(phase, tasks, workers):
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"{phase}.jsonl"
    done = _done_keys(phase)
    todo = [t for t in tasks if t["key"] not in done]
    print(f"[{phase}] {len(tasks)} tasks, {len(done)} done, {len(todo)} to run", flush=True)
    if not todo:
        return
    t0 = time.time()
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex, \
            path.open("a") as fh:
        futs = {ex.submit(run_task, t): t for t in todo}
        for n, f in enumerate(as_completed(futs), 1):
            t = futs[f]
            try:
                row = f.result()
            except Exception as exc:   # recorded as a failed attempt, not dropped
                row = {k: v for k, v in t.items() if k not in ("extra",)}
                row.update(hm_ok=False, hm_error=f"task exception: {type(exc).__name__}: {exc}")
            fh.write(json.dumps(_clean(row)) + "\n")
            fh.flush()
            if n % max(1, len(todo) // 20) == 0:
                print(f"[{phase}] {n}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)


def load(phase):
    rows = {}
    for line in _raw_lines(phase):
        r = json.loads(line)
        rows[r["key"]] = r
    return list(rows.values())


# ---------------------------------------------------------------------------
# Phase 1 audit and E0 (Phases 3-4), run in-process
# ---------------------------------------------------------------------------
def provenance():
    def git(*a):
        try:
            return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()
        except Exception:
            return None
    import scipy
    return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}


def phase_audit():
    data = make_dataset(dict(kind="synthetic", design="A", log_beta=3.0, sigma=0.0, noise_seed=None))
    noisy = make_dataset(dict(kind="synthetic", design="A", log_beta=3.0, sigma=2e-4, noise_seed=_seed(0, 0)))
    mp_err, bal = mp_check(data["c_tot"][:, 0], data["c_tot"][:, 1], 3.0, data["c_true"])
    res = {"provenance": provenance(), "ols_config_requested": OLS_CONFIG,
           "simulator_vs_50_digits_max_rel": mp_err, "simulator_balance_max_rel": bal}
    # extreme regimes of the simulator
    ext = []
    for lb in (-1.0, 1.0, 3.0, 7.0, 9.0, 12.0):
        for design in ("A", "B"):
            h, g = design_totals(design, min(lb, 9.0))
            C = conc_1to1(h, g, lb)
            e, b = mp_check(h, g, lb, C)
            ext.append({"design": design, "log_beta": lb, "max_rel_vs_50_digits": e, "balance_max_rel": b})
    res["simulator_extremes"] = ext
    with tempfile.TemporaryDirectory() as td:
        for name, d in (("noise_free", data), ("noisy_2e-4", noisy)):
            res[name] = run_hmfit(d, 1.0, (0.0, 6.0), td, audit=True)
            res[name].pop("A", None)
    # production speciation vs closed form, and production objective vs reference
    from hmfit_core.processors import spectroscopy_processor as sp
    solver = sp._build_equilibrium_solver("Newton-Raphson", data["c_tot"], [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
                                          [], "Free")
    ref = Reference(data["y"], data["c_tot"])
    cmp_rows = []
    for lb in np.linspace(0.0, 6.0, 25):
        Cp = np.asarray(solver.concentraciones(np.array([lb]))[0], float)
        Ca = conc_1to1(data["c_tot"][:, 0], data["c_tot"][:, 1], lb)
        fit = sp._solve_spectral_model(Cp, data["y"], eps_solver_mode="soft_penalty", mu=0.0, delta_mode="off",
                                       alpha_smooth=0.0, weights_row=np.ones((1, WL.size)))
        rms_p = sp._spectral_profile_objective(fit, data["y"], np.ones((1, WL.size)), 0.0, 0.0, None, "legacy")
        cmp_rows.append({"log_beta": float(lb), "C_prod_vs_closed_form_max_rel":
                         float(np.max(np.abs(Cp - Ca) / np.maximum(np.abs(Ca), 1e-300))),
                         "F_production": rms_p ** 2 * data["y"].size, "F_reference": ref.F(lb)})
    res["production_vs_reference_profile"] = cmp_rows
    # the normal-equation branch of the mu = 0 soft-penalty solver
    Cn = conc_1to1(noisy["c_tot"][:, 0], noisy["c_tot"][:, 1], 3.0)
    A_prod = sp._exact_soft_penalty_columns(Cn, noisy["y"], mu=0.0)
    A_lst = np.linalg.lstsq(Cn, noisy["y"], rcond=None)[0]
    res["mu0_soft_penalty_vs_lstsq"] = {
        "columns_with_negative_lstsq": int(np.sum(np.any(A_lst < 0, axis=0))),
        "max_rel_diff": float(np.max(np.abs(A_prod - A_lst)) / np.max(np.abs(A_lst))),
        "cond_C": float(np.linalg.cond(Cn)), "cond_CtC": float(np.linalg.cond(Cn.T @ Cn))}
    return res


def phase_e0():
    from scipy import optimize
    from hmfit_core.processors import spectroscopy_processor as sp
    data = make_dataset(dict(kind="synthetic", design="A", log_beta=3.0, sigma=0.0, noise_seed=None))
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for x0 in E0_STARTS:
            r = run_hmfit(data, x0, (0.0, 6.0), td)
            r.pop("A", None)
            rows.append(r)
    ref_row, ref = _row_reference(data, 0.0, 6.0)
    # precision study: same production objective, separately: (a) default
    # Powell (as HM Fit), (b) tight Powell tolerances, (c) bounded Brent;
    # plus the closed-form C inside the production linear solve.
    solver = sp._build_equilibrium_solver("Newton-Raphson", data["c_tot"], [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
                                          [], "Free")
    W = np.ones((1, WL.size))

    def f_prod(x):
        C = np.asarray(solver.concentraciones(np.atleast_1d(np.asarray(x, float)))[0], float)
        fit = sp._solve_spectral_model(C, data["y"], eps_solver_mode="soft_penalty", mu=0.0, delta_mode="off",
                                       alpha_smooth=0.0, weights_row=W)
        return sp._spectral_profile_objective(fit, data["y"], W, 0.0, 0.0, None, "legacy")

    def f_prod_closed_C(x):
        C = conc_1to1(data["c_tot"][:, 0], data["c_tot"][:, 1], float(np.ravel(x)[0]))
        fit = sp._solve_spectral_model(C, data["y"], eps_solver_mode="soft_penalty", mu=0.0, delta_mode="off",
                                       alpha_smooth=0.0, weights_row=W)
        return sp._spectral_profile_objective(fit, data["y"], W, 0.0, 0.0, None, "legacy")

    study = []
    for x0 in E0_STARTS:
        for label, fun, kw in (
                ("powell_default", f_prod, {}),
                ("powell_xtol1e-12_ftol1e-15", f_prod, {"options": {"xtol": 1e-12, "ftol": 1e-15, "maxfev": 20000}}),
                ("powell_tight_closed_form_C", f_prod_closed_C,
                 {"options": {"xtol": 1e-12, "ftol": 1e-15, "maxfev": 20000}})):
            r = optimize.minimize(fun, [x0], method="Powell", bounds=[(0.0, 6.0)], **kw)
            study.append({"x0": x0, "variant": label, "log_beta": float(r.x[0]), "err": float(r.x[0]) - 3.0,
                          "nfev": int(r.nfev), "fun": float(r.fun), "message": str(r.message)})
        rb = optimize.minimize_scalar(f_prod, bounds=(0.0, 6.0), method="bounded",
                                      options={"xatol": 1e-12, "maxiter": 1000})
        study.append({"x0": None, "variant": "brent_bounded_production_objective", "log_beta": float(rb.x),
                      "err": float(rb.x) - 3.0, "nfev": int(rb.nfev), "fun": float(rb.fun)}) if x0 == E0_STARTS[0] else None
    # objective profile (reference and production) for figures
    grid = np.linspace(0.0, 6.0, 601)
    near = 3.0 + np.linspace(-2e-3, 2e-3, 81)
    profile = {"grid": grid.tolist(), "F_ref": [ref_obj for ref_obj in map(Reference(data["y"], data["c_tot"]).F, grid)],
               "F_prod": [f_prod(x) ** 2 * data["y"].size for x in grid],
               "near": near.tolist(), "F_ref_near": [Reference(data["y"], data["c_tot"]).F(x) for x in near],
               "F_prod_near": [f_prod(x) ** 2 * data["y"].size for x in near]}
    # resolution limit: F(x) ~ F_floor + kappa (x - x*)^2
    kappa = ref["sensitivity_full"] ** 2
    floor_prod = min(profile["F_prod_near"])
    return {"provenance": provenance(), "rows": rows, "reference": ref_row,
            "reference_E": ref["E"].tolist(), "true_E": data["eps"].tolist(),
            "precision_study": [s for s in study if s], "profile": profile,
            "kappa_dF_dlogb2": kappa, "F_floor_production": floor_prod,
            "resolution_sqrt_floor_over_kappa": math.sqrt(max(floor_prod, 0.0) / kappa)}


BOUNDS_PROBE = ((-1.0, 9.0), (0.0, 6.0), (0.0, 9.0), (-1.0, 7.0), (2.0, 6.0), (None, None))


def phase_bounds_probe():
    """Reproduction of the bounded-Powell failure seen in 'dependence' (design A).

    Noise-free data, HM Fit unchanged; only the box and the start vary. A fit
    counts as recovered when |log beta - truth| <= 1e-4. Also records the
    SciPy Powell trace on the production objective for one failing case.
    """
    from scipy import optimize
    from hmfit_core.processors import spectroscopy_processor as sp
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for lb in DEP_LOGB:
            data = make_dataset(dict(kind="synthetic", design="A", log_beta=lb, sigma=0.0, noise_seed=None))
            for bounds in BOUNDS_PROBE:
                lo, hi = (-1.0, 9.0) if bounds[0] is None else bounds
                for s in range(DEP_NOISELESS_STARTS):
                    x0 = _uniform_start(_seed(5, 0, int(lb), s), lo, hi, lb)
                    hb = (None, None) if bounds[0] is None else bounds
                    r = run_hmfit(data, x0, hb, td)
                    rows.append({"log_beta_true": lb, "bounds": list(bounds), "x0": x0,
                                 "log_beta": r.get("log_beta"), "err": r.get("err"),
                                 "returned_start": bool(r.get("hm_ok") and r["log_beta"] == x0),
                                 "optimizer_success": r.get("optimizer_success"),
                                 "scientific_status": r.get("scientific_status"),
                                 "rms": r.get("rms_reported"), "nfev": r.get("nfev"),
                                 "recovered": bool(r.get("hm_ok") and abs(r["err"]) <= 1e-4),
                                 "hm_error": r.get("hm_error")})
    data = make_dataset(dict(kind="synthetic", design="A", log_beta=4.0, sigma=0.0, noise_seed=None))
    solver = sp._build_equilibrium_solver("Newton-Raphson", data["c_tot"], [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
                                          [], "Free")
    W = np.ones((1, WL.size))
    trace = []

    def f(x):
        C = np.asarray(solver.concentraciones(np.atleast_1d(np.asarray(x, float)))[0], float)
        fit = sp._solve_spectral_model(C, data["y"], eps_solver_mode="soft_penalty", mu=0.0, delta_mode="off",
                                       alpha_smooth=0.0, weights_row=W)
        v = sp._spectral_profile_objective(fit, data["y"], W, 0.0, 0.0, None, "legacy")
        trace.append([float(np.ravel(x)[0]), v])
        return v

    x0 = _uniform_start(_seed(5, 0, 4, 6), -1.0, 9.0, 4.0)
    res = {}
    for name, kw in (("bounded_-1_9", {"bounds": [(-1.0, 9.0)]}), ("unbounded", {}),
                     ("bounded_0_6", {"bounds": [(0.0, 6.0)]})):
        trace.clear()
        r = optimize.minimize(f, [x0], method="Powell", **kw)
        res[name] = {"x0": x0, "x": float(r.x[0]), "fun": float(r.fun), "f_x0": trace[0][1], "nfev": int(r.nfev),
                     "message": str(r.message), "trace": list(trace)}
    ref = Reference(data["y"], data["c_tot"])
    grid = np.linspace(-1.0, 9.0, 1001)
    F = np.array([ref.F(x) for x in grid])
    minima = [[float(grid[i]), float(F[i])] for i in range(1, grid.size - 1) if F[i] < F[i - 1] and F[i] < F[i + 1]]
    return {"provenance": provenance(), "rows": rows, "scipy_trace_log_beta_4": res,
            "reference_profile_local_minima_log_beta_4": minima}


def phase_xlsx():
    d = OUT / "gui_examples"
    d.mkdir(parents=True, exist_ok=True)
    cases = {
        "E0_noise_free.xlsx": dict(kind="synthetic", design="A", log_beta=3.0, sigma=0.0, noise_seed=None),
        "E1_noise_2e-4.xlsx": dict(kind="synthetic", design="A", log_beta=3.0, sigma=2e-4, noise_seed=_seed(9, 1)),
        "E2_noise_2e-4_drift.xlsx": dict(kind="golden", seed=1001, component="C3", unit_power=0, tail_noise=0.0),
    }
    out = {}
    for name, spec in cases.items():
        data = make_dataset(spec)
        write_xlsx(data, d / name, truth=True, notes={"generator_spec": json.dumps(spec)})
        with tempfile.TemporaryDirectory() as td:
            r = run_hmfit(data, 1.0, (0.0, 6.0), td)
        r.pop("A", None)
        out[name] = {"spec": spec, "hmfit_from_start_1.0": r}
    return out


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["audit", "e0", "bounds_probe", "noise", "multistart", "bootstrap", "dependence", "compare",
                                      "xlsx", "report", "all"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    phases = ["audit", "e0", "bounds_probe", "xlsx", "noise", "multistart", "dependence", "compare", "bootstrap", "report"] \
        if a.phase == "all" else [a.phase]
    for ph in phases:
        t0 = time.time()
        if ph in ("audit", "e0", "xlsx", "bounds_probe"):
            res = {"audit": phase_audit, "e0": phase_e0, "xlsx": phase_xlsx, "bounds_probe": phase_bounds_probe}[ph]()
            (OUT / f"{ph}.json").write_text(json.dumps(_clean(res), indent=1))
        elif ph == "report":
            from validation import unprocessed_spectroscopy_report as rep
            rep.main()
        else:
            tasks = {"noise": tasks_noise, "multistart": tasks_multistart, "bootstrap": tasks_bootstrap,
                     "dependence": tasks_dependence, "compare": tasks_compare}[ph]()
            run_campaign(ph, tasks, a.workers)
        print(f"== {ph} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
