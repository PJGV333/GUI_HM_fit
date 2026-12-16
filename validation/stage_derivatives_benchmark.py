"""Stage 2 benchmark: experimental analytic kinetics Jacobian vs production finite differences.

For representative global kinetic fits it (1) checks the experimental residual Jacobian
against centred differences of the *production* objective, and (2) runs complete fits
with ``fit_global`` exactly as the GUI does (TRF, max_nfev=300, default ``'2-point'``
Jacobian) and with the experimental Jacobian, counting real model evaluations, ODE
integrations (ordinary and sensitivity) and RHS evaluations, and timing interleaved
repetitions.  Experimental only: nothing here changes the production optimizer.

    OPENBLAS_NUM_THREADS=1 python -m validation.stage_derivatives_benchmark --json OUT [--reps 5]
"""
from __future__ import annotations

import argparse
import json
import platform
import time
import tracemalloc

import numpy as np
import scipy

from hmfit.kinetics.data.dataset import KineticsDataset
from hmfit.kinetics.fit.objective import GlobalKineticsObjective
from hmfit.kinetics.fit.optimizer import fit_global
from hmfit.kinetics.mechanism_editor.parser import parse_mechanism
from hmfit.kinetics.model.kinetics_model import KineticsModel
from hmfit_core.derivatives import kinetics as dk


def _data(model, truth, specs, eps, seed, n_t=40, t_end=6.0, n_ch=6):
    rng = np.random.default_rng(seed)
    times = np.linspace(0.0, t_end, n_t)
    E = rng.random((len(model.dynamic_species), n_ch)) + 0.2
    out = []
    for y0, temperature in specs:
        ds = KineticsDataset(times, np.asarray(y0, float), temperature=temperature)
        c = model.solve_concentrations(times, ds.y0, truth, ds)
        ds.D = c @ E + rng.normal(0.0, eps, (n_t, n_ch))
        out.append(ds)
    return out


def cases():
    """(name, mechanism, truth dict, free names, log names, start dict, fixed names, dataset specs, eps)."""
    two = [([1.0, 0.0, 0.0], None), ([0.6, 0.3, 0.0], None)]
    return [
        ("consecutive_2k_moderate", "species: A, B, C\nA -> B; k1\nB -> C; k2", {"k1": 1.2, "k2": 0.4},
         ["k1", "k2"], {"k1", "k2"}, {"k1": 0.8, "k2": 0.6}, [], two, 1e-3),
        ("consecutive_2k_difficult", "species: A, B, C\nA -> B; k1\nB -> C; k2", {"k1": 0.50, "k2": 0.45},
         ["k1", "k2"], {"k1", "k2"}, {"k1": 0.7, "k2": 0.3}, [], [([1.0, 0.0, 0.0], None)], 3e-3),
        ("consecutive_3k_global", "species: A, B, C, D\nA -> B; k1\nB -> C; k2\nC -> D; k3",
         {"k1": 1.5, "k2": 0.6, "k3": 0.25}, ["k1", "k2", "k3"], {"k1", "k2", "k3"},
         {"k1": 1.0, "k2": 0.9, "k3": 0.15}, [], [([1, 0, 0, 0], None), ([0.5, 0.5, 0, 0], None),
                                                   ([0.2, 0.3, 0.5, 0], None)], 1e-3),
        ("consecutive_fixed_k2", "species: A, B, C\nA -> B; k1\nB -> C; k2", {"k1": 1.2, "k2": 0.4},
         ["k1", "k2"], {"k1", "k2"}, {"k1": 0.8, "k2": 0.4}, ["k2"], two, 1e-3),
        ("reversible", "species: A, B\nA -> B; kf\nB -> A; kr", {"kf": 0.9, "kr": 0.3},
         ["kf", "kr"], {"kf", "kr"}, {"kf": 0.5, "kr": 0.5}, [], [([1.0, 0.0], None), ([0.2, 0.8], None)], 1e-3),
        ("second_order", "species: A, B, C\nA + B -> C; k1", {"k1": 2.0},
         ["k1"], {"k1"}, {"k1": 1.0}, [], [([1.0, 0.8, 0.0], None), ([0.6, 1.0, 0.0], None)], 1e-3),
        ("arrhenius_3T", "species: A, B\nA -> B; k1\narrhenius: k1(A=A0,Ea=E)", {"A0": 2.0e3, "E": 2.0e4},
         ["A0", "E"], {"A0"}, {"A0": 1.0e3, "E": 1.8e4}, [],
         [([1.0, 0.0], 290.0), ([1.0, 0.0], 305.0), ([1.0, 0.0], 320.0)], 1e-3),
        ("eyring_3T", "species: A, B\nA -> B; k1\neyring: k1(dH=H,dS=S)",
         {"H": 8.4e4, "S": -10.0}, ["H", "S"], set(), {"H": 8.3e4, "S": -5.0}, [],
         [([1.0, 0.0], 330.0), ([1.0, 0.0], 340.0), ([1.0, 0.0], 350.0)], 1e-3),
    ]


class Counter:
    """Counts production ODE solves and experimental sensitivity solves (with RHS evaluations)."""
    def __init__(self):
        self.reset()
        self._orig_solve = KineticsModel.solve_concentrations
        self._orig_sens = dk.solve_mass_action_sensitivities
        import scipy.integrate as si
        self._si = si
        self._orig_ivp = si.solve_ivp

    def reset(self):
        self.ordinary = self.sensitivity = self.rhs_ordinary = self.rhs_sensitivity = 0
        self._in_sens = False

    def __enter__(self):
        counter = self
        orig_ivp = self._orig_ivp

        def ivp(*a, **k):
            sol = orig_ivp(*a, **k)
            if counter._in_sens:
                counter.rhs_sensitivity += int(sol.nfev)
            else:
                counter.rhs_ordinary += int(sol.nfev)
            return sol

        def solve(model, *a, **k):
            counter.ordinary += 1
            return counter._orig_solve(model, *a, **k)

        def sens(*a, **k):
            counter.sensitivity += 1
            counter._in_sens = True
            try:
                return counter._orig_sens(*a, **k)
            finally:
                counter._in_sens = False

        import hmfit.kinetics.model.kinetics_model as km
        self._km = km
        km.solve_ivp = ivp
        dk.solve_ivp = ivp
        KineticsModel.solve_concentrations = solve
        dk.solve_mass_action_sensitivities = sens
        return self

    def __exit__(self, *exc):
        self._km.solve_ivp = self._orig_ivp
        dk.solve_ivp = self._orig_ivp
        KineticsModel.solve_concentrations = self._orig_solve
        dk.solve_mass_action_sensitivities = self._orig_sens


def build(case, seed=1):
    name, mech, truth, free, logs, start, fixed, specs, eps = case
    model = KineticsModel(parse_mechanism(mech))
    datasets = _data(model, truth, specs, eps, seed)
    names = list(truth)
    objective = GlobalKineticsObjective(model, datasets, names, log_params=set(logs))
    x0 = np.array([np.log10(start[n]) if n in logs else start[n] for n in names])
    xt = np.array([np.log10(truth[n]) if n in logs else truth[n] for n in names])
    fixed_mask = [n in fixed for n in names]
    return objective, x0, xt, fixed_mask


def jacobian_check(objective, x):
    """Max relative error of the analytic Jacobian vs centred differences (two steps)."""
    jac = dk.experimental_projected_residual_jacobian(objective, x)
    errs = {}
    for rel in (1e-4, 1e-5):
        fd = np.empty_like(jac)
        for j in range(x.size):
            h = rel * max(1.0, abs(x[j]))
            step = np.zeros_like(x); step[j] = h
            fd[:, j] = (objective.residuals(x + step) - objective.residuals(x - step)) / (2 * h)
        scale = np.maximum(np.abs(fd).max(axis=0), 1e-300)
        errs[f"step_{rel:g}"] = float(np.max(np.abs(jac - fd).max(axis=0) / scale))
    return errs


def run_fit(objective, x0, fixed_mask, analytic):
    kwargs = dict(method="trf", fixed_mask=fixed_mask, max_nfev=300)
    if analytic:
        free = ~np.asarray(fixed_mask)
        full0 = x0.copy()

        def jac(xf):
            x = full0.copy(); x[free] = xf
            return dk.experimental_projected_residual_jacobian(objective, x)[:, free]
        kwargs["jac"] = jac
    with Counter() as c:
        t0 = time.perf_counter()
        res = fit_global(objective, x0, **kwargs)
        sec = time.perf_counter() - t0
    return res, sec, c


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args(argv)
    out = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
           "platform": platform.platform(), "reps": a.reps, "cases": {}}
    for case in cases():
        objective, x0, xt, fixed_mask = build(case)
        try:
            jacobian_check(objective, x0)
        except ValueError as exc:  # explicit rejection by the experimental Jacobian
            fd_res, sec, c = run_fit(objective, x0, fixed_mask, False)
            out["cases"][case[0]] = {"rejected": str(exc), "fd_fit": {
                "x": [float(v) for v in fd_res.result.x], "success": bool(fd_res.result.success),
                "nfev": int(fd_res.nfev), "seconds": sec, "ordinary_integrations": c.ordinary}}
            print(case[0], "REJECTED", exc, flush=True)
            continue
        rec = {"jacobian_error_at_start": jacobian_check(objective, x0),
               "jacobian_error_at_truth": jacobian_check(objective, xt), "fits": {}}
        times = {"fd": [], "analytic": []}
        for rep in range(a.reps):
            for label in (("fd", "analytic") if rep % 2 == 0 else ("analytic", "fd")):
                res, sec, c = run_fit(objective, x0, fixed_mask, label == "analytic")
                times[label].append(sec)
                if rep == 0:
                    rec["fits"][label] = {
                        "x": [float(v) for v in res.result.x], "ssq": float(res.ssq),
                        "success": bool(res.result.success), "status": int(res.result.status),
                        "message": str(res.result.message), "nfev": int(res.nfev),
                        "njev": None if res.njev is None else int(res.njev),
                        "errors": None if res.errors is None else np.asarray(res.errors, float).tolist(),
                        "ordinary_integrations": c.ordinary, "sensitivity_integrations": c.sensitivity,
                        "rhs_ordinary": c.rhs_ordinary, "rhs_sensitivity": c.rhs_sensitivity}
        for label in times:
            t = np.asarray(times[label])
            rec["fits"][label].update(seconds_median=float(np.median(t)), seconds_min=float(t.min()),
                                      seconds_max=float(t.max()), seconds_all=t.tolist())
        tracemalloc.start()
        run_fit(objective, x0, fixed_mask, True)
        rec["fits"]["analytic"]["python_peak_alloc_mb"] = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
        tracemalloc.start()
        run_fit(objective, x0, fixed_mask, False)
        rec["fits"]["fd"]["python_peak_alloc_mb"] = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
        f, an = rec["fits"]["fd"], rec["fits"]["analytic"]
        rec["max_abs_dx"] = float(np.max(np.abs(np.subtract(f["x"], an["x"]))))
        rec["relative_ssq_diff"] = float(abs(f["ssq"] - an["ssq"]) / max(f["ssq"], 1e-300))
        if f["errors"] and an["errors"]:
            fe, ae = np.asarray(f["errors"]), np.asarray(an["errors"])
            ok = np.isfinite(fe) & (fe > 0)
            rec["max_relative_se_diff"] = float(np.max(np.abs(ae[ok] - fe[ok]) / fe[ok])) if ok.any() else None
        rec["speedup_median"] = f["seconds_median"] / an["seconds_median"]
        out["cases"][case[0]] = rec
        print(case[0], json.dumps({k: rec[k] for k in ("jacobian_error_at_start", "max_abs_dx", "relative_ssq_diff",
                                                         "speedup_median")}),
              {lab: {k: rec["fits"][lab][k] for k in ("nfev", "njev", "success", "ordinary_integrations",
                                                      "sensitivity_integrations", "rhs_ordinary", "rhs_sensitivity",
                                                      "seconds_median")} for lab in ("fd", "analytic")}, flush=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
