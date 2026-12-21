"""Kinetics, NMR integrals: the three assignment modes on synthetic A -> B -> C data (small).

For each mode (exclusive integrals; a shared integral with independent responses; a shared
integral with a known ratio) the production fit (``fit_global``) is repeated on noisy
replicates: bias, SD of the estimates against the reported SE, coverage of the 95 % interval,
linear coefficients counted and degrees of freedom; plus the analytic reduced Jacobian
against central differences. Also: how often a negative response factor appears when an
integral is assigned to the wrong species.

    python -m validation.kinetics_nmr_integral_modes [out.json]
"""
from __future__ import annotations

import json
import sys

import numpy as np

from hmfit.kinetics.data.fit_dataset import KineticsFitDataset
from hmfit.kinetics.fit.objective import GlobalKineticsObjective
from hmfit.kinetics.fit.optimizer import fit_global
from hmfit.kinetics.fit.sensitivities import kinetics_jacobian
from hmfit.kinetics.mechanism_editor.parser import parse_mechanism
from hmfit.kinetics.model.kinetics_model import KineticsModel
from hmfit.kinetics.observation.signal_assignment import design_columns, channel_designs

ABC = "species: A, B, C\nA -> B ; k1\nB -> C ; k2\n"
TRUE = {"k1": 0.04, "k2": 0.01}
Y0 = {"A": 1e-3, "B": 0.0, "C": 0.0}
T = np.linspace(0.0, 400.0, 81)
# true responses: I1 = 3e3 A (exclusive), I2 = 2e3 B, I3 = 3e3 B + 6e3 C (overlapping B and C)
A_TRUE = np.array([[3e3, 0, 0], [0, 2e3, 3e3], [0, 0, 6e3]])
MODES = {
    "exclusive": [{"species": ["A"], "mode": "single"}, {"species": ["B"], "mode": "single"},
                  {"species": ["C"], "mode": "single"}],
    "shared, independent": [{"species": ["A"], "mode": "single"}, {"species": ["B"], "mode": "single"},
                            {"species": ["B", "C"], "mode": "independent"}],
    "shared, known ratio": [{"species": ["A"], "mode": "single"}, {"species": ["B"], "mode": "single"},
                            {"species": ["B", "C"], "mode": "ratio", "ratios": [3, 6]}],
}


def _data(a_true):
    model = KineticsModel(parse_mechanism(ABC))
    return model, model.solve_concentrations(T, Y0, TRUE) @ a_true


def run(reps=40, noise=0.02, seed=1):
    out = []
    for name, assignment in MODES.items():
        a_true = A_TRUE.copy()
        if name == "exclusive":
            a_true = np.array([[3e3, 0, 0], [0, 2e3, 0], [0, 0, 6e3]])
        model, D0 = _data(a_true)
        rng = np.random.default_rng(seed)
        est, se, n_lin, dof = [], [], None, None
        for _r in range(reps):
            ds = KineticsFitDataset(t=T, y0=dict(Y0), D=D0 + rng.normal(0, noise, D0.shape), channel_labels=["I1", "I2", "I3"],
                                    technique="nmr_integrals", name="run", signal_assignment=list(assignment))
            obj = GlobalKineticsObjective(model, [ds], param_names=["k1", "k2"])
            res = fit_global(obj, {"k1": 0.03, "k2": 0.02}, bounds=(1e-6, 1.0))
            est.append([res.params["k1"], res.params["k2"]])
            se.append(np.asarray(res.errors, dtype=float))
            n_lin, dof = res.result.n_linear, res.result.dof
        est, se = np.array(est), np.array(se)
        truth = np.array([TRUE["k1"], TRUE["k2"]])
        x = np.array([0.035, 0.012])
        J, _why = kinetics_jacobian(obj, x)
        h = 1e-7
        Jfd = np.column_stack([(obj.residuals(x + h * e) - obj.residuals(x - h * e)) / (2 * h) for e in np.eye(2)])
        out.append({"mode": name, "reps": reps, "noise": noise, "n_linear": n_lin, "dof": dof,
                    "n_obs": int(D0.size), "bias": (est.mean(0) - truth).tolist(), "sd": est.std(0, ddof=1).tolist(),
                    "median_se": np.median(se, 0).tolist(),
                    "coverage95": (np.abs(est - truth) <= 1.96 * se).mean(0).tolist(),
                    "jacobian_max_rel_diff": float(np.abs(J - Jfd).max() / np.abs(Jfd).max())})
    # wrong assignment: I1 (the decay of A) assigned to B and C; since A = A0 - B - C, the
    # integral is fitted with negative responses of B and C
    model, D0 = _data(A_TRUE)
    rng = np.random.default_rng(seed + 1)
    wrong = [{"species": ["B", "C"], "mode": "independent"}, {"species": ["B"], "mode": "single"},
             {"species": ["B", "C"], "mode": "independent"}]
    negatives = 0
    for _r in range(10):
        ds = KineticsFitDataset(t=T, y0=dict(Y0), D=D0 + rng.normal(0, noise, D0.shape), channel_labels=["I1", "I2", "I3"],
                                technique="nmr_integrals", name="run", signal_assignment=list(wrong))
        obj = GlobalKineticsObjective(model, [ds], param_names=["k1", "k2"])
        res = fit_global(obj, {"k1": 0.03, "k2": 0.02}, bounds=(1e-6, 1.0))
        _C, A, _D = obj.predict_dataset(res.params, ds)
        negatives += int(np.any(A[[1, 2], 0] < 0))
    out.append({"mode": "wrong assignment (the A integral given to B and C)", "reps": 10,
                "replicates_with_negative_response": negatives})
    return out


if __name__ == "__main__":
    res = run()
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as fh:
            json.dump(res, fh, indent=1, default=float)
    for r in res:
        print(json.dumps(r, default=float))
