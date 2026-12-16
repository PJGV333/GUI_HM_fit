"""Phase 7 follow-up probe: single-start least-squares TRF on the residual VECTOR (VarPro, bounded) vs the
scalar-RMS optimizers, from exactly the same starts as S0 in the strategies campaign.

Two Jacobians: analytic Golub-Pereyra (RefModel.resid_jac) and SciPy '2-point' finite differences on the
residual vector (what production could use without new derivations). Writes trf_probe.json.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from validation import solver_optimizer_audit as A


def _one(row):
    from scipy.optimize import least_squares
    warnings.simplefilter("ignore")
    t = row["task"]
    data = A.model_dataset(t["scenario"], t["noise"], t["rep"])
    ref = A.RefModel(data)
    box = row["box"]
    lo = np.array([b[0] for b in box]); hi = np.array([b[1] for b in box])
    x0 = np.clip(np.asarray(row["x0"], float), lo, hi)
    out = {"scenario": t["scenario"], "noise": t["noise"], "rep": t["rep"]}
    th, F, nfev = ref.local_fit(x0, box)
    out["trf_analytic"] = {"theta": th.tolist(), "F": F, "nfev": nfev}
    n = {"k": 0}

    def fun(x):
        n["k"] += 1
        try:
            return ref.solve(x)[3].ravel()
        except Exception:
            return np.full(ref.y.size, 1e3)
    r = least_squares(fun, x0, jac="2-point", bounds=(lo, hi), method="trf", x_scale="jac")
    out["trf_fd"] = {"theta": r.x.tolist(), "F": float(np.sum(r.fun ** 2)), "nfev": n["k"]}
    out["S0"] = {k: v for k, v in row["strategies"].items() if k.startswith("S0-")}
    out["F_S0"] = {k: ref.F(v["theta"]) for k, v in out["S0"].items() if v.get("theta") is not None}
    return out


def main(workers=28):
    rows = [r for r in A.load("strategies") if r["task"]["fn"] == "t_strategies" and r["task"]["family"] == "md"
            and "task_error" not in r]
    refs = {(r["task"]["scenario"], r["task"]["noise"], r["task"]["rep"]): r for r in A.load("strategies")
            if r["task"]["fn"] == "t_model_ref" and "task_error" not in r}
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_one, rows, chunksize=2))
    for r in res:
        ref = refs[(r["scenario"], r["noise"], r["rep"])]
        r["F_ref"] = ref["ref_F"]
        r["dof"] = ref["identifiability_truth"]["dof"]
    A.write_json("trf_probe.json", {"provenance": A.provenance(), "rows": res})


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 28)
