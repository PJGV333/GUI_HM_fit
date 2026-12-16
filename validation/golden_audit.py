"""Golden scientific-acceptance audit (docs/GOLDEN_ACCEPTANCE_AUDIT.md).

Runs the three cases of tests/test_spectro_golden_regression.py::test_spectro_golden_scientific_fit_quality
with the code of the tree this file is imported from (run it with the tree's root first on sys.path),
and records inputs, expected/obtained values, objectives, parameters, convergence and constraints.

    python validation/golden_audit.py <tree root> <output json>
"""
from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


ENHANCED = {"baseline_mode": "range", "baseline_start": 450.0, "baseline_end": 600.0,
            "baseline_auto_quantile": 0.20, "weighting_mode": "std", "weighting_power": 1.0,
            "weighting_normalize": True, "eps_solver_mode": "soft_bound", "mu": 1e-2, "delta_mode": "relative",
            "delta_rel": 0.005, "alpha_smooth": 0.02}


def _run_golden(G, seed, tail, tmp):
    """The test's two fits (basic and advanced configuration), with the tree's own data builder and
    base configuration; identical to _run_golden where the tree has it."""
    if hasattr(G, "_run_golden"):
        return G._run_golden(seed, tail, tmp)
    xlsx = tmp / f"golden_{seed}.xlsx"
    G._build_dataset(xlsx, seed=seed, tail_noise=tail)
    cfg = G._base_config(xlsx)
    out_d = G.run_spectroscopy(cfg)
    out_e = G.run_spectroscopy(dict(cfg, **ENHANCED))
    return out_d, out_e


def main(root, out_path):
    root = Path(root).resolve()
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "tests"))
    import test_spectro_golden_regression as G
    sha = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    cases = []
    for seed, tail in [(1, 0.0), (2, 0.0), (3, 1.5e-3)]:
        tmp = Path(tempfile.mkdtemp())
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            out_d, out_e = _run_golden(G, seed, tail, tmp)
        secs = time.perf_counter() - t0
        name = ("test_spectro_golden_scientific_fit_quality" if hasattr(G, "_run_golden")
                else "test_spectro_golden_regression_soft_bound")
        rec = dict(test=f"tests/test_spectro_golden_regression.py::{name}[{seed}-{tail}]", seed=seed, tail_noise=tail, seconds=secs,
                   criterion="RMS(advanced) <= 1.5 * RMS(basic)")
        for tag, out in (("basic", out_d), ("advanced", out_e)):
            ex = out.get("export_data") or {}
            st = out.get("statistics") or {}
            ov = out.get("optimization_validation") or {}
            A = np.asarray(ex.get("A_solver"), float)
            lb = np.asarray(ex.get("lower_bound") if ex.get("lower_bound") is not None else [], float).ravel()
            rec[tag] = dict(k=ex.get("k"), RMS=st.get("RMS"), optimizer=out.get("optimizer") or ex.get("optimizer"),
                            objective=st.get("objective") or st.get("fun"),
                            convergence={k: ov.get(k) for k in ("overall_status", "validation_status",
                                                                 "local_optimality_status", "converged",
                                                                 "optimizer_success", "limitations")
                                         if k in ov},
                            regularization_scale=out.get("regularization_scale") or ex.get("regularization_scale"),
                            A_min=float(np.min(A)) if A.size else None,
                            lower_bound_min=float(np.min(lb)) if lb.size else None,
                            warnings=[str(w) for w in (out.get("warnings") or [])][:10])
        rb, ra = float(rec["basic"]["RMS"]), float(rec["advanced"]["RMS"])
        rec.update(expected=f"RMS(advanced) <= {1.5 * rb:.6g}", obtained=ra, ratio=ra / rb,
                   abs_difference=ra - 1.5 * rb, rel_difference=(ra - 1.5 * rb) / (1.5 * rb), passed=ra <= 1.5 * rb)
        cases.append(rec)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(dict(tree=str(root), sha=sha, tracked_changes=bool(dirty), cases=cases),
                                         indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    for c in cases:
        print(c["test"], "passed" if c["passed"] else "FAILED", f"ratio={c['ratio']:.3f}",
              "k:", c["basic"]["k"], c["advanced"]["k"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
