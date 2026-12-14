"""P0 speciation counterexamples, solved by the NR/LM solvers of several revisions.

Cases (1:1, H + G <-> HG), each expressed in M, mM and uM. For a formation
constant written with concentrations, rescaling every concentration by s
gives beta' = beta * s**(1 - sum(nu)); for 1:1, sum(nu) = 2 and
log10 K' = log10 K - log10 s.

  A  Htot = 0.1,  Gtot = 5e-12, log K = 1   (trace guest beside a major host)
  B  Htot = Gtot = 1e-9,        log K = 7
  C  Htot = Gtot = 1e-10,       log K = 9
  D  Htot = 1e-3, Gtot = 1e-9,  log K = 9
  Z  Htot = 1e-3, Gtot = 0,     log K = 8   (exact zero total)

Independent reference: the 1:1 quadratic in a cancellation-free form,
  HG = 2 H G / (b + sqrt((H - G)^2 + (2 (H + G) + 1/K) / K)),  b = H + G + 1/K,
evaluated with the standard-library ``decimal`` module at 50 digits.

Revisions are loaded from git (``git show REV:path``) as separate modules, so
the comparison does not depend on the checked-out tree; ``worktree`` uses the
files on disk.

Run:  .venv/bin/python -m validation.p0_speciation_cases [REV ...]
Writes validation/results/p0_speciation_cases.json
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from decimal import Decimal, getcontext
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hmfit_core.solvers  # noqa: E402,F401  (parent package for relative imports)

getcontext().prec = 50
MODEL = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
CASES = {
    "A": (0.1, 5e-12, 1.0),
    "B": (1e-9, 1e-9, 7.0),
    "C": (1e-10, 1e-10, 9.0),
    "D": (1e-3, 1e-9, 9.0),
    "Z": (1e-3, 0.0, 8.0),
}
UNITS = {"M": 0, "mM": 3, "uM": 6}


def load_solvers(rev):
    mods = {}
    for name in ("nr_conc", "lm_conc"):
        if rev == "worktree":
            source = (ROOT / f"hmfit_core/solvers/{name}.py").read_text()
        else:
            source = subprocess.run(["git", "show", f"{rev}:hmfit_core/solvers/{name}.py"], cwd=ROOT,
                                    check=True, capture_output=True, text=True).stdout
        modname = f"hmfit_core.solvers._{name}_{rev.replace('-', '_')}"
        spec = importlib.util.spec_from_loader(modname, loader=None)
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = "hmfit_core.solvers"
        sys.modules[modname] = mod
        exec(compile(source, f"{rev}:{name}.py", "exec"), mod.__dict__)
        mods[name] = mod
    return mods["nr_conc"].NewtonRaphson, mods["lm_conc"].LevenbergMarquardt


def analytic_11(H, G, log_k):
    """Exact species (H, G, HG) at 50 digits; H, G, K in one consistent unit."""
    H, G, K = Decimal(H), Decimal(G), Decimal(10) ** Decimal(repr(log_k))
    if G == 0 or H == 0:
        return [H, G, Decimal(0)]
    b = H + G + 1 / K
    disc = (H - G) ** 2 + (2 * (H + G) + 1 / K) / K
    hg = 2 * H * G / (b + disc.sqrt())
    return [H - hg, G - hg, hg]


def run(revs):
    out = {"revisions": revs, "cases": []}
    solvers = {rev: load_solvers(rev) for rev in revs}
    for case, (H, G, log_k) in CASES.items():
        for unit, p in UNITS.items():
            s = 10.0 ** p
            Hs, Gs, lk = H * s, G * s, log_k - p
            ref = analytic_11(Hs, Gs, lk)
            row = {"case": case, "unit": unit, "Htot": Hs, "Gtot": Gs, "log_k": lk,
                   "reference": [float(v) for v in ref], "solvers": {}}
            for rev, (NR, LM) in solvers.items():
                for label, cls in (("NR", NR), ("LM", LM)):
                    try:
                        solver = cls(np.array([[Hs, Gs]]), MODEL, [], "Free")
                        _, full = solver.concentraciones(np.array([lk]))
                        c = np.asarray(full, float)[0]
                        # balances evaluated independently, at 50 digits, per component
                        cm = [Decimal(float(v)) for v in c]
                        bal = [cm[0] + cm[2] - Decimal(Hs), cm[1] + cm[2] - Decimal(Gs)]
                        tot = [Hs, Gs]
                        rel = [float(abs(b) / Decimal(t)) if t > 0 else (0.0 if b == 0 else float("inf"))
                               for b, t in zip(bal, tot)]
                        err = [float(abs(cm[j] - ref[j]) / ref[j]) if ref[j] != 0
                               else (0.0 if cm[j] == 0 else float("inf")) for j in range(3)]
                        row["solvers"][f"{rev}/{label}"] = {
                            "ok": True, "c": c.tolist(), "balance_rel_error": rel,
                            "species_rel_error": err,
                            "exact_zero_where_reference_zero": all(c[j] == 0 for j in range(3) if ref[j] == 0)}
                    except Exception as exc:  # report every failure, never hide it
                        row["solvers"][f"{rev}/{label}"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            out["cases"].append(row)
    return out


def summarize(result):
    lines = []
    for row in result["cases"]:
        for key, r in row["solvers"].items():
            if r["ok"]:
                lines.append(f"{row['case']} {row['unit']:>3} {key:<16} max balance rel {max(r['balance_rel_error']):.2e}"
                             f"  max species rel {max(r['species_rel_error']):.2e}")
            else:
                lines.append(f"{row['case']} {row['unit']:>3} {key:<16} FAILED {r['error']}")
    return "\n".join(lines)


def main(argv):
    out = "p0_speciation_cases.json"
    if argv and argv[0].startswith("--out="):
        out, argv = argv[0].split("=", 1)[1], argv[1:]
    revs = argv or ["f4dde79", "a207cb9", "worktree"]
    result = run(revs)
    path = ROOT / "validation/results" / out
    path.write_text(json.dumps(result, indent=1) + "\n")
    print(summarize(result))
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1:])
