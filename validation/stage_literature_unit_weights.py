"""Stage 3 diagnostic: literature benchmark through the production NMR path with explicit
unit weights (``weights_mode='unit'``), the default for new projects.

The benchmark proper (``validation.literature_benchmark run``) keeps its configuration,
criteria, references and baselines; it runs the historical per-signal IRLS because its
configurations have no ``weights_mode``.  This script changes only that key and applies
the same pre-registered comparison, to test the xfail attribution "IRLS weights".

    OPENBLAS_NUM_THREADS=1 python -m validation.stage_literature_unit_weights --json OUT
"""
from __future__ import annotations

import argparse
import json

from validation import literature_benchmark as lit


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("cases", nargs="*")
    a = ap.parse_args(argv)
    original = lit.gui_config

    def unit_config(*args, **kw):
        cfg = original(*args, **kw)
        cfg["weights_mode"] = "unit"
        return cfg

    lit.gui_config = unit_config
    try:
        run = lit.run_all(a.cases or None)
    finally:
        lit.gui_config = original
    run["weights_mode"] = "unit"
    for cid, rec in run["cases"].items():
        L = rec.get("levels") or {}
        print(f"{cid:15s} {rec['classification']:13s} "
              f"L1={L.get('L1', {}).get('pass')} L2={L.get('L2', {}).get('pass')} L3={L.get('L3', {}).get('pass')} "
              f"rms_rel={L.get('L1', {}).get('rel', float('nan')):+.4f}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(run, fh, indent=1, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
