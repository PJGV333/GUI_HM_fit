# SPDX-License-Identifier: GPL-3.0-or-later
"""Pre-merge check on real published data: Roelens/Vacca 2009 HypNMR cases, read from the
repository's literature benchmark (validation/literature_benchmark.py; provenance per case:
article, DOI, SI pages). Measured data, published constants from the articles.

Configurations, each compared with the pre-registered criteria (levels 1-3) of the benchmark:
  * powell_unit     - historical optimizer, unit weights (the reference result of the benchmark)
  * trf_unit        - new NMR project defaults: TRF + unit weights, local refinement
  * trf_multistart  - TRF + unit weights + guided multi-start (5 starts)

Usage: python validation/pre_merge_real_data_check.py OUT.json
"""
from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from validation import literature_benchmark as lb  # noqa: E402

CONFIGS = {
    "powell_unit": {"weights_mode": "unit", "optimizer": "powell"},
    "trf_unit": {"weights_mode": "unit", "optimizer": "trf"},
    "trf_multistart": {"weights_mode": "unit", "optimizer": "trf", "optimization_strategy": "multistart",
                       "strategy_options": {"n_starts": 5}},
}
SKIP = {"r09b-d-qx": "unsupported: fixed limiting shifts (docs/LITERATURE_BENCHMARK.md)"}


def main(out):
    original = lb.gui_config
    rows = []
    for cid in lb.case_ids("fit"):
        case = lb.load_case(cid)
        if cid in SKIP:
            rows.append({"case": cid, "skipped": SKIP[cid]})
            continue
        row = {"case": cid, "doi": case["source"].get("doi"), "citation": case["source"].get("citation"),
               "description": case["description"], "names": [s["name"] for s in case["species"]],
               "published_log_beta": {k: v.get("log_beta") for k, v in case["reference"]["log_beta"].items()}}
        for name, extra in CONFIGS.items():
            lb.gui_config = lambda *a, _e=extra, **k: {**original(*a, **k), **_e}
            try:
                t0 = time.perf_counter()
                fit = lb.fit_case(case, with_errors_tab=False)
                dt = time.perf_counter() - t0
            finally:
                lb.gui_config = original
            if not fit["success"]:
                row[name] = {"success": False, "error": fit.get("error")}
                continue
            cmp = lb.compare(case, fit)
            row[name] = {"success": True, "seconds": round(dt, 3), "log_beta": fit["log_beta"],
                         "classification": cmp["classification"],
                         "levels": {k: v.get("pass") for k, v in cmp["levels"].items() if "pass" in v}}
        p, t = row["powell_unit"], row["trf_unit"]
        if p.get("success") and t.get("success"):
            row["max_abs_dlogb_trf_vs_powell"] = max(abs(a - b) for a, b in zip(p["log_beta"], t["log_beta"]))
        m = row.get("trf_multistart", {})
        if m.get("success") and t.get("success"):
            row["max_abs_dlogb_multistart_vs_trf"] = max(abs(a - b) for a, b in zip(m["log_beta"], t["log_beta"]))
        rows.append(row)
        print(cid, {n: (row[n].get("classification"), row[n].get("seconds")) for n in CONFIGS},
              "dTRF-Powell %.2g" % row.get("max_abs_dlogb_trf_vs_powell", float("nan")),
              "dMS-TRF %.2g" % row.get("max_abs_dlogb_multistart_vs_trf", float("nan")), flush=True)
    with open(out, "w") as fh:
        json.dump({"data": "measured (published SI tables); reference: published HypNMR constants",
                   "rows": rows}, fh, indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1])
