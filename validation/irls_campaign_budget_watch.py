"""Budget watchdog for the IRLS confirmatory campaign (preregistration, amendment 1).

Every 5 minutes it sums the ``seconds`` field of every completed realization in RAW;
when the sum reaches CAP_H hours it sends SIGTERM to the campaign's process group,
appends a line to LOG and exits.  It also exits when the campaign process ends.
Reads only row counts and ``seconds``, never estimates or intervals.

    python -m validation.irls_campaign_budget_watch RAW LOG PGID [--cap-h 220]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import signal
import time


def spent_hours(raw: str) -> tuple[int, float]:
    n, total = 0, 0.0
    for path in glob.glob(os.path.join(raw, "*.jsonl")):
        if os.path.basename(path) == "manifest.jsonl":
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    total += float(json.loads(line)["seconds"])
                    n += 1
                except (ValueError, KeyError, TypeError):
                    pass  # torn line: not a completed realization
    return n, total / 3600.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("log")
    ap.add_argument("pgid", type=int)
    ap.add_argument("--cap-h", type=float, default=220.0)
    ap.add_argument("--interval-s", type=float, default=300.0)
    a = ap.parse_args(argv)
    while True:
        try:
            os.killpg(a.pgid, 0)
        except ProcessLookupError:
            n, h = spent_hours(a.raw)
            print(f"campaign process group ended: rows={n} cpu_h={h:.1f}", flush=True)
            return 0
        n, h = spent_hours(a.raw)
        if h >= a.cap_h:
            os.killpg(a.pgid, signal.SIGTERM)
            with open(a.log, "a", encoding="utf-8") as fh:
                fh.write(f"\n[budget-watch] stopped {time.strftime('%F %T')} rows={n} cpu_h={h:.1f} >= {a.cap_h}\n")
            print(f"budget reached, campaign stopped: rows={n} cpu_h={h:.1f}", flush=True)
            return 0
        time.sleep(a.interval_s)


if __name__ == "__main__":
    raise SystemExit(main())
