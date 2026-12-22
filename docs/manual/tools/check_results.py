"""Do the tutorials still give the numbers of the manual?

    python docs/manual/tools/tutorials.py          # runs them in the real window and rewrites data/results
    python docs/manual/tools/check_results.py      # compares with the numbers of the last commit

A constant may differ by 5 % of its standard error, or by one part in 10⁵. A larger difference means that the
program gives another result, so the text, the tables and the pictures of the tutorial must be examined.
"""
import json
import subprocess
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "data/results"
FREE = {"T21"}      # its two constants are not determined: only their sum is
bad, n = [], 0


def old(p):
    return json.loads(subprocess.run(["git", "show", f"HEAD:./{p.name}"], cwd=p.parent, capture_output=True, text=True, check=True).stdout)


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def same(where, a, b, tol):
    global n
    a, b = num(a), num(b)
    if a is None and b is None:
        return
    n += 1
    if a is None or b is None or abs(a - b) > tol:
        bad.append(f"{where}: {a} in the manual, {b} now")


for p in sorted(R.glob("T*.json")):
    a, b = old(p), json.loads(p.read_text())
    tag = p.stem
    if len(a["Parameters"]) != len(b["Parameters"]):
        bad.append(f"{tag}: other number of parameters")
        continue
    if tag in FREE:
        s = [sum(float(q["Refined value"]) for q in d["Parameters"]) for d in (a, b)]
        same(f"{tag} sum", *s, 1e-4 * abs(s[0]))
    else:
        for x, y in zip(a["Parameters"], b["Parameters"]):
            v, se = num(x.get("Refined value")), num(x.get("SE (refined scale)"))
            t = max(0.05 * (se or 0), 1e-5 * abs(v or 0))
            same(f"{tag} {x['Parameter ID']}", x.get("Refined value"), y.get("Refined value"), t)
            same(f"{tag} SE of {x['Parameter ID']}", x.get("SE (refined scale)"), y.get("SE (refined scale)"), 0.01 * (se or 0) + 1e-12)
    for x, y in zip(a["Statistics"], b["Statistics"]):
        if x["Statistic"].startswith(("RMS", "RSS", "Number", "Degrees")):
            same(f"{tag} {x['Statistic']}", x["Value"], y["Value"], 1e-3 * abs(num(x["Value"]) or 0))
print("\n".join(bad))
print(f"{n} numbers, {len(bad)} differences")
sys.exit(bool(bad))
