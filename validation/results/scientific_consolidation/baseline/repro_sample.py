import json, sys, random, math
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4]))
from validation import analytical_varpro as V
from validation import solver_optimizer_audit as A

TIMING = ("seconds", "time", "_s", "wall", "elapsed")
def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not any(t in k for t in TIMING)}
    if isinstance(o, list): return [strip(v) for v in o]
    return o

def run(t):
    try: return json.loads(json.dumps(A.clean(V._dispatch(t))))
    except Exception as e: return {"error": repr(e)}

if __name__ == "__main__":
    n = {"refmodel": 24, "hparams": 16, "production": 24, "strategies": 24, "confirm": 60}
    rnd = random.Random(20261215)
    jobs = []
    for ph, k in n.items():
        rows = [r for r in V.load(ph) if "task_error" not in r]
        for r in rnd.sample(rows, k): jobs.append((ph, r))
    with ProcessPoolExecutor(24, mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(run, [r["task"] | {"key": r["key"]} for _, r in jobs]))
    out = {}
    for (ph, r), new in zip(jobs, res):
        a, b = strip(json.loads(json.dumps(r))), strip(new)
        same = a == b
        d = out.setdefault(ph, {"n": 0, "identical": 0, "diff_keys": []})
        d["n"] += 1; d["identical"] += same
        if not same:
            def diff(x, y, p=""):
                if type(x) != type(y): return [p]
                if isinstance(x, dict): return sum((diff(x.get(k), y.get(k), p + "." + k) for k in set(x) | set(y)), [])
                if isinstance(x, list): return [p] if len(x) != len(y) else sum((diff(u, v, p) for u, v in zip(x, y)), [])
                return [] if x == y or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y)) else [p]
            d["diff_keys"].append((r["key"], sorted(set(diff(a, b)))[:8]))
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    for ph, d in out.items(): print(ph, d["identical"], "/", d["n"], d["diff_keys"][:3])
