import json, sys, collections, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4]))
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from validation import analytical_varpro as V
from validation import solver_optimizer_audit as A
def run(t): return json.loads(json.dumps(A.clean(V._dispatch(t))))
if __name__ == "__main__":
    out = {}
    for ph in ("hparams", "production"):
        rows = [r for r in V.load(ph) if "task_error" not in r][::max(1, len(V.load(ph))//40)][:40]
        with ProcessPoolExecutor(24, mp_context=mp.get_context("spawn")) as ex:
            new = list(ex.map(run, [r["task"] | {"key": r["key"]} for r in rows]))
        stat = collections.defaultdict(lambda: {"n":0,"theta_equal":0,"max_rel_F":0.0,"max_dtheta":0.0,"class_change":0})
        for r, nr in zip(rows, new):
            ref = r.get("ref") or {}; 
            Fall=[f.get("F") for f in r["fits"].values() if isinstance(f,dict) and f.get("F") is not None]
            Fb = min([ref.get("ref_F", np.inf)] + Fall); dof = ref.get("dof") or 1
            for m, f in r["fits"].items():
                g = nr["fits"].get(m)
                if not isinstance(f, dict) or not isinstance(g, dict) or f.get("F") is None or g.get("F") is None: continue
                s = stat[m]; s["n"] += 1
                s["theta_equal"] += f.get("theta") == g.get("theta")
                s["max_rel_F"] = max(s["max_rel_F"], abs(f["F"]-g["F"])/max(abs(f["F"]),1e-300))
                if f.get("theta") and g.get("theta"):
                    s["max_dtheta"] = max(s["max_dtheta"], float(np.max(np.abs(np.subtract(f["theta"], g["theta"])))))
                acc = lambda F: (F - Fb) / (Fb/dof) < 1
                s["class_change"] += acc(f["F"]) != acc(g["F"])
        out[ph] = {m: s for m, s in stat.items() if s["theta_equal"] < s["n"]}
        print(ph, json.dumps(out[ph], indent=0))
    json.dump(out, open(sys.argv[1], "w"), indent=1)
