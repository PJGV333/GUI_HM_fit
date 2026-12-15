"""Campaign seeds must not depend on the process (Python string hashing is salted).

The previous audit derived the strategies seed from ``hash(task["key"])`` inside
spawn workers; every worker had its own salt. ``stable_key_id`` replaces it.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_SNIPPET = r"""
import json, sys
sys.path.insert(0, %r)
from validation import solver_optimizer_audit as A
keys = ["s7/md/M7a/low/0", "s7/md/M4/moderate/29", "s7/1d/lb4/(-1.0, 9.0)/3"]
out = {}
for k in keys:
    sid = A.int_seed(93, A.stable_key_id(k))
    out[k] = [sid, A.sobol_starts([(-1.0, 9.0), (-1.0, 18.0)], 4, sid).round(12).tolist()]
print(json.dumps(out))
"""


def _run(hashseed):
    env = dict(os.environ, PYTHONHASHSEED=str(hashseed), OPENBLAS_NUM_THREADS="1")
    res = subprocess.run([sys.executable, "-c", _SNIPPET % str(ROOT)], env=env, capture_output=True, text=True,
                         check=True, cwd=ROOT)
    return json.loads(res.stdout.strip().splitlines()[-1])


def test_strategy_seeds_are_identical_across_processes():
    a, b, c = _run(0), _run(12345), _run("random")
    assert a == b == c


def test_stable_key_id_is_sha256_based_and_in_range():
    sys.path.insert(0, str(ROOT))
    from validation import solver_optimizer_audit as A
    assert A.stable_key_id("abc") == A.stable_key_id("abc")
    assert 0 <= A.stable_key_id("s7/md/M7a/low/0") < 100_000
    assert A.stable_key_id("a") != A.stable_key_id("b")
    assert A.SEED_POLICY.startswith("v2")
