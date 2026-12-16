"""Definitive validation campaign from a clean commit (docs/REPRODUCIBILITY_PROTOCOL.md).

    python validation/definitive_campaign.py --tree <clean git worktree> --out <directory outside the tree>

The tree must be a clean checkout of the commit under validation. Every step runs with the
tree's own code (``python -m ...`` with cwd = tree); results, logs, the execution manifest and the
environment description go to --out. The campaign is resumable: completed steps are recorded in
<out>/state.json together with the commit they ran on, and a different commit is refused. At the
end the tree is checked to be byte-identical to the commit (git status and SHA-256 of every
tracked file).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from pathlib import Path

ORIGINAL_AV_SEED = 7_222_615
INDEPENDENT_AV_SEED = 7_242_617          # never used before (bases: 7_212_614, 7_222_615, 7_232_616)
INDEPENDENT_SC_SEED = 7_252_618
GOLDEN_TREES = {"main": "origin/main", "pre_fixes": "2a5a84b"}

THREADS = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}


def sh(cmd, cwd=None, env=None, log=None, check=False):
    t0 = time.time()
    with (open(log, "a") if log else open(os.devnull, "w")) as fh:
        fh.write(f"\n$ {cmd if isinstance(cmd, str) else shlex.join(cmd)}\n")
        fh.flush()
        p = subprocess.run(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT,
                           shell=isinstance(cmd, str))
    if check and p.returncode:
        raise RuntimeError(f"command failed ({p.returncode}): {cmd}")
    return p.returncode, time.time() - t0


def out_of(cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, shell=isinstance(cmd, str)).stdout.strip()


def tracked_hashes(tree):
    files = out_of(["git", "ls-files", "-z"], cwd=tree).split("\0")
    out = {}
    for f in files:
        if f and (Path(tree) / f).is_file():
            out[f] = hashlib.sha256((Path(tree) / f).read_bytes()).hexdigest()
    return out


def environment(tree, py):
    parts = []
    for title, cmd in [
        ("date (UTC)", "date -u +%FT%TZ"),
        ("uname", "uname -a"),
        ("os-release", "cat /etc/os-release"),
        ("lscpu", "lscpu"),
        ("nproc", "nproc"),
        ("memory", "free -h"),
        ("python", f"{py} -VV"),
        ("numpy/scipy/BLAS", f"{py} -c \"import numpy, scipy; print('numpy', numpy.__version__); "
                             f"print('scipy', scipy.__version__); numpy.show_config()\""),
        ("threadpoolctl", f"{py} -c \"import threadpoolctl, json; print(json.dumps(threadpoolctl.threadpool_info(), "
                          f"indent=1))\" 2>&1 || echo 'threadpoolctl not installed'"),
        ("pip freeze", f"{py} -m pip freeze"),
        ("thread environment", "env | grep -E 'THREADS|QT_QPA' | sort"),
        ("processes (top 15 by CPU at start)", "ps -eo pid,pcpu,pmem,comm --sort=-pcpu | head -16"),
    ]:
        parts.append(f"===== {title}\n{out_of(cmd, cwd=tree)}\n")
    return "\n".join(parts)


def input_hashes(tree):
    files = out_of(["git", "ls-files", "tests/data", "validation/data", "data", "examples"], cwd=tree).splitlines()
    return {f: hashlib.sha256((Path(tree) / f).read_bytes()).hexdigest() for f in files if (Path(tree) / f).is_file()}


GOLDEN_EXPECTED_FAILURES = tuple(
    f"tests/test_spectro_golden_regression.py::test_spectro_golden_scientific_fit_quality[{c}]"
    for c in ("1-0.0", "2-0.0", "3-0.0015"))


def junit_verdict(path, allowed_failures):
    """A test step passes only with 0 errors and no failure outside the allowed list."""
    import xml.etree.ElementTree as ET
    if not Path(path).exists():
        return False, dict(reason="junit file missing")
    counts = dict(tests=0, failures=0, errors=0, skipped=0)
    failed, errored = [], []
    for case in ET.parse(path).getroot().iter("testcase"):
        counts["tests"] += 1
        node = case.get("classname", "").replace(".", "/") + ".py::" + case.get("name", "")
        if case.find("error") is not None:
            counts["errors"] += 1
            errored.append(node)
        elif case.find("failure") is not None:
            counts["failures"] += 1
            failed.append(node)
        elif case.find("skipped") is not None:
            counts["skipped"] += 1
    unexpected = [n for n in failed if n not in allowed_failures]
    ok = not errored and not unexpected
    return ok, dict(counts, errored=errored, failed=failed, unexpected_failures=unexpected)


def steps(tree, out, py, workers):
    av, avi = out / "analytical_varpro", out / "analytical_varpro_independent"
    sc, sci = out / "scientific_consolidation", out / "scientific_consolidation_independent"
    tmp = out / "pytest_tmp"
    tmp.mkdir(parents=True, exist_ok=True)  # pytest creates --basetemp but not its parent
    pytest = [py, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rfEsx"]
    S = []

    def add(name, cmd, env=None, expect=(0,), kind="reproduction", junit=None, allowed_failures=()):
        S.append(dict(name=name, cmd=cmd, env=env or {}, expect=list(expect), kind=kind,
                      junit=junit, allowed_failures=list(allowed_failures)))

    # tests
    add("pytest_default", pytest + [f"--basetemp={tmp}/default", f"--junitxml={out}/tests/pytest_default.xml"],
        kind="tests", junit=out / "tests" / "pytest_default.xml")
    add("pytest_gui_offscreen", pytest + ["-m", "gui", f"--basetemp={tmp}/gui", f"--junitxml={out}/tests/pytest_gui.xml"],
        kind="tests", junit=out / "tests" / "pytest_gui.xml")
    add("pytest_slow", pytest + ["-m", "slow", f"--basetemp={tmp}/slow", f"--junitxml={out}/tests/pytest_slow.xml"],
        kind="tests", junit=out / "tests" / "pytest_slow.xml")
    # the 3 golden scientific-acceptance failures are expected (docs/GOLDEN_ACCEPTANCE_AUDIT.md)
    add("pytest_scientific_acceptance", pytest + ["-m", "scientific_acceptance", f"--basetemp={tmp}/acc",
                                                  f"--junitxml={out}/tests/pytest_acceptance.xml"],
        expect=(0, 1), kind="tests", junit=out / "tests" / "pytest_acceptance.xml",
        allowed_failures=GOLDEN_EXPECTED_FAILURES)
    # analytical VarPro / TRF campaign, original seeds (reproduction)
    env_av = {"HMFIT_ANALYTICAL_OUT": str(av)}
    # m7a reads the starts written by refmodel, so it must run after it
    for ph in ("jacobian", "refmodel", "m7a", "hparams", "production", "strategies", "confirm"):
        add(f"av_{ph}", [py, "-m", "validation.analytical_varpro", ph, "--workers", str(workers)], env_av)
    # scientific consolidation (calibration, confirmation, C15, C20, bootstrap)
    env_sc = {"HMFIT_CONSOLIDATION_OUT": str(sc)}
    for ph in ("optcal", "optconf", "optcalball", "optconfball", "c20", "boot", "c15profiles", "c15design"):
        add(f"sc_{ph}", [py, "-m", "validation.scientific_consolidation", ph, "--workers", str(workers)], env_sc)
    # independent confirmation with new seed bases (never used before)
    env_avi = {"HMFIT_ANALYTICAL_OUT": str(avi), "HMFIT_ANALYTICAL_SEED_BASE": str(INDEPENDENT_AV_SEED)}
    add("avi_confirm", [py, "-m", "validation.analytical_varpro", "confirm", "--workers", str(workers)], env_avi,
        kind="independent")
    env_sci = {"HMFIT_CONSOLIDATION_OUT": str(sci), "HMFIT_CONSOLIDATION_SEED_BASE": str(INDEPENDENT_SC_SEED)}
    for ph in ("optconf", "optconfball", "c20", "boot"):
        add(f"sci_{ph}", [py, "-m", "validation.scientific_consolidation", ph, "--workers", str(workers)], env_sci,
            kind="independent")
    # performance alone on the machine (fewer workers, no other campaign running)
    add("av_perf", [py, "-m", "validation.analytical_varpro", "perf", "--workers", "8"], env_av)
    # golden acceptance audit: main, the branch before the consolidation fixes, the validated tree
    gold = out / "golden"
    for name, ref in GOLDEN_TREES.items():
        add(f"golden_tree_{name}", ["git", "worktree", "add", "--force", "--detach", str(gold / "trees" / name), ref],
            kind="golden")
        add(f"golden_{name}", [py, "-I", str(tree / "validation" / "golden_audit.py"), str(gold / "trees" / name),
                               str(gold / f"{name}.json")], kind="golden")
    add("golden_validated", [py, "-I", str(tree / "validation" / "golden_audit.py"), str(tree),
                             str(gold / "validated.json")], kind="golden")
    # reports and tables
    add("av_report", [py, "-m", "validation.analytical_varpro_report"], env_av, kind="report")
    add("avi_report", [py, "-c", "import json; from validation import analytical_varpro as V, "
                                 "analytical_varpro_report as R; V.write_json('summary.json', "
                                 "{'provenance': V.provenance(), 'protocol': V.CONFIRM_PROTOCOL, "
                                 "'confirm': R.summary_confirm()})"], env_avi, kind="report")
    for ph in ("optcal", "optconf", "c20", "boot", "c15profiles", "c15design"):
        add(f"sc_table_{ph}", [py, "-m", "validation.consolidation_analysis", ph, "--out", str(sc)], kind="report")
    for ph in ("optconf", "c20", "boot"):
        add(f"sci_table_{ph}", [py, "-m", "validation.consolidation_analysis", ph, "--out", str(sci)], kind="report")
    return S


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--only", nargs="*", help="run only these steps (still resumable)")
    a = ap.parse_args(argv)
    tree, out = Path(a.tree).resolve(), Path(a.out).resolve()
    if out == tree or tree in out.parents:
        raise SystemExit("--out must be outside the executed tree")
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    (out / "tests").mkdir(exist_ok=True)
    sha = out_of(["git", "rev-parse", "HEAD"], cwd=tree)
    if out_of(["git", "status", "--porcelain"], cwd=tree):
        raise SystemExit(f"tree {tree} is not clean:\n{out_of(['git', 'status', '--porcelain'], cwd=tree)}")
    state_path = out / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else None
    if state and state["sha"] != sha:
        raise SystemExit(f"{out} belongs to commit {state['sha']}, the tree is at {sha}")
    if state is None:
        hashes = tracked_hashes(tree)
        state = dict(sha=sha, branch=out_of(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=tree),
                     tree=str(tree), out=str(out), started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                     git_status_at_start=out_of(["git", "status", "--porcelain"], cwd=tree),
                     tracked_files=len(hashes), tracked_sha256=hashes, input_data_sha256=input_hashes(tree),
                     thread_environment=THREADS, workers=a.workers, python=a.python,
                     seed_bases=dict(analytical_varpro=ORIGINAL_AV_SEED, consolidation=7_232_616,
                                     independent_analytical_varpro=INDEPENDENT_AV_SEED,
                                     independent_consolidation=INDEPENDENT_SC_SEED),
                     platform=platform.platform(), steps={})
        (out / "environment.txt").write_text(environment(tree, a.python))
    env = dict(os.environ, **THREADS, QT_QPA_PLATFORM="offscreen", PYTHONDONTWRITEBYTECODE="1",
               PYTHONHASHSEED="0")
    for k in ("HMFIT_ANALYTICAL_OUT", "HMFIT_ANALYTICAL_SEED_BASE", "HMFIT_CONSOLIDATION_OUT",
              "HMFIT_CONSOLIDATION_SEED_BASE"):
        env.pop(k, None)
    plan = steps(tree, out, a.python, a.workers)
    state["plan"] = [dict(name=s["name"], command=shlex.join(s["cmd"]), env=s["env"], kind=s["kind"]) for s in plan]
    state_path.write_text(json.dumps(state, indent=1))
    for s in plan:
        if a.only and s["name"] not in a.only:
            continue
        if state["steps"].get(s["name"], {}).get("status") == "done":
            continue
        print(f"[definitive] {s['name']} ...", flush=True)
        start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rc, secs = sh(s["cmd"], cwd=tree, env=dict(env, **s["env"]), log=out / "logs" / f"{s['name']}.log")
        status = "done" if rc in s["expect"] else "failed"
        verdict = None
        if s.get("junit"):
            ok, verdict = junit_verdict(s["junit"], s["allowed_failures"])
            if not ok:
                status = "failed"
        state["steps"][s["name"]] = dict(status=status, returncode=rc, seconds=secs, start_utc=start,
                                         command=shlex.join(s["cmd"]), env=s["env"], kind=s["kind"],
                                         junit=verdict)
        state_path.write_text(json.dumps(state, indent=1))
        print(f"[definitive] {s['name']}: {status} (rc {rc}, {secs:.0f} s)", flush=True)
    # the executed tree must be unchanged
    after = tracked_hashes(tree)
    state["tree_unchanged"] = dict(git_status_at_end=out_of(["git", "status", "--porcelain"], cwd=tree),
                                   tracked_sha256_identical=after == state["tracked_sha256"],
                                   changed=[f for f in after if after[f] != state["tracked_sha256"].get(f)])
    state["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    state_path.write_text(json.dumps(state, indent=1))
    print(json.dumps(state["tree_unchanged"], indent=1))


if __name__ == "__main__":
    main()
