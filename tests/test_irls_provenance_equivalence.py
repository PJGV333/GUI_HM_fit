"""Comparator for the cross-provenance equivalence check (synthetic rows only)."""
import json

from validation import irls_provenance_equivalence as eqv

PLAN = (("p11-homo", 0), ("p11-homo", 1))
CELL = {"id": "p11-homo", "B": 199}


def _write(raw, rows, commit="aaa", extra_manifest=None):
    raw.mkdir(parents=True)
    m = [{"contract": "irls-fullrefit-v1", "provenance": {"commit": commit, "dirty": False}, "cells": {"p11-homo": CELL}}]
    m += extra_manifest or []
    (raw / "manifest.jsonl").write_text("".join(json.dumps(e) + "\n" for e in m))
    (raw / "p11-homo.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _row(rep, **over):
    r = {"cell": "p11-homo", "rep": rep, "contract": "irls-fullrefit-v1", "seconds": 10.0 + rep,
         "methods": {"fr_row": {"samples": [[3.5, 3.51]], "lo": [3.4], "n_fail": 0, "seconds": 5.0},
                     "irls": {"est": [3.5], "fit_ok": True, "stop_reason": "weights_stable"}}}
    for k, v in over.items():
        r["methods"]["fr_row"][k] = v
    return r


def test_identical_except_timing_is_equivalent(tmp_path):
    _write(tmp_path / "o", [_row(0), _row(1)])
    _write(tmp_path / "n", [dict(_row(1), seconds=1.0), dict(_row(0), seconds=2.0)], commit="bbb")
    rep = eqv.compare(tmp_path / "o", tmp_path / "n", plan=PLAN)
    assert rep["verdict"] == "equivalent" and rep["summary"]["identical"] == 2


def test_last_bit_difference_in_a_bootstrap_sample_rejects(tmp_path):
    import numpy as np
    _write(tmp_path / "o", [_row(0), _row(1)])
    _write(tmp_path / "n", [_row(0), _row(1, samples=[[3.5, float(np.nextafter(3.51, 4))]])], commit="bbb")
    rep = eqv.compare(tmp_path / "o", tmp_path / "n", plan=PLAN)
    assert rep["verdict"] == "reject"
    assert rep["realizations"][1]["differing_paths"] == ["/methods/fr_row/samples[0][1]"]


def test_failure_state_type_and_missing_fields_reject(tmp_path):
    _write(tmp_path / "o", [_row(0), _row(1)])
    bad = _row(1, n_fail=1)
    del bad["methods"]["irls"]["stop_reason"]
    _write(tmp_path / "n", [dict(_row(0), methods={**_row(0)["methods"], "irls": {**_row(0)["methods"]["irls"], "fit_ok": 1}}), bad], commit="bbb")
    rep = eqv.compare(tmp_path / "o", tmp_path / "n", plan=PLAN)
    paths = [p for r in rep["realizations"] for p in r.get("differing_paths", [])]
    assert rep["verdict"] == "reject"
    assert "/methods/irls/fit_ok" in paths and "/methods/fr_row/n_fail" in paths
    assert any("stop_reason (missing in new)" in p for p in paths)


def test_missing_realization_or_manifest_problems_reject(tmp_path):
    _write(tmp_path / "o", [_row(0), _row(1)])
    _write(tmp_path / "n", [_row(0)], commit="bbb",
           extra_manifest=[{"contract": "irls-fullrefit-v1", "provenance": {"commit": "ccc"}, "cells": {"p11-homo": CELL}}])
    rep = eqv.compare(tmp_path / "o", tmp_path / "n", plan=PLAN)
    assert rep["verdict"] == "reject" and rep["summary"]["missing_or_duplicated"] == 1 and rep["problems"]


def test_plan_is_fixed():
    assert len(eqv.PLAN) == 30 and set(r for _, r in eqv.PLAN) == set(range(5)) and eqv.EXCLUDED_KEYS == {"seconds"}
