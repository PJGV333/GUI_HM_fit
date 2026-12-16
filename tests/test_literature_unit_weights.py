"""Production NMR path with explicit unit weights against the published HypNMR results.

``tests/test_literature_benchmark.py`` keeps the historical configuration (no
``weights_mode`` -> per-signal IRLS) and its strict xfails.  Six of them are attributed to
the IRLS weights; here the same pre-registered comparison (levels 1-3) is applied with
``weights_mode='unit'`` (the default for new projects), so that attribution is checked by
the production estimator itself and not only by the independent diagnostic.
"""
import pytest

from validation import literature_benchmark as lb

IRLS_ATTRIBUTED = ["r09a-r1-5sp", "r09b-r-qx", "r09a-r1-11-3n", "r09a-p2-058", "r09a-p2-106", "r09a-r1-3sp"]


@pytest.mark.parametrize("cid", IRLS_ATTRIBUTED + ["r09a-r1-11-me", "r09b-b-qx"])
def test_unit_weights_reproduce_published_fit(cid, monkeypatch):
    original = lb.gui_config
    monkeypatch.setattr(lb, "gui_config", lambda *a, **k: {**original(*a, **k), "weights_mode": "unit"})
    case = lb.load_case(cid)
    fit = lb.fit_case(case)
    assert fit["success"]
    cmp = lb.compare(case, fit)
    assert cmp["classification"] == "reproduce", {k: v.get("pass") for k, v in cmp["levels"].items() if "pass" in v}


def test_dilution_case_stays_unreproduced_with_unit_weights(monkeypatch):
    """The r09a-qx-dil discrepancy is not a weighting effect (docs/LITERATURE_BENCHMARK.md §6.2)."""
    original = lb.gui_config
    monkeypatch.setattr(lb, "gui_config", lambda *a, **k: {**original(*a, **k), "weights_mode": "unit"})
    case = lb.load_case("r09a-qx-dil")
    cmp = lb.compare(case, lb.fit_case(case))
    assert cmp["classification"] == "no reproduce"
    assert cmp["levels"]["L1"]["rel"] == pytest.approx(0.072, abs=0.002)
