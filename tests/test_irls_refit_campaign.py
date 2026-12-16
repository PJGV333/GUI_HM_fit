"""Infrastructure of the preregistered NMR full-refit IRLS campaign (not its results)."""
import json

import numpy as np
import pytest

from validation import irls_refit_campaign as camp


def test_order_statistic_interval_uses_preregistered_ranks():
    samples = np.arange(1.0, 200.0)[:, None]  # 199 sorted values 1..199
    lo, hi = camp.order_stat_interval(np.random.default_rng(0).permutation(samples))
    assert (lo[0], hi[0]) == (5.0, 195.0)  # (B+1)*0.025 = 5


@pytest.mark.parametrize("covered,n,n_int,expected", [
    (380, 400, 400, "pass"), (360, 400, 400, "fail_undercoverage"),
    (399, 400, 400, "pass_conservative_wide"), (380, 400, 370, "fail_availability"),
])
def test_preregistered_verdict(covered, n, n_int, expected):
    assert camp.verdict(covered, n, n_int) == expected


def test_grid_identities_are_unique_and_frozen():
    cells = camp.grid()
    assert len({c["id"] for c in cells}) == len(cells)
    primary = {c["id"]: c for c in cells if c["role"] == "primary"}
    assert set(primary) == {"p11-homo", "p11-hetero", "p12-homo", "p12-hetero"}
    assert all(c["B"] == 199 for c in cells)
    assert [primary[k]["N"] for k in sorted(primary)] == [400, 400, 200, 200]


def test_simulation_is_reproducible_and_keeps_mask():
    cell = camp.grid()[1]
    a = camp.simulate(cell, np.random.default_rng(camp.seed_for(cell["id"], 3)))
    b = camp.simulate(cell, np.random.default_rng(camp.seed_for(cell["id"], 3)))
    np.testing.assert_array_equal(a, b)
    assert {tuple(x) for x in np.argwhere(~np.isfinite(a))} == set(camp.MASK_MISSING)


def test_smoke_campaign_resumes_without_repeating_and_rejects_changed_contract(tmp_path, monkeypatch):
    monkeypatch.setattr(camp, "_provenance", lambda: {"commit": "test"})
    cells = [c for c in camp.smoke_grid() if c["id"] == "smoke-p11-hetero"]
    camp.run(cells, tmp_path, workers=1, n_rep=1, progress=False)
    path = tmp_path / "smoke-p11-hetero.jsonl"
    first = json.loads(path.read_text().splitlines()[0])
    assert first["rep"] == 0 and first["methods"]["irls"]["fit_ok"]
    fr = first["methods"]["fr_el"]
    assert fr["n_success"] + fr["n_fail"] == 5 and fr["hc1_params"] >= 1
    assert first["methods"]["irls"]["local_check"]["reference"] == "nelder_mead_polish"
    # Simulated interruption: a torn second row is recomputed, the completed one is not.
    with path.open("a") as fh:
        fh.write('{"cell": "smoke-p11-hetero", "rep": 1, "tor')
    calls = []
    original = camp.run_replicate
    monkeypatch.setattr(camp, "run_replicate", lambda c, r: calls.append(r) or original(c, r))
    camp.run(cells, tmp_path, workers=1, n_rep=2, progress=False)
    assert calls == [1]
    rows = camp._read_rows(path)
    assert sorted(r["rep"] for r in rows) == [0, 1]
    assert rows[0] == first
    summary = camp.summarize(tmp_path)
    assert {s["method"] for s in summary} == {"unit", "irls", "fr_el", "fr_row"}
    changed = [dict(cells[0], B=7)]
    with pytest.raises(ValueError, match="contract|Inconsistent"):
        camp.run(changed, tmp_path, workers=1, n_rep=2, progress=False)
    monkeypatch.setattr(camp, "_provenance", lambda: {"commit": "other"})
    with pytest.raises(ValueError, match="provenance"):
        camp.run(cells, tmp_path, workers=1, n_rep=2, progress=False)
