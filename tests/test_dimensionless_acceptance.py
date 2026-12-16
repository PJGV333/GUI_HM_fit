"""P1.4 positive scientific acceptance of dimensionless_v1 (docs/SCIENTIFIC_ACCEPTANCE.md).

Re-runs the pre-registered confirmatory protocol (seeds 1001-1060, alpha~
from the committed calibration result) and requires every pre-registered
criterion. The historical criterion
(test_spectro_golden_scientific_fit_quality) is kept unchanged next to it.
"""
import json
import tempfile

import pytest

from validation import dimensionless_acceptance as acc


@pytest.mark.scientific_acceptance
def test_dimensionless_v1_confirmatory_acceptance():
    calibration = json.loads((acc.RESULTS / "dimensionless_acceptance_calibration.json").read_text())
    alpha = calibration["alpha_tilde_chosen"]
    with tempfile.TemporaryDirectory() as tmp:
        rows = acc.run_phase("confirmatory", sorted({0.0, alpha}), tmp)
        values, passed, informative = acc.confirm(rows, alpha)
        values["unit_invariance_max_abs_shift"] = acc.unit_invariance(alpha, tmp)
    passed["unit_invariance_max_abs_shift"] = (
        values["unit_invariance_max_abs_shift"] <= acc.CRITERIA["unit_invariance_max_abs_shift"])
    assert informative["fit_failures"] == 0
    failed = {k: values[k] for k, ok in passed.items() if not ok}
    assert not failed, failed
