"""NMR result validation counts only the estimable limiting shifts as linear parameters.

Roelens, Vacca & Venturi 2009 (DOI 10.1002/chem.200802298), case B: 1:1 R+G model, three
nuclei (NH-2 and NH-1 on R, Me on G), 58 observed shifts. Each nucleus has two limiting
shifts (free reagent and RG), so p = 1 + 6 and dof = 51. The former count, n_signals x
n_species = 9, included three structurally null shifts and gave dof = 48.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np

from validation import literature_benchmark as lb


def test_case_b_validation_dof_equals_the_estimator_dof():
    from hmfit_core.api import run_nmr_fit

    case = lb.load_case("r09a-r1-11-3n")
    conc, shifts = lb.numeric_table(case)
    with tempfile.TemporaryDirectory() as td:
        cfg = lb.gui_config(case, os.path.join(td, "c.xlsx"), conc, shifts)
        cfg["weights_mode"] = "unit"
        result = run_nmr_fit(cfg, progress_cb=lambda _m: None)
    ident = case["dof_identity"]
    local = result["optimization_validation"]["assessments"]["local_optimality"]
    assert local["residual_dof"] == ident["m"] - ident["p"] == 51
    # The reported SE (joint linearization, HypNMR 0.1179) is unchanged by this fix.
    np.testing.assert_allclose(result["constants"][0]["SE_log10K"], 0.117883, atol=5e-6)
