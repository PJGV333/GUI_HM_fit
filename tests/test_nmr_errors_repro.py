import numpy as np
import pytest
from hmfit_core.utils.errors import compute_errors_nmr_varpro

class MockRes:
    def __init__(self, m, n_abs, nspec):
        self.m = m
        self.n_abs = n_abs
        self.nspec = nspec
        # the same concentrations in every call, as a solver at given constants
        self.C, self.Co = np.random.rand(m, n_abs), np.random.rand(m, nspec)
    def concentraciones(self, k):
        return self.C, self.Co

def test_nmr_errors_realistic_11():
    m = 20
    # 1:1 model: H, G, HG
    # nspec=3, ncomp=2
    modelo = np.array([
        [1, 0], # H
        [0, 1], # G
        [1, 1], # HG
    ])
    nas = [] 
    k = np.array([3.0]) # log10K of HG
    
    # Simple titration: constant H, increasing G
    H_tot = 1e-3 * np.ones(m)
    G_tot = np.linspace(0, 2e-3, m)
    
    # Exact 1:1 speciation at K = 1000
    b_ = H_tot + G_tot + 1e-3
    C_HG = 0.5 * (b_ - np.sqrt(b_ ** 2 - 4 * H_tot * G_tot))
    C_H = H_tot - C_HG
    C_G = G_tot - C_HG
    Co = np.column_stack([C_H, C_G, C_HG])
    C_abs = Co # all absorbent
    
    class MockRes:
        def concentraciones(self, k):
            return C_abs, Co

    res = MockRes()
    # a titration curve with noise. The data used to be uniform noise, unrelated to the model:
    # they do not locate the constant, and no standard error is reported then (next test)
    rng = np.random.default_rng(11)
    dq = ((8.0 * C_H + 9.0 * C_HG) / H_tot + rng.normal(0, 2e-3, m)).reshape(m, 1)
    
    err_res = compute_errors_nmr_varpro(k, res, dq, H_tot, modelo, nas, mask=None)
    
    print(f"\n[TEST REALISTIC] SE_log10K: {err_res['SE_log10K']}")
    print(f"[TEST REALISTIC] s2: {err_res['covfit']}")
    print(f"[TEST REALISTIC] dof: {err_res['dof']}")
    
    assert err_res["SE_log10K"][0] > 0
    assert np.isfinite(err_res["covfit"])

def test_noise_without_titration_does_not_locate_the_constant():
    """Same design with pure noise: the value stays, a standard error of many decades is not given."""
    m = 20
    H_tot, G_tot = 1e-3 * np.ones(m), np.linspace(0, 2e-3, m)
    b_ = H_tot + G_tot + 1e-3
    C_HG = 0.5 * (b_ - np.sqrt(b_ ** 2 - 4 * H_tot * G_tot))
    Co = np.column_stack([H_tot - C_HG, G_tot - C_HG, C_HG])

    class Res:
        def concentraciones(self, k):
            return Co, Co

    # an alternating signal has no component along the curve
    dq = (8.0 + 1e-2 * (-1.0) ** np.arange(m)).reshape(m, 1)
    out = compute_errors_nmr_varpro(np.array([3.0]), Res(), dq, H_tot, np.array([[1, 0], [0, 1], [1, 1]]), [], mask=None)
    assert np.isnan(out["SE_log10K"][0])


def test_nmr_errors_mask_none_uses_signal_h():
    m = 4
    nP = 2
    C_abs = np.array([[1.0], [2.0], [3.0], [4.0]])
    Co = np.column_stack([C_abs[:, 0], np.full(m, 0.5)])

    class MockRes:
        def concentraciones(self, k):
            return C_abs, Co

    res = MockRes()
    H = np.column_stack([
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([2.0, 1.0, 4.0, 3.0]),
    ])
    deltas = np.array([10.0, 20.0])
    dq = np.zeros((m, nP), dtype=float)
    for j in range(nP):
        dq[:, j] = (C_abs[:, 0] / H[:, j]) * deltas[j]

    modelo = np.array([[1.0], [1.0]])
    nas = [1]
    k = np.array([1.0])

    err_res = compute_errors_nmr_varpro(k, res, dq, H, modelo, nas, mask=None)

    assert np.allclose(err_res["coef"][0], deltas, rtol=1e-6, atol=1e-8)
    assert np.max(np.abs(err_res["residuals_vec"])) < 1e-8

def test_nmr_errors_dof_logic():
    m = 40
    nP = 3
    n_abs = 2
    nspec = 4
    p = 2 # number of parameters k
    k = np.array([2.0, 3.0])
    
    res = MockRes(m, n_abs, nspec)
    H = np.ones(m)
    # responses of the mock species plus noise: pure noise left the constants not located (SE = NaN) in some draws
    dq = res.concentraciones(k)[0] @ np.random.rand(n_abs, nP) + np.random.normal(0, 1e-3, (m, nP))
    modelo = np.random.rand(nspec, 2) # nspec x n_comp
    nas = [0, 1] # indices of non-absorbent species
    
    # Test without mask
    err_res = compute_errors_nmr_varpro(k, res, dq, H, modelo, nas, mask=None)
    assert np.isfinite(err_res["covfit"]), "s2 should be finite"
    assert not np.all(err_res["SE_log10K"] == 0), "SE should not be all zero"
    
    # Test with mask
    mask = np.ones((m, nP), dtype=bool)
    # fixed_mask where the second parameter is fixed
    fixed_mask = np.array([False, True])
    err_res_masked = compute_errors_nmr_varpro(k, res, dq, H, modelo, nas, mask=mask, fixed_mask=fixed_mask)
    assert np.isfinite(err_res_masked["covfit"]), "s2 with mask should be finite"
    assert err_res_masked["SE_log10K"][1] == 0, "Fixed parameter SE should be 0"
    assert err_res_masked["SE_log10K"][0] > 0, f"Free parameter SE should be > 0, got {err_res_masked['SE_log10K'][0]}"
    # dof = n_obs - free nonlinear params - linear coefficients (limiting shifts) solved by VarPro
    expected_dof = m * nP - 1 - int(err_res_masked["n_linear"])
    assert err_res_masked["n_linear"] > 0
    assert err_res_masked["dof"] == expected_dof, f"dof should be {expected_dof}, got {err_res_masked['dof']}"
    assert err_res_masked["percK"][0] > 0, "Percent error should be non-zero"

    # Test with p_free = 0 (all fixed)
    fixed_mask_all = np.array([True, True])
    with pytest.warns(UserWarning, match="All parameters are fixed"):
        err_all_fixed = compute_errors_nmr_varpro(k, res, dq, H, modelo, nas, mask=mask, fixed_mask=fixed_mask_all)
    assert np.all(err_all_fixed["SE_log10K"] == 0), "All SE should be 0 if all params are fixed"
    assert np.all(err_all_fixed["percK"] == 0), "All % error should be 0 if all params are fixed"

def test_nmr_errors_fallback_logic():
    """Mocks the logic in nmr_processor.py when nas is empty."""
    m = 40
    nP = 3
    p = 5 # number of free parameters
    
    # Simulate residuals_vec
    residuals_vec = np.random.normal(0, 0.01, size=(m * nP))
    
    # This is what nmr_processor.py does on lines 415-417
    N_res = residuals_vec.size
    N_par = p
    dof = N_res - N_par
    
    SS_res = float(np.sum(residuals_vec**2))
    
    # Line 459 in nmr_processor.py
    s2 = (SS_res / dof) if dof > 0 else np.nan
    
    assert np.isfinite(s2), f"s2 should be finite, got {s2} (dof={dof})"
    assert dof == 115, f"dof should be 115, got {dof}"

def test_nmr_errors_stability_diag():
    m = 10
    nP = 2
    n_abs = 2
    nspec = 2
    k = np.array([2.0])
    
    res = MockRes(m, n_abs, nspec)
    dq = np.random.rand(m, nP)
    H = np.ones(m)
    modelo = np.array([[1, 0], [0, 1]])
    nas = []
    
    err_res = compute_errors_nmr_varpro(k, res, dq, H, modelo, nas)
    
    assert "stability_diag" in err_res
    diag = err_res["stability_diag"]
    assert "status" in diag
    assert "cond_jjt" in diag
    assert "diag_summary" in diag
    assert "diag_full" in diag
    # Since JJT is random/well-conditioned here, status should be excellent or warn
    assert diag["status"] in ["excellent", "warn", "critical"]

if __name__ == "__main__":
    test_nmr_errors_dof_logic()
    test_nmr_errors_fallback_logic()
