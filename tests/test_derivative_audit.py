"""P1.6: analytic derivatives vs adaptive finite differences (subset of validation/derivative_audit.py)."""
import warnings

import pytest

from validation import derivative_audit as da


@pytest.mark.parametrize("name", ["1:1", "competition", "2:2"])
@pytest.mark.parametrize("unit", [0, 6])
def test_species_sensitivities_match_adaptive_fd(name, unit):
    warnings.simplefilter("ignore")
    err, fd_err = da.dc_case(name, unit, zero_first=True)
    assert err <= da.TOL_EXACT, (err, fd_err)


@pytest.mark.parametrize("setting", ["Free", "Step by step", "Non-cooperative"])
@pytest.mark.parametrize("weights", ["none", "point"])
def test_spectro_jacobian_is_exact_at_zero_residual(setting, weights):
    warnings.simplefilter("ignore")
    err, fd_err, sign = da.check_jacobian(*da.spectro_case("1:2", setting, weights, 3, 0.0))
    assert err <= da.TOL_EXACT and sign == "+", (err, fd_err, sign)


@pytest.mark.parametrize("name", ["1:1", "2:1"])
def test_nmr_jacobian_is_exact_at_zero_residual(name):
    warnings.simplefilter("ignore")
    err, fd_err, sign = da.check_jacobian(*da.nmr_case(name, 3, 0.0))
    assert err <= da.TOL_EXACT and sign == "+", (err, fd_err, sign)
