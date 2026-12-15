"""Outer-optimization infrastructure for equilibrium fits.

Layers (docs/ANALYTICAL_VARPRO_OPTIMIZATION.md):

* ``sensitivities``  implicit derivatives of the equilibrium concentrations
  with respect to the fitted parameters (batched over titration points);
* ``varpro``         derivative of the variable-projection (profiled) residual
  of the spectral model, Golub--Pereyra and Kaufman forms;
* ``spectroscopy``   residual model whose squared norm is exactly the
  production spectroscopy objective, with a Jacobian provider that is
  analytic where verified and central finite differences elsewhere;
* ``nmr``            the same for the NMR chemical-shift model;
* ``local``          bounded trust-region reflective least squares (SciPy TRF)
  with fixed-parameter elimination;
* ``search``         optimizer-independent initialization and search
  strategies (guided start, multi-start, profile search, Auto);
* ``validation``     common result-validation policy (status fields).

Nothing here changes the chemical model, the experimental decisions or the
estimator requested by the user.
"""
