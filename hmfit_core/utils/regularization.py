# SPDX-License-Identifier: GPL-3.0-or-later
"""Spectral regularization conventions (P1.1 / P1.2 of the final consolidation).

Objective of the absorptivity problem for one set of constants (all modes):

    Phi(A) = sum_ij (W_ij (C A - Y)_ij)^2 + mu ||min(A, 0)||^2 + alpha tr(A L A^T)

with A (species x channels). The conventions differ in what mu, alpha and L
are:

``legacy`` / ``absolute`` (historical, unchanged)
    mu and alpha are absolute numbers and L = D2^T D2 with D2 the
    second difference by channel index. Both penalties scale as 1/unit^2 of
    the concentrations, and the smoothness penalty of a fixed spectral shape
    as n^-3 in the number of channels (index differences of a sampled curve
    shrink as 1/n^2, the number of terms grows as n), so the same numbers
    mean different estimators for different units or resolutions.

``dimensionless_v1``
    The user enters dimensionless mu~ and alpha~. With

        d_ref = mean_j lambda_max(T^T diag(W_.j^2) T)

    computed from the matrix T of component totals (points x components)
    and the residual multipliers W, fixed per dataset and independent of the
    constants (so the objective does not move during the outer optimization),

        mu_eff    = mu~ * d_ref
        alpha_eff = alpha~ * d_ref * n_lambda
        L         = L_x  (continuous second-derivative operator below)

    and the estimator is the ``absolute`` one with these values. Invariances:
    concentration unit (A ~ 1/s, penalties ~ 1/s^2, d_ref ~ s^2), global
    weight scale (data, penalties and d_ref all ~ c^2), and resolution: for a
    smooth spectral shape tr(A L_x A^T) approximates sum_s int (a_s'')^2 dx,
    independent of n_lambda, while the data curvature of that shape grows as
    n_lambda d_ref; the factor n_lambda keeps their ratio, hence the bias, fixed.
    The variance still follows the information in the data.

``L_x``: on the normalized coordinate x = (lambda - min) / (max - min) in
[0, 1], sorted, with spacings h_k, the second derivative at interior node i is
2 [(u_{i+1} - u_i)/h_+ - (u_i - u_{i-1})/h_-] / (h_- + h_+) (exact for
quadratics on any mesh) and the quadrature weight is (h_- + h_+)/2; L_x = D^T
diag(q) D, permuted back to the input channel order. Repeated or non-finite
channel coordinates are rejected.
"""
from __future__ import annotations

from typing import Any

import numpy as onp

CONVENTIONS = ("legacy", "absolute", "dimensionless_v1")
OPERATOR_INDEX = "index_second_difference"
OPERATOR_CONTINUOUS = "continuous_second_derivative_v1"


def index_second_difference(n: int) -> onp.ndarray:
    """Historical L = D2^T D2 by channel index (kept for legacy/absolute)."""
    n = int(max(n, 0))
    if n < 3:
        return onp.zeros((n, n), dtype=float)
    D2 = onp.zeros((n - 2, n), dtype=float)
    idx = onp.arange(n - 2)
    D2[idx, idx] = 1.0
    D2[idx, idx + 1] = -2.0
    D2[idx, idx + 2] = 1.0
    return D2.T @ D2


def normalized_coordinate(wavelengths) -> onp.ndarray:
    x = onp.asarray(wavelengths, dtype=float).ravel()
    if x.size < 3:
        raise ValueError("the continuous smoothness operator needs at least 3 channels")
    if not onp.isfinite(x).all():
        raise ValueError("channel coordinates must be finite")
    xs = onp.sort(x)
    if onp.any(onp.diff(xs) <= 0.0):
        raise ValueError("repeated channel coordinates: the second derivative is undefined")
    return (x - xs[0]) / (xs[-1] - xs[0])


def continuous_second_derivative(wavelengths) -> onp.ndarray:
    """L_x with tr(A L_x A^T) ~ sum_s int_0^1 (a_s'')^2 dx (any order, any mesh)."""
    x = normalized_coordinate(wavelengths)
    n = x.size
    order = onp.argsort(x)
    xs = x[order]
    h = onp.diff(xs)
    hm, hp = h[:-1], h[1:]
    D = onp.zeros((n - 2, n), dtype=float)
    rows = onp.arange(n - 2)
    s = hm + hp
    D[rows, rows] = 2.0 / (hm * s)
    D[rows, rows + 1] = -2.0 / (hm * hp)
    D[rows, rows + 2] = 2.0 / (hp * s)
    q = 0.5 * s
    Ls = D.T @ (q[:, None] * D)
    inv = onp.empty(n, dtype=int)
    inv[order] = onp.arange(n)
    return Ls[onp.ix_(inv, inv)]


def reference_curvature(totals, weights_row, n_lambda: int) -> float:
    """d_ref = mean over channels of lambda_max(T^T diag(W_.j^2) T)."""
    T = onp.asarray(totals, dtype=float)
    if T.ndim != 2 or T.shape[0] == 0:
        raise ValueError("totals must be a non-empty (points x components) matrix")
    T = T[:, onp.any(T != 0.0, axis=0)] if onp.any(T != 0.0) else T
    m = T.shape[0]
    W = None if weights_row is None else onp.abs(onp.asarray(weights_row, dtype=float))
    if W is None:
        d = float(onp.linalg.eigvalsh(T.T @ T).max())
    else:
        W = onp.broadcast_to(W if W.ndim == 2 else W.reshape(1, -1), (m, int(n_lambda)))
        W2 = W * W
        if onp.all(W2 == W2[0:1, :]):
            # weights constant along the points: lambda_max(T^T T) * w_j^2
            d = float(onp.linalg.eigvalsh(T.T @ T).max()) * float(onp.mean(W2[0]))
        else:
            d = float(onp.mean([onp.linalg.eigvalsh(T.T @ (T * W2[:, j, None])).max()
                                for j in range(W2.shape[1])]))
    if not onp.isfinite(d) or d <= 0.0:
        raise ValueError("degenerate reference curvature (all totals or weights zero)")
    return d


def resolve(convention: str, *, mu: float, alpha: float, n_lambda: int, wavelengths=None,
            totals=None, weights_row=None) -> dict[str, Any]:
    """Effective estimator of a convention: solver mode, mu, alpha, operator.

    Returns a dict with keys convention, solver_mode, mu_user, alpha_user,
    mu_effective, alpha_effective, operator, d_ref, n_lambda and
    smooth_matrix (None when alpha is 0).
    """
    convention = str(convention or "legacy").strip().lower()
    if convention not in CONVENTIONS:
        raise ValueError(f"weight_regularization_mode must be one of {CONVENTIONS}")
    mu = float(mu)
    alpha = float(alpha)
    if not (onp.isfinite(mu) and onp.isfinite(alpha)) or mu < 0.0 or alpha < 0.0:
        raise ValueError("mu and alpha_smooth must be finite and nonnegative")
    out = {"convention": convention, "mu_user": mu, "alpha_user": alpha, "n_lambda": int(n_lambda),
           "d_ref": None}
    if convention in ("legacy", "absolute"):
        L = index_second_difference(n_lambda) if alpha > 0.0 and n_lambda >= 3 else None
        out.update(solver_mode=convention, mu_effective=mu, alpha_effective=alpha if L is not None else 0.0,
                   operator=OPERATOR_INDEX, smooth_matrix=L)
        return out
    d_ref = reference_curvature(totals, weights_row, n_lambda)
    L = continuous_second_derivative(wavelengths) if alpha > 0.0 else None
    out.update(solver_mode="absolute", d_ref=d_ref, mu_effective=mu * d_ref,
               alpha_effective=alpha * d_ref * int(n_lambda) if L is not None else 0.0,
               operator=OPERATOR_CONTINUOUS, smooth_matrix=L)
    return out


def public_block(resolved: dict[str, Any], wavelengths=None) -> dict[str, Any]:
    """JSON-safe description that is enough to rebuild the same estimator."""
    block = {k: v for k, v in resolved.items() if k != "smooth_matrix"}
    if wavelengths is not None and resolved.get("operator") == OPERATOR_CONTINUOUS:
        block["channel_coordinates"] = [float(v) for v in onp.asarray(wavelengths, dtype=float).ravel()]
    return block


def rebuild(block: dict[str, Any], n_lambda: int) -> tuple[str, float, float, Any]:
    """(solver_mode, mu, alpha, smooth_matrix) of an exported block (bootstrap refits)."""
    alpha = float(block.get("alpha_effective") or 0.0)
    L = None
    if alpha > 0.0:
        if block.get("operator") == OPERATOR_CONTINUOUS:
            coords = block.get("channel_coordinates")
            if coords is None or len(coords) != int(n_lambda):
                raise ValueError("regularization block lacks the channel coordinates of its operator")
            L = continuous_second_derivative(coords)
        else:
            L = index_second_difference(n_lambda)
    return str(block.get("solver_mode") or "legacy"), float(block.get("mu_effective") or 0.0), alpha, L
