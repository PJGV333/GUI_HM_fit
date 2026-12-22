"""
Helpers for the "Non-cooperative" / statistical 1:N (or N:1) model.

The model is valid only for 2 components and a pure sequential series:
  - 1:N: (1,1), (1,2), ..., (1,N)
  - N:1: (1,1), (2,1), ..., (N,1)

This module infers N and the stage index j for each complex column so the
formation constants (beta) can be assigned robustly even when complex columns
are not ordered as HG, HG2, ...
"""

from __future__ import annotations

import numpy as onp
from typing import Iterable, Tuple


def _as_int_stoich(x: float) -> int:
    xi = int(round(float(x)))
    if abs(float(x) - xi) > 1e-9:
        raise ValueError("Non-cooperative needs integer stoichiometric coefficients (1..N).")
    return xi


def infer_noncoop_series(modelo: onp.ndarray) -> Tuple[int, onp.ndarray, onp.ndarray]:
    """
    Infer N and the stage index j for each complex column.

    Args:
        modelo: (n_comp, nspec) stoichiometry matrix.

    Returns:
        N: max stage in the 1:N or N:1 series (also equals n_complex).
        j_per_complex_col: (n_complex,) array with j in [1..N] for each complex column.
        complex_cols: (n_complex,) array with column indices in the original model.
    """
    M = onp.asarray(modelo, dtype=float)
    if M.ndim != 2:
        raise ValueError("The model matrix must be 2D.")
    n_comp, nspec = M.shape
    if n_comp != 2:
        raise ValueError("Non-cooperative needs exactly 2 components.")

    complex_cols = onp.arange(n_comp, nspec, dtype=int)
    n_complex = int(nspec - n_comp)
    if n_complex <= 0:
        raise ValueError("Non-cooperative needs at least one complex (1:N or N:1).")

    a = onp.array([_as_int_stoich(M[0, col]) for col in complex_cols], dtype=int)
    b = onp.array([_as_int_stoich(M[1, col]) for col in complex_cols], dtype=int)

    if onp.all(a == 1):
        stages = b
        orientation = "1:N"
    elif onp.all(b == 1):
        stages = a
        orientation = "N:1"
    else:
        raise ValueError(
            "Non-cooperative needs a complete 1:N or N:1 series of 2 components "
            "(for example (1,1),(1,2),... or (1,1),(2,1),...)."
        )

    if onp.any(stages <= 0):
        raise ValueError("Non-cooperative needs positive coefficients in the complexes.")

    N = int(onp.max(stages))
    expected = set(range(1, N + 1))
    got = set(int(x) for x in stages.tolist())
    if got != expected or n_complex != N:
        raise ValueError(
            f"Non-cooperative ({orientation}) needs exactly the complexes j=1..N; "
            f"expected {sorted(expected)}, got {sorted(got)} (n_complex={n_complex})."
        )

    return N, stages, complex_cols


def noncoop_derived_from_logK1(modelo: onp.ndarray, logK1: float) -> dict:
    """
    Compute stepwise macroscopic log10(K_j) and cumulative log10(beta_j) for Non-cooperative models.

    Args:
        modelo: (2, nspec) stoichiometry matrix.
        logK1: log10 of the first macroscopic step constant K1.

    Statistical factors (equal and independent sites): K_j = K_1 (N - j + 1) / (j N) and
    beta_j = K_1 ... K_j = K_1^j C(N, j) / N^j. K_1 is the only independent constant, so
    SE(log K_j) = SE(log K_1) and SE(log beta_j) = j SE(log K_1), fully correlated.

    Returns:
        dict with:
          - N: number of stages
          - logbeta_by_j: (N,) log10(beta_j)
          - species_by_j: (N,) index of the species of stage j in the model (its column)
          - logK_by_j: (N,) log10(K_j) for j=1..N
          - K_by_j: (N,) K_j values (linear)
    """
    N, stages, cols = infer_noncoop_series(modelo)
    js = onp.arange(1, N + 1, dtype=float)
    logK_by_j = float(logK1) + onp.log10((N - js + 1.0) / (js * float(N)))
    return {
        "N": int(N),
        "logK_by_j": onp.asarray(logK_by_j, dtype=float),
        "K_by_j": onp.power(10.0, logK_by_j),
        "logbeta_by_j": onp.cumsum(logK_by_j),
        "species_by_j": [int(cols[int(onp.flatnonzero(stages == j)[0])]) for j in range(1, N + 1)],
    }


def noncoop_block(modelo: onp.ndarray, logK1: float) -> Tuple[dict, str]:
    """(plain dict stored with the result, text for the report) of the derived constants."""
    d = noncoop_derived_from_logK1(modelo, logK1)
    M = onp.asarray(modelo, dtype=float)
    block = {"N": d["N"], "logK_by_j": d["logK_by_j"].tolist(), "logbeta_by_j": d["logbeta_by_j"].tolist(),
             "species_by_j": d["species_by_j"], "independent_constants": 1}
    lines = ["Derived constants (Non-cooperative). K1 is the only refined constant; the others follow from it:",
             "j | species | log10(Kj) | log10(beta)"]
    for j in range(1, d["N"] + 1):
        c = d["species_by_j"][j - 1]
        comp = ":".join(f"{v:g}" for v in M[:, c])
        lines.append(f"{j} | Sp{c + 1} ({comp}) | {block['logK_by_j'][j - 1]:.6g} | {block['logbeta_by_j'][j - 1]:.6g}")
    lines.append("SE(log Kj) = SE(log K1); SE(log beta_j) = j SE(log K1).")
    return block, "\n".join(lines)
