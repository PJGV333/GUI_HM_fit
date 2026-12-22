# SPDX-License-Identifier: GPL-3.0-or-later
"""Statistics of a fit to spectra reconstructed with a truncated SVD (the "EFA" option).

The fit minimizes the distance to ``Y_rec = P_k(Y_exp)``, the reconstruction of the experimental
matrix with its ``k`` largest singular values. That objective is not changed here. What this
module supplies is what the residuals against ``Y_rec`` cannot give: the experimental noise and
its propagation to the constants.

* ``R_exp = Y_exp - Y_calc``, ``R_rec = Y_rec - Y_calc``, ``R_removed = Y_exp - Y_rec``. In the
  unweighted, unconstrained fit ``R_rec`` and ``R_removed`` are orthogonal, so
  ``RSS_exp = RSS_rec + RSS_removed``: a variance estimated from ``R_rec`` with the degrees of
  freedom of the full matrix is too small by the noise that the SVD removed.
* The fitted constants are a function of ``Y_exp`` through ``P_k``. To first order
  ``d theta = -(J J^T)^-1 <J, W * DP_k[dY_exp]>`` and ``DP_k`` is self-adjoint, so the influence
  of the experimental noise is ``H_j = DP_k[W * J_j] / W`` and
  ``Cov = s^2 (J J^T)^-1 H H^T (J J^T)^-1``, with s^2 from ``R_exp``. When ``k`` is at least the
  chemical rank and the noise is small, ``H = J`` to first order and the result is the covariance
  of the fit without EFA: the reconstruction does not improve the precision of the constants.

Conditions: independent errors with the variance implied by the weights (as without EFA), noise
small enough for a linear expansion, and ``k`` not lower than the number of independent absorbing
concentration profiles. With a lower rank the constants can be shifted or lose precision in a way
that this expansion does not guarantee to describe; no standard error is given.
"""
from __future__ import annotations

import numpy as np

UNCERTAINTY_SCHEMA = "experimental_noise_v1"
METHOD_EXPERIMENTAL = "Linearized covariance (Jacobian), variable projection"
METHOD_RECONSTRUCTED = ("Linearized covariance with the experimental residual variance, propagated through the "
                        "SVD reconstruction (EFA)")
LEGACY_NOTE = ("Calculated with a method of an earlier version: the standard errors, RMS and LOF refer to the "
               "SVD-reconstructed (EFA) spectra, not to the experimental ones, and the standard errors are usually "
               "too small. The stored values are shown unchanged; run the fit again to obtain the corrected ones.")
#: how far above the white-noise edge the first discarded singular value must be to be reported
STRUCTURE_FACTOR = 1.1


def truncated_svd_derivative(U, s, Vt, k, G):
    """Directional derivative at ``Y = U diag(s) Vt`` of the rank-k truncation, applied to ``G``.

    The map is self-adjoint (``P_k(Y)`` is the gradient of half the sum of the k largest squared
    singular values), so the same function propagates a perturbation and its adjoint."""
    U, s, Vt, G = (np.asarray(a, dtype=float) for a in (U, s, Vt, G))
    p = s.size
    k = int(k)
    if k >= p:
        return G.copy()
    A = U.T @ G @ Vt.T
    K = np.zeros_like(A)
    K[:k, :k] = A[:k, :k]
    si, sj = s[:k, None], s[None, k:]
    den = si ** 2 - sj ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        K[:k, k:] = (si ** 2 * A[:k, k:] + si * sj * A[k:, :k].T) / den
        K[k:, :k] = ((si ** 2 * A[k:, :k].T + si * sj * A[:k, k:]) / den).T
    out = U @ K @ Vt
    Uk, Vk = U[:, :k], Vt[:k, :]
    UtG = Uk.T @ G
    out += Uk @ (UtG - (UtG @ Vt.T) @ Vt)          # outside the row space of the thin SVD
    GV = G @ Vk.T
    out += (GV - U @ (U.T @ GV)) @ Vk              # outside its column space
    return out


class SpectralPreprocessing:
    """SVD truncation and baseline of the experimental spectra, repeatable on simulated data.

    ``rank``: singular values kept (None: no reconstruction). ``baseline_channels``: indices of
    the channels whose mean is subtracted (None: no baseline). Matrices are points x channels."""

    def __init__(self, rank=None, baseline_channels=None, per_spectrum=True):
        self.rank = None if rank is None else int(rank)
        self.baseline_channels = None if baseline_channels is None else np.asarray(baseline_channels, dtype=int)
        self.per_spectrum = bool(per_spectrum)

    @classmethod
    def from_dict(cls, d):
        d = d or {}
        return cls(d.get("rank"), d.get("baseline_channels"), d.get("per_spectrum", True))

    def to_dict(self):
        return {"rank": self.rank, "per_spectrum": self.per_spectrum,
                "baseline_channels": None if self.baseline_channels is None else self.baseline_channels.tolist()}

    def baseline(self, Y):
        Y = np.asarray(Y, dtype=float)
        if self.baseline_channels is None or self.baseline_channels.size == 0:
            return np.zeros(Y.shape[0])
        part = Y[:, self.baseline_channels]
        return np.nan_to_num(np.nanmean(part, axis=1)) if self.per_spectrum else np.full(Y.shape[0], np.nanmean(part))

    def __call__(self, Y):
        """What the fit receives for the experimental matrix ``Y``."""
        Y = np.asarray(Y, dtype=float)
        if self.rank is not None and self.rank < min(Y.shape):
            U, s, Vt = np.linalg.svd(Y, full_matrices=False)
            Y = (U[:, :self.rank] * s[:self.rank]) @ Vt[:self.rank, :]
        return Y - self.baseline(Y)[:, None]


def experimental_covariance(J_free, W, cov_unit, Y_raw, rank, resid_exp):
    """Influence of the experimental noise and covariance of the free constants, for s^2 = 1.

    J_free: (p, points*channels) weighted Jacobian; W: residual multipliers (points x channels);
    cov_unit: (J J^T)^-1; Y_raw: the experimental matrix that was decomposed; resid_exp:
    unweighted experimental residuals, used for the noise of channels with zero weight (they do
    not enter the objective, but they do enter the SVD). Returns (H, covariance)."""
    J = np.asarray(J_free, dtype=float)
    W = np.asarray(W, dtype=float)
    U, s, Vt = np.linalg.svd(np.asarray(Y_raw, dtype=float), full_matrices=False)
    pos = W > 0
    inv = np.divide(1.0, W, out=np.zeros_like(W), where=pos)
    unit = None
    if not pos.all():
        r = np.asarray(resid_exp, dtype=float)
        s0 = np.sqrt(np.mean((r[pos] * W[pos]) ** 2))
        rms = np.sqrt(np.mean(r ** 2, axis=0, keepdims=True))
        unit = np.broadcast_to(rms / s0 if s0 > 0 else 0.0 * rms, W.shape)
        inv = np.where(pos, inv, unit)
    H = np.empty_like(J)
    for j in range(J.shape[0]):
        H[j] = (truncated_svd_derivative(U, s, Vt, rank, W * J[j].reshape(W.shape)) * inv).reshape(-1)
    B = cov_unit @ H
    return H, B @ B.T


def _rms(a):
    return float(np.sqrt(np.mean(np.square(a)))) if np.size(a) else float("nan")


def reconstruction_report(Y_raw, rank, Y_exp, Y_rec, Y_calc, n_profiles):
    """Separate statistics against the experimental and the reconstructed spectra.

    Y_raw: experimental matrix before the baseline (the one decomposed); Y_exp, Y_rec, Y_calc:
    experimental, reconstructed and calculated spectra in the scale of the fit (baseline
    subtracted). n_profiles: independent absorbing concentration profiles of the fitted model."""
    Y_exp, Y_rec, Y_calc = (np.asarray(a, dtype=float) for a in (Y_exp, Y_rec, Y_calc))
    s = np.linalg.svd(np.asarray(Y_raw, dtype=float), compute_uv=False)
    m, n = np.shape(Y_raw)
    k = int(rank)

    def stats(Y):
        R = Y - Y_calc
        tot = float(np.sum((Y - Y.mean()) ** 2))
        rss = float(np.sum(R ** 2))
        return {"RMS": _rms(R), "RSS": rss, "LOF": 0.0 if tot <= 1e-30 else 100.0 * rss / tot,
                "MAE": float(np.mean(np.abs(R)))}
    removed = Y_exp - Y_rec
    energy = float(np.sum(s ** 2))
    out = {"rank": k, "rank_max": int(s.size), "rank_selection": "set by the user", "scope": "global truncated SVD",
           "experimental": stats(Y_exp), "reconstruction": stats(Y_rec),
           "removed": {"RMS": _rms(removed), "RSS": float(np.sum(removed ** 2)), "norm": float(np.linalg.norm(removed)),
                       "largest_singular_value": float(s[k]) if k < s.size else 0.0},
           "energy_kept_fraction": 1.0 if energy <= 0 else float(np.sum(s[:k] ** 2) / energy),
           "energy_removed_fraction": 0.0 if energy <= 0 else float(np.sum(s[k:] ** 2) / energy),
           "singular_values": s.tolist(), "absorbing_profiles": int(n_profiles)}
    # Is the first discarded component larger than white noise can make it?
    tail = s[k + 1:]
    dof = (m - k - 1) * (n - k - 1)
    structure, edge = None, None
    if tail.size >= 3 and dof > 0:
        noise = float(np.sqrt(np.sum(tail ** 2) / dof))
        edge = noise * (np.sqrt(m - k) + np.sqrt(n - k))
        structure = bool(s[k] > STRUCTURE_FACTOR * edge)
        out["removed"]["noise_level"] = noise
    out["removed"]["white_noise_edge"] = edge
    out["removed"]["structure_above_noise"] = structure
    out["rank_sufficient"] = bool(k >= n_profiles)
    notes = []
    if k < n_profiles:
        notes.append(f"EFA keeps {k} singular value{'s' if k != 1 else ''}, but {n_profiles} species or groups absorb "
                     "independently in this model. Chemical signal may have been removed: the constants can be shifted "
                     "or lose precision, so no standard error is reported. Keep at least "
                     f"{n_profiles} singular values, or switch EFA off to fit the experimental spectra.")
    if structure:
        notes.append(f"The first singular value discarded by EFA ({s[k]:.3g}) is above the level expected from white "
                     f"noise ({edge:.3g}): the discarded part can contain a further species, an instrumental "
                     "component, or noise that is correlated or not uniform. With correlated noise, prefer the "
                     "bootstrap that resamples whole titration points.")
    out["notes"] = notes
    return out


def is_active(rank, shape) -> bool:
    """True when the reconstruction changes the data (fewer singular values than the maximum)."""
    return rank is not None and 0 < int(rank) < min(shape)


def legacy_reconstruction(config, statistics=None) -> bool:
    """True when a stored spectroscopy run used EFA with a reduced rank and has no record of the
    corrected method: its statistics refer to the reconstructed spectra."""
    cfg = config or {}
    try:
        kept = int(cfg.get("efa_eigenvalues") or 0)
    except (TypeError, ValueError):
        kept = 0
    return bool(cfg.get("efa_enabled")) and kept > 0 and not (statistics or {}).get("efa")


def report_text(r) -> str:
    """The EFA block of the text report."""
    e, c, d = r["experimental"], r["reconstruction"], r["removed"]
    lines = [f"EFA (global truncated SVD): {r['rank']} of {r['rank_max']} singular values kept, set by the user",
             "The optimizer fitted the reconstructed spectra; RMS, LOF, s² and SE refer to the experimental ones.",
             "Residuals            | RMS      | RSS      | LOF (%)",
             f"experimental - fit   | {e['RMS']:.3e} | {e['RSS']:.3e} | {e['LOF']:.3e}",
             f"reconstructed - fit  | {c['RMS']:.3e} | {c['RSS']:.3e} | {c['LOF']:.3e}",
             f"discarded by EFA     | {d['RMS']:.3e} | {d['RSS']:.3e} |",
             f"Sum of squares discarded: {100 * r['energy_removed_fraction']:.3g} % of the data (norm {d['norm']:.3g})"]
    lines += [">>> WARNING (EFA): " + n for n in r["notes"]]
    return "\n".join(lines)


def errors_context(export_data) -> dict | None:
    """Experimental data of a result calculated with EFA, for the uncertainty methods (None
    without EFA). Matrices are channels x points, as in the exported result."""
    ed = export_data or {}
    if not ed.get("efa") or not ed.get("Y_experimental"):
        return None
    return {"Y_exp": np.asarray(ed["Y_experimental"], dtype=float), "Y_raw": np.asarray(ed["Y_raw"], dtype=float),
            "rank": int(ed["efa"]["rank"]), "preprocessing": dict(ed["efa_preprocessing"])}


def simulated_origin(efa_context, y_fit):
    """(calculated, observed) spectra before SVD and baseline, for bootstraps that simulate new
    experimental spectra and repeat the whole treatment."""
    raw = np.asarray(efa_context["Y_raw"], dtype=float)
    base = SpectralPreprocessing.from_dict(efa_context["preprocessing"]).baseline(raw.T)
    return np.asarray(y_fit, dtype=float) + base[None, :], raw


BOOTSTRAP_NOTE = ("EFA: every replicate adds noise to the experimental spectra, repeats the SVD with the rank set by "
                  "the user ({rank}) and {last}. The choice of the rank is not repeated.")
