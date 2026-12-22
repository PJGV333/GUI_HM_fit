"""Acid-base at known pH with several acid-base components (UV-Vis and NMR).

With pH a known input of each sample, the speciation of every component follows from its own
constants: alpha_c(pH; log beta_c). The observable model is linear in the species responses:

* NMR (fast exchange): each signal belongs to one component, chosen explicitly
  (``signal_components``); delta_s = sum_i alpha_ci(pH) delta_si over the species of that
  component [+ baseline]. The proton is not an eligible component. A system with one
  component assigns every signal to it (recorded as such); with several, a signal without
  a component is an error that names it, never component 0 by default.
* UV-Vis (Beer-Lambert): A_w = sum over the absorbing species of every component of
  alpha_ci(pH) e'_ciw [+ baseline], e' = (analytical concentration x path) x epsilon, the
  scale each component's constant concentration carries in the fraction-based single
  component path (unchanged). ``absorbing_species`` lists them (default: every species).
  With totals or path lengths that change along the samples (``dataset.totals``,
  ``dataset.path_length``; hmfit_core.acid_base_samples) the columns of component c are
  w_cj alpha_ci, w_cj = l_j C_cj, and the responses are the molar ones.

The constants of one component (``fitted_component``, the analyte) are the parameters; the
other components keep the constants of the model (reported as held). The linear responses
are estimated by ordinary or weighted least squares per channel, exactly as in the single
component path (no automatic NNLS or penalty). Residual and analytic Jacobian follow
:class:`hmfit_core.acid_base.AcidBaseLinearModel` (Golub-Pereyra per group of channels).

Structural rank deficiency. The fractions of every component sum to 1, so a component whose
species all absorb contributes its total column w_c (the constant vector when the totals do
not change) whatever the pH. Let W hold those columns and the baseline. Its rank depends only on the
totals, never on the pKa: with constant (or proportional) totals two components give rank 1,
with independent totals rank 2. The design is replaced by a basis of the same column space: a
full-rank subset of W plus w_c alpha_ck for k >= 1 (the h = 0 column of each complete component
removed, since alpha_c0 = 1 - sum_k alpha_ck). Residual, fitted values and pKa are identical;
the Jacobian is analytic (no rank-deficient projection); a response is reported NaN exactly
when it is not determined on its own (its entry in the null space of W is not zero), with the
identifiable combinations (differences within a component, combined constant terms). See
``identifiability`` for the linear and nonlinear (pKa) assessment and its criteria.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from hmfit_core.acid_base import (
    AcidBaseSystem,
    _normalise_observed_matrix,
    _sigma_array,
    component_log_beta,
    component_species_names,
    distribution_fractions_from_pH,
    linear_column_groups,
    log_beta_to_pka,
)


#: relative singular value below which the total columns count as linearly dependent: changes
#: of the totals smaller than this carry no experimental information
TOTALS_RCOND = 1e-10


class AcidBaseAssignmentError(ValueError):
    def __init__(self, message: str, *, pending: Sequence[str] = ()):
        super().__init__(message)
        self.pending = list(pending)


def component_names(system: AcidBaseSystem) -> list[str]:
    return [str(c.name) for c in system.components]


def resolve_fitted_component(system: AcidBaseSystem, fitted: Any) -> int:
    names = component_names(system)
    if fitted is None:
        if len(names) == 1:
            return 0
        raise AcidBaseAssignmentError(
            f"Choose the component whose pKa are fitted ({', '.join(names)}).")
    if isinstance(fitted, (int, np.integer)) and not isinstance(fitted, bool):
        if 0 <= int(fitted) < len(names):
            return int(fitted)
    elif str(fitted) in names:
        return names.index(str(fitted))
    raise AcidBaseAssignmentError(f"Fitted component {fitted!r} is not one of {', '.join(names)}.")


def resolve_signal_components(system: AcidBaseSystem, labels: Sequence[str], assigned: Any) -> tuple[list[int], str]:
    """Component index of each NMR signal, and how it was obtained ("explicit" or
    "only eligible component"). Several components and a missing entry: error naming them."""
    names = component_names(system)
    labels = [str(v) for v in labels]
    if assigned is None or (isinstance(assigned, (list, tuple)) and not assigned):
        if len(names) == 1:
            return [0] * len(labels), "only eligible component"
        raise AcidBaseAssignmentError(
            "Assign a parent component to the following NMR signals before fitting: "
            f"{', '.join(labels)}.", pending=labels)
    if isinstance(assigned, Mapping):
        values = [assigned.get(label) for label in labels]
    else:
        values = list(assigned)
        if len(values) != len(labels):
            raise AcidBaseAssignmentError(
                f"{len(values)} signal components for {len(labels)} NMR signals.", pending=labels)
    out, pending = [], []
    for label, value in zip(labels, values):
        name = None if value is None else str(value).strip()
        if not name or name not in names:
            pending.append(label)
            out.append(-1)
        else:
            out.append(names.index(name))
    if pending:
        raise AcidBaseAssignmentError(
            "Assign a parent component to the following NMR signals before fitting: "
            f"{', '.join(pending)}.", pending=pending)
    return out, "explicit"


def resolve_absorbing_species(system: AcidBaseSystem, absorbing: Any) -> list[tuple[int, int]]:
    """(component index, species position in the h_count order) of each absorbing species."""
    pairs = [(c, k) for c, comp in enumerate(system.components) for k in range(len(component_species_names(comp)))]
    if absorbing is None:
        return pairs
    wanted = [str(v) for v in absorbing]
    by_name = {component_species_names(system.components[c])[k]: (c, k) for c, k in pairs}
    unknown = [w for w in wanted if w not in by_name]
    if unknown:
        raise AcidBaseAssignmentError(f"Absorbing species {', '.join(unknown)} are not in the model.")
    chosen = [p for p in pairs if component_species_names(system.components[p[0]])[p[1]] in set(wanted)]
    if not chosen:
        raise AcidBaseAssignmentError("Mark at least one absorbing species.")
    return chosen


class MultiComponentKnownPHModel:
    """Residual r(theta) = vec_finite[(Y - X(theta) E) / sigma] and its analytic Jacobian.

    theta = the pKa of the fitted component (log beta = cumulative sums). NMR: one design per
    component, used by the channels of that component; UV: one design for every channel.
    """

    def __init__(self, dataset, system: AcidBaseSystem, fit_options: Mapping[str, Any] | None = None, *,
                 kind: str = "nmr"):
        opts = dict(fit_options or {})
        self.kind = str(kind)
        if self.kind == "nmr":
            Y, _ = _normalise_observed_matrix(dataset.shifts, name="shifts")
            labels = list(getattr(dataset, "nuclei_labels", None) or [f"signal {j + 1}" for j in range(Y.shape[1])])
        elif self.kind == "spectroscopy":
            Y, _ = _normalise_observed_matrix(dataset.signal, name="signal")
            labels = [f"channel {j + 1}" for j in range(Y.shape[1])]
        else:
            raise ValueError(f"unknown acid-base observable kind {kind!r}")
        for key in ("species_signals", "species_shifts"):
            if opts.get(key) is not None:
                raise NotImplementedError("Known pure responses are not available with several components.")
        self.pH = np.asarray(dataset.pH, dtype=float).reshape(-1)
        if Y.shape[0] != self.pH.size:
            raise ValueError("pH and observations have incompatible lengths.")
        self.Y = Y
        self.system = system
        self.sample_scale, self.column_scale = self._sample_scale(dataset)
        self.fitted = resolve_fitted_component(system, opts.get("fitted_component"))
        self.base_log_beta = [np.asarray(component_log_beta(c), dtype=float) for c in system.components]
        self.baseline = bool(opts.get("baseline", False))
        self.weights = _sigma_array(opts.get("sigma"), Y.shape)
        self.sigma = opts.get("sigma")
        if self.kind == "nmr":
            self.channel_component, self.assignment_source = resolve_signal_components(
                system, labels, opts.get("signal_components"))
            self.blocks = []
            for c in sorted(set(self.channel_component)):
                cols = np.flatnonzero(np.asarray(self.channel_component) == c)
                self.blocks.append((cols, [(c, k) for k in range(self.base_log_beta[c].size + 1)]))
        else:
            self.channel_component = None
            self.assignment_source = "absorbing species"
            self.blocks = [(np.arange(Y.shape[1]), resolve_absorbing_species(system, opts.get("absorbing_species")))]
        self.labels = labels
        self.n_params = self.base_log_beta[self.fitted].size
        self.bases = [self._basis(pairs) for _cols, pairs in self.blocks]
        self.groups = []
        for (cols, _pairs), basis in zip(self.blocks, self.bases):
            self.groups.append(linear_column_groups(Y[:, cols], self.weights[:, cols], np.ones(Y.shape[0], bool),
                                                    len(basis["columns"])))
        self.stats = {"residual_evaluations": 0, "jacobian_evaluations": 0, "analytic_jacobians": 0,
                      "fd_jacobians": 0, "fallback_reasons": {}}
        self.row_reduction = {"active": False, "reason": "several acid-base components"}

    # ----------------------------------------------------------------- design
    def fractions(self, theta) -> list[np.ndarray]:
        F = []
        for c, lb in enumerate(self.base_log_beta):
            if c == self.fitted:
                lb = np.cumsum(np.asarray(theta, dtype=float).reshape(-1))
            F.append(distribution_fractions_from_pH(self.pH, list(np.asarray(lb, dtype=float))))
        return F

    def _sample_scale(self, dataset):
        """w_cj = l_j C_cj (samples x components), each column divided by its maximum, and those
        maxima. Constant totals: ones (the factor belongs to the responses, as before)."""
        m, nc = self.pH.size, len(self.system.components)
        totals = getattr(dataset, "totals", None)
        path = getattr(dataset, "path_length", None)
        self.variable_totals = totals is not None or path is not None
        if self.kind == "nmr" or not self.variable_totals:
            self.variable_totals = False
            return np.ones((m, nc)), np.ones(nc)
        W = np.ones((m, nc)) if totals is None else np.asarray(totals, dtype=float).reshape(m, -1)
        if W.shape != (m, nc):
            raise ValueError(f"Total concentrations: {W.shape[1]} columns for {nc} components.")
        if path is not None:
            W = W * np.asarray(path, dtype=float).reshape(m, 1)
        if not np.all(np.isfinite(W)) or np.any(W < 0) or np.any(W.max(axis=0) <= 0):
            raise ValueError("Total concentrations and path lengths must be finite, not negative, and not zero in "
                             "every sample.")
        top = W.max(axis=0)
        return W / top[None, :], top

    def _basis(self, pairs) -> dict[str, Any]:
        """Columns of a basis of span{w_c alpha_ck (pairs), baseline}: ("total", i), the i-th
        column of W (complete components, then the baseline), or (c, k)."""
        sizes = {c: self.base_log_beta[c].size + 1 for c, _k in pairs}
        complete = sorted(c for c in sizes if {k for cc, k in pairs if cc == c} == set(range(sizes[c])))
        W = [self.sample_scale[:, c] for c in complete] + ([np.ones(self.pH.size)] if self.baseline else [])
        W = np.column_stack(W) if W else np.zeros((self.pH.size, 0))
        pivots, T, own = _independent_columns(W)
        columns: list[tuple] = [("total", int(i)) for i in pivots]
        columns += [(c, k) for c, k in pairs if not (c in complete and k == 0)]
        return {"columns": columns, "complete": complete, "W": W, "T": T, "own": own,
                "structural_deficiency": W.shape[1] - len(pivots),
                "n_species_columns": len(pairs) + (1 if self.baseline else 0)}

    def _basis_of(self, pairs):
        for (_cols, bp), basis in zip(self.blocks, self.bases):
            if bp is pairs:
                return basis
        return self._basis(pairs)

    def _design(self, F, pairs) -> np.ndarray:
        basis = self._basis_of(pairs)
        return np.column_stack([basis["W"][:, col[1]] if col[0] == "total" else
                                self.sample_scale[:, col[0]] * F[col[0]][:, col[1]] for col in basis["columns"]])

    def _species_design(self, F, pairs) -> np.ndarray:
        """The design with one column per species (+ baseline), as written in the model."""
        X = np.column_stack([self.sample_scale[:, c] * F[c][:, k] for c, k in pairs])
        return np.column_stack([X, np.ones(X.shape[0])]) if self.baseline else X

    def _species_coefficients(self, basis, pairs, G) -> np.ndarray:
        """Responses per species (+ baseline row) from the basis coefficients G; NaN where a
        response is not identifiable on its own. W = W_pivots T, so the coefficients g of W (the
        h = 0 responses, the baseline) satisfy T g = G_pivots."""
        cols = basis["columns"]
        pos = {col: i for i, col in enumerate(cols)}
        E = np.full((len(pairs) + (1 if self.baseline else 0), G.shape[1]), np.nan)
        n_piv = basis["T"].shape[0]
        g = np.linalg.pinv(basis["T"]) @ G[:n_piv] if n_piv else np.zeros((0, G.shape[1]))
        g[~basis["own"]] = np.nan
        for r, (c, k) in enumerate(pairs):
            if c not in basis["complete"]:
                E[r] = G[pos[(c, k)]]
            else:
                g_c = g[basis["complete"].index(c)]
                E[r] = g_c if k == 0 else g_c + G[pos[(c, k)]]
            E[r] /= self.column_scale[c]
        if self.baseline:
            E[-1] = g[-1]
        return E

    def _d_design(self, F, pairs) -> np.ndarray:
        """params x points x basis columns; nonzero only in the columns of the fitted component."""
        n = self.n_params
        Ff = F[self.fitted]
        ln10 = np.log(10.0)
        D = -ln10 * Ff[None, :, :] * Ff.T[1:, :, None]                    # d F / d log beta_j
        idx = np.arange(n)
        D[idx, :, idx + 1] += ln10 * Ff[:, 1:].T
        T = np.tril(np.ones((n, n)))                                       # log beta = T pKa
        dF = np.tensordot(T.T, D, axes=(1, 0))                             # p x m x (n+1)
        columns = self._design_columns(pairs)
        out = np.zeros((n, self.pH.size, len(columns)))
        for j, col in enumerate(columns):
            if col[0] == self.fitted:
                out[:, :, j] = self.sample_scale[None, :, self.fitted] * dF[:, :, col[1]]
        return out

    def _design_columns(self, pairs):
        return self._basis_of(pairs)["columns"]

    # --------------------------------------------------------------- residual
    def _residual_matrix(self, theta):
        F = self.fractions(theta)
        R = np.full(self.Y.shape, np.nan)
        calc = np.full(self.Y.shape, np.nan)
        coeffs = []
        for (cols, pairs), groups, basis in zip(self.blocks, self.groups, self.bases):
            X = self._design(F, pairs)
            G = np.full((X.shape[1], cols.size), np.nan)
            for gcols, rows, w in groups:
                Xw = X[rows] * w[:, None]
                Yw = self.Y[np.ix_(rows, cols[gcols])] * w[:, None]
                G[:, gcols] = np.linalg.lstsq(Xw, Yw, rcond=1e-12)[0]
            solved = ~np.all(np.isnan(G), axis=0)
            calc[:, cols[solved]] = X @ G[:, solved]
            coeffs.append((cols, pairs, self._species_coefficients(basis, pairs, G)))
        R = (self.Y - calc) / self.weights
        return R, calc, coeffs, F

    def residual(self, theta):
        self.stats["residual_evaluations"] += 1
        R = self._residual_matrix(theta)[0]
        return R[np.isfinite(R)].reshape(-1)

    residual_full = residual
    __call__ = residual

    def jacobian(self, theta):
        from hmfit_core.optimization.varpro import ols_varpro_jacobian

        self.stats["jacobian_evaluations"] += 1
        F = self.fractions(theta)
        m, nw = self.Y.shape
        p = self.n_params
        Jcube = np.full((m, nw, p), np.nan)
        for (cols, pairs), groups in zip(self.blocks, self.groups):
            X = self._design(F, pairs)
            dX = self._d_design(F, pairs)
            for gcols, rows, w in groups:
                Cw = X[rows] * w[:, None]
                s = np.linalg.svd(Cw, compute_uv=False)
                if not (s.size == Cw.shape[1] and s[0] > 0 and s[-1] > 1e-12 * s[0]):
                    self.stats["fd_jacobians"] += 1
                    self.stats["fallback_reasons"]["rank-deficient design"] = \
                        self.stats["fallback_reasons"].get("rank-deficient design", 0) + 1
                    return self._fd(theta)
                cc = cols[gcols]
                Yw = self.Y[np.ix_(rows, cc)] * w[:, None]
                _, _, J0, _ = ols_varpro_jacobian(Cw, dX[:, rows, :] * w[None, :, None], Yw, rcond=None)
                J0 = J0.reshape(rows.size, cc.size, p)
                scale = (1.0 / np.maximum(self.weights[rows[0], cc], 1e-300)) / w[0]
                Jcube[np.ix_(rows, cc)] = J0 * scale[None, :, None]
        finite = np.isfinite(self._residual_matrix(theta)[0])
        self.stats["analytic_jacobians"] += 1
        return Jcube[finite]

    jacobian_full = jacobian

    def _fd(self, theta):
        theta = np.asarray(theta, dtype=float).reshape(-1)
        h = np.cbrt(np.finfo(float).eps) * np.maximum(np.abs(theta), 1.0)
        cols = []
        for j in range(theta.size):
            e = np.zeros_like(theta)
            e[j] = h[j]
            cols.append((self.residual(theta + e) - self.residual(theta - e)) / (2.0 * h[j]))
        return np.column_stack(cols)

    def n_linear(self, theta) -> int:
        """Linear responses estimated: per channel, the rank of its design on its rows."""
        R, _, _, F = self._residual_matrix(theta)
        total = 0
        for cols, pairs in self.blocks:
            X = self._design(F, pairs)
            for j in cols:
                rows = np.isfinite(R[:, j])
                if np.any(rows):
                    total += int(np.linalg.matrix_rank(X[rows]))
        return total

    def layout_record(self, theta) -> dict[str, Any]:
        names = component_names(self.system)
        _, calc, coeffs, _ = self._residual_matrix(theta)
        rec: dict[str, Any] = {
            "kind": self.kind,
            "fitted_component": names[self.fitted],
            "fitted_component_id": f"C{self.fitted + 1}",
            "held_components": [
                {"component": names[c], "component_id": f"C{c + 1}",
                 "pKa": [float(v) for v in log_beta_to_pka(list(self.base_log_beta[c]))]}
                for c in range(len(names)) if c != self.fitted],
            "assignment_source": self.assignment_source,
            "baseline": self.baseline,
        }
        if self.variable_totals:
            rec["response_unit"] = "signal / (concentration unit x path unit): totals of each sample used"
        ident = self.identifiability(theta)
        rec["design_columns"] = ident["linear"]["species_columns"]
        rec["design_rank"] = ident["linear"]["rank"]
        rec["identifiability"] = ident
        if ident["notes"]:
            rec["identifiability_note"] = " ".join(ident["notes"])
        if self.kind == "nmr":
            rec["signals"] = [{"signal": self.labels[j], "component": names[c], "component_id": f"C{c + 1}"}
                              for j, c in enumerate(self.channel_component)]
        else:
            sp = [(c, component_species_names(self.system.components[c])[k]) for c, k in self.blocks[0][1]]
            rec["absorbing_species"] = [{"species": s, "component": names[c]} for c, s in sp]
        return rec


# Numerical criteria (documented in docs/SCIENTIFIC_DEVELOPMENT_GUIDE.md):
#  rank:        singular values above max(m, n) * eps * s_max (the LAPACK / numpy.matrix_rank
#               default), on column-scaled matrices so that units do not decide;
#  conditioning: cond > eps**-1/2 (~6.7e7) of a column-scaled design or Jacobian: the normal
#               matrix X^T X or J^T J then has cond > 1/eps, i.e. no correct digit is left
#               in a covariance built from it.
ILL_CONDITIONED = float(np.finfo(float).eps) ** -0.5


def _independent_columns(W: np.ndarray) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Pivot columns (in order), T with W = W[:, pivots] T, and which coefficients of W are
    determined on their own (zero row in the null space of W)."""
    n = W.shape[1]
    if n == 0:
        return [], np.zeros((0, 0)), np.zeros(0, dtype=bool)
    norms = np.linalg.norm(W, axis=0)
    Ws = W / norms[None, :]
    _u, sv, Vt = np.linalg.svd(Ws, full_matrices=True)
    rank = int(np.count_nonzero(sv > TOTALS_RCOND * sv[0]))
    pivots: list[int] = []
    for j in range(n):                             # the first independent columns, in model order
        trial = pivots + [j]
        if np.linalg.svd(Ws[:, trial], compute_uv=False)[-1] > TOTALS_RCOND * sv[0]:
            pivots = trial
        if len(pivots) == rank:
            break
    T = np.linalg.lstsq(W[:, pivots], W, rcond=None)[0]
    T[np.abs(T) < 1e-12] = 0.0
    null = Vt[rank:]
    own = np.all(np.abs(null) < 1e-8, axis=0) if null.size else np.ones(n, dtype=bool)
    return pivots, T, own


def _scaled_svd(M: np.ndarray) -> tuple[np.ndarray, int, float, np.ndarray]:
    M = np.asarray(M, dtype=float)
    norms = np.linalg.norm(M, axis=0)
    zero = norms <= 0.0
    Ms = M / np.where(zero, 1.0, norms)[None, :]
    sv = np.linalg.svd(Ms, compute_uv=False) if M.size else np.zeros(0)
    tol = max(M.shape) * np.finfo(float).eps * (sv[0] if sv.size else 0.0)
    rank = int(np.count_nonzero(sv > tol)) if sv.size else 0
    cond = float(sv[0] / sv[rank - 1]) if rank else float("inf")
    return sv, rank, cond, zero


def _identifiability(self, theta) -> dict[str, Any]:
    """Linear (species responses) and nonlinear (pKa) identifiability at ``theta``.

    linear: per block, the species design (as written) and its basis: structural rank
    deficiency (the constant represented n_ones times, for every pH), numerical rank and
    condition of the column-scaled, weighted basis design; the species whose response is not
    identifiable on its own. nonlinear: column-scaled SVD of the reduced (variable projection)
    Jacobian of the pKa; a zero column or a numerical null space means not identifiable (the
    error analysis then gives NaN); cond > eps**-1/2 means ill-conditioned.
    """
    theta = np.asarray(theta, dtype=float).reshape(-1)
    F = self.fractions(theta)
    names = component_names(self.system)
    blocks, notes = [], []
    total_cols = total_rank = 0
    for (cols, pairs), basis in zip(self.blocks, self.bases):
        X = self._design(F, pairs) / self.weights[:, [int(cols[0])]]      # weighted (first channel's sigma)
        sv, rank, cond, zero = _scaled_svd(X)
        sp_names = [component_species_names(self.system.components[c])[k] for c, k in pairs]
        not_ident = [sp_names[r] for r, (c, _k) in enumerate(pairs)
                     if c in basis["complete"] and not basis["own"][basis["complete"].index(c)]]
        b = {"columns": [n for n in sp_names] + (["baseline"] if self.baseline else []),
             "species_columns": basis["n_species_columns"], "basis_columns": len(basis["columns"]),
             "structural_deficiency": basis["structural_deficiency"],
             "numerical_rank": rank, "condition": cond, "singular_values": [float(v) for v in sv],
             "numerically_rank_deficient": rank < len(basis["columns"]),
             "ill_conditioned": bool(rank and cond > ILL_CONDITIONED),
             "not_identifiable_species": not_ident}
        if self.kind == "nmr":
            b["component"] = names[pairs[0][0]]
        blocks.append(b)
        total_cols += basis["n_species_columns"]
        total_rank += rank
        if basis["structural_deficiency"]:
            tied = [names[c] for i, c in enumerate(basis["complete"]) if not basis["own"][i]]
            comps = ", ".join(tied) + (" and the baseline" if self.baseline and not basis["own"][-1] else "")
            why = ("and their totals (concentration x path) are linearly dependent along the samples, "
                   if self.variable_totals else "")
            notes.append(
                f"Structural rank deficiency {basis['structural_deficiency']}: the fractions of {comps} each sum to 1 "
                f"at every pH, {why}so the responses of {', '.join(not_ident)} are not identifiable on their own "
                "(reported NaN); differences within each component and the sum of the constant terms are.")
        if b["numerically_rank_deficient"]:
            notes.append(f"The design has numerical rank {rank} < {len(basis['columns'])} beyond the structural "
                         "deficiency (species that barely change over the pH range): some responses are not "
                         "determined by these data.")
        elif b["ill_conditioned"]:
            notes.append(f"The design is ill-conditioned (cond {cond:.3g} > {ILL_CONDITIONED:.3g}).")
    J = self.jacobian(theta)
    sv, rank, cond, zero = _scaled_svd(J)
    pnames = [f"pKa{j + 1}" for j in range(self.n_params)]
    # numerically flat: moving the constant across the whole pH range changes the weighted
    # fitted values by less than sqrt(eps) of the weighted data (projection round-off level)
    Yw = self.Y / self.weights
    y_norm = float(np.linalg.norm(Yw[np.isfinite(Yw)]))
    span = float(np.nanmax(self.pH) - np.nanmin(self.pH))
    flat = np.linalg.norm(J, axis=0) * span <= np.sqrt(np.finfo(float).eps) * y_norm
    zero = zero | flat
    nonlin = {"parameters": pnames, "jacobian_rank": rank, "condition": cond,
              "singular_values": [float(v) for v in sv],
              "zero_columns": [pnames[j] for j in np.flatnonzero(zero)],
              "rank_deficient": rank < self.n_params,
              "ill_conditioned": bool(rank and cond > ILL_CONDITIONED)}
    if nonlin["zero_columns"]:
        notes.append(f"{', '.join(nonlin['zero_columns'])} of {names[self.fitted]} do not change the fitted "
                     "values (none of its species is observed by a channel that depends on them): not identifiable.")
    elif nonlin["rank_deficient"]:
        notes.append(f"The pKa of {names[self.fitted]} are not all identifiable (reduced Jacobian rank {rank} "
                     f"< {self.n_params}).")
    elif nonlin["ill_conditioned"]:
        notes.append(f"The pKa of {names[self.fitted]} are ill-conditioned (cond {cond:.3g} of the scaled reduced "
                     "Jacobian).")
    return {"linear": {"blocks": blocks, "species_columns": total_cols, "rank": total_rank},
            "nonlinear": nonlin, "notes": notes, "criteria": {
                "rank": "singular values > max(m, n) * eps * s_max of the column-scaled matrix",
                "ill_conditioned": f"condition > eps**-1/2 = {ILL_CONDITIONED:.3g}"}}


def _location_scan(self, theta, s2: float, threshold: float, *, n: int = 60) -> list[dict[str, Any]]:
    """Scan of the SSE along each pKa, from the estimate down to min(pH, estimate) - 3 and up
    to max(pH, estimate) + 3, with the *other pKa held* at ``theta`` (the linear responses are
    re-estimated). With one pKa it is the likelihood profile; with several it is a conditional
    scan, narrower than the profile, never a full likelihood profile. A side is closed when
    (SSE - SSE_min) / s2 reaches ``threshold`` (t^2(0.975, dof), the square of the t quantile
    of the linearized interval). An open side is conclusive also for the profile: no value
    beyond the estimate on that side is excluded, and the linearized uncertainty is not
    meaningful. A closed one is not a proof of identifiability."""
    theta = np.asarray(theta, dtype=float).reshape(-1)
    r0 = self.residual(theta)
    sse0 = float(r0 @ r0)
    lo_pH, hi_pH = float(np.nanmin(self.pH)), float(np.nanmax(self.pH))
    out = []
    for j in range(theta.size):
        rec = {"parameter": f"pKa{j + 1}", "closed_low": False, "closed_high": False}
        for side, end in (("low", min(lo_pH, theta[j]) - 3.0), ("high", max(hi_pH, theta[j]) + 3.0)):
            for x in np.linspace(theta[j], end, n + 1)[1:]:
                t = theta.copy()
                t[j] = x
                r = self.residual(t)
                if (float(r @ r) - sse0) / s2 >= threshold:
                    rec[f"closed_{side}"] = True
                    rec[f"bound_{side}"] = float(x)
                    break
        out.append(rec)
    return out


def _titration_test(self, theta) -> dict[str, Any]:
    """Nested F test: does the fit need the pH dependence of the fitted component?

    H0 drops every design column of the fitted component (its response becomes part of the
    constant term), which removes the pKa; H1 is the fitted model. F = ((SSE0 - SSE1) / q) /
    (SSE1 / dof1) with q = the linear columns removed x their channels + the pKa. Under H0 the
    pKa are not defined (a nuisance parameter only under the alternative), so the F reference
    is approximate; it is used one way only: not significant at 5 % means these data show no
    titration of the component and its pKa are not located."""
    from scipy.stats import f as f_dist

    theta = np.asarray(theta, dtype=float).reshape(-1)
    F = self.fractions(theta)
    r1 = self.residual(theta)
    sse1 = float(r1 @ r1)
    sse0 = 0.0
    q = theta.size
    n_lin1 = self.n_linear(theta)
    for (cols, pairs), groups in zip(self.blocks, self.groups):
        columns = self._design_columns(pairs)
        keep = [j for j, col in enumerate(columns) if col[0] != self.fitted]
        X = self._design(F, pairs)
        for gcols, rows, w in groups:
            Yw = self.Y[np.ix_(rows, cols[gcols])] * w[:, None]
            X0 = X[np.ix_(rows, keep)] * w[:, None] if keep else np.zeros((rows.size, 0))
            R0 = Yw - (X0 @ np.linalg.lstsq(X0, Yw, rcond=None)[0] if X0.shape[1] else 0.0)
            # the group shares the multipliers of its first channel: restore those of each one
            scale = (1.0 / np.maximum(self.weights[rows[0], cols[gcols]], 1e-300)) / w[0]
            sse0 += float(np.sum((R0 * scale[None, :]) ** 2))
            q += (len(columns) - len(keep)) * gcols.size
    n = r1.size
    dof1 = n - theta.size - n_lin1
    if dof1 <= 0 or sse1 <= 0 or q <= 0:
        return {"F": None, "p_value": None, "significant": None, "q": q, "dof": dof1}
    stat = ((sse0 - sse1) / q) / (sse1 / dof1)
    pval = float(f_dist.sf(stat, q, dof1))
    return {"F": float(stat), "p_value": pval, "significant": bool(pval < 0.05), "q": int(q), "dof": int(dof1),
            "sse_without_component": sse0, "sse": sse1}


MultiComponentKnownPHModel.titration_test = _titration_test
MultiComponentKnownPHModel.identifiability = _identifiability
MultiComponentKnownPHModel.location_scan = _location_scan


__all__ = ["AcidBaseAssignmentError", "MultiComponentKnownPHModel", "resolve_fitted_component",
           "resolve_signal_components", "resolve_absorbing_species", "component_names"]
