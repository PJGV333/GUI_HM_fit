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

The constants of one component (``fitted_component``, the analyte) are the parameters; the
other components keep the constants of the model (reported as held). The linear responses
are estimated by ordinary or weighted least squares per channel, exactly as in the single
component path (no automatic NNLS or penalty). Residual and analytic Jacobian follow
:class:`hmfit_core.acid_base.AcidBaseLinearModel` (Golub-Pereyra per group of channels).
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
        self.groups = []
        for cols, pairs in self.blocks:
            n_cols = len(pairs) + (1 if self.baseline else 0)
            self.groups.append(linear_column_groups(Y[:, cols], self.weights[:, cols], np.ones(Y.shape[0], bool), n_cols))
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

    def _design(self, F, pairs) -> np.ndarray:
        X = np.column_stack([F[c][:, k] for c, k in pairs])
        return np.column_stack([X, np.ones(X.shape[0])]) if self.baseline else X

    def _d_design(self, F, pairs) -> np.ndarray:
        """params x points x columns; nonzero only in the columns of the fitted component."""
        n = self.n_params
        Ff = F[self.fitted]
        ln10 = np.log(10.0)
        D = -ln10 * Ff[None, :, :] * Ff.T[1:, :, None]                    # d F / d log beta_j
        idx = np.arange(n)
        D[idx, :, idx + 1] += ln10 * Ff[:, 1:].T
        T = np.tril(np.ones((n, n)))                                       # log beta = T pKa
        dF = np.tensordot(T.T, D, axes=(1, 0))                             # p x m x (n+1)
        out = np.zeros((n, self.pH.size, len(pairs) + (1 if self.baseline else 0)))
        for j, (c, k) in enumerate(pairs):
            if c == self.fitted:
                out[:, :, j] = dF[:, :, k]
        return out

    # --------------------------------------------------------------- residual
    def _residual_matrix(self, theta):
        F = self.fractions(theta)
        R = np.full(self.Y.shape, np.nan)
        calc = np.full(self.Y.shape, np.nan)
        coeffs = []
        for (cols, pairs), groups in zip(self.blocks, self.groups):
            X = self._design(F, pairs)
            E = np.full((X.shape[1], cols.size), np.nan)
            for gcols, rows, w in groups:
                Xw = X[rows] * w[:, None]
                Yw = self.Y[np.ix_(rows, cols[gcols])] * w[:, None]
                E[:, gcols] = np.linalg.lstsq(Xw, Yw, rcond=1e-12)[0]
            solved = ~np.all(np.isnan(E), axis=0)
            calc[:, cols[solved]] = X @ E[:, solved]
            coeffs.append((cols, pairs, E))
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
        designs = [self._design(self.fractions(theta), pairs) for _cols, pairs in self.blocks]
        rec["design_columns"] = int(sum(X.shape[1] for X in designs))
        rec["design_rank"] = int(sum(np.linalg.matrix_rank(X) for X in designs))
        if rec["design_rank"] < rec["design_columns"]:
            rec["identifiability_note"] = (
                "The species responses are not all separately identifiable (the fractions of each component "
                "sum to 1): only the estimable combinations are determined; the pKa are unaffected.")
        if self.kind == "nmr":
            rec["signals"] = [{"signal": self.labels[j], "component": names[c], "component_id": f"C{c + 1}"}
                              for j, c in enumerate(self.channel_component)]
        else:
            sp = [(c, component_species_names(self.system.components[c])[k]) for c, k in self.blocks[0][1]]
            rec["absorbing_species"] = [{"species": s, "component": names[c]} for c, s in sp]
        return rec


__all__ = ["AcidBaseAssignmentError", "MultiComponentKnownPHModel", "resolve_fitted_component",
           "resolve_signal_components", "resolve_absorbing_species", "component_names"]
