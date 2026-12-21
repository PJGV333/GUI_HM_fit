"""Identifiability study: acid-base at known pH with several components (synthetic).

Small and deterministic (a few hundred fits, about a minute): every case is generated with
the model's own equations, fitted with the production fit (``fit_spectroscopy_acid_base`` /
``fit_nmr_acid_base``) and assessed with the production error analysis
(``compute_errors_acid_base_from_context`` through ``run_acid_base``), the identifiability
report of the model, and analytic vs finite-difference reduced Jacobians.

    python -m validation.acid_base_multicomponent_identifiability [out.json]

Cases (fitted component A; B held at its model constant):
  separated / close pKa; distinct / strongly correlated spectra; noise 0, 1e-3, 1e-2;
  deliberately non-identifiable (A's species have one spectrum; A does not absorb;
  pKa of A outside the pH range); constant, proportionally diluted and non-proportional
  analytical concentrations (the known-pH model assumes constant concentrations: the last
  two are misspecified on purpose, to measure the bias); NMR with separated and close pKa.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from hmfit_core.acid_base import component_log_beta, distribution_fractions_from_pH
from hmfit_core.acid_base_model_utils import acid_base_system_from_model
from hmfit_core.acid_base_multicomponent import MultiComponentKnownPHModel
from hmfit_core.run_acid_base import run_acid_base

PH = np.linspace(2.0, 11.0, 31)
EPS_A = np.array([[1.0, 0.2, 0.5, 0.1], [0.1, 0.9, 0.3, 0.6]])          # rows: A, HA; columns: channels
EPS_B_DISTINCT = np.array([[0.5, 0.0, 0.2, 0.8], [0.0, 0.7, 0.9, 0.1]])


def model_def(pka_a: float, pka_b: float) -> dict:
    return {"components": [{"name": "A", "charge": -1, "analytical_concentration": 1e-3},
                           {"name": "B", "charge": 0, "analytical_concentration": 1e-3}],
            "species": [{"name": "A", "parent_component": "A", "h_count": 0},
                        {"name": "HA", "parent_component": "A", "h_count": 1, "log_beta": pka_a},
                        {"name": "B", "parent_component": "B", "h_count": 0},
                        {"name": "HB", "parent_component": "B", "h_count": 1, "log_beta": pka_b}]}


def fractions(pka_a, pka_b):
    system = acid_base_system_from_model(model_def(pka_a, pka_b))
    return (system, distribution_fractions_from_pH(PH, component_log_beta(system.components[0])),
            distribution_fractions_from_pH(PH, component_log_beta(system.components[1])))


def uv_signal(pka_a, pka_b, eps_a, eps_b, conc=None):
    _s, FA, FB = fractions(pka_a, pka_b)
    ca, cb = (np.ones(PH.size), np.ones(PH.size)) if conc is None else conc
    return (ca[:, None] * FA) @ eps_a + (cb[:, None] * FB) @ eps_b


def run_case(name, kind, pka_a, pka_b, Y, *, noise, start, absorbing=None, baseline=False, reps=1, seed=0,
             signal_components=None):
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(reps):
        Yn = Y + (rng.normal(0.0, noise, Y.shape) if noise else 0.0)
        cfg = {"data_type": kind, "acid_base_model": model_def(pka_a, pka_b), "component_name": "A",
               "pka_initial": str(start), "known_pH": PH.tolist(), "signal_matrix": Yn.tolist(),
               "channel_labels": [f"s{j + 1}" for j in range(Y.shape[1])], "baseline": baseline,
               "defer_graphs": True}
        if absorbing is not None:
            cfg["absorbing_species"] = absorbing
        if signal_components is not None:
            cfg["signal_components"] = signal_components
        out = run_acid_base(cfg, progress_cb=lambda _m: None)
        ed = out["export_data"]
        pka = float(ed["pka_table"][0]["value"])
        se = _se(out)
        rows.append({"pka": pka, "se": se, "dof": _get(out, "dof") if r == 0 else None, "n_linear": None,
                     "layout": ed.get("known_ph_layout") if r == 0 else None})
    first = rows[0]
    lay = first["layout"] or {}
    ident = lay.get("identifiability") or {}
    pkas = np.array([r["pka"] for r in rows])
    ses = np.array([r["se"] for r in rows], dtype=float)
    cover = np.abs(pkas - pka_a) <= 1.96 * ses
    res = {"case": name, "kind": kind, "true_pKa_A": pka_a, "pKa_B": pka_b, "noise": noise, "reps": reps,
           "mean_pKa": float(np.mean(pkas)), "bias": float(np.mean(pkas) - pka_a),
           "sd_pKa": float(np.std(pkas, ddof=1)) if reps > 1 else None,
           "median_SE": float(np.nanmedian(ses)) if np.any(np.isfinite(ses)) else None,
           "SE_reported_fraction": float(np.mean(np.isfinite(ses))),
           "coverage95": float(np.mean(cover[np.isfinite(ses)])) if np.any(np.isfinite(ses)) else None,
           "dof": first["dof"], "n_linear": first["n_linear"],
           "design_rank": lay.get("design_rank"), "design_columns": lay.get("design_columns"),
           "structural_deficiency": [b["structural_deficiency"] for b in (ident.get("linear") or {}).get("blocks", [])],
           "design_condition": [b["condition"] for b in (ident.get("linear") or {}).get("blocks", [])],
           "jacobian_condition": (ident.get("nonlinear") or {}).get("condition"),
           "jacobian_singular_values": (ident.get("nonlinear") or {}).get("singular_values"),
           "notes": ident.get("notes"), "not_located_fraction": float(np.mean(~np.isfinite(ses)))}
    res["jacobian_check"] = jacobian_check(kind, pka_a, pka_b, Y, absorbing, baseline, signal_components)
    res["n_linear"] = res["jacobian_check"].pop("n_linear")
    res["n_obs"] = int(np.isfinite(Y).sum())
    return res


def _get(out, key):
    from hmfit_core.acid_base_errors import compute_errors_acid_base_from_context

    if key == "dof":
        return compute_errors_acid_base_from_context(out["export_data"]["errors_context"]).get("dof")
    return None


def _se(out):
    table = out["export_data"].get("error_pka_table")
    try:
        return float(table["SE"].iloc[0])
    except Exception:
        return float("nan")


def jacobian_check(kind, pka_a, pka_b, Y, absorbing, baseline, signal_components):
    from hmfit_core.acid_base import NMRAcidBaseDataset, SpectroscopicAcidBaseDataset

    system = acid_base_system_from_model(model_def(pka_a, pka_b))
    ds = (SpectroscopicAcidBaseDataset(pH=PH, signal=Y, wavelengths=None) if kind == "spectroscopy" else
          NMRAcidBaseDataset(pH=PH, shifts=Y, nuclei_labels=[f"s{j + 1}" for j in range(Y.shape[1])]))
    opts = {"fitted_component": "A", "baseline": baseline, "absorbing_species": absorbing,
            "signal_components": signal_components}
    m = MultiComponentKnownPHModel(ds, system, opts, kind=kind)
    worst = amax = 0.0
    for x in (pka_a - 0.3, pka_a + 0.2):
        J = m.jacobian(np.array([x]))
        h = 1e-6
        Jfd = ((m.residual(np.array([x + h])) - m.residual(np.array([x - h]))) / (2 * h))[:, None]
        # relative to the larger of the two, with the residual scale as floor (both ~0 when flat)
        # relative to the larger of the two; floor: sqrt(eps) of the data (both at round-off when flat)
        scale = max(float(np.abs(Jfd).max()), float(np.abs(J).max()),
                    np.sqrt(np.finfo(float).eps) * float(np.linalg.norm(Y)))
        worst = max(worst, float(np.abs(J - Jfd).max() / scale))
        amax = max(amax, float(np.abs(J).max()))
    return {"max_rel_diff": worst, "max_abs_J": amax, "analytic": m.stats["analytic_jacobians"] > 0 and m.stats["fd_jacobians"] == 0,
            "n_linear": m.n_linear(np.array([pka_a]))}


def main(path=None):
    cases = []
    sep, close = (4.5, 8.0), (4.5, 4.8)
    for (label, (pa, pb)) in (("separated", sep), ("close", close)):
        for noise, reps in ((0.0, 1), (1e-3, 60), (1e-2, 60)):
            Y = uv_signal(pa, pb, EPS_A, EPS_B_DISTINCT)
            cases.append(run_case(f"UV {label} pKa, distinct spectra", "spectroscopy", pa, pb, Y,
                                  noise=noise, start=pa + 0.4, reps=reps, seed=1))
        eps_b_corr = EPS_A + 0.01 * np.array([[1, -1, 1, -1], [-1, 1, -1, 1]])   # correlation > 0.999
        for noise, reps in ((0.0, 1), (1e-3, 60)):
            Y = uv_signal(pa, pb, EPS_A, eps_b_corr)
            cases.append(run_case(f"UV {label} pKa, correlated spectra", "spectroscopy", pa, pb, Y,
                                  noise=noise, start=pa + 0.4, reps=reps, seed=2))
    # deliberately non-identifiable
    flat_a = np.vstack([EPS_A[0], EPS_A[0]])
    for noise, reps in ((0.0, 1), (1e-3, 30)):
        cases.append(run_case("UV A species with one spectrum (no pH information on A)", "spectroscopy",
                              4.5, 8.0, uv_signal(4.5, 8.0, flat_a, EPS_B_DISTINCT), noise=noise, start=5.0,
                              reps=reps, seed=3))
    cases.append(run_case("UV A does not absorb", "spectroscopy", 4.5, 8.0,
                          uv_signal(4.5, 8.0, 0 * EPS_A, EPS_B_DISTINCT), noise=1e-3, start=5.0,
                          absorbing=["B", "HB"], reps=1, seed=4))
    cases.append(run_case("UV pKa of A outside the pH range (13)", "spectroscopy", 13.0, 8.0,
                          uv_signal(13.0, 8.0, EPS_A, EPS_B_DISTINCT), noise=1e-3, start=12.0, reps=30, seed=5))
    # analytical concentrations: constant (the model), common dilution, non-proportional
    d = np.linspace(1.0, 0.7, PH.size)
    for label, conc in (("constant", None), ("proportional dilution (uncorrected)", (d, d)),
                        ("non-proportional (B varies)", (np.ones(PH.size), np.linspace(0.5, 1.5, PH.size)))):
        cases.append(run_case(f"UV concentrations {label}", "spectroscopy", 4.5, 8.0,
                              uv_signal(4.5, 8.0, EPS_A, EPS_B_DISTINCT, conc), noise=1e-3, start=4.9,
                              reps=30, seed=6))
    # NMR: one signal of A, one of B; with a baseline the limiting shifts are not separable
    _s, FA, FB = fractions(4.5, 8.0)
    Ynmr = np.column_stack([FA @ [7.0, 7.6], FB @ [3.0, 3.5], FA @ [1.2, 1.0]])
    cases.append(run_case("NMR separated pKa", "nmr", 4.5, 8.0, Ynmr, noise=2e-3, start=4.9, reps=30, seed=7,
                          signal_components={"s1": "A", "s2": "B", "s3": "A"}))
    _s, FA, FB = fractions(4.5, 4.8)
    Ynmr = np.column_stack([FA @ [7.0, 7.6], FB @ [3.0, 3.5], FA @ [1.2, 1.0]])
    cases.append(run_case("NMR close pKa", "nmr", 4.5, 4.8, Ynmr, noise=2e-3, start=4.9, reps=30, seed=8,
                          signal_components={"s1": "A", "s2": "B", "s3": "A"}))
    out = {"pH": [float(PH[0]), float(PH[-1]), int(PH.size)], "cases": cases}
    text = json.dumps(out, indent=1, default=float)
    if path:
        with open(path, "w") as fh:
            fh.write(text)
    return out


if __name__ == "__main__":
    res = main(sys.argv[1] if len(sys.argv) > 1 else None)
    for c in res["cases"]:
        print(f"{c['case'][:58]:58s} noise={c['noise']:<6g} pKa={c['mean_pKa']:.4f} bias={c['bias']:+.2e} "
              f"SE={c['median_SE']} sd={c['sd_pKa']} cov={c['coverage95']} rank={c['design_rank']}/"
              f"{c['design_columns']} dof={c['dof']} nlin={c['n_linear']} Jfd={c['jacobian_check']['max_rel_diff']:.1e}")
