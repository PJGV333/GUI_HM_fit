"""Write the input workbooks and a manifest for docs/MANUAL_VALIDATION_PROTOCOL.md.

    python -m validation.manual_validation_inputs OUT_DIR

* Published NMR data (transcribed from the SI of R09a/R09b, tests/data/literature): one
  XLSX per supported fit case with the sheet and columns the NMR tab reads, plus the model,
  stoichiometry, starting values (published + 0.2), fixed constants and the published
  reference.  These are experimental data of their authors, not synthetic.
* Synthetic UV-Vis golden datasets (tests/test_spectro_golden_regression.py), seeds 1-3.

The manifest records SHA-256 of every file so both program versions read identical bytes.
No experimental data are generated here.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

SUPPORTED = ["r09a-r1-11-me", "r09a-r1-11-3n", "r09a-r1-3sp", "r09a-r1-5sp", "r09a-qx-dil",
             "r09a-p2-058", "r09a-p2-106", "r09b-r-qx", "r09b-b-qx"]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0] if argv else "manual_validation_inputs")
    out.mkdir(parents=True, exist_ok=True)
    from validation import literature_benchmark as lit
    from tests.test_spectro_golden_regression import _base_config, _build_dataset

    manifest = {"published_nmr": [], "synthetic_uvvis": [],
                "note": "NMR cases are published experimental data (R09a/R09b SI); UV-Vis cases are synthetic."}
    for name in SUPPORTED:
        case = lit.load_case(name)
        conc, shifts = lit.numeric_table(case)
        path = out / f"nmr_{name}.xlsx"
        cfg = lit.gui_config(case, str(path), conc, shifts)
        ref = case["reference"]
        manifest["published_nmr"].append({
            "case": name, "file": path.name, "sha256": _sha(path), "source": case.get("source"),
            "description": case.get("description"), "sheet": "data", "concentration_columns_mol_per_L": cfg["column_names"],
            "signal_columns_ppm": cfg["signal_names"], "n_rows": int(len(conc)),
            "species": [{"name": sp["name"], "status": sp["status"], **({"log_beta": sp["log_beta"]} if sp["status"] == "fixed" else {})}
                        for sp in case["species"]],
            "model_matrix_species_x_components": cfg["modelo"], "stoichiometry_map": cfg["stoichiometry_map"],
            "model_settings": "Free", "algorithm": "Newton-Raphson", "optimizer": "powell",
            "initial_log_beta": cfg["initial_k"], "fixed": cfg["k_fixed"], "bounds": "none",
            "reference_log_beta": {k: v.get("log_beta") for k, v in ref.get("log_beta", {}).items()},
            "reference_sd": {k: v.get("sd") for k, v in ref.get("log_beta", {}).items()},
            "reference_rms_weighted_residual": ref.get("rms_weighted_residual"), "reference_sigma": ref.get("sigma"),
            "reference_program": f"{ref.get('program')} {ref.get('version')} (as printed in the SI)",
        })
    for seed, tail in ((1, 0.0), (2, 0.0), (3, 0.0015)):
        path = out / f"uvvis_golden_{seed}.xlsx"
        _build_dataset(path, seed=seed, tail_noise=tail)
        cfg = _base_config(path)
        manifest["synthetic_uvvis"].append({
            "seed": seed, "tail_noise": tail, "file": path.name, "sha256": _sha(path),
            "truth_log_beta": 3.0, "config": {k: v for k, v in cfg.items() if k != "file_path"},
        })
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
    print(f"{len(manifest['published_nmr'])} published NMR and {len(manifest['synthetic_uvvis'])} synthetic UV-Vis inputs in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
