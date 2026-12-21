# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any, Callable, Mapping, Optional

ProgressCallback = Optional[Callable[[str], None]]


def _normalize_config(config: Mapping[str, Any] | Any) -> dict[str, Any]:
    if is_dataclass(config):
        return asdict(config)
    if isinstance(config, Mapping):
        return dict(config)
    raise TypeError("config must be a dict-like mapping or a dataclass instance")


def run_nmr(config: Mapping[str, Any] | Any, progress_cb: ProgressCallback = None, *, data_frames=None) -> dict[str, Any]:
    """
    Run the NMR workflow using `hmfit_core.processors.nmr_processor`.

    This directly calls `process_nmr_data(...)`.
    """
    cfg = _normalize_config(config)
    from hmfit_core.api import _reject_retired_optimizer
    from hmfit_core.nmr_weighting import resolve_nmr_weights_mode

    _reject_retired_optimizer(cfg)
    weights_mode = resolve_nmr_weights_mode(cfg)
    from hmfit_core.processors.nmr_processor import process_nmr_data, set_progress_callback

    set_progress_callback(progress_cb, loop=None)

    multi_runs = cfg.get("multi_start_runs", 1)  # validated (with the seeds) by the processor
    multi_seeds = cfg.get("multi_start_seeds")

    bounds_raw = list(cfg.get("bounds") or [])
    k_bounds: list[dict[str, float]] = []
    for b in bounds_raw:
        if isinstance(b, dict):
            k_bounds.append({"min": b.get("min"), "max": b.get("max")})
        elif isinstance(b, (list, tuple)) and len(b) >= 2:
            k_bounds.append({"min": b[0], "max": b[1]})
        else:
            k_bounds.append({"min": None, "max": None})

    from hmfit_core.nmr_assignment import (
        resolve_nmr_stoichiometry, signal_assignment_table, signal_parents_from_data)

    # Explicit parent assignment of every signal (or an explicit map); raises
    # NMRAssignmentError otherwise - no automatic assignment exists.
    stoich_map, assignment_source = resolve_nmr_stoichiometry(cfg)
    signal_names = [str(s) for s in cfg.get("signal_names") or []]
    if cfg.get("signal_parents") is not None:
        parents = [str(p or "") for p in cfg.get("signal_parents") or []]
    elif assignment_source == "signal_data":
        parents = signal_parents_from_data(signal_names, cfg.get("signal_data"))
    else:
        parents = None
    if progress_cb is not None:
        progress_cb(f"[DEBUG] stoichiometry_map present? {stoich_map is not None}")
        if stoich_map is not None:
            try:
                import numpy as np

                arr = np.asarray(stoich_map)
                min_val = "NA"
                max_val = "NA"
                if arr.size:
                    try:
                        min_val = float(np.nanmin(arr))
                        max_val = float(np.nanmax(arr))
                    except Exception:
                        min_val = "NA"
                        max_val = "NA"
                progress_cb(
                    f"[DEBUG] stoichiometry_map raw shape={arr.shape}, min={min_val}, max={max_val}"
                )
            except Exception as exc:
                progress_cb(f"[DEBUG] stoichiometry_map raw shape=<error: {exc}>")

    result = process_nmr_data(
        file_path=str(cfg["file_path"]) if data_frames is None else str(cfg.get("file_path") or ""),
        spectra_sheet=str(cfg["nmr_sheet"]),
        conc_sheet=str(cfg["conc_sheet"]),
        column_names=list(cfg["column_names"]),
        signal_names=list(cfg["signal_names"]),
        receptor_label=str(cfg.get("receptor_label") or ""),
        guest_label=str(cfg.get("guest_label") or ""),
        model_matrix=cfg.get("modelo") or [],
        k_initial=list(cfg.get("initial_k") or []),
        k_bounds=k_bounds,
        algorithm=str(cfg.get("algorithm") or "Newton-Raphson"),
        optimizer=str(cfg.get("optimizer") or "powell"),
        model_settings=str(cfg.get("model_settings") or "Free"),
        non_absorbent_species=list(cfg.get("non_abs_species") or []),
        k_fixed=list((cfg.get("k_fixed") if cfg.get("k_fixed") is not None else cfg.get("fixed_mask")) or []) or None,
        stoichiometry_map=stoich_map,
        show_stability_diagnostics=bool(cfg.get("show_stability_diagnostics", False)),
        multi_start_runs=multi_runs,
        multi_start_seeds=multi_seeds,
        multi_start_parallel=bool(cfg.get("multi_start_parallel", False)),
        multi_start_max_workers=cfg.get("multi_start_max_workers"),
        weights_mode=weights_mode,
        data_frames=data_frames,
        local_optimality_check=bool(cfg.get("local_optimality_check", True)),
        render_graphs=bool(cfg.get("render_graphs", True)),
        optimization_strategy=str(cfg.get("optimization_strategy") or "local"),
        strategy_options=dict(cfg.get("strategy_options") or {}),
    )
    ed = result.get("export_data") if isinstance(result, dict) else None
    if isinstance(ed, dict):
        # Traceability: the assignment and the full map (before excluding species) of this run.
        ed["signal_assignment_source"] = assignment_source
        ed["signal_parents"] = list(parents) if parents is not None else []
        ed["stoichiometry_map_full"] = [list(r) for r in stoich_map]
        ed["signal_assignment"] = signal_assignment_table(
            signal_names, [str(c) for c in cfg.get("column_names") or []], stoich_map, parents)
    from hmfit_core.optimization.multistart_seeds import apply_config_seed_source

    return apply_config_seed_source(result, cfg)
