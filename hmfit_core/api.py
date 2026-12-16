# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any, Callable, Mapping, Optional

ProgressCallback = Optional[Callable[[str], None]]
CancelCallback = Optional[Callable[[], bool]]


class FitCancelled(RuntimeError):
    pass


def _normalize_config(config: Mapping[str, Any] | Any) -> dict[str, Any]:
    if is_dataclass(config):
        return asdict(config)
    if isinstance(config, Mapping):
        return dict(config)
    raise TypeError("config must be a dict-like mapping or a dataclass instance")


def _normalize_nmr_config(config: Mapping[str, Any] | Any) -> dict[str, Any]:
    """
    Accepted config schema (compatible with historical UI naming):

    Required:
    - file_path: str
    - conc_sheet: str
    - column_names: list[str]
    - signal_names: list[str]
    - modelo: list[list[float]]

    Sheet key (either):
    - nmr_sheet: str (historical / current hmfit_core naming)
    - spectra_sheet: str (historical FastAPI endpoint naming; sheet with chemical shifts)
    - signals_sheet: str (historical FastAPI naming, alias of spectra_sheet)

    Optional:
    - receptor_label: str
    - guest_label: str
    - non_abs_species: list[int]
    - algorithm: str
    - model_settings: str
    - optimizer: str
    - initial_k: list[float]
    - bounds: list[[min,max]] | list[{"min":..,"max":..}]
    - k_fixed / fixed_mask / fixed: list[bool]
    """
    cfg = _normalize_config(config)

    if "nmr_sheet" not in cfg:
        if "spectra_sheet" in cfg:
            cfg["nmr_sheet"] = cfg["spectra_sheet"]
        elif "signals_sheet" in cfg:
            cfg["nmr_sheet"] = cfg["signals_sheet"]

    if "k_fixed" not in cfg and "fixed_mask" not in cfg and "fixed" in cfg:
        cfg["k_fixed"] = cfg["fixed"]

    return cfg


def _reject_retired_optimizer(cfg: Mapping[str, Any]) -> None:
    if str(cfg.get("optimizer") or "").strip().lower() == "explicit_lm":
        raise ValueError("explicit_lm is retired; choose a supported optimizer such as powell explicitly.")


def _wrap_progress(progress_cb: ProgressCallback, cancel: CancelCallback) -> ProgressCallback:
    if cancel is None:
        return progress_cb

    def _cb(msg: str) -> None:
        if cancel():
            raise FitCancelled("Fit cancelled.")
        if progress_cb is not None:
            progress_cb(msg)
        else:
            print(str(msg).rstrip())

    setattr(_cb, "_hmfit_cancel", cancel)
    return _cb


def run_spectroscopy_fit(
    config: Mapping[str, Any] | Any,
    progress_cb: ProgressCallback = None,
    cancel: CancelCallback = None,
) -> dict[str, Any]:
    cfg = _normalize_config(config)
    _reject_retired_optimizer(cfg)
    from hmfit_core.run_spectroscopy import run_spectroscopy

    return run_spectroscopy(cfg, progress_cb=_wrap_progress(progress_cb, cancel))


def suggest_spectroscopy_initial_values(
    config: Mapping[str, Any] | Any,
    progress_cb: ProgressCallback = None,
    cancel: CancelCallback = None,
) -> dict[str, Any]:
    """Suggested initial constants for a spectroscopy configuration (guided start).

    Reads the totals exactly as the fit does (same sheet, columns and receptor/guest
    handling), respects the parameterization, the reaction transform, fixed constants and
    the bounds, and returns the suggestion without fitting or changing any result."""
    import numpy as _np
    import pandas as pd

    from hmfit_core.optimization.search import suggest_initial_values
    from hmfit_core.processors import spectroscopy_processor as sp
    from hmfit_core.utils.solver_param_transform import coerce_param_transform

    cfg = _normalize_config(config)
    column_names = list(cfg.get("column_names") or [])
    if not cfg.get("file_path") or not cfg.get("conc_sheet") or not column_names:
        raise ValueError("Load the data and select the concentration columns first.")
    if not cfg.get("modelo"):
        raise ValueError("Define the model first.")
    concentracion = pd.read_excel(str(cfg["file_path"]), str(cfg["conc_sheet"]), header=0)
    modelo_rows = _np.asarray(cfg["modelo"], dtype=float)
    guest_label = cfg.get("guest_label") or None
    guest_missing = guest_label is None or str(guest_label).strip() == "" or guest_label not in column_names
    if guest_missing and modelo_rows.ndim == 2 and modelo_rows.shape[1] == 1 and modelo_rows.shape[0] > 0:
        # same dummy-guest expansion as the processor
        concentracion["__DUMMY_GUEST__"] = 0.0
        column_names = column_names + ["__DUMMY_GUEST__"]
        n_cols = modelo_rows.shape[1]
        modelo_rows = _np.concatenate([modelo_rows, _np.zeros((modelo_rows.shape[0], 1))], axis=1)
        dummy_row = _np.zeros((1, n_cols + 1))
        dummy_row[0, n_cols] = 1.0
        modelo_rows = _np.concatenate([modelo_rows[:n_cols], dummy_row, modelo_rows[n_cols:]], axis=0)
    C_T = concentracion[column_names].to_numpy(dtype=float)
    M = modelo_rows.T                                    # components x species, as in the processor
    settings = str(cfg.get("solver_model_settings") or cfg.get("model_settings") or "Free")
    transform = coerce_param_transform(cfg.get("solver_param_transform"),
                                       expected_rows=sp._infer_n_complex_from_model(M))
    n_params = sp._expected_param_count(M, settings, cfg.get("solver_param_transform"))
    if progress_cb is not None:
        progress_cb("Suggesting initial values (guided start; no fit is run).")
    out = suggest_initial_values(M, C_T, model_settings=settings, transform=transform, n_params=n_params,
                                 bounds=cfg.get("bounds"), fixed_mask=cfg.get("fixed_mask"),
                                 current=cfg.get("initial_k"))
    out["success"] = True
    return out


def run_nmr_fit(
    config: Mapping[str, Any] | Any,
    progress_cb: ProgressCallback = None,
    cancel: CancelCallback = None,
    *,
    data_frames: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    cfg = _normalize_nmr_config(config)
    _reject_retired_optimizer(cfg)
    from hmfit_core.run_nmr import run_nmr

    return run_nmr(cfg, progress_cb=_wrap_progress(progress_cb, cancel), data_frames=data_frames)


def run_acid_base_fit(
    config: Mapping[str, Any] | Any,
    progress_cb: ProgressCallback = None,
    cancel: CancelCallback = None,
) -> dict[str, Any]:
    from hmfit_core.run_acid_base import run_acid_base

    return run_acid_base(_normalize_config(config), progress_cb=_wrap_progress(progress_cb, cancel))
