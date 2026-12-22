from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from hmfit.kinetics.data.fit_dataset import KineticsFitDataset
from hmfit_gui_qt.style.plots import SERIES_COLORS

# One marker shape per channel (with its colour), so channels differ by more than colour.
_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "<", ">", "h")
# Points of the fine time grid used to draw the model prediction between measured times.
DENSE_POINTS = 400


def _series_id(prefix: str, *parts: object) -> str:
    tail = "_".join(str(p) for p in parts if p is not None)
    return f"{prefix}_{tail}" if tail else prefix


def _with_unit(label: str, unit: str | None) -> str:
    unit = str(unit or "").strip()
    return f"{label} ({unit})" if unit else label


def channel_key(dataset: KineticsFitDataset, ch: int) -> str:
    """Display name of channel ``ch`` of ``dataset`` ('410 nm'); shared across runs."""
    labels = list(dataset.channel_labels or [])
    label = labels[ch] if ch < len(labels) else f"ch{ch}"
    unit = str(dataset.x_unit or "").strip()
    try:
        float(label)
    except (TypeError, ValueError):
        return str(label)
    return f"{label} {unit}".strip()


_channel_label = channel_key  # former name


def dataset_source_text(dataset: KineticsFitDataset) -> str:
    """Where a run comes from: 'Cinetica_UVVis.xlsx › data' (file, and sheet for workbooks)."""
    source = str(getattr(dataset, "source_path", "") or "")
    if not source:
        return "values stored in the configuration"
    text = Path(source).name
    sheet = getattr(dataset, "loader_sheet", None)
    if sheet and Path(source).suffix.lower() in {".xlsx", ".xls"}:
        text += f" › {sheet}"
    return text


def channel_order(datasets: Sequence[KineticsFitDataset]) -> list[str]:
    """Channel names in order of first appearance across the runs."""
    order: list[str] = []
    for ds in datasets:
        D = getattr(ds, "D", None)
        n = int(np.asarray(D).shape[1]) if D is not None and np.asarray(D).ndim == 2 else (1 if D is not None else 0)
        for ch in range(n):
            key = channel_key(ds, ch)
            if key not in order:
                order.append(key)
    return order


def _channel_style(key: str, order: list[str]) -> tuple[str, str]:
    idx = order.index(key) if key in order else 0
    return SERIES_COLORS[idx % len(SERIES_COLORS)], _MARKERS[idx % len(_MARKERS)]


def _prefix(name: str, n_datasets: int) -> str:
    return f"{name}: " if n_datasets > 1 else ""


def evaluate_dense_prediction(
    model: Any,
    dataset: KineticsFitDataset,
    params: dict[str, float],
    *,
    points: int = DENSE_POINTS,
    rtol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Model prediction on a fine time grid: (t, C(t), D_hat(t)), or None.

    The fitted curve is the model's own prediction: C(t) is integrated by the same
    ``KineticsModel.solve_concentrations`` the fit uses (same parameters, initial and
    constant concentrations, temperature) on a grid that contains every measured time,
    and multiplied by the fitted response matrix A, as the fit does at the measured times
    (D_hat = C A). The grid result is accepted only if, at the measured times, it
    reproduces the fit's own D_hat within ``rtol`` of the signal range; otherwise None is
    returned and the predictions at the measured times are drawn instead. Observations are
    never smoothed or interpolated.
    """
    try:
        t = np.asarray(dataset.t, dtype=float).ravel()
        A = getattr(dataset, "fit_A", None)
        D_hat = getattr(dataset, "fit_D_hat", None)
        if model is None or A is None or D_hat is None or t.size < 2 or not params:
            return None
        if getattr(dataset, "efa_enabled", False) or list(getattr(dataset, "channel_parents", []) or []):
            return None
        A = np.asarray(A, dtype=float)
        D_hat = np.asarray(D_hat, dtype=float)
        grid = np.union1d(t, np.linspace(float(t[0]), float(t[-1]), int(points)))
        C = np.asarray(model.solve_concentrations(grid, dataset.y0, dict(params), dataset), dtype=float)
        if C.ndim != 2 or C.shape[0] != grid.size or C.shape[1] != A.shape[0]:
            return None
        prediction = C @ A
        at_measured = prediction[np.searchsorted(grid, t)]
        scale = float(np.nanmax(np.abs(D_hat))) if D_hat.size else 0.0
        if at_measured.shape != D_hat.shape or not np.all(np.isfinite(prediction)):
            return None
        if scale > 0 and float(np.nanmax(np.abs(at_measured - D_hat))) > rtol * scale + 1e-12:
            return None
        return grid, C, prediction
    except Exception:
        return None


def _channel_count(D) -> int:
    arr = np.asarray(D)
    return int(arr.shape[1]) if arr.ndim == 2 else (1 if D is not None else 0)


def build_kinetics_data_sources(datasets: list[KineticsFitDataset]) -> dict[str, Any]:
    """Experimental signals against time, available as soon as a dataset is imported."""
    datasets = [ds for ds in datasets if isinstance(ds, KineticsFitDataset) and ds.D is not None]
    order = channel_order(datasets)
    data = {"seriesOptions": [], "seriesData": {}, "x_label": "", "y_label": ""}
    for d_idx, dataset in enumerate(datasets):
        name = dataset.name or f"run {d_idx + 1}"
        t = np.asarray(dataset.t, dtype=float).ravel().tolist()
        if not data["x_label"]:
            data["x_label"] = _with_unit("time", dataset.time_unit)
        if not data["y_label"]:
            data["y_label"] = _with_unit("signal", dataset.signal_unit)
        D_arr = np.asarray(dataset.D, dtype=float)
        if D_arr.ndim == 1:
            D_arr = D_arr[:, None]
        for ch in range(D_arr.shape[1]):
            key = channel_key(dataset, ch)
            color, marker = _channel_style(key, order)
            sid = _series_id("x", d_idx, ch)
            data["seriesOptions"].append({"id": sid, "label": _prefix(name, len(datasets)) + key})
            data["seriesData"][sid] = {
                "x": t,
                "y": D_arr[:, ch].tolist(),
                "mode": "markers",
                "style": {"color": color, "marker": marker, "role": "observed", "legend_label": key,
                          "run": name, "run_index": d_idx},
            }
    if not data["x_label"]:
        data["x_label"] = "time"
    if not data["y_label"]:
        data["y_label"] = "signal"
    return {"kinetics_data": data}


def build_kinetics_plot_sources(result: dict[str, Any]) -> dict[str, Any]:
    datasets = [ds for ds in (result.get("datasets") or []) if isinstance(ds, KineticsFitDataset)]
    species = list(result.get("dynamic_species") or [])
    n_ds = len(datasets)
    order = channel_order(datasets)

    conc_data = {"seriesOptions": [], "seriesData": {}, "x_label": "", "y_label": ""}
    d_fit_data = {"seriesOptions": [], "seriesData": {}, "x_label": "", "y_label": ""}
    resid_data = {"seriesOptions": [], "seriesData": {}, "x_label": "", "y_label": ""}
    a_prof_data = {"seriesOptions": [], "seriesData": {}, "x_label": "", "y_label": "molar response"}

    for d_idx, dataset in enumerate(datasets):
        name = dataset.name or f"run {d_idx + 1}"
        pre = _prefix(name, n_ds)
        t_arr = np.asarray(dataset.t, dtype=float).ravel()
        t = t_arr.tolist()
        dense = getattr(dataset, "fit_dense", None)
        time_label = _with_unit("time", dataset.time_unit)
        for block in (conc_data, d_fit_data, resid_data):
            if not block["x_label"]:
                block["x_label"] = time_label
        if not conc_data["y_label"]:
            conc_data["y_label"] = _with_unit("concentration", getattr(dataset, "concentration_unit", ""))
        if not d_fit_data["y_label"]:
            d_fit_data["y_label"] = _with_unit("signal", dataset.signal_unit)
        if not resid_data["y_label"]:
            resid_data["y_label"] = _with_unit("residual", dataset.signal_unit)

        C = dataset.fit_C
        if C is not None and species:
            # The model's concentrations: on the fine grid when it was verified.
            t_c, C_arr = (dense[0], dense[1]) if dense is not None else (t_arr, np.asarray(C, dtype=float))
            for s_idx, sp in enumerate(species):
                if s_idx >= C_arr.shape[1]:
                    continue
                series_id = _series_id("c", d_idx, s_idx)
                conc_data["seriesOptions"].append({"id": series_id, "label": f"{pre}{sp}"})
                conc_data["seriesData"][series_id] = {
                    "x": np.asarray(t_c, dtype=float).tolist(),
                    "y": C_arr[:, s_idx].tolist(),
                    "mode": "lines",
                    "style": {"color": SERIES_COLORS[s_idx % len(SERIES_COLORS)], "linewidth": 1.8,
                              "linestyle": ["-", "--", "-."][d_idx % 3]},
                }

        D = dataset.D
        D_hat = dataset.fit_D_hat
        if D is not None and D_hat is not None:
            D_arr = np.asarray(D, dtype=float)
            if D_arr.ndim == 1:
                D_arr = D_arr[:, None]
            D_hat_arr = np.asarray(D_hat, dtype=float)
            if D_hat_arr.ndim == 1:
                D_hat_arr = D_hat_arr[:, None]
            t_fit, D_fit = (dense[0], dense[2]) if dense is not None else (t_arr, D_hat_arr)
            for ch in range(D_arr.shape[1]):
                key = channel_key(dataset, ch)
                color, marker = _channel_style(key, order)
                base_id = _series_id("d", d_idx, ch)
                data_id = f"{base_id}_data"
                fit_id = f"{base_id}_fit"
                d_fit_data["seriesOptions"].append({"id": data_id, "label": f"{pre}{key}"})
                d_fit_data["seriesOptions"].append({"id": fit_id, "label": f"{pre}{key} fit"})
                d_fit_data["seriesData"][data_id] = {
                    "x": t,
                    "y": D_arr[:, ch].tolist(),
                    "mode": "markers",
                    "style": {"color": color, "marker": marker, "role": "observed", "legend_label": key,
                              "run": name, "run_index": d_idx},
                }
                d_fit_data["seriesData"][fit_id] = {
                    "x": np.asarray(t_fit, dtype=float).tolist(),
                    "y": np.asarray(D_fit[:, ch], dtype=float).tolist(),
                    "mode": "lines",
                    "style": {"color": color, "role": "fit"},
                    "show_legend": False,
                }

            resid = dataset.fit_residuals
            if resid is None:
                resid = D_arr - D_hat_arr
            resid_arr = np.asarray(resid, dtype=float)
            if resid_arr.ndim == 1:
                resid_arr = resid_arr[:, None]
            for ch in range(resid_arr.shape[1]):
                key = channel_key(dataset, ch)
                color, marker = _channel_style(key, order)
                series_id = _series_id("r", d_idx, ch)
                resid_data["seriesOptions"].append({"id": series_id, "label": f"{pre}{key}"})
                resid_data["seriesData"][series_id] = {
                    "x": t,
                    "y": resid_arr[:, ch].tolist(),
                    "mode": "markers",
                    "style": {"color": color, "marker": marker, "run": name, "run_index": d_idx,
                              "legend_label": key},
                }

        A = dataset.fit_A
        x = dataset.x
        if x is not None and A is not None and species:
            x_vals = np.asarray(x, dtype=float).ravel().tolist()
            if not a_prof_data["x_label"]:
                a_prof_data["x_label"] = _with_unit("channel", dataset.x_unit)
            A_arr = np.asarray(A, dtype=float)
            for s_idx, sp in enumerate(species):
                if s_idx >= A_arr.shape[0] or not np.any(A_arr[s_idx, :]):
                    continue                       # silent species: no response to draw
                series_id = _series_id("a", d_idx, s_idx)
                a_prof_data["seriesOptions"].append({"id": series_id, "label": f"{pre}{sp}"})
                a_prof_data["seriesData"][series_id] = {
                    "x": x_vals,
                    "y": A_arr[s_idx, :].tolist(),
                    "mode": "lines+markers",
                    "style": {"color": SERIES_COLORS[s_idx % len(SERIES_COLORS)], "markersize": 3.5},
                }

    for block in (conc_data, d_fit_data, resid_data):
        if not block["x_label"]:
            block["x_label"] = "time"
    conc_data["y_label"] = conc_data["y_label"] or "concentration"
    d_fit_data["y_label"] = d_fit_data["y_label"] or "signal"
    resid_data["y_label"] = resid_data["y_label"] or "residual"
    if not a_prof_data["x_label"]:
        a_prof_data["x_label"] = "channel"

    out = {
        "kinetics_concentrations": conc_data,
        "kinetics_d_fit": d_fit_data,
        "kinetics_residuals": resid_data,
        "kinetics_a_profiles": a_prof_data,
    }
    out.update(build_kinetics_data_sources(datasets))
    return out


def series_ids_for_channel(datasets: Sequence[KineticsFitDataset], key: str) -> dict[str, set[str]]:
    """Series of every Kinetics plot that belong to channel ``key`` (all runs).

    Used to *show* one channel: a display choice, the fitted data are not changed.
    """
    data_ids, fit_ids, resid_ids = set(), set(), set()
    for d_idx, dataset in enumerate(datasets):
        for ch in range(_channel_count(getattr(dataset, "D", None))):
            if channel_key(dataset, ch) == key:
                data_ids.add(_series_id("x", d_idx, ch))
                fit_ids.update({f"{_series_id('d', d_idx, ch)}_data", f"{_series_id('d', d_idx, ch)}_fit"})
                resid_ids.add(_series_id("r", d_idx, ch))
    return {"kinetics_x_selected": data_ids, "kinetics_d_selected": fit_ids, "kinetics_resid_selected": resid_ids}
