from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import numpy as np


from contextlib import contextmanager


@contextmanager
def _writer_context(output_path, writer=None):
    """A new ExcelWriter for ``output_path``, or ``writer`` itself (left open)."""
    if writer is not None:
        yield writer
        return
    with pd.ExcelWriter(output_path, engine="openpyxl") as new_writer:
        yield new_writer


def write_results_xlsx(
    output_path: str | Path,
    *,
    constants: list[dict] | None = None,
    statistics: dict | None = None,
    results_text: str = "",
    export_data: dict | None = None,
    record: Any = None,
    project_config: dict | None = None,
    inputs: dict | None = None,
    writer: Any = None,
    export_mode: str = "required",
) -> Any:
    """
    Write an XLSX file with results.

    Without ``record`` this writes the historical technique sheets only (unchanged).
    With a ``RunRecord`` the workbook becomes the full report: Summary, Parameters,
    Statistics, Diagnostics, ... plus these sheets and, when ``project_config`` is given,
    the reproducible ``HMFit_Project`` sheet (see hmfit_core.reporting.xlsx_report).
    ``writer`` lets the historical sheets be written into an open pandas ExcelWriter.
    ``export_mode`` ("required" or "all") selects the source worksheets embedded.
    """
    if record is not None and writer is None:
        from .reporting.xlsx_report import write_report_workbook

        return write_report_workbook(
            output_path, record, project_config=project_config, inputs=inputs, export_mode=export_mode,
            legacy=lambda w: write_results_xlsx(output_path, constants=constants, statistics=statistics,
                                                results_text=results_text, export_data=export_data, writer=w))
    from openpyxl.styles import Font

    constants = constants or []
    statistics = statistics or {}
    export_data = export_data or {}

    output_path = Path(output_path) if output_path is not None else None

    def as_dataframe(_name: str, data: Any, *, allow_none: bool = True) -> Optional[pd.DataFrame]:
        if data is None:
            return None if allow_none else pd.DataFrame()
        if isinstance(data, pd.DataFrame):
            return data
        if isinstance(data, pd.Series):
            return data.to_frame()
        if isinstance(data, dict):
            return pd.DataFrame(list(data.items()), columns=["key", "value"])
        return pd.DataFrame(data)

    def format_sheet(writer: pd.ExcelWriter, sheet_name: str, title: str):
        if sheet_name not in writer.sheets:
            return
        ws = writer.sheets[sheet_name]
        ws.insert_rows(1)
        ws.cell(row=1, column=1, value=title)
        
        # Bold and slightly larger font for the title
        ws.cell(row=1, column=1).font = Font(bold=True, size=12)
        
        # Freeze panes so header (row 2) stays visible
        ws.freeze_panes = "A3"

    def point_frame(df: pd.DataFrame) -> pd.DataFrame:
        """Rows numbered from 1 in an explicit "Point" column (no pandas index)."""
        out = df.reset_index(drop=True)
        out.insert(0, "Point", range(1, len(out) + 1))
        return out

    def species_ids(n_all: int, n_cols: int, nas: list) -> list[str]:
        """Species IDs of the columns of a subset (never renumbered: Sp2, Sp5 stay Sp2, Sp5)."""
        nas_idx = {int(x) for x in nas if str(x).lstrip("-").isdigit()}
        if n_all > 0:
            selected = [i for i in range(n_all) if i not in nas_idx]
            if len(selected) == n_cols:
                return [f"Sp{i + 1}" for i in selected]
        return [f"Sp{i + 1}" for i in range(n_cols)]

    def constant_scale(ed: dict) -> str:
        settings = str(ed.get("solver_model_settings") or ed.get("model_settings") or "")
        return {"Free": "log10 β", "Step by step": "log10 K", "Non-cooperative": "log10 K1",
                "Statistical": "log10 K1"}.get(settings, "log10 K or log10 β (see Model)")

    def constants_frames(ed: dict, k_vals: list, percK: list, k_ini: list) -> tuple[pd.DataFrame, pd.DataFrame]:
        names = list(ed.get("param_names") or [])
        if len(names) != len(k_vals):
            names = [f"K{i + 1}" for i in range(len(k_vals))]
        fixed = list(ed.get("fixed_mask") or [])
        scale = constant_scale(ed)
        rel = []
        for i in range(len(k_vals)):
            v = percK[i] if i < len(percK) else None
            is_fixed = bool(fixed[i]) if i < len(fixed) else False
            rel.append(None if is_fixed or v is None else v)    # a fixed constant has no SE (not 0)
        df_k = pd.DataFrame({"Parameter ID": names, f"Refined value ({scale})": list(k_vals),
                             "Relative SE of linear constant (%)": rel})
        ini_names = names[: len(k_ini)] if len(names) >= len(k_ini) else [f"K{i + 1}" for i in range(len(k_ini))]
        df_ini = pd.DataFrame({"Parameter ID": ini_names, f"Initial value ({scale})": list(k_ini)})
        return df_k, df_ini

    is_nmr_export = any(
        key in export_data for key in ("Chemical_Shifts", "Calculated_Chemical_Shifts", "signal_names")
    )
    is_acid_base_export = str(export_data.get("analysis_type") or "").lower() == "acid_base"

    TITLES_MAP = {
        "Constants": "Global constants and fitted parameters",
        "Statistics": "Summary of fit statistics",
        "Report": "Detail Report / Text Summary",
        "Model": "Model definition / Stoichiometry",
        "Selected_species": "Selected / observable species concentrations (M)",
        "All_species": "All species concentrations (M)",
        "Tot_con_comp": "Total component concentrations (M)",
        "Molar_Absortivities": "Molar absorptivities (a.u. or M^-1 cm^-1)",
        "Molar_Absortivities_Species": "Species-level molar absorptivities reconstructed from shared groups",
        "Absorptivity_Groups": "Shared absorptivity groups",
        "Y_observed": "Observed spectra, Y_obs (a.u.)",
        "Y_raw": "Measured spectra, before baseline correction and EFA",
        "Y_experimental": "Experimental spectra of the fitted channels (own baseline correction, no EFA)",
        "Residuals_recon": "Residuals: calculated minus reconstructed spectra (EFA; unweighted)",
        "Discarded_EFA": "Experimental minus reconstructed spectra: what EFA discarded",
        "Y_corrected": "Observed spectra after baseline correction",
        "Y_calculated": "Calculated spectra, Y_fit (a.u.)",
        "Baseline": "Per-spectrum baseline values",
        "Weights": "Per-wavelength weights used in residuals",
        "Stats": "Fit statistics / diagnostics",
        "Chemical_Shifts": "Observed chemical shifts (ppm)",
        "Calculated_Chemical_Shifts": "Calculated chemical shifts (ppm)",
        "Coefficients": "Limiting chemical shifts of the observed species (ppm)",
        "K_calculated": "Refined equilibrium constants (log10 scale) and relative SE of the linear constant",
        "Init_guess_K": "Initial values of the equilibrium constants (log10 scale)",
    }

    with _writer_context(output_path, writer) as writer:
        # --- Common sheets ---
        if constants:
            df_constants = pd.DataFrame(constants)
            df_constants.to_excel(writer, sheet_name="Constants", index=False)
            format_sheet(writer, "Constants", TITLES_MAP["Constants"])

        if statistics:
            df_stats_common = pd.DataFrame(list(statistics.items()), columns=["metric", "value"])
            df_stats_common.to_excel(writer, sheet_name="Statistics", index=False)
            format_sheet(writer, "Statistics", TITLES_MAP["Statistics"])

        if results_text.strip():
            lines = [ln.rstrip("\n") for ln in str(results_text).splitlines()]
            pd.DataFrame({"text": lines}).to_excel(writer, sheet_name="Report", index=False)
            format_sheet(writer, "Report", TITLES_MAP["Report"])

        status = export_data.get("scientific_status")
        if isinstance(status, dict) and "scientific_status" in status:
            from .utils.scientific_status import status_rows
            pd.DataFrame(status_rows(status), columns=["metric", "value"]).to_excel(
                writer, sheet_name="Scientific_status", index=False)
            format_sheet(writer, "Scientific_status",
                         "Scientific status (independent mass-balance check; not an uncertainty validation)")

        opt_val = export_data.get("optimization_validation")
        if isinstance(opt_val, dict) and "validation_status" in opt_val:
            from .optimization.validation import validation_rows
            rows = [(k, v if not isinstance(v, (list, dict)) else str(v)) for k, v in validation_rows(opt_val)]
            pd.DataFrame(rows, columns=["metric", "value"]).to_excel(
                writer, sheet_name="Optimization_validation", index=False)
            format_sheet(writer, "Optimization_validation",
                         "Optimization validation (first-order local check; not a global-optimality proof)")

        # --- Export payload sheets ---
        if is_acid_base_export:
            def acid_frame(*keys: str) -> pd.DataFrame:
                data = None
                for key in keys:
                    if key in export_data:
                        data = export_data.get(key)
                        if data is not None:
                            break
                if data is None:
                    return pd.DataFrame()
                if isinstance(data, pd.DataFrame):
                    return data
                if isinstance(data, dict):
                    return pd.DataFrame(data)
                return pd.DataFrame(data)

            acid_sheets = {
                "Fit_summary": acid_frame("fit_summary"),
                "Parameters": acid_frame("error_parameters", "parameter_table"),
                "pKa": acid_frame("error_pka_table", "pka_table"),
                "log_beta": acid_frame("error_log_beta_table", "log_beta_table"),
                "Derived_constants": acid_frame("derived_constants"),
                "Experimental_vs_Calc": acid_frame("experimental_vs_calculated"),
                "Species_vs_pH": acid_frame("species_vs_pH"),
                "Species_vs_Volume": acid_frame("species_vs_volume"),
                "Covariance": acid_frame("error_covariance_matrix", "covariance_matrix"),
                "Correlation": acid_frame("error_correlation_matrix", "correlation_matrix"),
                "Error_diagnostics": acid_frame("error_diagnostics"),
                "Bootstrap_samples": acid_frame("bootstrap_samples"),
                "Residuals": pd.DataFrame({"residual": np.asarray(export_data.get("residuals") or [], dtype=float).ravel()}),
                "pKa_convention": pd.DataFrame({"note": list(export_data.get("pka_convention") or [])}),
            }
            for name, df in acid_sheets.items():
                if df is None or df.empty:
                    continue
                use_index = name in {"Covariance", "Correlation"}
                df.to_excel(writer, sheet_name=name[:31], index=use_index)
                format_sheet(writer, name[:31], name.replace("_", " "))
        elif is_nmr_export:
            modelo = as_dataframe("Model", export_data.get("modelo"), allow_none=False)
            C_T = as_dataframe("Tot_con_comp", export_data.get("C_T"), allow_none=False)
            dq = as_dataframe("Chemical_Shifts", export_data.get("Chemical_Shifts"), allow_none=False)
            dq_cal = as_dataframe(
                "Calculated_Chemical_Shifts",
                export_data.get("Calculated_Chemical_Shifts"),
                allow_none=False,
            )
            
            signal_names = list(export_data.get("signal_names") or [])
            column_names = list(export_data.get("column_names") or [])
            nas = list(export_data.get("non_absorbent_species") or [])

            # Correct data mapping: 
            # export_data["Co"] = All species, export_data["C"] = Selected species
            df_all = as_dataframe("All_species", export_data.get("Co"), allow_none=False)
            df_sel = as_dataframe("Selected_species", export_data.get("C"), allow_none=False)
            
            n_all = df_all.shape[1] if not df_all.empty else 0
            if not df_all.empty:
                df_all.columns = species_ids(n_all, df_all.shape[1], [])
                df_all = point_frame(df_all)

            if not df_sel.empty:
                df_sel.columns = species_ids(n_all, df_sel.shape[1], nas)
                df_sel = point_frame(df_sel)

            if not C_T.empty:
                C_T.columns = [f"C{i + 1}" for i in range(C_T.shape[1])]
                C_T = point_frame(C_T)

            # Signal names are kept exactly; missing observations stay empty (never 0).
            if not dq.empty:
                if signal_names and len(signal_names) == dq.shape[1]:
                    dq.columns = signal_names
                elif all(isinstance(c, (int, np.integer)) for c in dq.columns):
                    dq.columns = [f"signal_{i+1}" for i in range(dq.shape[1])]
                dq = point_frame(dq)

            if not dq_cal.empty:
                if signal_names and len(signal_names) == dq_cal.shape[1]:
                    dq_cal.columns = signal_names
                elif all(isinstance(c, (int, np.integer)) for c in dq_cal.columns):
                    dq_cal.columns = [f"signal_{i+1}" for i in range(dq_cal.shape[1])]
                dq_cal = point_frame(dq_cal)

            df_k, df_k_ini = constants_frames(export_data, list(export_data.get("k") or []),
                                              list(export_data.get("percK") or []),
                                              list(export_data.get("k_ini") or []))

            stats_table = export_data.get("stats_table")
            if stats_table:
                df_stats = pd.DataFrame(stats_table, columns=["Core statistic", "Value (as returned by the core)"])
            else:
                df_stats = pd.DataFrame(list(statistics.items()),
                                        columns=["Core statistic", "Value (as returned by the core)"])
            df_stats["Value (as returned by the core)"] = [
                v if isinstance(v, (int, float, str, bool)) or v is None else str(v)
                for v in df_stats["Value (as returned by the core)"]]

            coef = as_dataframe("Coefficients", export_data.get("Coefficients"), allow_none=True)
            if coef is None or coef.empty:
                try:
                    dq_arr = np.asarray(export_data.get("Chemical_Shifts"), dtype=float)
                    C_arr = np.asarray(export_data.get("C"), dtype=float)

                    coef_mat = np.full((C_arr.shape[1], dq_arr.shape[1]), np.nan, dtype=float)
                    Xbase = np.asarray(C_arr, float)
                    finite_rows = np.isfinite(Xbase).all(axis=1)
                    nonzero_rows = np.linalg.norm(Xbase, axis=1) > 0.0
                    goodX = finite_rows & nonzero_rows
                    # Same fractions as the fit (project_coeffs_block_onp_frac): with a
                    # per-signal stoichiometry map the signal is normalised by the total of
                    # its own reagent, D = C @ S_j, and each species weighted by S_j.
                    S_map = None
                    S_raw = export_data.get("stoichiometry_map")
                    if S_raw is not None and len(S_raw):
                        S_try = np.asarray(S_raw, dtype=float)
                        if S_try.shape == (Xbase.shape[1], dq_arr.shape[1]):
                            S_map = S_try

                    for j in range(dq_arr.shape[1]):
                        if S_map is not None:
                            S_j = S_map[:, j]
                            D = Xbase @ S_j
                            mj = np.isfinite(dq_arr[:, j]) & goodX & np.isfinite(D) & (np.abs(D) > 1e-12)
                            if int(mj.sum()) < 2:
                                continue
                            Xj = (Xbase[mj, :] * S_j[None, :]) / D[mj][:, None]
                            y = dq_arr[mj, j]
                            coef_vec, *_ = np.linalg.lstsq(Xj, y, rcond=1e-10)
                            coef_vec = np.where(S_j > 0, coef_vec, np.nan)
                            coef_mat[:, j] = coef_vec
                            continue
                        # no explicit map: the coefficients are left empty (no parent is guessed)

                    coef = pd.DataFrame(coef_mat)
                except Exception:
                    coef = pd.DataFrame()

            if not isinstance(coef, pd.DataFrame):
                coef = pd.DataFrame(np.asarray(coef))
            
            if not coef.empty:
                if signal_names and len(signal_names) == coef.shape[1]:
                    coef.columns = signal_names
                elif all(isinstance(c, (int, np.integer)) for c in coef.columns):
                    coef.columns = [f"signal_{i+1}" for i in range(coef.shape[1])]
                coef = coef.reset_index(drop=True)
                coef.insert(0, "Species ID", species_ids(n_all, len(coef), nas))

            sheets: Dict[str, pd.DataFrame] = {
                "Model": modelo if modelo is not None else pd.DataFrame(),
                "Selected_species": df_sel,
                "All_species": df_all,
                "Tot_con_comp": C_T if C_T is not None else pd.DataFrame(),
                "Chemical_Shifts": dq if dq is not None else pd.DataFrame(),
                "Calculated_Chemical_Shifts": dq_cal if dq_cal is not None else pd.DataFrame(),
                "Coefficients": coef if coef is not None else pd.DataFrame(),
                "K_calculated": df_k,
                "Init_guess_K": df_k_ini,
                "Stats": df_stats,
            }
            for name, df in sheets.items():
                df.to_excel(writer, sheet_name=name, index=name == "Model")
                format_sheet(writer, name, TITLES_MAP.get(name, name))
        else:
            if export_data:
                inner_optimality = export_data.get("inner_optimality")
                if isinstance(inner_optimality, dict):
                    rows = list(inner_optimality.items())
                    rows.append(("uncertainty_status", export_data.get("uncertainty_status")))
                    pd.DataFrame(rows, columns=["metric", "value"]).to_excel(
                        writer, sheet_name="Inner_Optimality", index=False)
                    format_sheet(writer, "Inner_Optimality", "Spectral inner optimality (not uncertainty validation)")
                modelo = as_dataframe("Model", export_data.get("modelo"))
                if modelo is not None:
                    modelo.to_excel(writer, sheet_name="Model", index=False)
                    format_sheet(writer, "Model", TITLES_MAP["Model"])

                C = as_dataframe("Selected_species", export_data.get("C"))
                Co = as_dataframe("All_species", export_data.get("Co"))
                nas = list(export_data.get("non_abs_species") or [])
                n_all = Co.shape[1] if Co is not None else 0

                if C is not None:
                    C.columns = species_ids(n_all, C.shape[1], nas)
                    point_frame(C).to_excel(writer, sheet_name="Selected_species", index=False)
                    format_sheet(writer, "Selected_species", TITLES_MAP.get("Selected_species", "Selected species concentrations (M)"))

                if Co is not None:
                    Co.columns = species_ids(n_all, Co.shape[1], [])
                    point_frame(Co).to_excel(writer, sheet_name="All_species", index=False)
                    format_sheet(writer, "All_species", TITLES_MAP["All_species"])

                C_T = as_dataframe("Tot_con_comp", export_data.get("C_T"))
                if C_T is not None:
                    C_T.columns = [f"C{i + 1}" for i in range(C_T.shape[1])]
                    point_frame(C_T).to_excel(writer, sheet_name="Tot_con_comp", index=False)
                    format_sheet(writer, "Tot_con_comp", TITLES_MAP["Tot_con_comp"])

                A = export_data.get("A_solver", export_data.get("A"))
                nm = export_data.get("A_index") or export_data.get("nm")
                abs_group_labels = [str(lbl) for lbl in (export_data.get("abs_group_labels") or []) if str(lbl).strip()]
                abs_species_labels = [str(lbl) for lbl in (export_data.get("abs_species_labels") or []) if str(lbl).strip()]
                if A is not None:
                    dfA = as_dataframe("Molar_Absortivities", A, allow_none=True)
                    if dfA is not None:
                        if nm is not None:
                            dfA.index = nm
                        dfA.index.name = "Wavelength (nm)"
                        if abs_group_labels and len(abs_group_labels) == dfA.shape[1]:
                            dfA.columns = abs_group_labels
                        elif all(isinstance(c, (int, np.integer)) for c in dfA.columns):
                            dfA.columns = [f"A_{i+1}" for i in range(dfA.shape[1])]
                        dfA.to_excel(writer, sheet_name="Molar_Absortivities", index=True)
                        format_sheet(writer, "Molar_Absortivities", TITLES_MAP["Molar_Absortivities"])

                A_species = export_data.get("A_species_solver", export_data.get("A_species"))
                if A_species is not None:
                    dfA_species = as_dataframe("Molar_Absortivities_Species", A_species, allow_none=True)
                    if dfA_species is not None and not dfA_species.empty:
                        if nm is not None:
                            dfA_species.index = nm
                        dfA_species.index.name = "Wavelength (nm)"
                        if abs_species_labels and len(abs_species_labels) == dfA_species.shape[1]:
                            dfA_species.columns = abs_species_labels
                        elif all(isinstance(c, (int, np.integer)) for c in dfA_species.columns):
                            dfA_species.columns = species_ids(n_all, dfA_species.shape[1], nas)
                        dfA_species.to_excel(writer, sheet_name="Molar_Absortivities_Species", index=True)
                        format_sheet(
                            writer,
                            "Molar_Absortivities_Species",
                            TITLES_MAP["Molar_Absortivities_Species"],
                        )

                group_members = export_data.get("abs_group_members") or []
                if abs_group_labels and group_members:
                    rows = []
                    for idx, label in enumerate(abs_group_labels):
                        members = group_members[idx] if idx < len(group_members) else []
                        rows.append(
                            {
                                "group": label,
                                "members": ", ".join(str(m) for m in members if str(m).strip()),
                            }
                        )
                    df_groups = pd.DataFrame(rows)
                    df_groups.to_excel(writer, sheet_name="Absorptivity_Groups", index=False)
                    format_sheet(writer, "Absorptivity_Groups", TITLES_MAP["Absorptivity_Groups"])

                Y = export_data.get("Y")
                if Y is not None:
                    dfY = as_dataframe("Y_observed", Y, allow_none=True)
                    if dfY is not None:
                        if nm is not None:
                            dfY.index = nm
                        dfY.index.name = "Wavelength (nm)"
                        if all(isinstance(c, (int, np.integer)) for c in dfY.columns):
                            dfY.columns = [f"yobs_{i+1}" for i in range(dfY.shape[1])]
                        dfY.to_excel(writer, sheet_name="Y_observed", index=True)
                        format_sheet(writer, "Y_observed", TITLES_MAP["Y_observed"])

                Y_raw = export_data.get("Y_raw")
                if Y_raw is not None:
                    dfY_raw = as_dataframe("Y_raw", Y_raw, allow_none=True)
                    if dfY_raw is not None:
                        if nm is not None:
                            dfY_raw.index = nm
                        dfY_raw.index.name = "Wavelength (nm)"
                        if all(isinstance(c, (int, np.integer)) for c in dfY_raw.columns):
                            dfY_raw.columns = [f"yraw_{i+1}" for i in range(dfY_raw.shape[1])]
                        dfY_raw.to_excel(writer, sheet_name="Y_raw", index=True)
                        format_sheet(writer, "Y_raw", TITLES_MAP["Y_raw"])

                if export_data.get("efa"):
                    y_exp, y_rec, y_cal = (np.asarray(export_data[k], dtype=float)
                                           for k in ("Y_experimental", "Y", "yfit"))
                    for sheet, values in (("Y_experimental", y_exp), ("Residuals_recon", y_cal - y_rec), ("Discarded_EFA", y_exp - y_rec)):
                        df_efa = pd.DataFrame(values, index=nm,
                                              columns=[f"s_{i + 1}" for i in range(values.shape[1])])
                        df_efa.index.name = "Wavelength (nm)"
                        df_efa.to_excel(writer, sheet_name=sheet, index=True)
                        format_sheet(writer, sheet, TITLES_MAP[sheet])

                Y_corr = export_data.get("Y_corr")
                if Y_corr is not None:
                    dfY_corr = as_dataframe("Y_corrected", Y_corr, allow_none=True)
                    if dfY_corr is not None:
                        if nm is not None:
                            dfY_corr.index = nm
                        dfY_corr.index.name = "Wavelength (nm)"
                        if all(isinstance(c, (int, np.integer)) for c in dfY_corr.columns):
                            dfY_corr.columns = [f"ycorr_{i+1}" for i in range(dfY_corr.shape[1])]
                        dfY_corr.to_excel(writer, sheet_name="Y_corrected", index=True)
                        format_sheet(writer, "Y_corrected", TITLES_MAP["Y_corrected"])

                yfit = export_data.get("yfit")
                if yfit is not None:
                    dfPhi = as_dataframe("Y_calculated", yfit, allow_none=True)
                    if dfPhi is not None:
                        if nm is not None:
                            dfPhi.index = nm
                        dfPhi.index.name = "Wavelength (nm)"
                        if all(isinstance(c, (int, np.integer)) for c in dfPhi.columns):
                            dfPhi.columns = [f"ycal_{i+1}" for i in range(dfPhi.shape[1])]
                        dfPhi.to_excel(writer, sheet_name="Y_calculated", index=True)
                        format_sheet(writer, "Y_calculated", TITLES_MAP["Y_calculated"])

                residuals = export_data.get("residuals")
                if residuals is not None:
                    df_residuals = as_dataframe("Residuals", residuals, allow_none=True)
                    if df_residuals is not None and not df_residuals.empty:
                        if nm is not None:
                            df_residuals.index = nm
                        df_residuals.index.name = "Wavelength (nm)"
                        df_residuals.to_excel(writer, sheet_name="Residuals", index=True)
                        format_sheet(writer, "Residuals", "Residuals: calculated minus observed (unweighted)")

                baseline_vals = export_data.get("baseline_vals")
                if baseline_vals is not None:
                    df_base = point_frame(pd.DataFrame({"Baseline": np.asarray(baseline_vals, dtype=float).ravel()}))
                    df_base.to_excel(writer, sheet_name="Baseline", index=False)
                    format_sheet(writer, "Baseline", TITLES_MAP["Baseline"])

                weights = export_data.get("weights")
                if weights is not None:
                    df_w = pd.DataFrame({"Weight": np.asarray(weights, dtype=float).ravel()})
                    if nm is not None and len(nm) == len(df_w):
                        df_w.index = nm
                        df_w.index.name = "Wavelength (nm)"
                        df_w.to_excel(writer, sheet_name="Weights", index=True)
                    else:
                        point_frame(df_w).to_excel(writer, sheet_name="Weights", index=False)
                    format_sheet(writer, "Weights", TITLES_MAP["Weights"])

                k_vals = list(export_data.get("k") or [])
                k_ini = list(export_data.get("k_ini") or [])
                df_k_spec, df_k_ini_spec = constants_frames(export_data, k_vals,
                                                            list(export_data.get("percK") or []), k_ini)
                if k_vals:
                    df_k_spec.to_excel(writer, sheet_name="K_calculated", index=False)
                    format_sheet(writer, "K_calculated", TITLES_MAP["K_calculated"])
                if k_ini:
                    df_k_ini_spec.to_excel(writer, sheet_name="Init_guess_K", index=False)
                    format_sheet(writer, "Init_guess_K", TITLES_MAP["Init_guess_K"])
