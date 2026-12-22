"""Dataset definitions for kinetics fits and GUI usage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .dataset import KineticsDataset


TechniqueType = Literal["spec_full", "spec_channels", "nmr_integrals", "nmr_full", "scalar"]


@dataclass
class KineticsFitDataset(KineticsDataset):
    """Dataset with observed signals and metadata for fitting."""

    D: np.ndarray | None = None
    x: np.ndarray | None = None
    channel_labels: list[str] = field(default_factory=list)
    technique: TechniqueType = "spec_channels"
    time_unit: str = "s"
    x_unit: str = ""
    signal_unit: str = ""
    name: str = "Dataset"
    source_path: str | None = None
    loader_kind: str | None = None
    loader_delimiter: str | None = None
    loader_header: bool = True
    loader_transpose: bool = False
    loader_time_col: int | str = 0
    loader_sheet: str | None = None
    loader_conc_sheet: str | None = None
    loader_shift_sheet: str | None = None
    channel_indices: list[int] = field(default_factory=list)
    channel_parents: list[str] = field(default_factory=list)
    # Species seen by the signals: "" (default of the data type) | "all" | "common" |
    # "per_channel"; the species of "common"; and, per channel, {"species": [...], "mode":
    # "single" | "independent" | "ratio" | "known", "ratios" | "coefficients": [...]} or None
    # while unassigned
    # (hmfit.kinetics.observation.signal_assignment)
    observation_mode: str = ""
    observed_species: list[str] = field(default_factory=list)
    signal_assignment: list = field(default_factory=list)
    fit_C: np.ndarray | None = None
    fit_A: np.ndarray | None = None
    fit_D_hat: np.ndarray | None = None
    fit_residuals: np.ndarray | None = None
    efa_enabled: bool = False
    efa_eigen: int = 0
    # Empty preserves old projects: the original format did not record concentration units.
    concentration_unit: str = ""
