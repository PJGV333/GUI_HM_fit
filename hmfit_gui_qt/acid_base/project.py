"""Acid-base project: one chemical model, the measurements that inform it, and its constants.

The project is the unit the workspace opens and saves (JSON). It is built so that other
modules can later add their data to the *same* analysis ("Determine pKa with these data"):

* ``chemistry``  - the analyte's protonation ladder and its pKa (values and fit choices);
* ``titrations`` - potentiometric titrations. Their pH (or potential) is the **observed**
  response: it is what the model must reproduce (``pH_role = "observed"``);
* ``known_ph_measurements`` - UV-Vis or NMR signals measured at pH values that were set or
  measured beforehand. There pH is a **known input** of each sample, not a fitted response
  (``pH_role = "known_input"``). Each is fitted on its own (the joint fit of several
  techniques comes later): the pKa are shared by the signals included in the fit, and each
  signal has its own limiting responses;
* ``constants`` - the constants currently in use and where they come from: entered by the
  user, or fitted (from which measurement, when, with which quality).

Nothing here computes chemistry: :meth:`AcidBaseProject.titration_run_config` and
:meth:`AcidBaseProject.known_ph_run_config` translate a measurement into the configuration the
validated core runner (``run_acid_base_fit``) reads.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from hmfit_core.acid_base_model_utils import parse_model_integer
from hmfit_gui_qt.acid_base.chemistry import core_to_steps, steps_to_core, template

SCHEMA = "hmfit.acid_base_project"
VERSION = 1
PH_OBSERVED = "observed"
PH_KNOWN_INPUT = "known_input"
RESPONSE_KINDS = ("pH", "pH*", "mV")
VOLUME_UNITS = {"mL": 1.0, "µL": 1.0e-3, "L": 1.0e3}


@dataclass
class Chemistry:
    name: str = "L"
    base_charge: int = -2
    pka_steps: list[float] = field(default_factory=lambda: [3.5, 7.5])   # most acidic first
    fit_steps: list[bool] = field(default_factory=lambda: [True, True])
    bounds_steps: list[list[float]] = field(default_factory=lambda: [[-5.0, 25.0], [-5.0, 25.0]])
    template: str = "diprotic"

    @property
    def n_protons(self) -> int:
        return len(self.pka_steps)

    def set_protons(self, n: int, *, default_pka: float = 7.0) -> None:
        n = max(1, int(n))
        while len(self.pka_steps) < n:
            last = self.pka_steps[-1] if self.pka_steps else default_pka - 2.0
            self.pka_steps.append(round(float(last) + 2.0, 2))
        del self.pka_steps[n:]
        self.normalise()

    def normalise(self) -> None:
        n = len(self.pka_steps)
        self.fit_steps = (list(self.fit_steps) + [True] * n)[:n]
        self.bounds_steps = (list(self.bounds_steps) + [[-5.0, 25.0]] * n)[:n]

    @classmethod
    def from_template(cls, key: str) -> "Chemistry":
        t = template(key)
        n = len(t.pka_steps)
        return cls(name=t.name, base_charge=t.base_charge, pka_steps=list(t.pka_steps),
                   fit_steps=[True] * n, bounds_steps=[[-5.0, 25.0] for _ in range(n)], template=key)


@dataclass
class Medium:
    pkw: float = 14.0
    temperature_c: float = 25.0
    ionic_strength: float | None = None   # recorded; the core does not correct activities

    @property
    def temperature_k(self) -> float:
        return float(self.temperature_c) + 273.15


@dataclass
class Calibration:
    """How a potential (mV) relates to pH in the core: E = E0 + s·pH (Nernst form)."""

    mode: str = "fixed"        # "fixed": E0 and s as entered; "fit": fitted with the pKa
    e0_mV: float | None = None
    slope_mV: float | None = None   # None → the core's −59.16 mV/pH


@dataclass
class Titration:
    name: str = "Titration 1"
    kind: str = "potentiometric_titration"
    pH_role: str = PH_OBSERVED
    source_path: str = ""
    source_sheet: str = ""
    volume_column: str = ""
    response_column: str = ""
    volume_unit: str = "mL"
    response_kind: str = "pH"
    volumes: list[float] = field(default_factory=list)     # in volume_unit, as in the file
    response: list[float] = field(default_factory=list)    # pH, pH* or mV, as in the file
    included: list[bool] = field(default_factory=list)
    initial_volume_mL: float = 20.0
    analyte_concentration_M: float = 1.0e-3
    titrant_type: str = "base"
    titrant_concentration_M: float = 0.1
    strong_acid_added_M: float = 0.0     # e.g. HCl added to the sample before titrating
    volume_offset_mL: float = 0.0
    calibration: Calibration = field(default_factory=Calibration)
    fit_analyte_concentration: bool = False
    fit_titrant_concentration: bool = False
    fit_volume_offset: bool = False
    fit_pkw: bool = False

    @property
    def volumes_mL(self) -> list[float]:
        f = VOLUME_UNITS.get(self.volume_unit, 1.0)
        return [float(v) * f for v in self.volumes]

    @property
    def n_points(self) -> int:
        return len(self.volumes)


@dataclass
class KnownPHMeasurement:
    """Signals recorded at known pH (UV-Vis or NMR). pH is an input, not a fitted response.

    ``pH`` holds the acidity of each sample on the scale the user declared (``scale``: pH, pD
    or pH*); it is passed to the core as is, so the constants come out on that same scale.
    """

    name: str = ""
    technique: str = "uvvis"          # "uvvis" | "nmr"
    kind: str = "spectroscopy_vs_pH"
    pH_role: str = PH_KNOWN_INPUT
    pH: list[float] = field(default_factory=list)
    signal: list[list[float]] = field(default_factory=list)   # rows: samples; columns: channels
    channel_labels: list[str] = field(default_factory=list)
    source: str = ""                   # where it came from (file, module)
    origin_module: str = ""           # "Spectroscopy" / "NMR" when handed over
    scale: str = "pH"                  # "pH" | "pD" | "pH*" (as declared; never converted)
    source_path: str = ""
    source_sheet: str = ""
    layout: str = "samples_in_rows"    # or "channels_in_rows" (spectra in columns)
    column_roles: dict[str, str] = field(default_factory=dict)   # file column -> role (assignment)
    manual_pH: list[float | None] = field(default_factory=list)  # pH typed in the preview
    sample_names: list[str] = field(default_factory=list)
    channel_values: list[float | None] = field(default_factory=list)   # λ (nm) when known
    fit_channels: list[bool] = field(default_factory=list)   # signals included in the fit
    shown_channel: int = 0             # the signal drawn (a view choice, not a fit input)
    included: list[bool] = field(default_factory=list)       # samples included in the fit
    pairing: str = ""                  # how the conditions were paired with the samples (handover)
    #: totals of every sample (hmfit_core.acid_base_samples); empty: the same in all of them
    sample_concentrations: dict[str, Any] = field(default_factory=dict)
    pairing_pending: bool = False      # ambiguous pairing not yet confirmed: no fit until it is

    @property
    def n_samples(self) -> int:
        return len(self.pH)

    @property
    def n_channels(self) -> int:
        return len(self.channel_labels)

    def normalise(self) -> None:
        n, m = self.n_samples, self.n_channels
        self.included = (list(self.included) + [True] * n)[:n]
        self.fit_channels = (list(self.fit_channels) + [True] * m)[:m]
        self.channel_values = (list(self.channel_values) + [None] * m)[:m]
        self.sample_names = (list(self.sample_names) + [str(i + 1) for i in range(len(self.sample_names), n)])[:n]
        if not 0 <= self.shown_channel < max(m, 1):
            self.shown_channel = 0

    def fitted_indices(self) -> list[int]:
        return [j for j, on in enumerate(self.fit_channels) if on]

    def sample_concentrations_for(self, name: str) -> dict[str, Any]:
        """The declaration under the current name of the compound (one component here, so a
        renamed analyte keeps its concentrations)."""
        out = dict(self.sample_concentrations or {})
        for key in ("totals", "initial", "titrant"):
            values = dict(out.get(key) or {})
            if len(values) == 1:
                out[key] = {str(name): next(iter(values.values()))}
        return out


@dataclass
class Simulation:
    pH_min: float = 0.0
    pH_max: float = 14.0
    concentration_M: float = 1.0e-3


@dataclass
class ConstantsRecord:
    origin: str = "entered"            # "entered" | "fitted"
    pka_steps: list[float] = field(default_factory=list)
    se_steps: list[float | None] = field(default_factory=list)
    ci95_steps: list[list[float] | None] = field(default_factory=list)
    fitted_from: str = ""              # measurement name
    when: str = ""
    rms: float | None = None
    rms_unit: str = ""
    n_points: int | None = None
    dof: int | None = None
    stability: str = ""
    other_parameters: dict[str, float] = field(default_factory=dict)   # fitted E0, slope, conc., ...
    fingerprint: str = ""              # what was fitted (data, signals, equilibria); see fit_fingerprint
    fitted_signals: list[str] = field(default_factory=list)

    def describe(self) -> str:
        if self.origin == "fitted":
            src = f" to {self.fitted_from}" if self.fitted_from else ""
            return f"Fitted{src}" + (f" ({self.when})" if self.when else "")
        return "Entered (not fitted)"


@dataclass
class AcidBaseProject:
    name: str = "Acid-base analysis"
    mode: str = "titration"            # "titration" | "simulation" | "uvvis" | "nmr"
    chemistry: Chemistry = field(default_factory=Chemistry)
    medium: Medium = field(default_factory=Medium)
    titrations: list[Titration] = field(default_factory=list)
    known_ph_measurements: list[KnownPHMeasurement] = field(default_factory=list)
    simulation: Simulation = field(default_factory=Simulation)
    constants: ConstantsRecord | None = None

    # ---- the constants the distribution is drawn with --------------------------------
    def constants_in_use(self) -> ConstantsRecord:
        if self.constants is not None and self.constants.origin == "fitted" and \
                len(self.constants.pka_steps) == self.chemistry.n_protons:
            return self.constants
        return ConstantsRecord(origin="entered", pka_steps=list(self.chemistry.pka_steps),
                               se_steps=[None] * self.chemistry.n_protons)

    # ---- handover from other modules (later iterations) --------------------------------
    def add_known_ph_measurement(self, *, technique: str, pH: Sequence[float],
                                 signal: Sequence[Sequence[float]], channel_labels: Sequence[str] = (),
                                 name: str = "", source: str = "", origin_module: str = "") -> KnownPHMeasurement:
        """Entry point for 'Determine pKa with these data' from Spectroscopy or NMR.

        The pH values are kept as *known inputs* of each sample; they are never treated as a
        titration response.
        """
        rows = [list(map(float, r)) for r in signal]
        if len(rows) != len(pH):
            raise ValueError("One signal row per pH value is needed.")
        m = KnownPHMeasurement(
            name=name or f"{'UV-Vis' if technique == 'uvvis' else 'NMR'} vs pH {len(self.known_ph_measurements) + 1}",
            technique=technique, kind="spectroscopy_vs_pH" if technique == "uvvis" else "nmr_vs_pH",
            pH=[float(v) for v in pH], signal=rows, channel_labels=[str(c) for c in channel_labels],
            source=source, origin_module=origin_module,
        )
        m.normalise()
        self.known_ph_measurements.append(m)
        return m

    def known_ph(self, technique: str | None = None) -> KnownPHMeasurement | None:
        """The measurement of the current UV-Vis or NMR analysis (one per project)."""
        technique = technique or self.mode
        return next((m for m in self.known_ph_measurements if m.technique == technique), None)

    def known_ph_run_config(self, technique: str | None = None) -> dict[str, Any]:
        """Core configuration for a UV-Vis or NMR measurement at known pH.

        Only the samples and the signals included in the fit are sent; pH values go as declared
        (pH, pD or pH*). pKa go to the core in its order, as for titrations.
        """
        m = self.known_ph(technique)
        if m is None:
            raise ValueError("No UV-Vis or NMR data in the project.")
        m.normalise()
        chem = self.chemistry
        chem.normalise()
        rows = [i for i, on in enumerate(m.included) if on]
        cols = m.fitted_indices()
        cfg: dict[str, Any] = {
            "data_type": "nmr" if m.technique == "nmr" else "spectroscopy",
            "known_pH": [float(m.pH[i]) for i in rows],
            "signal_matrix": [[_nan(m.signal[i][j]) for j in cols] for i in rows],
            "channel_labels": [m.channel_labels[j] for j in cols],
            "acidity_scale": m.scale,
            "temperature": self.medium.temperature_k,
            "component_name": chem.name,
            "base_charge": int(chem.base_charge),
            "pka_initial": steps_to_core(chem.pka_steps),
            "pka_fit_mask": list(reversed(chem.fit_steps)),
            "pka_bounds": [{"min": float(b[0]), "max": float(b[1])} for b in reversed(chem.bounds_steps)],
            "pkw": float(self.medium.pkw),
        }
        values = [m.channel_values[j] for j in cols]
        if m.technique != "nmr" and values and all(v is not None for v in values):
            cfg["channel_values"] = [float(v) for v in values]
        if m.sample_concentrations:
            from hmfit_core.acid_base_samples import subset

            cfg["sample_concentrations"] = subset(m.sample_concentrations_for(chem.name), rows)
        return cfg

    def fit_fingerprint(self, technique: str | None = None) -> str:
        """Digest of what a UV-Vis/NMR fit depends on: data, samples and signals included,
        equilibria and fit choices. A different fingerprint marks a fit as out of date; the
        signal shown and the plot view are not part of it."""
        m = self.known_ph(technique)
        if m is None:
            return ""
        m.normalise()
        c = self.chemistry
        payload = {
            "pH": m.pH, "signal": m.signal, "scale": m.scale, "included": m.included,
            "fit_channels": m.fit_channels, "name": c.name, "charge": c.base_charge,
            "start": c.pka_steps, "fit": c.fit_steps, "bounds": c.bounds_steps,
        }
        if m.sample_concentrations:
            payload["sample_concentrations"] = m.sample_concentrations
        text = json.dumps(_finite(payload), sort_keys=True, default=str)
        return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]

    # ---- core configuration -----------------------------------------------------------
    def titration_run_config(self, index: int = 0) -> dict[str, Any]:
        """The configuration ``hmfit_core.api.run_acid_base_fit`` reads for this titration.

        Volumes are converted to mL (the core's unit); pKa go to the core in its order
        (core pKa1 = the protonation step HL ⇌ L + H⁺, see chemistry.steps_to_core).
        """
        t = self.titrations[index]
        chem = self.chemistry
        chem.normalise()
        included = list(t.included) if len(t.included) == t.n_points else [True] * t.n_points
        cfg: dict[str, Any] = {
            "data_type": "potentiometry",
            "titrant_volume": t.volumes_mL,
            "observed_signal": [float(v) for v in t.response],
            "included_mask": included,
            "signal_type": t.response_kind,
            "volume_unit": "mL",
            "source_volume_unit": t.volume_unit,
            "initial_volume": float(t.initial_volume_mL),
            "analyte_concentration": float(t.analyte_concentration_M),
            "titrant_concentration": float(t.titrant_concentration_M),
            "titrant_type": t.titrant_type,
            "temperature": self.medium.temperature_k,
            "component_name": chem.name,
            "base_charge": int(chem.base_charge),
            "pka_initial": steps_to_core(chem.pka_steps),
            "pka_fit_mask": list(reversed(chem.fit_steps)),
            "pka_bounds": [{"min": float(b[0]), "max": float(b[1])} for b in reversed(chem.bounds_steps)],
            "pkw": float(self.medium.pkw),
            "fit_pkw": bool(t.fit_pkw),
            "fit_analyte_concentration": bool(t.fit_analyte_concentration),
            "fit_titrant_concentration": bool(t.fit_titrant_concentration),
            "fit_volume_offset": bool(t.fit_volume_offset),
            "volume_offset": float(t.volume_offset_mL),
        }
        if self.medium.ionic_strength is not None:
            cfg["ionic_strength"] = float(self.medium.ionic_strength)
        if t.strong_acid_added_M:
            # A strong acid in the sample adds its anion as a spectator negative charge.
            cfg["initial_strong_charge"] = -float(t.strong_acid_added_M)
        if t.response_kind == "mV":
            cal = t.calibration
            cfg["electrode_e0"] = cal.e0_mV
            cfg["electrode_slope"] = cal.slope_mV
            cfg["fit_electrode"] = cal.mode == "fit"
        return cfg

    # ---- persistence ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["schema"] = SCHEMA
        data["version"] = VERSION
        return _finite(data)

    def save(self, path: str | Path) -> None:
        data = self.to_dict()
        base = Path(path).resolve().parent
        for t in data["titrations"] + data["known_ph_measurements"]:
            if t.get("source_path"):
                try:
                    t["source_path_relative"] = str(Path(t["source_path"]).resolve().relative_to(base))
                except ValueError:
                    t["source_path_relative"] = ""
        Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AcidBaseProject":
        if data.get("schema") != SCHEMA:
            raise ValueError("Not an HM fit acid-base project.")
        chem = Chemistry(**_known(Chemistry, data.get("chemistry") or {}))
        # an integer as saved (2 or 2.0); a fraction or text is an error, never truncated
        chem.base_charge = int(parse_model_integer(chem.base_charge, field="base charge", row=chem.name))
        chem.normalise()
        titrations = []
        for t in data.get("titrations") or []:
            entry = _known(Titration, t)
            entry["calibration"] = Calibration(**_known(Calibration, t.get("calibration") or {}))
            titrations.append(Titration(**entry))
        const = data.get("constants")
        return cls(
            name=str(data.get("name") or "Acid-base analysis"),
            mode=str(data.get("mode") or "titration"),
            chemistry=chem,
            medium=Medium(**_known(Medium, data.get("medium") or {})),
            titrations=titrations,
            known_ph_measurements=[_measurement(m) for m in data.get("known_ph_measurements") or []],
            simulation=Simulation(**_known(Simulation, data.get("simulation") or {})),
            constants=ConstantsRecord(**_known(ConstantsRecord, const)) if isinstance(const, dict) else None,
        )

    @classmethod
    def load(cls, path: str | Path) -> "AcidBaseProject":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        project = cls.from_dict(data)
        base = Path(path).resolve().parent
        for t, raw in [*zip(project.titrations, data.get("titrations") or []),
                       *zip(project.known_ph_measurements, data.get("known_ph_measurements") or [])]:
            rel = raw.get("source_path_relative")
            if rel and not Path(t.source_path).is_file() and (base / rel).is_file():
                t.source_path = str(base / rel)
        return project


def fitted_record(result: dict[str, Any], chemistry: Chemistry, measurement: str) -> ConstantsRecord:
    """Constants of a core result, in deprotonation order, with their standard errors."""
    n = chemistry.n_protons
    core = [None] * n
    for row in result.get("constants") or []:
        name = str(row.get("parameter") or "")
        if name.startswith("pKa") and name[3:].isdigit():
            idx = int(name[3:]) - 1
            if 0 <= idx < n:
                core[idx] = float(row["value"])
    se_core: list[float | None] = [None] * n
    ci_core: list[list[float] | None] = [None] * n
    export = result.get("export_data") or {}
    table = export.get("error_pka_table")
    rows = _table_rows(table)
    fixed_names = {str(c.get("name")) for c in (result.get("errors_context") or {}).get("fixed_constants") or []}
    for row in rows:
        name = str(row.get("Parameter") or "")
        if name.startswith("pKa") and name[3:].isdigit():
            idx = int(name[3:]) - 1
            se = _num(row.get("SE"))
            if 0 <= idx < n and name not in fixed_names and se is not None and se < 50:
                se_core[idx] = se   # an SE of tens of pKa units is not an estimate
                lo, hi = _num(row.get("CI 2.5")), _num(row.get("CI 97.5"))
                if lo is not None and hi is not None:
                    ci_core[idx] = [lo, hi]
    stats = result.get("statistics") or {}
    ctx = result.get("errors_context") or {}
    others = {}
    for name, value in zip(ctx.get("parameter_names") or [], ctx.get("theta_hat") or []):
        if not str(name).startswith("pKa"):
            others[str(name)] = float(value)
    return ConstantsRecord(
        origin="fitted",
        pka_steps=core_to_steps([float("nan") if v is None else v for v in core]),
        se_steps=list(reversed(se_core)),
        ci95_steps=list(reversed(ci_core)),
        fitted_from=measurement,
        when=datetime.now().strftime("%Y-%m-%d %H:%M"),
        rms=_num(stats.get("RMS")), rms_unit=str(stats.get("RMS_unit") or ""),
        n_points=int(stats["N"]) if stats.get("N") is not None else None,
        dof=int(stats["dof"]) if stats.get("dof") is not None else None,
        stability=str(stats.get("stability_status") or ""),
        other_parameters=others,
    )


def from_legacy_config(cfg: dict[str, Any]) -> AcidBaseProject | None:
    """A potentiometry configuration of the classic acid-base tab, as a project.

    Returns None for configurations the workspace does not handle yet (spectroscopy or NMR vs
    pH, several components): the classic editor opens those.
    """
    kind = str(cfg.get("data_type") or "potentiometry")
    model = cfg.get("acid_base_model")
    if kind != "potentiometry":
        return None
    if isinstance(model, dict):
        analytes = [c for c in model.get("components") or [] if not c.get("is_proton") and not c.get("implicit")]
        if len(analytes) > 1:
            return None
    raw = cfg.get("pka_initial") or cfg.get("initial_pka") or "5.0"
    if isinstance(raw, str):
        core = [float(v) for v in raw.replace(";", ",").split(",") if v.strip()]
    else:
        core = [float(v) for v in raw]
    steps = core_to_steps(core)
    n = len(steps)
    fit_core = list(cfg.get("pka_fit_mask") or [True] * n)[:n]
    bounds_core = []
    for b in list(cfg.get("pka_bounds") or [])[:n]:
        if isinstance(b, dict):
            bounds_core.append([float(b.get("min", -5.0)), float(b.get("max", 25.0))])
        else:
            bounds_core.append([float(b[0]), float(b[1])])
    chem = Chemistry(name=str(cfg.get("component_name") or "L"), base_charge=_config_base_charge(cfg),
                     pka_steps=steps, fit_steps=list(reversed(fit_core)) or [True] * n,
                     bounds_steps=list(reversed(bounds_core)) or [[-5.0, 25.0]] * n, template="custom")
    chem.normalise()
    t = Titration(
        name=Path(str(cfg.get("file_path") or "Titration")).stem or "Titration 1",
        source_path=str(cfg.get("file_path") or ""), source_sheet=str(cfg.get("sheet_name") or ""),
        volume_column=str(cfg.get("volume_column") or ""), response_column=str(cfg.get("signal_column") or ""),
        volume_unit="mL", response_kind=str(cfg.get("signal_type") or "pH"),
        initial_volume_mL=float(cfg.get("initial_volume", 10.0) or 10.0),
        analyte_concentration_M=float(cfg.get("analyte_concentration", 1e-3) or 1e-3),
        titrant_type=str(cfg.get("titrant_type") or "base"),
        titrant_concentration_M=float(cfg.get("titrant_concentration", 1e-3) or 1e-3),
        volume_offset_mL=float(cfg.get("volume_offset", 0.0) or 0.0),
        calibration=Calibration(mode="fit" if cfg.get("fit_electrode") else "fixed",
                                e0_mV=_num(cfg.get("electrode_e0")), slope_mV=_num(cfg.get("electrode_slope"))),
        fit_analyte_concentration=bool(cfg.get("fit_analyte_concentration")),
        fit_titrant_concentration=bool(cfg.get("fit_titrant_concentration")),
        fit_volume_offset=bool(cfg.get("fit_volume_offset")),
        fit_pkw=bool(cfg.get("fit_pkw")),
    )
    if cfg.get("titrant_volume") is not None and cfg.get("observed_signal") is not None:
        t.volumes = [float(v) for v in cfg["titrant_volume"]]
        t.response = [float(v) for v in cfg["observed_signal"]]
        t.included = [bool(v) for v in (cfg.get("included_mask") or [True] * len(t.volumes))]
    pkw = cfg.get("pkw")
    medium = Medium(pkw=float(pkw) if pkw not in (None, "") else 14.0,
                    temperature_c=float(cfg.get("temperature", 298.15) or 298.15) - 273.15)
    return AcidBaseProject(name=t.name, mode="titration", chemistry=chem, medium=medium, titrations=[t])


# ---- helpers ---------------------------------------------------------------------------
def _known(cls, data: dict[str, Any]) -> dict[str, Any]:
    names = set(cls.__dataclass_fields__)
    return {k: v for k, v in dict(data).items() if k in names and k != "calibration"}


def _measurement(data: dict[str, Any]) -> KnownPHMeasurement:
    m = KnownPHMeasurement(**_known(KnownPHMeasurement, data))
    m.pH = [_nan(v) for v in m.pH]                       # JSON null (missing) -> NaN
    m.signal = [[_nan(v) for v in row] for row in m.signal]
    m.normalise()
    return m


def _nan(value) -> float:
    """A float, with JSON null (a missing value) as NaN."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _num(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _finite(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


def _table_rows(table) -> list[dict[str, Any]]:
    if table is None:
        return []
    if hasattr(table, "to_dict"):
        try:
            return list(table.to_dict(orient="records"))
        except TypeError:
            pass
    if isinstance(table, dict):
        keys = list(table)
        n = len(table[keys[0]]) if keys else 0
        return [{k: table[k][i] for k in keys} for i in range(n)]
    if isinstance(table, list):
        return [r for r in table if isinstance(r, dict)]
    return []


__all__ = [
    "SCHEMA", "VERSION", "PH_OBSERVED", "PH_KNOWN_INPUT", "RESPONSE_KINDS", "VOLUME_UNITS",
    "Chemistry", "Medium", "Calibration", "Titration", "KnownPHMeasurement", "Simulation",
    "ConstantsRecord", "AcidBaseProject", "fitted_record", "from_legacy_config",
]


def _config_base_charge(cfg: dict[str, Any]) -> int:
    """The analyte charge of a configuration: as written (an explicit 0 stays 0); -1 only when
    the key is absent or blank; a fraction or text is an error."""
    value = parse_model_integer(cfg.get("base_charge"), field="base charge", row=cfg.get("component_name") or "L",
                                allow_empty=True)
    return -1 if value is None else int(value)
