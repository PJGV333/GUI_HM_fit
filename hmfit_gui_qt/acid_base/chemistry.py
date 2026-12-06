"""Acid-base chemistry as the workspace shows it, computed by the validated core.

One analyte with ``n`` exchangeable protons (the ladder the potentiometric core fits):

    H_nL  ⇌  H_(n-1)L + H⁺  ⇌ ...  ⇌  L + n H⁺

The model distinguishes protonation states (L, HL, H₂L, ...), not sites: every constant
belongs to a protonation step. The workspace names them as chemists do, pKa₁ for the first
deprotonation (H_nL ⇌ H_(n−1)L + H⁺), pKa₂ for the second, and so on, always with the reaction.

The core stores *cumulative protonation* constants, log β_k for L + k H⁺ ⇌ H_kL, and numbers
its stepwise constants from L upward: core ``pKa_k = log β_k − log β_(k−1)`` belongs to
``H_kL ⇌ H_(k−1)L + H⁺`` (see ``hmfit_core.acid_base.pka_to_log_beta``). So the workspace's
pKa₁ is the core's pKa_n; that correspondence is kept as technical detail on every row. Nothing here changes the core's numbers: the
conversions are exact reorderings and partial sums.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from hmfit_core.acid_base import (
    component_species_sorted,
    distribution_fractions_from_pH,
    log_beta_to_pka,
    make_simple_acid_base_system,
    pka_equilibria,
    pka_to_log_beta,
    simulate_species_vs_pH,
)

_SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_SUP = str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")


@dataclass(frozen=True)
class Template:
    key: str
    label: str
    name: str          # symbol of the fully deprotonated form
    base_charge: int   # its charge
    pka_steps: tuple[float, ...]   # example values, in deprotonation order (most acidic first)
    note: str = ""


TEMPLATES: tuple[Template, ...] = (
    Template("monoprotic", "Monoprotic acid HA", "A", -1, (4.8,), "HA ⇌ A⁻ + H⁺"),
    Template("diprotic", "Diprotic acid H₂L", "L", -2, (3.5, 7.5), "H₂L ⇌ HL⁻ ⇌ L²⁻"),
    Template("triprotic", "Triprotic acid H₃L", "L", -3, (2.5, 6.5, 10.0), "H₃L ⇌ H₂L⁻ ⇌ HL²⁻ ⇌ L³⁻"),
    Template("amino_acid", "Amino acid (H₂L⁺)", "L", -1, (2.4, 9.6), "H₂L⁺ ⇌ HL ⇌ L⁻"),
    Template("weak_base", "Weak base B (HB⁺)", "B", 0, (9.2,), "HB⁺ ⇌ B + H⁺"),
)


def template(key: str) -> Template:
    for item in TEMPLATES:
        if item.key == key:
            return item
    raise KeyError(key)


# ---- names -------------------------------------------------------------------------
def species_name(name: str, h_count: int) -> str:
    """Core species name (``L``, ``HL``, ``H2L``), as ``make_simple_acid_base_system`` builds it."""
    if h_count <= 0:
        return name
    return ("H" if h_count == 1 else f"H{h_count}") + name


def charge_text(charge: int) -> str:
    if charge == 0:
        return ""
    mag = "" if abs(charge) == 1 else str(abs(charge))
    return (mag + ("+" if charge > 0 else "-")).translate(_SUP)


def pretty_species(name: str, charge: int) -> str:
    """'H2L', -1 → 'H₂L⁻' (digits after H become subscripts; charge as superscript)."""
    out = []
    for i, ch in enumerate(name):
        out.append(ch.translate(_SUB) if ch.isdigit() and i > 0 and name[i - 1] in "H0123456789" else ch)
    return "".join(out) + charge_text(charge)


# ---- constant ordering -------------------------------------------------------------
def steps_to_core(pka_steps: Sequence[float]) -> list[float]:
    """Deprotonation order (pKa₁ first) → core order (core pKa1 = the step H L ⇌ L + H⁺)."""
    return [float(v) for v in reversed(list(pka_steps))]


def core_to_steps(pka_core: Sequence[float]) -> list[float]:
    return [float(v) for v in reversed(list(pka_core))]


@dataclass(frozen=True)
class ConstantRow:
    step: int              # 1 = first deprotonation
    label: str             # "pKa₁" (this workspace, exports)
    acid: str              # pretty names
    base: str
    reaction: str          # "H₂L ⇌ HL⁻ + H⁺"
    pka: float
    core_name: str         # "pKa2"
    core_index: int        # 0-based index in the core vector
    log_beta_name: str     # "log β₂"
    log_beta: float        # cumulative, of the acid of this step
    cumulative_reaction: str   # "L²⁻ + 2 H⁺ ⇌ H₂L"

    @property
    def relation(self) -> str:
        """How this pKa follows from the cumulative constants: "log β₂ − log β₁" (or "log β₁")."""
        if self.core_index == 0:
            return self.log_beta_name
        return f"{self.log_beta_name} − log β{str(self.core_index).translate(_SUB)}"


def constant_rows(name: str, base_charge: int, pka_steps: Sequence[float]) -> list[ConstantRow]:
    """One row per deprotonation, in the order base titration removes protons."""
    steps = [float(v) for v in pka_steps]
    n = len(steps)
    core = steps_to_core(steps)
    log_beta = pka_to_log_beta(core) if n else []
    rows = []
    base_pretty = pretty_species(name, base_charge)
    for j, value in enumerate(steps, start=1):
        h_acid = n - j + 1
        acid = pretty_species(species_name(name, h_acid), base_charge + h_acid)
        base = pretty_species(species_name(name, h_acid - 1), base_charge + h_acid - 1)
        protons = "H⁺" if h_acid == 1 else f"{h_acid} H⁺"
        rows.append(ConstantRow(
            step=j, label=step_label(j), acid=acid, base=base, reaction=f"{acid} ⇌ {base} + H⁺", pka=value,
            core_name=f"pKa{h_acid}", core_index=h_acid - 1,
            log_beta_name=f"log β{str(h_acid).translate(_SUB)}", log_beta=float(log_beta[h_acid - 1]),
            cumulative_reaction=f"{base_pretty} + {protons} ⇌ {acid}",
        ))
    return rows


def step_label(step: int) -> str:
    """pKa₁, pKa₂, ...: the n-th deprotonation of the fully protonated form."""
    return "pKa" + str(int(step)).translate(_SUB)


def species_labels(name: str, base_charge: int, n: int) -> list[str]:
    """Pretty labels in the core's species order (L, HL, H2L, ...)."""
    return [pretty_species(species_name(name, h), base_charge + h) for h in range(n + 1)]


def order_warning(pka_steps: Sequence[float]) -> str:
    """Successive deprotonations normally get harder: pKa should increase down the list."""
    steps = [float(v) for v in pka_steps]
    bad = [j for j in range(1, len(steps)) if steps[j] < steps[j - 1]]
    if not bad:
        return ""
    j = bad[0]
    return (f"Step {j + 1} (pKa {steps[j]:g}) is below step {j} (pKa {steps[j - 1]:g}): each "
            "deprotonation is usually harder than the previous one. The values are used as "
            "entered; check the order (inverted constants are mostly determined by their sum).")


# ---- the core's system and distributions -------------------------------------------
def make_system(name: str, base_charge: int, pka_steps: Sequence[float], *,
                concentration: float = 1.0e-3, pkw: float = 14.0, temperature_k: float = 298.15):
    return make_simple_acid_base_system(
        name=name, analytical_concentration=float(concentration), pka=steps_to_core(pka_steps),
        base_charge=int(base_charge), temperature=float(temperature_k), kw=10.0 ** (-float(pkw)),
    )


def distribution_vs_pH(name: str, base_charge: int, pka_steps: Sequence[float], *,
                       pH_min: float = 0.0, pH_max: float = 14.0, n_points: int = 701,
                       concentration: float = 1.0e-3):
    """Fractions of every species against pH, from the core (no optimizer)."""
    system = make_system(name, base_charge, pka_steps, concentration=concentration)
    return simulate_species_vs_pH(system, pH_min=pH_min, pH_max=pH_max, n_points=n_points)


@dataclass(frozen=True)
class HalfPoint:
    """Speciation at pH = pKa of one step, as fractions of the total analyte (core values)."""
    label: str                 # "pKa₁"
    reaction: str
    pH: float
    species: list[str]         # deprotonation order: H₂L, HL⁻, L²⁻
    fractions: list[float]     # same order; they sum to 1
    acid: int                  # indices into species of the two forms of this step
    base: int

    @property
    def pair_equal(self) -> bool:
        return abs(self.fractions[self.acid] - self.fractions[self.base]) <= 1e-9


def half_point_check(name: str, base_charge: int, pka_steps: Sequence[float]) -> list[HalfPoint]:
    """At pH = pKa of a step its acid and base forms have equal fractions.

    The common value is 1/2 only when the other species are negligible: with pKa 4.0 and 5.0,
    at pH 4.0 the fractions are 47.62 % H₂L, 47.62 % HL⁻ and 4.76 % L²⁻. All fractions are
    computed by the core's ``distribution_fractions_from_pH`` from the cumulative constants,
    so this also checks the order, the labels and the conversion.
    """
    steps = [float(v) for v in pka_steps]
    if not steps:
        return []
    n = len(steps)
    log_beta = pka_to_log_beta(steps_to_core(steps))
    labels = list(reversed(species_labels(name, base_charge, n)))       # H_nL ... L
    out = []
    for row in constant_rows(name, base_charge, steps):
        core = distribution_fractions_from_pH(np.asarray([row.pka]), log_beta)[0]   # L, HL, ...
        fractions = [float(v) for v in reversed(list(core))]
        out.append(HalfPoint(label=row.label, reaction=row.reaction, pH=row.pka, species=labels,
                             fractions=fractions, acid=row.step - 1, base=row.step))
    return out


def core_equilibria(name: str, base_charge: int, pka_steps: Sequence[float]) -> list[str]:
    """The core's own label for each of its constants (pKa1, pKa2, ...)."""
    return pka_equilibria(make_system(name, base_charge, pka_steps))


def core_species_names(name: str, base_charge: int, n: int) -> list[str]:
    system = make_system(name, base_charge, [7.0] * n) if n else None
    return [sp.name for sp in component_species_sorted(system.components[0])] if system else [name]


def steps_from_log_beta(log_beta: Sequence[float]) -> list[float]:
    return core_to_steps(log_beta_to_pka(list(log_beta)))


def nernst_slope_mV(temperature_k: float) -> float:
    """−(RT ln 10)/F in mV per pH unit (−59.16 mV at 25 °C), the sign the core uses."""
    R, F = 8.314462618, 96485.33212
    return -1000.0 * R * float(temperature_k) * np.log(10.0) / F


__all__ = [
    "TEMPLATES", "Template", "template", "species_name", "pretty_species", "charge_text",
    "steps_to_core", "core_to_steps", "ConstantRow", "constant_rows", "species_labels",
    "order_warning", "make_system", "distribution_vs_pH", "half_point_check", "HalfPoint", "step_label", "core_equilibria",
    "core_species_names", "steps_from_log_beta", "nernst_slope_mV",
]
