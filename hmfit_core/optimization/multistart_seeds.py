"""Multi-start seeds: explicit, validated, recorded (NMR and Spectroscopy).

Every random start of a multi-start fit draws its starting point from
``numpy.random.default_rng(seed)``. For a run to be reproducible, the seeds actually used must
be known:

* explicit seeds are used exactly: a seed that is not a non-negative integer, or a list whose
  length is not the number of runs, is an error (never ignored or replaced); repeated seeds
  are allowed (they give identical starts) and reported;
* without explicit seeds, one seed per run is generated here from operating-system entropy and
  recorded, so the run can be repeated with exactly the same starts;
* seeds belong to the run index (run 0 is always the user's own starting point), assigned
  before any worker starts; the best run is the lowest objective, ties going to the lowest run
  index, whatever the order in which parallel workers finish.
"""
from __future__ import annotations

import math
import numbers
from typing import Any, Sequence

import numpy as np

SEED_MAX = 2**63 - 1
#: more runs than this is taken as a typing error (e.g. a seed typed where the run count goes)
MAX_RUNS = 10_000


class MultiStartSeedError(ValueError):
    """Seeds or run count that cannot be used as given."""


def parse_seed(value: Any, *, position: int | None = None) -> int:
    where = "" if position is None else f" #{position + 1}"
    if isinstance(value, bool):
        raise MultiStartSeedError(f"Seed{where} {value!r} is not an integer.")
    if isinstance(value, numbers.Integral):
        out = int(value)
    elif isinstance(value, numbers.Real) and math.isfinite(float(value)) and float(value).is_integer():
        out = int(value)
    elif isinstance(value, str) and value.strip().lstrip("+-").isdigit():
        out = int(value.strip())
    else:
        raise MultiStartSeedError(f"Seed{where} {value!r} is not an integer.")
    if out < 0 or out > SEED_MAX:
        raise MultiStartSeedError(f"Seed{where} {out} is outside 0 … {SEED_MAX}.")
    return out


def parse_runs(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        raise MultiStartSeedError(f"Number of multi-start runs {value!r} is not a positive integer.")
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise MultiStartSeedError(f"Number of multi-start runs {value!r} is not a positive integer.") from None
    if not math.isfinite(f) or not f.is_integer() or f < 1:
        raise MultiStartSeedError(f"Number of multi-start runs {value!r} is not a positive integer.")
    if f > MAX_RUNS:
        raise MultiStartSeedError(f"{int(f)} multi-start runs is more than {MAX_RUNS}; to give one seed, "
                                  "write 'seed 7'.")
    return int(f)


def duplicate_seeds(seeds: Sequence[int]) -> list[int]:
    seen: set[int] = set()
    dup: list[int] = []
    for s in seeds:
        if s in seen and s not in dup:
            dup.append(s)
        seen.add(s)
    return dup


def generate_seeds(n: int) -> list[int]:
    """``n`` independent seeds from operating-system entropy (recorded by the caller)."""
    if n <= 0:
        return []
    return [int(v) for v in np.random.SeedSequence().generate_state(int(n), dtype=np.uint32)]


def resolve_multistart_seeds(runs: Any, seeds: Any = None) -> dict[str, Any]:
    """The seeds a multi-start fit uses, one per run, and how they were obtained.

    Returns ``{"runs", "seeds", "seed_source", "seeds_requested", "duplicates"}`` where
    ``seed_source`` is ``"explicit"`` (given, used exactly) or ``"generated"`` (drawn here,
    recorded so that the fit can be repeated). Raises :class:`MultiStartSeedError` for a
    seed that is not an integer in range, or a count that differs from ``runs``.
    """
    n = parse_runs(runs)
    if seeds is None:
        used = generate_seeds(n)
        return {"runs": n, "seeds": used, "seed_source": "generated", "seeds_requested": None,
                "duplicates": []}
    if isinstance(seeds, (str, bytes)) or not isinstance(seeds, (Sequence, np.ndarray)):
        raise MultiStartSeedError(f"Multi-start seeds must be a list of integers, got {seeds!r}.")
    parsed = [parse_seed(v, position=i) for i, v in enumerate(list(seeds))]
    if len(parsed) != n:
        raise MultiStartSeedError(
            f"{len(parsed)} multi-start seeds were given for {n} runs; give one seed per run "
            "(or no seeds, and they are generated and recorded).")
    return {"runs": n, "seeds": parsed, "seed_source": "explicit", "seeds_requested": list(parsed),
            "duplicates": duplicate_seeds(parsed)}


def parse_multistart_text(text: str) -> tuple[int, list[int] | None]:
    """The Multi-start field: ``N`` (N runs, seeds generated and recorded), ``a-b`` (the
    seeds a … b, one run each), ``s1, s2, …`` (those seeds) or ``seed s`` (one run with seed s;
    a bare number is always a run count). Anything else is an error."""
    raw = str(text or "").strip()
    if not raw:
        raise MultiStartSeedError("Enter the number of runs (e.g. 10), a seed range (1-10) or seeds (3, 7, 11).")
    low = raw.lower()
    for prefix in ("seeds", "seed"):
        if low.startswith(prefix):
            rest = raw[len(prefix):].strip().lstrip(":").strip()
            if not rest:
                raise MultiStartSeedError(f"Multi-start {raw!r}: write the seed after 'seed'.")
            if "," in rest or ";" in rest or "-" in rest:
                return parse_multistart_text(rest)
            return 1, [parse_seed(rest)]
    if "," in raw or ";" in raw:
        parts = [p for p in raw.replace(";", ",").split(",")]
        if any(not p.strip() for p in parts):
            raise MultiStartSeedError(f"Multi-start seeds {raw!r}: an entry is empty.")
        seeds = [parse_seed(p.strip(), position=i) for i, p in enumerate(parts)]
        return len(seeds), seeds
    if "-" in raw:
        a_str, b_str = raw.split("-", 1)
        a, b = parse_seed(a_str.strip()), parse_seed(b_str.strip())
        if a > b:
            raise MultiStartSeedError(f"Seed range {raw!r}: the first seed is larger than the last.")
        return b - a + 1, list(range(a, b + 1))
    return parse_runs(raw), None


def format_multistart_text(runs: int, seeds: Sequence[int] | None) -> str:
    if not seeds:
        return str(int(runs))
    seq = [int(s) for s in seeds]
    if len(seq) == 1:
        return f"seed {seq[0]}"
    if len(seq) >= 2 and all(seq[i] + 1 == seq[i + 1] for i in range(len(seq) - 1)):
        return f"{seq[0]}-{seq[-1]}"
    return ", ".join(str(s) for s in seq)


def multistart_record(info: dict[str, Any], *, strategy: str = "local", parallel: bool = False) -> dict[str, Any]:
    """What a report and a replay need: runs, seeds used (and requested), their origin and
    the rule that picks the result."""
    local = str(strategy or "local") == "local"
    return {
        "runs": int(info["runs"]),
        "seeds_used": [int(s) for s in info["seeds"]],
        "seeds_requested": None if info.get("seeds_requested") is None else [int(s) for s in info["seeds_requested"]],
        "seed_source": str(info["seed_source"]),
        "duplicate_seeds": [int(s) for s in info.get("duplicates") or []],
        "strategy": str(strategy or "local"),
        "random_starts_used": bool(local and int(info["runs"]) > 1),
        "parallel": bool(parallel),
        "selection": SELECTION_RULE,
        "start_rule": "run 1 = the initial values; run i > 1 = default_rng(seed_i) inside the bounds",
    }


def apply_config_seed_source(result: Any, cfg: dict[str, Any]) -> Any:
    """Seeds generated by the interface (``multi_start_seed_source = "generated"``) reach the
    core as a list; the record keeps saying they were generated, not typed by the user."""
    if isinstance(result, dict) and str(cfg.get("multi_start_seed_source") or "") == "generated":
        ed = result.get("export_data") if isinstance(result.get("export_data"), dict) else {}
        holders = [ed, result, ed.get("irls_diagnostics"), result.get("irls_diagnostics")]
        for holder in holders:
            ms = holder.get("multistart") if isinstance(holder, dict) else None
            if isinstance(ms, dict):
                ms["seed_source"] = "generated"
                ms["seeds_requested"] = None
    return result


#: A later run replaces the current best only when its objective is lower by more than this
#: relative amount: differences at round-off level (another platform, BLAS or summation order)
#: do not change the chosen run, which stays the lowest index among equivalent ones.
SELECTION_RTOL = 1e-9
SELECTION_RULE = (
    "valid runs only (finished, finite objective, finite parameters); lowest objective; a later run "
    f"replaces the best only when lower by more than {SELECTION_RTOL:g} relative, so round-off ties go to "
    "the lowest run index (independent of workers, completion order and platform round-off)")


def valid_run(value: Any, params: Any) -> bool:
    """A run that can be selected: finite objective and every parameter finite."""
    try:
        v = float(value)
        p = np.asarray(params, dtype=float).ravel()
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(v) and p.size > 0 and np.all(np.isfinite(p)))


def improves(value: Any, params: Any, best_value: float) -> bool:
    """True when this run (taken in run order) becomes the best: valid, and lower than the
    current best by more than SELECTION_RTOL relative (the first valid run always is)."""
    if not valid_run(value, params):
        return False
    if not np.isfinite(best_value):
        return True
    return float(value) < float(best_value) - SELECTION_RTOL * abs(float(best_value))


def best_run(results: dict[int, tuple[float, Any]]) -> int | None:
    """Index of the best finished run under the selection rule (runs taken in index order);
    ``results[i] = (objective, parameters)`` or None for a failed run."""
    best_i, best_v = None, float("inf")
    for i in sorted(results):
        v = results[i]
        if v is not None and improves(v[0], v[1], best_v):
            best_i, best_v = int(i), float(v[0])
    return best_i


__all__ = [
    "MultiStartSeedError", "parse_seed", "parse_runs", "duplicate_seeds", "generate_seeds",
    "resolve_multistart_seeds", "multistart_record", "apply_config_seed_source", "parse_multistart_text", "format_multistart_text", "best_run",
    "valid_run", "improves", "SELECTION_RTOL", "SELECTION_RULE",
]
