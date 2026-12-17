# SPDX-License-Identifier: GPL-3.0-or-later
"""Reproducible HM Fit project embedded in a results workbook (sheet ``HMFit_Project``).

One JSON document is the single source of truth for repeating a calculation:

* ``config``     - the configuration of the run, with every path to an input file replaced
                   by a token ``hmfit-embedded:<name>``;
* ``inputs``     - the input files themselves: every sheet of an Excel workbook cell by cell,
                   or the exact text of a CSV/TXT file. Floats are stored with ``repr`` (JSON
                   numbers), so they round-trip exactly to float64; NaN/inf are tagged;
* ``stored_results`` - the run record (parameters, statistics, diagnostics, uncertainty);
* ``integrity``  - SHA-256 of the canonical JSON of config, inputs, model and results.

The document is written as text in numbered cells (``HMF1:`` prefix, at most
``CHUNK_CHARS`` characters per cell, below Excel's 32767 limit), optionally zlib-compressed
and base64-encoded when large. Nothing in it is executable: no pickle, no formulas, no
macros, no external links. The hashes detect accidental modification; they are not a
cryptographic proof of authorship.
"""
from __future__ import annotations

import base64
import copy
import datetime as _dt
import hashlib
import json
import math
import os
import zlib
from pathlib import Path
from typing import Any

FORMAT = "hmfit.project"
SCHEMA_VERSION = 1
SUPPORTED_SCHEMA_VERSIONS = (1,)
SHEET = "HMFit_Project"
CHUNK_PREFIX = "HMF1:"
CHUNK_CHARS = 30000
COMPRESS_ABOVE = 2_000_000          # characters of JSON
MAX_PAYLOAD_CHARS = 400_000_000     # refuse absurd sizes before decoding
EMBED_TOKEN = "hmfit-embedded:"
SEED_MECHANISM = "numpy.random.default_rng(seed) / SeedSequence; recorded seeds per analysis (v1)"

# Configuration keys that name input files, per module.
PATH_KEYS = ("file_path", "source_path", "path", "absolute_path", "data_path")

EXCEL_MAX_ROWS = 1_048_576
EXCEL_MAX_COLS = 16_384


class ProjectError(ValueError):
    """The workbook is not a usable HM Fit project (the message says exactly why)."""


# --------------------------------------------------------------------------- hashing
def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_value(value: Any) -> str:
    return sha256_text(canonical_json(value))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- cell encoding
def encode_cell(value: Any) -> Any:
    """JSON form of one cell value (exact for float64; NaN/inf and dates tagged)."""
    if value is None or isinstance(value, (bool, str)):
        return value
    try:
        import numpy as np

        if isinstance(value, np.generic):
            value = value.item()
    except Exception:
        pass
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return {"$f": "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")}
    if isinstance(value, (_dt.datetime, _dt.date, _dt.time)):
        return {"$dt": value.isoformat()}
    if isinstance(value, _dt.timedelta):
        return {"$td": value.total_seconds()}
    return str(value)


def decode_cell(value: Any) -> Any:
    if isinstance(value, dict):
        if "$f" in value:
            return {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")}[str(value["$f"])]
        if "$dt" in value:
            text = str(value["$dt"])
            for parse in (_dt.datetime.fromisoformat, _dt.date.fromisoformat, _dt.time.fromisoformat):
                try:
                    return parse(text)
                except ValueError:
                    continue
            return text
        if "$td" in value:
            return _dt.timedelta(seconds=float(value["$td"]))
        raise ProjectError(f"unknown tagged cell {sorted(value)}")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise ProjectError(f"unexpected cell type {type(value).__name__}")


# --------------------------------------------------------------------------- inputs
def _sheet_cells(ws) -> list[list[Any]]:
    rows = []
    for row in ws.iter_rows(values_only=True):
        rows.append([encode_cell(v) for v in row])
    while rows and all(v is None for v in rows[-1]):
        rows.pop()
    width = max((len(r) for r in rows), default=0)
    while width and all((len(r) < width or r[width - 1] is None) for r in rows):
        width -= 1
    return [list(r[:width]) + [None] * max(0, width - len(r)) for r in rows]


def embed_file(path: str | Path, *, sheets: list[str] | None = None) -> dict[str, Any]:
    """Embedded copy of one input file (all sheets of a workbook, or the text of a CSV)."""
    p = Path(path)
    if not p.is_file():
        raise ProjectError(f"input file not found: {p.name}")
    entry: dict[str, Any] = {"name": p.name, "sha256_source": sha256_file(p), "size_bytes": p.stat().st_size}
    suffix = p.suffix.lower()
    if suffix in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook

        wb = load_workbook(p, read_only=True, data_only=True)
        try:
            names = [s for s in wb.sheetnames if sheets is None or s in sheets]
            entry["kind"] = "xlsx"
            entry["sheet_order"] = list(wb.sheetnames)
            entry["sheets"] = [{"name": s, "cells": _sheet_cells(wb[s])} for s in names]
        finally:
            wb.close()
    elif suffix == ".xls":
        import pandas as pd

        book = pd.read_excel(p, sheet_name=None, header=None)
        entry["kind"] = "xlsx"                     # re-materialized as .xlsx
        entry["original_kind"] = "xls"
        entry["sheet_order"] = list(book)
        entry["sheets"] = [{"name": str(n), "cells": [[encode_cell(v if v == v else None) for v in row]
                                                      for row in df.itertuples(index=False)]}
                           for n, df in book.items() if sheets is None or n in sheets]
    else:
        raw = p.read_bytes()
        try:
            entry.update(kind="text", encoding="utf-8", text=raw.decode("utf-8"))
        except UnicodeDecodeError:
            entry.update(kind="binary", data_base64=base64.b64encode(raw).decode("ascii"))
    entry["sha256_embedded"] = sha256_value({k: entry[k] for k in ("kind", "sheets", "text", "data_base64")
                                             if k in entry})
    return entry


def _path_value(config: dict[str, Any], key: str) -> str:
    v = config.get(key)
    return str(v) if isinstance(v, str) else ""


def strip_local_paths(config: Any) -> Any:
    """A copy whose file paths keep only the file name (for configurations whose data are
    already inline: the folders of the author's computer are not written to the report)."""
    if isinstance(config, dict):
        out = {}
        for key, value in config.items():
            if key in PATH_KEYS and isinstance(value, str) and value and not value.startswith(EMBED_TOKEN):
                out[key] = os.path.basename(value.replace("\\", "/"))
            else:
                out[key] = strip_local_paths(value)
        return out
    if isinstance(config, list):
        return [strip_local_paths(v) for v in config]
    return copy.deepcopy(config)


def embed_inputs(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """(config with embedded tokens, inputs) for every input file named by the configuration.

    Paths are looked for at the top level and inside lists of dicts (datasets, titrations)
    and nested ``source`` dicts. A path that does not exist is reported, not guessed.
    """
    config = copy.deepcopy(config)
    files: list[dict[str, Any]] = []
    by_path: dict[str, str] = {}
    missing: list[str] = []

    def token_for(path: str) -> str | None:
        real = str(Path(path).resolve()) if path else ""
        if not real:
            return None
        if real in by_path:
            return by_path[real]
        if not Path(real).is_file():
            missing.append(os.path.basename(path))
            return None
        entry = embed_file(real)
        name = entry["name"]
        used = {f["name"] for f in files}
        stem, suffix = os.path.splitext(name)
        i = 2
        while name in used:
            name = f"{stem}_{i}{suffix}"
            i += 1
        entry["name"] = name
        files.append(entry)
        by_path[real] = EMBED_TOKEN + name
        return by_path[real]

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key in list(node):
                value = node[key]
                if key in PATH_KEYS and isinstance(value, str) and value and not value.startswith(EMBED_TOKEN):
                    tok = token_for(value)
                    if tok:
                        node[key] = tok
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(config)
    return config, {"files": files, "missing": missing}


def materialize_inputs(config: dict[str, Any], inputs: dict[str, Any], directory: str | Path) -> dict[str, Any]:
    """Write the embedded input files into ``directory`` and return the configuration with
    real paths. The written files reproduce the embedded cells/text exactly."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for entry in inputs.get("files") or []:
        name = os.path.basename(str(entry.get("name") or "input"))
        kind = entry.get("kind")
        if kind == "xlsx":
            target = directory / (os.path.splitext(name)[0] + ".xlsx")
            from openpyxl import Workbook

            wb = Workbook()
            wb.remove(wb.active)
            for sheet in entry.get("sheets") or []:
                ws = wb.create_sheet(str(sheet["name"])[:31])
                for row in sheet.get("cells") or []:
                    values = []
                    for v in row:
                        v = decode_cell(v)
                        if isinstance(v, str) and v.startswith("="):
                            v = "'" + v              # never written as a formula
                        values.append(v)
                    ws.append(values)
            wb.save(target)
        elif kind == "text":
            target = directory / name
            target.write_text(str(entry.get("text") or ""), encoding=str(entry.get("encoding") or "utf-8"))
        elif kind == "binary":
            target = directory / name
            target.write_bytes(base64.b64decode(str(entry.get("data_base64") or "")))
        else:
            raise ProjectError(f"unknown embedded input kind {kind!r} for {name}")
        paths[EMBED_TOKEN + str(entry.get("name"))] = str(target)

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        if isinstance(node, str) and node.startswith(EMBED_TOKEN):
            if node not in paths:
                raise ProjectError(f"the configuration refers to an input that is not embedded: {node}")
            return paths[node]
        return node

    return walk(copy.deepcopy(config))


# --------------------------------------------------------------------------- payload
MODEL_KEYS = ("modelo", "non_abs_species", "column_names", "signal_names", "signal_data", "stoichiometry_map",
              "equation_text", "model_settings", "mechanism_text", "hypotheses", "chemistry", "receptor_label",
              "guest_label", "base_charge", "pka_initial", "acid_base_model")


def model_subset(config: dict[str, Any]) -> dict[str, Any]:
    return {k: config[k] for k in MODEL_KEYS if k in config}


def build_payload(record, project_config: dict[str, Any], inputs: dict[str, Any] | None) -> dict[str, Any]:
    """The project document of a run (``record`` is a RunRecord)."""
    from .run_record import json_safe

    config = json_safe(project_config) or {}
    inputs = json_safe(inputs) if inputs is not None else {"files": [], "missing": []}
    stored = record.to_dict()
    payload = {
        "format": FORMAT, "schema_version": SCHEMA_VERSION, "hmfit_version": record.versions.get("hmfit", "unknown"),
        "run_id": record.run_id, "module": record.module, "calculation_type": record.calculation_type,
        "technique": record.technique, "created_at": record.created_at,
        "exported_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "config": config, "inputs": inputs, "stored_results": stored,
        "software": dict(record.versions), "seed_mechanism": SEED_MECHANISM,
        "reproducible": not (inputs or {}).get("missing"),
    }
    payload["integrity"] = {
        "algorithm": "sha256 of canonical JSON (sorted keys, no whitespace)",
        "config": sha256_value(config), "model": sha256_value(model_subset(config)),
        "inputs": sha256_value(inputs), "stored_results": sha256_value(stored),
        "files": {f["name"]: {"sha256_source": f.get("sha256_source"), "sha256_embedded": f.get("sha256_embedded")}
                  for f in inputs.get("files") or []},
        "note": "Detects accidental modification; not a cryptographic proof of authenticity.",
    }
    return payload


def encode_payload(payload: dict[str, Any]) -> tuple[str, list[str], str]:
    """(encoding, chunks, sha256 of the decoded JSON text)."""
    text = canonical_json(payload)
    digest = sha256_text(text)
    if len(text) > COMPRESS_ABOVE:
        body = base64.b64encode(zlib.compress(text.encode("utf-8"), 9)).decode("ascii")
        encoding = "zlib+base64"
    else:
        body, encoding = text, "json"
    size = CHUNK_CHARS - len(CHUNK_PREFIX)
    chunks = [CHUNK_PREFIX + body[i:i + size] for i in range(0, len(body), size)] or [CHUNK_PREFIX]
    return encoding, chunks, digest


def write_project_sheet(workbook, payload: dict[str, Any]) -> None:
    """Add the ``HMFit_Project`` sheet to an openpyxl workbook."""
    from openpyxl.styles import Font

    encoding, chunks, digest = encode_payload(payload)
    ws = workbook.create_sheet(SHEET)
    header = [
        ("format", FORMAT), ("hmfit_project_schema_version", SCHEMA_VERSION),
        ("hmfit_version", payload.get("hmfit_version")), ("run_id", payload.get("run_id")),
        ("module", payload.get("module")), ("encoding", encoding), ("chunks", len(chunks)),
        ("payload_sha256", digest),
        ("note", "Internal data used to reproduce the calculation in HM Fit (Open HM Fit results...). "
                 "Do not edit: a modified block is detected and the project is refused."),
    ]
    for key, value in header:
        ws.append([key, value])
    ws.append(["chunk", "data"])
    for i, chunk in enumerate(chunks, start=1):
        ws.append([i, chunk])
    for row in ws.iter_rows(min_row=1, max_row=len(header) + 1, max_col=1):
        row[0].font = Font(bold=True)
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 100
    ws.sheet_state = "visible"


def read_project_sheet(path: str | Path) -> dict[str, Any]:
    """Decode and validate the project of a results workbook. Raises ProjectError."""
    from openpyxl import load_workbook

    try:
        wb = load_workbook(path, read_only=True, data_only=False)
    except Exception as exc:
        raise ProjectError(f"the file is not a readable XLSX workbook: {exc}") from exc
    try:
        if SHEET not in wb.sheetnames:
            raise ProjectError(f"no {SHEET} sheet: this is not a reproducible HM Fit project")
        ws = wb[SHEET]
        meta: dict[str, Any] = {}
        chunks: dict[int, str] = {}
        in_chunks = False
        for row in ws.iter_rows(values_only=True):
            if not row or row[0] is None:
                continue
            key = row[0]
            value = row[1] if len(row) > 1 else None
            if key == "chunk":
                in_chunks = True
                continue
            if not in_chunks:
                meta[str(key)] = value
                continue
            if not isinstance(value, str) or not value.startswith(CHUNK_PREFIX):
                raise ProjectError(f"{SHEET}: block {key} is not an HM Fit data block (modified or a formula)")
            try:
                chunks[int(key)] = value[len(CHUNK_PREFIX):]
            except (TypeError, ValueError) as exc:
                raise ProjectError(f"{SHEET}: invalid block number {key!r}") from exc
    finally:
        wb.close()
    if meta.get("format") != FORMAT:
        raise ProjectError(f"{SHEET}: unknown format {meta.get('format')!r}")
    try:
        version = int(meta.get("hmfit_project_schema_version"))
    except (TypeError, ValueError) as exc:
        raise ProjectError(f"{SHEET}: missing schema version") from exc
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ProjectError(f"project schema version {version} is not supported by this HM Fit "
                           f"(supported: {', '.join(map(str, SUPPORTED_SCHEMA_VERSIONS))}); update HM Fit")
    try:
        n = int(meta.get("chunks"))
    except (TypeError, ValueError) as exc:
        raise ProjectError(f"{SHEET}: missing block count") from exc
    if sorted(chunks) != list(range(1, n + 1)):
        raise ProjectError(f"{SHEET}: expected blocks 1..{n}, found {len(chunks)} (incomplete or modified)")
    body = "".join(chunks[i] for i in range(1, n + 1))
    if len(body) > MAX_PAYLOAD_CHARS:
        raise ProjectError(f"{SHEET}: payload too large ({len(body)} characters)")
    encoding = str(meta.get("encoding") or "json")
    try:
        if encoding == "json":
            text = body
        elif encoding == "zlib+base64":
            text = zlib.decompress(base64.b64decode(body.encode("ascii"))).decode("utf-8")
        else:
            raise ProjectError(f"{SHEET}: unknown encoding {encoding!r}")
    except ProjectError:
        raise
    except Exception as exc:
        raise ProjectError(f"{SHEET}: the data block cannot be decoded ({exc}); it was modified or truncated") from exc
    if sha256_text(text) != str(meta.get("payload_sha256") or ""):
        raise ProjectError(f"{SHEET}: integrity check failed (SHA-256 differs): an internal block was modified")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProjectError(f"{SHEET}: invalid JSON ({exc})") from exc
    validate_payload(payload)
    return payload


def validate_payload(payload: Any) -> None:
    if not isinstance(payload, dict):
        raise ProjectError("project payload is not an object")
    if payload.get("format") != FORMAT or payload.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        raise ProjectError("project payload: unknown format or version")
    from .run_record import MODULES

    if payload.get("module") not in MODULES:
        raise ProjectError(f"project payload: unknown module {payload.get('module')!r}")
    for key, kind in (("config", dict), ("inputs", dict), ("stored_results", dict), ("integrity", dict)):
        if not isinstance(payload.get(key), kind):
            raise ProjectError(f"project payload: missing or invalid {key!r}")
    integ = payload["integrity"]
    for key, value in (("config", payload["config"]), ("inputs", payload["inputs"]),
                       ("stored_results", payload["stored_results"])):
        if integ.get(key) and integ[key] != sha256_value(value):
            raise ProjectError(f"project payload: {key} does not match its SHA-256")
    for f in payload["inputs"].get("files") or []:
        if not isinstance(f, dict) or "name" not in f or f.get("kind") not in ("xlsx", "text", "binary"):
            raise ProjectError("project payload: invalid embedded input entry")
        sub = {k: f[k] for k in ("kind", "sheets", "text", "data_base64") if k in f}
        if f.get("sha256_embedded") and f["sha256_embedded"] != sha256_value(sub):
            raise ProjectError(f"embedded input {f['name']} does not match its SHA-256")
        for sheet in f.get("sheets") or []:
            cells = sheet.get("cells")
            if not isinstance(cells, list) or any(not isinstance(r, list) for r in cells):
                raise ProjectError(f"embedded sheet {sheet.get('name')!r}: invalid cell table")
            widths = {len(r) for r in cells}
            if len(widths) > 1:
                raise ProjectError(f"embedded sheet {sheet.get('name')!r}: rows of different widths")
    if payload["inputs"].get("missing"):
        # A project can be opened to inspect stored results even if an input was missing at export.
        pass


# --------------------------------------------------------------------------- classification
LEGACY_SHEETS = {
    "spectroscopy": {"Y_observed", "Molar_Absortivities", "K_calculated", "Tot_con_comp"},
    "nmr": {"Chemical_Shifts", "Calculated_Chemical_Shifts", "K_calculated"},
    "acid_base": {"pKa", "Experimental_vs_Calc", "Species_vs_pH", "Fit_summary"},
    "kinetics": {"RawData", "FitData", "Concentrations_Ct", "Absorbance_Profiles"},
}


def classify_workbook(path: str | Path) -> dict[str, Any]:
    """'project' (reproducible), 'legacy_report' (old HM Fit results) or 'data' (experimental)."""
    from openpyxl import load_workbook

    try:
        wb = load_workbook(path, read_only=True)
        names = list(wb.sheetnames)
        wb.close()
    except Exception as exc:
        return {"kind": "unreadable", "error": str(exc), "sheets": []}
    if SHEET in names:
        return {"kind": "project", "sheets": names}
    hits = {m: sorted(LEGACY_SHEETS[m] & set(names)) for m in LEGACY_SHEETS}
    best = max(hits, key=lambda m: len(hits[m]))
    if len(hits[best]) >= 2 or ({"Constants", "Report"} <= set(names)):
        return {"kind": "legacy_report", "module": best if hits[best] else None, "sheets": names,
                "missing": ["the HMFit_Project sheet (configuration, model, initial values, bounds and the "
                            "embedded experimental data)"]}
    return {"kind": "data", "sheets": names}


def compare_visible_inputs(path: str | Path, payload: dict[str, Any]) -> list[str]:
    """Differences between the visible Experimental_Data sheets and the embedded inputs."""
    from openpyxl import load_workbook

    mapping = (payload.get("stored_results") or {}).get("extra", {}).get("visible_input_sheets") or {}
    if not mapping:
        return []
    embedded = {(f["name"], s["name"]): s["cells"] for f in payload["inputs"].get("files") or []
                for s in f.get("sheets") or []}
    issues: list[str] = []
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        for visible, ref in mapping.items():
            key = (ref.get("file"), ref.get("sheet"))
            if visible not in wb.sheetnames or key not in embedded:
                continue
            first = int(ref.get("first_row") or 1)
            rows = list(wb[visible].iter_rows(min_row=first, values_only=True))
            cells = embedded[key]
            for i, row in enumerate(cells):
                got = rows[i] if i < len(rows) else ()
                for j, want in enumerate(row):
                    have = got[j] if j < len(got) else None
                    w = decode_cell(want)
                    if isinstance(w, float) and isinstance(have, (int, float)) and not isinstance(have, bool):
                        same = (math.isnan(w) and math.isnan(float(have))) or float(have) == w or \
                               abs(float(have) - w) <= 1e-15 * max(1.0, abs(w))
                    elif isinstance(w, float) and math.isnan(w):
                        same = have is None
                    else:
                        same = have == w
                    if not same:
                        issues.append(f"{visible}: cell row {i + first}, column {j + 1} differs from the embedded "
                                      "data")
                        break
                if len(issues) >= 5:
                    break
    finally:
        wb.close()
    return issues


__all__ = [
    "FORMAT", "SCHEMA_VERSION", "SHEET", "ProjectError", "embed_file", "embed_inputs", "materialize_inputs",
    "build_payload", "encode_payload", "write_project_sheet", "read_project_sheet", "validate_payload",
    "classify_workbook", "compare_visible_inputs", "sha256_value", "sha256_file", "encode_cell", "decode_cell",
]
