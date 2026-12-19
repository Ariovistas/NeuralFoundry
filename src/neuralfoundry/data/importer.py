"""CSV import, immutable dataset versions and profiling (capabilities C01 and C02)."""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass

import numpy as np

from ..errors import InputInvalid
from ..util import sha256_bytes, sha256_json, short_id

MAX_ROWS = 100_000
MAX_COLUMNS = 100
MAX_BYTES = 64 * 1024 * 1024  # beta default; the plan's workspace quota is 2 GB
PARSER = {"format": "csv", "delimiter": ",", "encoding": "utf-8", "header": True}
TASKS = {"binary_classification"}
_ID_NAME = re.compile(r"(^|_)(id|uuid|key|code|number|no)$", re.IGNORECASE)


@dataclass
class Table:
    columns: list[str]
    raw: dict[str, list[str]]

    @property
    def n_rows(self) -> int:
        return len(next(iter(self.raw.values()))) if self.raw else 0


def parse_csv(data: bytes) -> Table:
    if len(data) > MAX_BYTES:
        raise InputInvalid(f"file is {len(data)} bytes; the import limit is {MAX_BYTES}")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InputInvalid(f"file is not UTF-8 ({exc.reason} at byte {exc.start})") from exc
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration as exc:
        raise InputInvalid("file is empty") from exc
    header = [h.strip() for h in header]
    if len(header) > MAX_COLUMNS:
        raise InputInvalid(f"{len(header)} columns; the limit is {MAX_COLUMNS}")
    if len(set(header)) != len(header) or any(not h for h in header):
        raise InputInvalid("column names must be unique and non-empty")
    raw: dict[str, list[str]] = {h: [] for h in header}
    for lineno, row in enumerate(reader, start=2):
        if not row:
            continue
        if len(row) != len(header):
            raise InputInvalid(f"line {lineno}: expected {len(header)} fields, found {len(row)}")
        for h, v in zip(header, row):
            raw[h].append(v.strip())
        if len(raw[header[0]]) > MAX_ROWS:
            raise InputInvalid(f"more than {MAX_ROWS} rows; the beta does not truncate silently")
    if not raw[header[0]]:
        raise InputInvalid("file has a header but no rows")
    return Table(header, raw)


def _to_float(v: str) -> float | None:
    if v == "":
        return None
    try:
        f = float(v)
    except ValueError:
        return None
    return f


def infer_column(name: str, values: list[str]) -> dict:
    present = [v for v in values if v != ""]
    floats = [_to_float(v) for v in present]
    numeric = bool(present) and all(f is not None for f in floats)
    if numeric:
        bad = [v for v, f in zip(present, floats) if not math.isfinite(f)]
        if bad:
            raise InputInvalid(f"column {name!r} has non-finite values such as {bad[0]!r}; "
                               "the beta has no transform policy for them")
    return {"name": name, "dtype": "numeric" if numeric else "categorical", "nullable": len(present) < len(values)}


def numeric_array(values: list[str]) -> np.ndarray:
    return np.array([float(v) if v != "" else np.nan for v in values], dtype=np.float64)


def build_schema(table: Table, target: str, task: str) -> dict:
    if task not in TASKS:
        raise InputInvalid(f"task {task!r} is not in the beta (supported: {sorted(TASKS)})")
    if target not in table.raw:
        raise InputInvalid(f"target column {target!r} not found; columns are {table.columns}")
    labels = table.raw[target]
    if any(v == "" for v in labels):
        raise InputInvalid(f"target {target!r} has {sum(v == '' for v in labels)} missing values")
    classes = sorted(set(labels))
    if len(classes) != 2:
        raise InputInvalid(f"binary classification needs exactly 2 target classes, found {len(classes)}: {classes[:5]}")
    fields = []
    for name in table.columns:
        spec = infer_column(name, table.raw[name])
        spec["role"] = "target" if name == target else "feature"
        fields.append(spec)
    return {"task": task, "target": target, "classes": classes, "positive_class": classes[1], "fields": fields}


def profile(table: Table, schema: dict) -> dict:
    n = table.n_rows
    target = schema["target"]
    cols = {}
    suspects = []
    for f in schema["fields"]:
        vals = table.raw[f["name"]]
        missing = sum(v == "" for v in vals)
        uniq = len(set(v for v in vals if v != ""))
        entry = {"dtype": f["dtype"], "missing": missing, "missing_rate": round(missing / n, 4), "unique": uniq}
        if f["dtype"] == "numeric":
            arr = numeric_array(vals)
            arr = arr[~np.isnan(arr)]
            entry.update(min=float(arr.min()), max=float(arr.max()), mean=round(float(arr.mean()), 4),
                         std=round(float(arr.std()), 4), median=float(np.median(arr)))
        else:
            counts: dict[str, int] = {}
            for v in vals:
                if v != "":
                    counts[v] = counts.get(v, 0) + 1
            entry["top"] = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
        if f["name"] != target and n >= 20 and uniq / n >= 0.95 and (
            f["dtype"] == "categorical" or _ID_NAME.search(f["name"])
        ):
            entry["identifier_suspect"] = True
            suspects.append(f["name"])
        cols[f["name"]] = entry
    label_counts = {c: table.raw[target].count(c) for c in schema["classes"]}
    return {"n_rows": n, "n_columns": len(table.columns), "columns": cols,
            "identifier_suspects": suspects, "label_counts": label_counts}


def dataset_manifest(source_sha256: str, schema: dict) -> dict:
    """Version identity: same bytes + parser settings + target/task -> same version id."""
    return {"format_version": 1, "source_sha256": source_sha256, "parser": PARSER,
            "task": schema["task"], "target": schema["target"]}


def version_id_for(manifest: dict) -> tuple[str, str]:
    h = sha256_json(manifest)
    return short_id("dv", h), h


def source_digest(data: bytes) -> str:
    return sha256_bytes(data)
