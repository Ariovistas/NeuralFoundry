"""Train-only preprocessing with an explicit feature map (capability C04).

The fitted state is plain JSON (transform.json), so it can be applied identically to validation, test and
inference rows, inspected, hashed and shipped in a model bundle without pickling anything.
"""

from __future__ import annotations

import numpy as np

from .data.importer import numeric_array
from .errors import InputInvalid
from .util import sha256_json

MAX_EXPANDED_FEATURES = 2048
MISSING = "__missing__"
UNKNOWN = "__unknown__"


def fit_transform_state(raw: dict[str, list[str]], schema: dict, columns: list[str], train_idx: np.ndarray,
                        *, standardize: bool = True, missing_indicators: bool = True,
                        membership_hash: str = "") -> dict:
    dtypes = {f["name"]: f["dtype"] for f in schema["fields"]}
    steps = []
    feature_map = []
    width = 0
    for col in columns:
        if col not in raw:
            raise InputInvalid(f"feature column {col!r} is missing")
        values = [raw[col][i] for i in train_idx]
        if dtypes[col] == "numeric":
            arr = numeric_array(values)
            present = arr[~np.isnan(arr)]
            if present.size == 0:
                raise InputInvalid(f"numeric column {col!r} has no values in the training rows")
            median = float(np.median(present))
            filled = np.where(np.isnan(arr), median, arr)
            mean = float(filled.mean()) if standardize else 0.0
            std = float(filled.std()) if standardize else 1.0
            std = std if std > 1e-12 else 1.0
            add_ind = missing_indicators and bool(np.isnan(arr).any())
            steps.append({"column": col, "kind": "numeric", "median": median, "mean": mean, "std": std,
                          "missing_indicator": add_ind})
            feature_map.append({"index": width, "name": col, "source": col, "kind": "scaled"})
            width += 1
            if add_ind:
                feature_map.append({"index": width, "name": f"{col}__is_missing", "source": col, "kind": "missing"})
                width += 1
        else:
            levels = sorted({(v if v != "" else MISSING) for v in values})
            if width + len(levels) + 1 > MAX_EXPANDED_FEATURES:
                raise InputInvalid(f"one-hot expansion of {col!r} would exceed {MAX_EXPANDED_FEATURES} features; "
                                   "exclude it or bucket it before import")
            steps.append({"column": col, "kind": "categorical", "levels": levels})
            for lv in levels:
                feature_map.append({"index": width, "name": f"{col}={lv}", "source": col, "kind": "onehot"})
                width += 1
            feature_map.append({"index": width, "name": f"{col}={UNKNOWN}", "source": col, "kind": "unknown"})
            width += 1
    state = {
        "format_version": 1,
        "fitted_on": "train",
        "source_membership_hash": membership_hash,
        "input_columns": list(columns),
        "steps": steps,
        "feature_map": feature_map,
        "n_features": width,
    }
    state["state_hash"] = sha256_json({k: v for k, v in state.items() if k != "state_hash"})
    return state


def apply_transform(state: dict, raw: dict[str, list[str]], idx: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Apply a fitted state. Columns are matched by unique name; a missing column is a contract error."""
    missing_cols = [c for c in state["input_columns"] if c not in raw]
    if missing_cols:
        raise InputInvalid(f"input is missing required columns: {missing_cols}")
    n = len(raw[state["input_columns"][0]]) if idx is None else len(idx)
    X = np.zeros((n, state["n_features"]), dtype=np.float32)
    unknown: dict[str, int] = {}
    col = 0
    for step in state["steps"]:
        values = raw[step["column"]] if idx is None else [raw[step["column"]][i] for i in idx]
        if step["kind"] == "numeric":
            try:
                arr = numeric_array(values)
            except ValueError as exc:
                raise InputInvalid(f"column {step['column']!r} has a non-numeric value: {exc}") from exc
            if not np.all(np.isfinite(arr[~np.isnan(arr)])):
                raise InputInvalid(f"column {step['column']!r} has non-finite values")
            isna = np.isnan(arr)
            filled = np.where(isna, step["median"], arr)
            X[:, col] = (filled - step["mean"]) / step["std"]
            col += 1
            if step["missing_indicator"]:
                X[:, col] = isna.astype(np.float32)
                col += 1
        else:
            lookup = {lv: j for j, lv in enumerate(step["levels"])}
            unk_col = col + len(step["levels"])
            count = 0
            for r, v in enumerate(values):
                key = v if v != "" else MISSING
                j = lookup.get(key)
                if j is None:
                    X[r, unk_col] = 1.0
                    count += 1
                else:
                    X[r, col + j] = 1.0
            if count:
                unknown[step["column"]] = count
            col += len(step["levels"]) + 1
    return X, {"unknown_categories": unknown}


def feature_groups(state: dict) -> dict[str, list[int]]:
    """Map each source column to its encoded output indices (used to report importance by input field)."""
    groups: dict[str, list[int]] = {}
    for f in state["feature_map"]:
        groups.setdefault(f["source"], []).append(f["index"])
    return groups
