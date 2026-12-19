"""ExperimentSpec -> typed task DAG with role contracts (the plan's experiment compiler, S03 / S04).

Every edge carries a data role. Fit nodes may only read TRAIN, selection nodes (early stopping, threshold,
calibration) only VALIDATION, and nothing in a normal experiment may read TEST: the test cohort opens only
through the one-time final-test action. A spec that would route test rows into fitting or selection is
rejected here, before any job is allocated.
"""

from __future__ import annotations

import copy

from .classical import validate_params
from .errors import Blocked, InputInvalid, SplitLeakage, UnsupportedModel
from .graph import analyze
from .util import sha256_json

SPEC_VERSION = 1
ROLES = {"train": "TRAIN", "validation": "VALIDATION", "test": "TEST"}
DEFAULT_TRAINING = {"epochs": 80, "batch_size": 64, "lr": 0.002, "weight_decay": 1e-4,
                    "patience": 15, "min_delta": 1e-4}
DEFAULT_TRANSFORM = {"standardize": True, "missing_indicators": True, "fit_on": "train"}
MAX_EPOCHS = 500
MODEL_KINDS = ("majority", "logistic", "tree", "forest", "graph")
CALIBRATION = ("none", "temperature")


def normalize_spec(spec: dict) -> dict:
    """Fill explicit defaults so the canonical hash covers everything that affects the result."""
    s = copy.deepcopy(spec)
    s.setdefault("schema_version", SPEC_VERSION)
    s.setdefault("task", "binary_classification")
    s.setdefault("excluded_columns", [])
    s["excluded_columns"] = sorted(set(s["excluded_columns"]))
    s["transform"] = {**DEFAULT_TRANSFORM, **s.get("transform", {})}
    model = s.get("model") or {}
    if model.get("kind") == "logistic":
        model = {"kind": "logistic", "C": 1.0, "max_iter": 1000, **model}
    elif model.get("kind") == "graph":
        model = {**model, "training": {**DEFAULT_TRAINING, **model.get("training", {})}}
        model.setdefault("early_stopping_on", "validation")
    elif model.get("kind") in ("majority", "tree", "forest"):
        model = validate_params(model)
    s["model"] = model
    thr = {"value": 0.5, "selected_on": "fixed", **s.get("threshold", {})}
    if thr["selected_on"] != "fixed":
        thr.setdefault("objective", "macro_f1")
    s["threshold"] = thr
    s["calibration"] = {"method": "none", "fitted_on": "validation", **s.get("calibration", {})}
    s.setdefault("objective", {"metric": "log_loss", "cohort": "validation"})
    s.setdefault("seed", 7)
    s.setdefault("evaluation_profile", "binary_v1")
    return s


def compile_experiment(spec: dict, *, schema: dict, profile: dict, split: dict) -> dict:
    """Validate the spec and return an immutable task plan, or raise a typed error."""
    s = normalize_spec(spec)
    if s["schema_version"] != SPEC_VERSION:
        raise InputInvalid(f"unsupported spec schema_version {s['schema_version']}")
    if s["task"] != schema["task"]:
        raise InputInvalid(f"spec task {s['task']!r} does not match dataset task {schema['task']!r}")
    if s.get("target", schema["target"]) != schema["target"]:
        raise InputInvalid("spec target differs from the dataset version's target")
    s["target"] = schema["target"]

    # split must be usable
    if split["version_id"] != s["dataset_version"]:
        raise InputInvalid("split belongs to a different dataset version")
    if split["status"] != "ready":
        raise SplitLeakage(f"split {split['id']} is {split['status']}: its audit did not pass", details=split["audit"])
    missing_excl = sorted(set(split["policy"]["exclude"]) - set(s["excluded_columns"]))
    if missing_excl:
        raise SplitLeakage(f"columns excluded by the split must stay excluded: {missing_excl}")
    for col in profile.get("identifier_suspects", []):
        if col not in s["excluded_columns"]:
            raise SplitLeakage(f"{col!r} looks like a row identifier and must be excluded")

    features = [f["name"] for f in schema["fields"]
                if f["role"] == "feature" and f["name"] not in s["excluded_columns"]]
    if not features:
        raise InputInvalid("no feature columns left after exclusions")

    # role-typed DAG
    tr = s["transform"]
    model = s["model"]
    nodes = [
        {"id": "snapshot", "kind": "dataset_snapshot", "reads": [], "emits": "rows"},
        {"id": "split", "kind": "split_membership", "reads": ["snapshot"], "emits": "roles"},
        {"id": "fit_transform", "kind": "fit", "reads": [f"split:{tr['fit_on']}"], "emits": "transform_state"},
        {"id": "train", "kind": "fit", "reads": ["split:train", "fit_transform"], "emits": "model"},
    ]
    if model.get("kind") == "graph":
        nodes.append({"id": "early_stopping", "kind": "select",
                      "reads": [f"split:{model['early_stopping_on']}", "train"], "emits": "best_epoch"})
    elif model.get("kind") not in MODEL_KINDS:
        raise UnsupportedModel(f"model kind {model.get('kind')!r} is not supported (one of {MODEL_KINDS})")
    cal = s["calibration"]
    if cal["method"] not in CALIBRATION:
        raise InputInvalid(f"calibration method must be one of {CALIBRATION}")
    if cal["method"] != "none":
        nodes.append({"id": "calibrate", "kind": "select", "reads": [f"split:{cal['fitted_on']}", "train"],
                      "emits": "temperature"})
    thr = s["threshold"]
    if not (0.0 < float(thr["value"]) < 1.0):
        raise InputInvalid("threshold value must be strictly between 0 and 1")
    if thr.get("selected_on", "fixed") != "fixed":
        nodes.append({"id": "threshold", "kind": "select", "reads": [f"split:{thr['selected_on']}", "train"],
                      "emits": "threshold"})
    nodes.append({"id": "evaluate", "kind": "score", "reads": [f"split:{s['objective']['cohort']}", "train"],
                  "emits": "validation_report"})
    nodes.append({"id": "predictions", "kind": "export", "reads": ["evaluate"], "emits": "predictions_csv"})

    for n in nodes:
        for r in n["reads"]:
            if not r.startswith("split:"):
                continue
            role = r.split(":", 1)[1]
            if role not in ROLES:
                raise InputInvalid(f"node {n['id']!r} reads unknown cohort {role!r}")
            typed = ROLES[role]
            if typed == "TEST":
                raise SplitLeakage(
                    f"node {n['id']!r} ({n['kind']}) would read the TEST cohort; test rows open only through the "
                    "one-time final test", details={"node": n["id"], "role": typed})
            if n["kind"] == "fit" and typed != "TRAIN":
                raise SplitLeakage(f"fit node {n['id']!r} accepts TRAIN only, got {typed}")
            if n["kind"] == "select" and typed != "VALIDATION":
                raise SplitLeakage(f"selection node {n['id']!r} accepts VALIDATION only, got {typed}")

    # resource and model checks before any allocation
    graph_report = None
    if model["kind"] == "graph":
        t = model["training"]
        if not (1 <= t["epochs"] <= MAX_EPOCHS):
            raise InputInvalid(f"epochs must be in 1..{MAX_EPOCHS}")
        if not (1 <= t["batch_size"] <= 4096):
            raise InputInvalid("batch_size must be in 1..4096")
        graph_report = {"pending_input_width": True}
        # width depends on the fitted transform; analyze with a provisional width now to catch structural errors
        analyze(model["graph"], [_provisional_width(schema, features, profile)])

    plan = {
        "spec_hash": sha256_json(s),
        "features": features,
        "nodes": nodes,
        "graph_check": "structural check passed" if graph_report else None,
    }
    plan["plan_hash"] = sha256_json(plan)
    return {"spec": s, "plan": plan}


def _provisional_width(schema: dict, features: list[str], profile: dict) -> int:
    width = 0
    dtypes = {f["name"]: f["dtype"] for f in schema["fields"]}
    for c in features:
        if dtypes[c] == "numeric":
            width += 2
        else:
            width += len(profile["columns"][c].get("top", [])) + 2
    return width


def check_holdout(split_row: dict) -> str:
    """Runs created after the holdout was consumed are exploratory and cannot be final-tested."""
    return "consumed_before_run" if split_row["holdout_state"] == "consumed" else "sealed"


def require_compatible(run_a: dict, run_b: dict) -> None:
    for key in ("version_id", "split_id", "membership_hash", "target"):
        if run_a[key] != run_b[key]:
            raise Blocked(f"runs are not comparable: different {key}")
