"""Portable model bundles, ONNX parity, batch inference and drift reports (C16, C18).

A bundle is a folder: manifest.json, model.onnx, transform.json, drift_reference.json and model_card.md.
Both model families export through the same path (the logistic baseline becomes one Linear layer), so
inference is always: validate columns -> frozen transform -> ONNX Runtime on CPU -> sigmoid -> threshold.
"""

from __future__ import annotations

import io
import json
import warnings
from pathlib import Path

import numpy as np

from .data.importer import numeric_array
from .errors import Corrupt, ExportMismatch, InputInvalid
from .features import apply_transform
from .metrics import categorical_counts, jsd, numeric_counts
from .util import sha256_bytes, sha256_file

OPSET = 17
ALLOWED_ONNX_OPS = {"Gemm", "MatMul", "Add", "Relu", "Gelu", "Erf", "Mul", "Div", "Sqrt", "Pow", "Identity",
                    "Constant", "Concat", "Flatten", "Reshape", "Conv", "MaxPool", "BatchNormalization"}
# GRU export adds a few tensor-plumbing ops; quantized models add the INT8 kernels (see quantize.py)
SEQUENCE_OPS = {"GRU", "Transpose", "Squeeze", "Unsqueeze", "Gather", "Slice", "Shape", "ConstantOfShape", "Expand",
                "Cast"}
PARITY_TOLERANCE = 1e-4
BUNDLE_FILES = ("model.onnx", "transform.json", "drift_reference.json", "model_card.md")
PROFILES = {"onnx": "model.onnx", "data-only": "model.json"}


def bundle_files(profile: str) -> tuple[str, ...]:
    if profile not in PROFILES:
        raise Corrupt(f"unknown export profile {profile!r}")
    return (PROFILES[profile], "transform.json", "drift_reference.json", "model_card.md")
DRIFT_WARNING = 0.10
DRIFT_CRITICAL = 0.25
DRIFT_MIN_BATCH = 200
SCORE_BINS = np.linspace(0, 1, 11)


def logistic_as_module(params: dict):
    import torch
    from torch import nn

    lin = nn.Linear(len(params["coef"]), 1)
    with torch.no_grad():
        lin.weight.copy_(torch.tensor([params["coef"]], dtype=torch.float32))
        lin.bias.copy_(torch.tensor([params["intercept"]], dtype=torch.float32))
    return lin.eval()


def export_onnx(module, width: int | list[int], *, output_name: str = "logit",
                allowed_ops: set[str] | None = None) -> bytes:
    """Export in eval mode with a dynamic batch axis, then validate the graph: checker, operator whitelist and
    no external tensor data. `width` is the feature count, or a full input shape such as [3, 24, 24]."""
    import torch

    module.eval()
    shape = [width] if isinstance(width, int) else list(width)
    dummy = torch.zeros([1] + shape, dtype=torch.float32)
    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(module, (dummy,), buf, input_names=["features"], output_names=[output_name],
                          dynamic_axes={"features": {0: "batch"}, output_name: {0: "batch"}},
                          opset_version=OPSET, dynamo=False)
    data = buf.getvalue()
    return validate_onnx(data, allowed_ops)


def validate_onnx(data: bytes, allowed_ops: set[str] | None = None) -> bytes:
    import onnx

    try:
        model = onnx.load_from_string(data)
        onnx.checker.check_model(model)
    except Exception as exc:  # malformed protobuf or invalid graph
        raise ExportMismatch(f"ONNX model failed validation: {type(exc).__name__}: {exc}") from exc
    ops = {node.op_type for node in model.graph.node}
    bad = sorted(ops - (allowed_ops or ALLOWED_ONNX_OPS))
    if bad:
        raise ExportMismatch(f"exported graph uses operators outside the release profile: {bad}")
    for init in model.graph.initializer:
        if init.data_location == onnx.TensorProto.EXTERNAL:
            raise ExportMismatch("external tensor data is not allowed in a bundle")
    return data


def ort_session(onnx_bytes: bytes):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(onnx_bytes, sess_options=opts, providers=["CPUExecutionProvider"])


def ort_logits(session, X: np.ndarray) -> np.ndarray:
    return session.run(["logit"], {"features": X.astype(np.float32)})[0].reshape(-1).astype(np.float64)


def parity_check(onnx_bytes: bytes, reference_logits: np.ndarray, X: np.ndarray, threshold: float, *,
                 temperature: float = 1.0) -> dict:
    session = ort_session(onnx_bytes)
    got = ort_logits(session, X)
    diff = float(np.max(np.abs(got - reference_logits))) if len(X) else 0.0
    prob_ref = 1 / (1 + np.exp(-reference_logits / temperature))
    prob_got = 1 / (1 + np.exp(-got / temperature))
    flips = int(np.sum((prob_ref >= threshold) != (prob_got >= threshold)))
    ok = diff <= PARITY_TOLERANCE and flips == 0
    return {"rows": int(len(X)), "max_abs_logit_diff": diff, "decision_flips": flips,
            "tolerance": PARITY_TOLERANCE, "passed": ok, "runtime": "onnxruntime CPUExecutionProvider"}


def data_only_parity(params: dict, reference_logits: np.ndarray, X: np.ndarray, threshold: float,
                     temperature: float = 1.0) -> dict:
    """Round-trip the data-only model through JSON and re-score: the bundle must reproduce the run exactly."""
    from .classical import classical_logits, validate_model

    restored = json.loads(json.dumps(params))
    validate_model(restored, X.shape[1])
    got = classical_logits(restored, X)
    diff = float(np.max(np.abs(got - reference_logits))) if len(X) else 0.0
    flips = int(np.sum((1 / (1 + np.exp(-reference_logits / temperature)) >= threshold)
                       != (1 / (1 + np.exp(-got / temperature)) >= threshold)))
    return {"rows": int(len(X)), "max_abs_logit_diff": diff, "decision_flips": flips, "tolerance": PARITY_TOLERANCE,
            "passed": diff <= PARITY_TOLERANCE and flips == 0, "runtime": "NumPy tree traversal (data-only)"}


def drift_reference(raw: dict[str, list[str]], columns: list[str], schema: dict, train_idx: np.ndarray,
                    train_scores: np.ndarray) -> dict:
    from .metrics import categorical_reference, numeric_reference

    dtypes = {f["name"]: f["dtype"] for f in schema["fields"]}
    feats = {}
    for c in columns:
        vals = [raw[c][i] for i in train_idx]
        feats[c] = numeric_reference(numeric_array(vals)) if dtypes[c] == "numeric" else categorical_reference(vals)
    score_counts, _ = np.histogram(train_scores, bins=SCORE_BINS)
    return {"fitted_on": "train", "rows": int(len(train_idx)), "features": feats,
            "score": {"edges": SCORE_BINS.tolist(), "counts": score_counts.astype(int).tolist()},
            "thresholds": {"warning": DRIFT_WARNING, "critical": DRIFT_CRITICAL, "min_batch": DRIFT_MIN_BATCH}}


def load_bundle(path: Path) -> dict:
    path = Path(path)
    manifest_path = path / "manifest.json"
    if not manifest_path.exists():
        raise InputInvalid(f"{path} is not a NeuralFoundry bundle (no manifest.json)")
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as exc:
        raise Corrupt(f"manifest.json is not valid JSON: {exc}") from exc
    profile = manifest.get("export_profile", "onnx")
    expected = bundle_files(profile)
    if set(manifest.get("artifacts", {})) != set(expected):
        raise Corrupt(f"manifest lists {sorted(manifest.get('artifacts', {}))}, expected {sorted(expected)}")
    for name in expected:
        f = path / name
        if f.is_symlink() or not f.is_file():
            raise Corrupt(f"bundle file {name} is missing or not a regular file")
        if sha256_file(f) != manifest["artifacts"][name]:
            raise Corrupt(f"bundle file {name} does not match its manifest hash")
    out = {
        "manifest": manifest,
        "profile": profile,
        "transform": json.loads((path / "transform.json").read_text()),
        "drift_reference": json.loads((path / "drift_reference.json").read_text()),
    }
    if profile == "onnx":
        out["onnx"] = validate_onnx((path / "model.onnx").read_bytes())
    else:
        from .classical import validate_model

        out["model"] = json.loads((path / "model.json").read_text())
        validate_model(out["model"], out["transform"]["n_features"])
    return out


def score_batch(bundle: dict, raw: dict[str, list[str]]) -> dict:
    X, diag = apply_transform(bundle["transform"], raw)
    if bundle.get("profile", "onnx") == "onnx":
        logits = ort_logits(ort_session(bundle["onnx"]), X)
    else:
        from .classical import classical_logits

        logits = classical_logits(bundle["model"], X)
    t = float(bundle["manifest"].get("temperature", 1.0))
    prob = 1 / (1 + np.exp(-logits / t))
    thr = bundle["manifest"]["threshold"]
    return {"prob": prob, "pred": (prob >= thr).astype(int), "diagnostics": diag, "logits": logits}


def drift_window(reference: dict, raw: dict[str, list[str]], scores: np.ndarray, schema_dtypes: dict) -> dict:
    n = len(scores)
    th = reference["thresholds"]
    out = {"rows": n, "eligible": n >= th["min_batch"], "features": {}, "thresholds": th}
    for col, ref in reference["features"].items():
        values = raw[col]
        if ref["kind"] == "numeric":
            counts = numeric_counts(ref, numeric_array(values))
            ref_missing = ref["counts"][-1] / max(sum(ref["counts"]), 1)
            cur_missing = counts[-1] / max(sum(counts), 1)
            unknown = None
        else:
            counts = categorical_counts(ref, values)
            ref_missing = cur_missing = None
            unknown = counts[-1]
        d = jsd(np.array(ref["counts"]) + 0.0, np.array(counts) + 0.0) if sum(counts) else None
        status = "insufficient_samples" if not out["eligible"] else (
            "critical" if d >= th["critical"] else "warning" if d >= th["warning"] else "ok")
        entry = {"jsd": None if d is None else round(d, 4), "status": status, "batch_counts": counts}
        if ref_missing is not None:
            entry["missing_rate_delta"] = round(cur_missing - ref_missing, 4)
        if unknown is not None:
            entry["unknown_count"] = unknown
        out["features"][col] = entry
    sc, _ = np.histogram(scores, bins=np.asarray(reference["score"]["edges"]))
    ds = jsd(np.array(reference["score"]["counts"]) + 0.0, sc + 0.0)
    out["prediction_shift"] = {"jsd": round(ds, 4), "mean_score": round(float(np.mean(scores)), 4),
                               "note": "a prediction shift is not proof of lost accuracy"}
    return out


def mark_alerts(current: dict, previous: dict | None) -> list[str]:
    """Alert only when two consecutive eligible windows breach the warning threshold for the same feature."""
    alerts = []
    for col, entry in current["features"].items():
        if entry["status"] not in ("warning", "critical"):
            continue
        prev = (previous or {}).get("features", {}).get(col)
        if previous and previous.get("eligible") and prev and prev["status"] in ("warning", "critical"):
            entry["alert"] = True
            alerts.append(col)
        else:
            entry["alert"] = False
    return alerts


def file_digest(path: Path) -> str:
    return sha256_file(path)


def bytes_digest(data: bytes) -> str:
    return sha256_bytes(data)
