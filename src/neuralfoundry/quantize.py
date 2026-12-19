"""Post-training INT8 compression with a quality budget (capability C17).

A compressed model is a *candidate*: it is only accepted when every budget holds on the validation cohort.
Dynamic quantisation needs no data. Static quantisation needs calibration rows, and those come from the
training cohort only (the calibration manifest records their ids), so validation stays a fair judge.
Latency is measured honestly: same session options, warm-up runs, median of repeated batches, on this CPU.
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import numpy as np

from .errors import InputInvalid
from .serving import ALLOWED_ONNX_OPS, SEQUENCE_OPS, ort_session, validate_onnx

METHODS = ("dynamic", "static")
INT8_OPS = {"DynamicQuantizeLinear", "MatMulInteger", "ConvInteger", "QuantizeLinear", "DequantizeLinear",
            "QLinearConv", "QLinearMatMul", "QGemm", "DynamicQuantizeMatMul", "Cast", "Mul", "Add",
            "QLinearAdd", "Transpose"}
DEFAULT_BUDGET = {"max_metric_drop": 0.01, "max_decision_flip_rate": 0.02, "max_abs_prob_diff": 0.05}


def check_budget(budget: dict | None) -> dict:
    b = dict(DEFAULT_BUDGET)
    for k, v in (budget or {}).items():
        if k not in DEFAULT_BUDGET:
            raise InputInvalid(f"unknown budget key {k!r}; allowed: {sorted(DEFAULT_BUDGET)}")
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not (0 <= v <= 1):
            raise InputInvalid(f"budget {k} must be a number in [0, 1]")
        b[k] = float(v)
    return b


class _Reader:
    def __init__(self, X: np.ndarray, batch: int = 32):
        self.batches = [X[i:i + batch].astype(np.float32) for i in range(0, len(X), batch)]
        self.i = 0

    def get_next(self):
        if self.i >= len(self.batches):
            return None
        self.i += 1
        return {"features": self.batches[self.i - 1]}

    def rewind(self):
        self.i = 0


def quantize_bytes(onnx_bytes: bytes, method: str, calib: np.ndarray | None = None) -> bytes:
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_dynamic, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    if method not in METHODS:
        raise InputInvalid(f"method must be one of {METHODS}")
    with tempfile.TemporaryDirectory() as d:
        src, pre, dst = Path(d, "in.onnx"), Path(d, "pre.onnx"), Path(d, "out.onnx")
        src.write_bytes(onnx_bytes)
        try:
            quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
        except Exception:
            pre.write_bytes(onnx_bytes)
        if method == "dynamic":
            quantize_dynamic(str(pre), str(dst), weight_type=QuantType.QInt8)
        else:
            if calib is None or len(calib) < 16:
                raise InputInvalid("static quantisation needs at least 16 calibration rows from the training cohort")
            quantize_static(str(pre), str(dst), _Reader(calib), quant_format=QuantFormat.QDQ,
                            weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)
        data = dst.read_bytes()
    return validate_onnx(data, ALLOWED_ONNX_OPS | SEQUENCE_OPS | INT8_OPS)


def latency_ms(onnx_bytes: bytes, X: np.ndarray, *, repeats: int = 30, warmup: int = 5) -> dict:
    sess = ort_session(onnx_bytes)
    name = sess.get_outputs()[0].name
    batch = X[: min(len(X), 64)].astype(np.float32)
    for _ in range(warmup):
        sess.run([name], {"features": batch})
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        sess.run([name], {"features": batch})
        times.append((time.perf_counter() - t) * 1000)
    return {"median_ms": float(np.median(times)), "p90_ms": float(np.percentile(times, 90)), "batch": len(batch),
            "repeats": repeats, "threads": 1, "cpu_count": os.cpu_count()}


def _outputs(onnx_bytes: bytes, X: np.ndarray) -> np.ndarray:
    sess = ort_session(onnx_bytes)
    return sess.run([sess.get_outputs()[0].name], {"features": X.astype(np.float32)})[0].astype(np.float64)


def _probs(out: np.ndarray, temperature: float) -> np.ndarray:
    if out.ndim == 2 and out.shape[1] > 1:
        z = out / temperature
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)
    return 1.0 / (1.0 + np.exp(-out.reshape(-1) / temperature))


def compress(onnx_bytes: bytes, X_val: np.ndarray, y_val: np.ndarray, *, method: str = "dynamic",
             calib: np.ndarray | None = None, calib_ids: list[int] | None = None, threshold: float = 0.5,
             temperature: float = 1.0, budget: dict | None = None) -> dict:
    """Quantise, then judge the candidate against the float model on the same validation rows."""
    from .metrics import classification_report

    b = check_budget(budget)
    q = quantize_bytes(onnx_bytes, method, calib)
    ref_p = _probs(_outputs(onnx_bytes, X_val), temperature)
    got_p = _probs(_outputs(q, X_val), temperature)
    if ref_p.ndim == 2:
        ref_pred, got_pred = ref_p.argmax(1), got_p.argmax(1)
        metric = "accuracy"
        ref_m, got_m = float(np.mean(ref_pred == y_val)), float(np.mean(got_pred == y_val))
    else:
        ref_pred, got_pred = (ref_p >= threshold).astype(int), (got_p >= threshold).astype(int)
        metric = "roc_auc"
        ref_m = classification_report(y_val, ref_p, threshold)["roc_auc"]
        got_m = classification_report(y_val, got_p, threshold)["roc_auc"]
    flips = int(np.sum(ref_pred != got_pred))
    checks = {
        "metric_drop": {"value": ref_m - got_m, "limit": b["max_metric_drop"]},
        "decision_flip_rate": {"value": flips / max(len(y_val), 1), "limit": b["max_decision_flip_rate"]},
        "max_abs_prob_diff": {"value": float(np.max(np.abs(ref_p - got_p))), "limit": b["max_abs_prob_diff"]},
    }
    for c in checks.values():
        c["ok"] = bool(c["value"] <= c["limit"] + 1e-12)
    lat_f, lat_q = latency_ms(onnx_bytes, X_val), latency_ms(q, X_val)
    decision = "accepted" if all(c["ok"] for c in checks.values()) else "rejected"
    return {
        "method": method, "weight_type": "int8",
        "calibration": None if method == "dynamic" else {"cohort": "train", "rows": int(len(calib)),
                                                         "row_ids": calib_ids},
        "evaluated_on": {"cohort": "validation", "rows": int(len(y_val))},
        "metric": metric, "float_metric": ref_m, "int8_metric": got_m, "decision_flips": flips,
        "size_bytes": {"float": len(onnx_bytes), "int8": len(q), "ratio": round(len(q) / len(onnx_bytes), 3)},
        "latency": {"float": lat_f, "int8": lat_q,
                    "speedup": round(lat_f["median_ms"] / max(lat_q["median_ms"], 1e-9), 2)},
        "budget": b, "checks": checks, "decision": decision,
        "note": "speed numbers are from this machine only; small models may not get faster after quantisation",
        "_bytes": q,
    }
