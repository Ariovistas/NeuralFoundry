"""Validation-only temperature scaling and threshold selection (capability C13).

Both are *selection* steps: they read validation rows only, are fitted once per run and are then frozen into
the run manifest, the final test and the exported bundle. Changing either after the holdout was consumed
requires a new split, which the holdout rules already enforce.
"""

from __future__ import annotations

import numpy as np

from .errors import InputInvalid
from .metrics import log_loss

T_RANGE = (0.05, 20.0)
OBJECTIVES = ("macro_f1", "balanced_accuracy", "youden_j", "cost")


def _nll(logits: np.ndarray, y: np.ndarray, t: float) -> float:
    return log_loss(y, 1 / (1 + np.exp(-logits / t)))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> dict:
    """Minimise validation log loss over T with a golden-section search on log T (the loss is unimodal in
    practice). T > 1 softens over-confident logits, T < 1 sharpens under-confident ones."""
    if len(np.unique(y)) < 2:
        raise InputInvalid("temperature scaling needs both classes in the validation rows")
    a, b = np.log(T_RANGE[0]), np.log(T_RANGE[1])
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = _nll(logits, y, np.exp(c)), _nll(logits, y, np.exp(d))
    for _ in range(80):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = _nll(logits, y, np.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = _nll(logits, y, np.exp(d))
    t = float(np.exp((a + b) / 2))
    before = _nll(logits, y, 1.0)
    after = _nll(logits, y, t)
    if after > before:  # never accept a temperature that makes validation worse
        t, after = 1.0, before
    return {"temperature": t, "log_loss_before": before, "log_loss_after": after, "fitted_on": "validation",
            "rows": int(len(y))}


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    return logits / temperature


def _score(y: np.ndarray, pred: np.ndarray, objective: str, cost_fp: float, cost_fn: float) -> float:
    tp = float(np.sum((pred == 1) & (y == 1)))
    tn = float(np.sum((pred == 0) & (y == 0)))
    fp = float(np.sum((pred == 1) & (y == 0)))
    fn = float(np.sum((pred == 0) & (y == 1)))
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    if objective == "balanced_accuracy":
        return (tpr + tnr) / 2
    if objective == "youden_j":
        return tpr + tnr - 1
    if objective == "cost":
        return -(cost_fp * fp + cost_fn * fn) / len(y)
    f1_pos = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    f1_neg = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
    return (f1_pos + f1_neg) / 2


def select_threshold(prob: np.ndarray, y: np.ndarray, objective: str = "macro_f1", *,
                     cost_fp: float = 1.0, cost_fn: float = 1.0, grid: int = 99) -> dict:
    """Pick the threshold that maximises a predeclared objective on validation rows. Ties go to the threshold
    closest to 0.5 so the choice is deterministic."""
    if objective not in OBJECTIVES:
        raise InputInvalid(f"threshold objective must be one of {OBJECTIVES}")
    if cost_fp <= 0 or cost_fn <= 0:
        raise InputInvalid("costs must be positive")
    cands = np.round(np.linspace(0.01, 0.99, grid), 4)
    scores = np.array([_score(y, (prob >= t).astype(int), objective, cost_fp, cost_fn) for t in cands])
    best = scores.max()
    tied = cands[np.isclose(scores, best, rtol=0, atol=1e-12)]
    thr = float(tied[np.argmin(np.abs(tied - 0.5))])
    return {"threshold": thr, "objective": objective, "score": float(best), "selected_on": "validation",
            "curve": [{"threshold": float(t), "score": float(s)} for t, s in zip(cands[::7], scores[::7])],
            "default_score": float(_score(y, (prob >= 0.5).astype(int), objective, cost_fp, cost_fn))}
