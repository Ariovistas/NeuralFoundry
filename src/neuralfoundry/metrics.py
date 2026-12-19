"""Metrics, calibration, paired bootstrap, permutation importance and drift (C13, C14, C15, C18).

Written in plain NumPy so they can be checked against hand-computed fixtures. Undefined values come back as
None with a reason rather than an invented number.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

DEFINITION_VERSION = 1
EPS = 1e-15


def confusion(y: np.ndarray, pred: np.ndarray) -> list[list[int]]:
    """Fixed label order [0, 1]: rows are true labels, columns predicted labels."""
    return [[int(np.sum((y == t) & (pred == p))) for p in (0, 1)] for t in (0, 1)]


def _safe_div(a: float, b: float) -> float | None:
    return None if b == 0 else a / b


def roc_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=np.float64)
    sp = p[order]
    i = 0
    while i < len(sp):  # average ranks for ties
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def average_precision(y: np.ndarray, p: np.ndarray) -> float | None:
    pos = int(y.sum())
    if pos == 0 or pos == len(y):
        return None
    order = np.argsort(-p, kind="mergesort")
    ys, ps = y[order], p[order]
    tp = np.cumsum(ys)
    # step-wise AP over distinct thresholds
    distinct = np.r_[np.where(np.diff(ps))[0], len(ps) - 1]
    precision = tp[distinct] / (distinct + 1)
    recall = tp[distinct] / pos
    prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - prev) * precision))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    q = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, bins - 1)
    out = []
    ece = 0.0
    for b in range(bins):
        m = idx == b
        n = int(m.sum())
        if n == 0:
            out.append({"bin": b, "lo": float(edges[b]), "hi": float(edges[b + 1]), "count": 0,
                        "mean_predicted": None, "observed_rate": None})
            continue
        mp, obs = float(p[m].mean()), float(y[m].mean())
        ece += n / len(y) * abs(mp - obs)
        out.append({"bin": b, "lo": float(edges[b]), "hi": float(edges[b + 1]), "count": n,
                    "mean_predicted": round(mp, 4), "observed_rate": round(obs, 4)})
    return {"bins": out, "ece": round(float(ece), 4)}


def classification_report(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    y = y.astype(int)
    pred = (p >= threshold).astype(int)
    cm = confusion(y, pred)
    per_class = {}
    f1s, recalls = [], []
    for c in (0, 1):
        tp = cm[c][c]
        fp = sum(cm[t][c] for t in (0, 1) if t != c)
        fn = sum(cm[c][q] for q in (0, 1) if q != c)
        prec = _safe_div(tp, tp + fp)
        rec = _safe_div(tp, tp + fn)
        f1 = None if prec is None or rec is None or (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
        per_class[str(c)] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
        f1s.append(f1)
        recalls.append(rec)
    return {
        "n": int(len(y)),
        "threshold": threshold,
        "confusion_matrix": cm,
        "label_order": [0, 1],
        "per_class": per_class,
        "macro_f1": None if None in f1s else float(np.mean(f1s)),
        "balanced_accuracy": None if None in recalls else float(np.mean(recalls)),
        "accuracy": float(np.mean(pred == y)),
        "log_loss": log_loss(y, p),
        "roc_auc": roc_auc(y, p),
        "average_precision": average_precision(y, p),
        "brier": brier(y, p),
        "calibration": reliability(y, p),
        "definition_version": DEFINITION_VERSION,
    }


METRICS: dict[str, tuple[Callable[[np.ndarray, np.ndarray], float | None], str]] = {
    "roc_auc": (roc_auc, "higher"),
    "log_loss": (log_loss, "lower"),
    "brier": (brier, "lower"),
    "average_precision": (average_precision, "higher"),
}


def paired_bootstrap(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, metric: str = "roc_auc",
                     n_boot: int = 1000, seed: int = 0, min_support: int = 100) -> dict:
    """Delta = metric(A) - metric(B) over the same rows, resampled jointly. Assumes IID rows."""
    fn, direction = METRICS[metric]
    n = len(y)
    if n < min_support or y.sum() < 10 or (n - y.sum()) < 10:
        return {"metric": metric, "status": "insufficient_support", "n": int(n)}
    base = fn(y, pa) - fn(y, pb)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        a, b = fn(y[idx], pa[idx]), fn(y[idx], pb[idx])
        if a is not None and b is not None:
            deltas.append(a - b)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    better = (lo > 0) if direction == "higher" else (hi < 0)
    worse = (hi < 0) if direction == "higher" else (lo > 0)
    verdict = "A better" if better else ("B better" if worse else "no clear difference")
    return {"metric": metric, "direction": direction, "delta": float(base), "ci95": [float(lo), float(hi)],
            "n": int(n), "resamples": len(deltas), "verdict": verdict, "status": "ok",
            "assumption": "IID rows, paired by row id"}


def permutation_importance(predict: Callable[[np.ndarray], np.ndarray], X: np.ndarray, y: np.ndarray,
                           groups: dict[str, list[int]], repeats: int = 5, seed: int = 0) -> list[dict]:
    """Drop in ROC-AUC when one input field's encoded columns are shuffled together (validation rows)."""
    base = roc_auc(y, predict(X))
    out = []
    for name in sorted(groups):
        cols = groups[name]
        drops = []
        for r in range(repeats):
            rng = np.random.default_rng(seed * 1000 + r)
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[:, cols] = X[perm][:, cols]
            drops.append(base - roc_auc(y, predict(Xp)))
        out.append({"feature": name, "mean_drop": float(np.mean(drops)), "std": float(np.std(drops)),
                    "repeats": repeats})
    out.sort(key=lambda d: -d["mean_drop"])
    return out


# --------------------------------------------------------------------------- drift
def jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence, base-2 logs, zero terms omitted. 0 = identical, 1 = disjoint."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return float(min(max(0.5 * kl(p, m) + 0.5 * kl(q, m), 0.0), 1.0))


def numeric_reference(values: np.ndarray, bins: int = 10) -> dict:
    present = values[~np.isnan(values)]
    edges = np.unique(np.quantile(present, np.linspace(0, 1, bins + 1)))
    return {"kind": "numeric", "edges": [float(e) for e in edges],
            "counts": numeric_counts({"edges": edges.tolist()}, values)}


def numeric_counts(ref: dict, values: np.ndarray) -> list[int]:
    """Bins: [underflow, interior quantile bins..., overflow, missing]."""
    edges = np.asarray(ref["edges"])
    present = values[~np.isnan(values)]
    under = int(np.sum(present < edges[0]))
    over = int(np.sum(present > edges[-1]))
    inside = present[(present >= edges[0]) & (present <= edges[-1])]
    hist, _ = np.histogram(inside, bins=edges)
    return [under] + hist.astype(int).tolist() + [over, int(np.isnan(values).sum())]


def categorical_reference(values: list[str]) -> dict:
    levels = sorted({v if v != "" else "__missing__" for v in values})
    return {"kind": "categorical", "levels": levels, "counts": categorical_counts({"levels": levels}, values)}


def categorical_counts(ref: dict, values: list[str]) -> list[int]:
    """Levels in training order plus a final unknown bucket."""
    idx = {lv: i for i, lv in enumerate(ref["levels"])}
    counts = [0] * (len(ref["levels"]) + 1)
    for v in values:
        counts[idx.get(v if v != "" else "__missing__", len(ref["levels"]))] += 1
    return counts
