"""Temporal forecasting on one regular series (capability C07).

Rules that keep it honest:
* timestamps must be unique, strictly increasing UTC and on one cadence; gaps are rejected, not filled;
* a training example at origin t uses observations at times <= t only and its label is y[t + h];
* examples are assigned to train / validation / test by their **label** time, with an embargo of `gap`
  steps between cohorts so no window straddles a boundary;
* seasonal-naive, lagged ridge and a GRU (built by the graph compiler) are scored on exactly the same
  eligible origins; the GRU early-stops on validation only, and the model is chosen on validation.
"""

from __future__ import annotations

import csv
import io
from datetime import UTC, datetime, timedelta

import numpy as np

from .classical import ridge_fit, ridge_predict
from .errors import InputInvalid

MAX_POINTS = 50_000


def synthetic_series(n: int = 730, seed: int = 21, start: str = "2024-01-01") -> list[tuple[str, float]]:
    """Daily demand-like series: trend + weekly cycle + slow yearly wave + noise. Fully synthetic."""
    rng = np.random.default_rng(seed)
    t0 = datetime.fromisoformat(start).replace(tzinfo=UTC)
    t = np.arange(n)
    y = 100 + 0.05 * t + 12 * np.sin(2 * np.pi * t / 7) + 6 * np.cos(2 * np.pi * t / 7) \
        + 8 * np.sin(2 * np.pi * t / 365.25) + rng.normal(0, 2.0, n)
    return [((t0 + timedelta(days=int(i))).strftime("%Y-%m-%dT%H:%M:%SZ"), round(float(v), 3)) for i, v in zip(t, y)]


def series_csv(points: list[tuple[str, float]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["timestamp", "value"])
    w.writerows(points)
    return buf.getvalue()


def parse_series(text: str) -> tuple[np.ndarray, np.ndarray, int]:
    """Validate and return (epoch seconds, values, cadence seconds)."""
    rows = list(csv.reader(io.StringIO(text)))
    if not rows or [h.strip() for h in rows[0]] != ["timestamp", "value"]:
        raise InputInvalid("series CSV needs the header: timestamp,value")
    body = [r for r in rows[1:] if r]
    if len(body) < 30:
        raise InputInvalid("series needs at least 30 points")
    if len(body) > MAX_POINTS:
        raise InputInvalid(f"series has more than {MAX_POINTS} points")
    ts, vals = [], []
    for i, r in enumerate(body, start=2):
        if len(r) != 2:
            raise InputInvalid(f"line {i}: expected 2 fields")
        try:
            dt = datetime.fromisoformat(r[0].strip().replace("Z", "+00:00"))
        except ValueError as exc:
            raise InputInvalid(f"line {i}: bad timestamp {r[0]!r}") from exc
        if dt.tzinfo is None or dt.utcoffset() != timedelta(0):
            raise InputInvalid(f"line {i}: timestamps must be UTC (Z or +00:00)")
        try:
            v = float(r[1])
        except ValueError as exc:
            raise InputInvalid(f"line {i}: value {r[1]!r} is not a number (missing periods are rejected)") from exc
        if not np.isfinite(v):
            raise InputInvalid(f"line {i}: non-finite value")
        ts.append(dt.timestamp())
        vals.append(v)
    t = np.array(ts)
    d = np.diff(t)
    if np.any(d == 0):
        raise InputInvalid("duplicate timestamps")
    if np.any(d < 0):
        raise InputInvalid("timestamps are not sorted ascending")
    cadence = int(d[0])
    bad = np.nonzero(d != cadence)[0]
    if len(bad):
        raise InputInvalid(f"irregular cadence: step {int(d[bad[0]])} s after point {int(bad[0]) + 1}, "
                           f"expected {cadence} s; fill or resample the series before import")
    return t, np.array(vals), cadence


def make_windows(y: np.ndarray, lags: int, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """X[i] = y[o-lags+1 .. o], label = y[o+h] for every eligible origin o. Returns (X, labels, origins)."""
    if lags < 1 or horizon < 1:
        raise InputInvalid("lags and horizon must be >= 1")
    origins = np.arange(lags - 1, len(y) - horizon)
    if len(origins) == 0:
        raise InputInvalid("series too short for these lags and horizon")
    X = np.stack([y[o - lags + 1: o + 1] for o in origins])
    return X, y[origins + horizon], origins


def chronological_roles(origins: np.ndarray, horizon: int, n: int, fractions=(0.7, 0.15, 0.15),
                        gap: int | None = None) -> np.ndarray:
    """Assign each example a role by label time; drop examples inside the embargo around each cut."""
    gap = horizon if gap is None else gap
    label_t = origins + horizon
    cut1 = int(n * fractions[0])
    cut2 = int(n * (fractions[0] + fractions[1]))
    roles = np.full(len(origins), "", dtype=object)
    roles[label_t < cut1] = "train"
    roles[(label_t >= cut1 + gap) & (label_t < cut2)] = "validation"
    roles[label_t >= cut2 + gap] = "test"
    return roles


def check_no_leakage(origins: np.ndarray, roles: np.ndarray, lags: int, horizon: int) -> dict:
    """Independent check on the built windows. Training examples may only read (inputs and labels) points before
    every later cohort's first label, separated by the embargo. Later cohorts may read earlier history as
    inputs: at forecast time that history has already been observed."""
    tr = origins[roles == "train"]
    train_last_read = int((tr + horizon).max())
    out = {"train_last_index_read": train_last_read}
    for r in ("validation", "test"):
        o = origins[roles == r]
        first_label = int((o + horizon).min())
        out[r] = {"first_label_index": first_label, "embargo": first_label - train_last_read - 1,
                  "train_reads_this_cohort": bool(train_last_read >= first_label)}
    vt = origins[roles == "validation"]
    tt = origins[roles == "test"]
    out["validation_reads_test_labels"] = bool(int((vt + horizon).max()) >= int((tt + horizon).min()))
    out["ok"] = not (out["validation"]["train_reads_this_cohort"] or out["test"]["train_reads_this_cohort"]
                     or out["validation_reads_test_labels"])
    return out


def seasonal_naive(y: np.ndarray, origins: np.ndarray, horizon: int, season: int) -> np.ndarray:
    """Forecast for origin o at o+h is the last observed value one season before the target: y[o+h-season*k]
    with the smallest k that keeps the index <= o."""
    k = int(np.ceil(horizon / season))
    return y[origins + horizon - season * k]


def mape(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs((y - p) / np.where(y == 0, 1, y))) * 100)


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    e = p - y
    return {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))), "mape_pct": mape(y, p),
            "n": int(len(y))}


def gru_graph(hidden: int = 24) -> dict:
    return {"nodes": [{"id": "x", "op": "Input"},
                      {"id": "gru", "op": "GRU", "in": ["x"], "hidden_size": hidden},
                      {"id": "out", "op": "Linear", "in": ["gru"], "out_features": 1}],
            "output": "out", "head": "regression"}


def train_gru(Xtr, ytr, Xva, yva, seed: int, *, hidden: int = 24, epochs: int = 120, patience: int = 15,
              lr: float = 0.01, batch_size: int = 64):
    import torch
    from torch import nn

    from .graph import build_module

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    module, report = build_module(gru_graph(hidden), [Xtr.shape[1], 1], seed)
    opt = torch.optim.Adam(module.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)
    xtr = torch.tensor(Xtr[..., None], dtype=torch.float32)
    ttr = torch.tensor(ytr[:, None], dtype=torch.float32)
    xva = torch.tensor(Xva[..., None], dtype=torch.float32)
    tva = torch.tensor(yva[:, None], dtype=torch.float32)
    best, best_state, bad, history = float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        module.train()
        perm = torch.randperm(len(xtr), generator=gen)
        tot = 0.0
        for i in range(0, len(xtr), batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(module(xtr[b]), ttr[b])
            if not torch.isfinite(loss):
                raise InputInvalid(f"non-finite GRU loss at epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(module.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
        module.eval()
        with torch.no_grad():
            vl = float(loss_fn(module(xva), tva))
        history.append({"epoch": epoch, "train_loss": tot / len(xtr), "val_loss": vl})
        if vl < best - 1e-6:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in module.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    module.load_state_dict(best_state)
    module.eval()
    return module, report, history


def gru_predict(module, X: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        return module(torch.tensor(X[..., None], dtype=torch.float32)).numpy().reshape(-1).astype(np.float64)


def forecast_lab(text: str, *, lags: int = 28, horizon: int = 7, season: int = 7, seed: int = 3,
                 hidden: int = 24, epochs: int = 120) -> dict:
    t, y, cadence = parse_series(text)
    X, labels, origins = make_windows(y, lags, horizon)
    roles = chronological_roles(origins, horizon, len(y))
    leak = check_no_leakage(origins, roles, lags, horizon)
    if not leak["ok"]:
        raise InputInvalid("window construction would read training labels from a later cohort")
    idx = {r: np.nonzero(roles == r)[0] for r in ("train", "validation", "test")}
    # scale with training statistics only
    mu, sd = float(y[: int(len(y) * 0.7)].mean()), float(y[: int(len(y) * 0.7)].std()) or 1.0
    Xs, ls = (X - mu) / sd, (labels - mu) / sd
    preds: dict[str, np.ndarray] = {}
    preds["seasonal_naive"] = seasonal_naive(y, origins, horizon, season)
    rp = ridge_fit(Xs[idx["train"]], ls[idx["train"]], alpha=1.0)
    preds["lagged_ridge"] = ridge_predict(rp, Xs) * sd + mu
    module, graph_report, history = train_gru(Xs[idx["train"]], ls[idx["train"]], Xs[idx["validation"]],
                                              ls[idx["validation"]], seed, hidden=hidden, epochs=epochs)
    preds["gru"] = gru_predict(module, Xs) * sd + mu
    results = {name: {r: metrics(labels[idx[r]], p[idx[r]]) for r in ("validation", "test")}
               for name, p in preds.items()}
    chosen = min(results, key=lambda k: results[k]["validation"]["mae"])
    tail = idx["test"][-60:]
    iso = [datetime.fromtimestamp(float(t[o + horizon]), tz=UTC).strftime("%Y-%m-%d") for o in origins]
    return {
        "points": int(len(y)), "cadence_seconds": cadence, "lags": lags, "horizon": horizon, "season": season,
        "examples": {r: int(len(v)) for r, v in idx.items()},
        "embargo_steps": horizon, "leakage_check": leak,
        "timeline": {r: [iso[int(idx[r][0])], iso[int(idx[r][-1])]] for r in idx},
        "results": results, "chosen_on_validation": chosen,
        "gru": {"params": graph_report["params"], "epochs_run": len(history), "graph": "Input -> GRU -> Linear",
                "best_val_loss": min(h["val_loss"] for h in history)},
        "history": history,
        "plot": {"dates": [iso[int(i)] for i in tail], "actual": [round(float(labels[i]), 3) for i in tail],
                 **{k: [round(float(preds[k][i]), 3) for i in tail] for k in preds}},
        "_module": module,
    }
