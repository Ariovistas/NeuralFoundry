"""Training engines: a logistic baseline and the graph-compiled neural network (C05, C10).

Neural training is CPU-only and reproducible: Python, NumPy and PyTorch are seeded, shuffling uses an explicit
generator, the thread count is pinned, and every epoch ends with an atomic checkpoint holding the model,
optimizer, RNG states and early-stopping state. A resumed run continues from the last committed epoch and,
on the same machine and library versions, reproduces the uninterrupted run exactly.
"""

from __future__ import annotations

import io
import platform
import random
from pathlib import Path

import numpy as np

from .errors import Blocked, NonFinite
from .graph import build_module
from .util import atomic_write_bytes, sha256_json

CHECKPOINT = "checkpoint.pt"


class Interrupted(Exception):
    """Raised to simulate a crash after a committed epoch (used by `--stop-after-epoch` and tests)."""

    def __init__(self, epoch: int):
        super().__init__(f"worker stopped after epoch {epoch}")
        self.epoch = epoch


class Pruned(Exception):
    """Raised from an epoch hook when a search pruner stops an unpromising trial."""

    def __init__(self, epoch: int, reason: str):
        super().__init__(f"pruned after epoch {epoch}: {reason}")
        self.epoch = epoch
        self.reason = reason


def environment() -> dict:
    import sklearn
    import torch

    env = {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__.split("+")[0],
        "device": "cpu",
        "threads": 1,
        "deterministic": True,
    }
    env["environment_hash"] = sha256_json(env)
    return env


def _seed_all(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


# ----------------------------------------------------------------------------- logistic
def train_logistic(X: np.ndarray, y: np.ndarray, model: dict, seed: int) -> dict:
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(C=model["C"], max_iter=model["max_iter"], random_state=seed)
    clf.fit(X, y)
    coef = clf.coef_[0].astype(float).tolist()
    intercept = float(clf.intercept_[0])
    if not all(np.isfinite(coef)) or not np.isfinite(intercept):
        raise NonFinite("logistic fit produced non-finite coefficients")
    return {"kind": "logistic", "coef": coef, "intercept": intercept, "n_iter": int(clf.n_iter_[0])}


def logistic_logits(params: dict, X: np.ndarray) -> np.ndarray:
    return X.astype(np.float64) @ np.asarray(params["coef"]) + params["intercept"]


# ----------------------------------------------------------------------------- neural
def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def graph_logits(module, X: np.ndarray) -> np.ndarray:
    import torch

    module.eval()
    with torch.no_grad():
        return module(torch.from_numpy(X.astype(np.float32))).numpy().reshape(-1).astype(np.float64)


def _save_checkpoint(path: Path, state: dict) -> None:
    import torch

    buf = io.BytesIO()
    torch.save(state, buf)
    atomic_write_bytes(path, buf.getvalue())


def load_checkpoint(path: Path) -> dict:
    import torch

    # weights_only: tensors, dicts, lists and primitives only; nothing is unpickled as code
    return torch.load(path, map_location="cpu", weights_only=True)


def train_graph(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray, model: dict, seed: int,
                staging: Path, lineage: dict, *, stop_after_epoch: int | None = None, resume: bool = False,
                on_epoch=None) -> dict:
    import torch
    from torch import nn

    t = model["training"]
    _seed_all(seed)
    module, report = build_module(model["graph"], [Xtr.shape[1]], seed)
    opt = torch.optim.AdamW(module.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(seed)
    xtr = torch.from_numpy(Xtr.astype(np.float32))
    ytr_t = torch.from_numpy(ytr.astype(np.float32)).reshape(-1, 1)
    xva = torch.from_numpy(Xva.astype(np.float32))
    yva_t = torch.from_numpy(yva.astype(np.float32)).reshape(-1, 1)
    n = len(xtr)

    ckpt_path = staging / CHECKPOINT
    start_epoch = 1
    best = {"loss": float("inf"), "epoch": 0, "state": None}
    bad_epochs = 0
    history: list[dict] = []
    lineage_hash = sha256_json(lineage)
    if resume:
        if not ckpt_path.exists():
            raise Blocked("no committed checkpoint to resume from")
        ck = load_checkpoint(ckpt_path)
        if ck["lineage_hash"] != lineage_hash:
            raise Blocked("checkpoint lineage differs from this run (data, split, graph or environment changed); "
                          "start a new run instead")
        module.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        gen.set_state(ck["generator"])
        torch.set_rng_state(ck["torch_rng"])
        best = {"loss": ck["best_loss"], "epoch": ck["best_epoch"], "state": ck["best_state"]}
        bad_epochs = ck["bad_epochs"]
        history = [dict(zip(("epoch", "train_loss", "val_loss"), row)) for row in ck["history"]]
        start_epoch = ck["epoch"] + 1

    stopped = "epoch_budget"
    for epoch in range(start_epoch, t["epochs"] + 1):
        module.train()
        perm = torch.randperm(n, generator=gen)
        total = 0.0
        for i in range(0, n, t["batch_size"]):
            idx = perm[i:i + t["batch_size"]]
            opt.zero_grad()
            loss = loss_fn(module(xtr[idx]), ytr_t[idx])
            if not torch.isfinite(loss):
                raise NonFinite(f"non-finite training loss at epoch {epoch}")
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(module.parameters(), 5.0)
            if not torch.isfinite(grad_norm):
                raise NonFinite(f"non-finite gradient at epoch {epoch}")
            opt.step()
            total += loss.item() * len(idx)
        module.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(module(xva), yva_t))
        train_loss = total / n
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best["loss"] - t["min_delta"]:
            best = {"loss": val_loss, "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in module.state_dict().items()}}
            bad_epochs = 0
        else:
            bad_epochs += 1
        _save_checkpoint(ckpt_path, {
            "epoch": epoch, "model": module.state_dict(), "optimizer": opt.state_dict(),
            "generator": gen.get_state(), "torch_rng": torch.get_rng_state(),
            "best_loss": best["loss"], "best_epoch": best["epoch"], "best_state": best["state"],
            "bad_epochs": bad_epochs, "lineage_hash": lineage_hash,
            "history": [[h["epoch"], h["train_loss"], h["val_loss"]] for h in history],
        })
        if on_epoch:
            on_epoch(epoch, train_loss, val_loss)
        if stop_after_epoch is not None and epoch >= stop_after_epoch and epoch < t["epochs"]:
            raise Interrupted(epoch)
        if bad_epochs >= t["patience"]:
            stopped = "early_stopping"
            break

    module.load_state_dict(best["state"])
    module.eval()
    weights = io.BytesIO()
    torch.save(module.state_dict(), weights)
    return {"module": module, "graph_report": report, "history": history, "best_epoch": best["epoch"],
            "best_val_loss": best["loss"], "stopped": stopped, "weights": weights.getvalue()}


def load_graph_module(graph: dict, width: int, weights: bytes, seed: int):
    import torch

    torch.set_num_threads(1)  # same kernel path as training, so restored predictions match bit for bit
    module, _ = build_module(graph, [width], seed)
    state = torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True)
    module.load_state_dict(state)
    module.eval()
    return module

