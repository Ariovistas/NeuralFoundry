"""Classical supervised models with data-only persistence (capability C05).

scikit-learn fits the estimators inside the trusted workspace, but nothing is ever pickled. A fitted tree or
forest is written as plain arrays (children, split feature, threshold, leaf probability and node cover),
validated on load and evaluated with a bounded NumPy traversal. Reconstruction is checked against the native
estimator before the artifact is accepted, so the stored JSON is the model, not a description of it.

Binary classification:  majority baseline, decision tree, random forest (logistic lives in train.py).
Regression (lab):       mean baseline, closed-form ridge, regression tree.
"""

from __future__ import annotations

import numpy as np

from .errors import Corrupt, InputInvalid, NonFinite

LIMITS = {"max_depth": (1, 16), "n_estimators": (1, 300), "min_samples_leaf": (1, 1000)}
MAX_NODES_PER_TREE = 20_000
PARITY_TOL = 1e-9
PROB_CLIP = 1e-6


def _check_int(model: dict, key: str) -> int:
    lo, hi = LIMITS[key]
    val = model[key]
    if not isinstance(val, int) or isinstance(val, bool) or not (lo <= val <= hi):
        raise InputInvalid(f"{model['kind']}: {key} must be an integer in {lo}..{hi}, got {val!r}")
    return val


def validate_params(model: dict) -> dict:
    """Reject invalid hyper-parameters before any worker or allocation (plan T05.3)."""
    kind = model.get("kind")
    if kind == "majority":
        return {"kind": "majority"}
    if kind == "tree":
        m = {"kind": "tree", "max_depth": 5, "min_samples_leaf": 5, **model}
        _check_int(m, "max_depth")
        _check_int(m, "min_samples_leaf")
        return m
    if kind == "forest":
        m = {"kind": "forest", "n_estimators": 60, "max_depth": 7, "min_samples_leaf": 3,
             "max_features": "sqrt", **model}
        for k in ("n_estimators", "max_depth", "min_samples_leaf"):
            _check_int(m, k)
        if m["max_features"] not in ("sqrt", "log2", 1.0):
            raise InputInvalid("forest: max_features must be 'sqrt', 'log2' or 1.0")
        return m
    raise InputInvalid(f"unknown classical model kind {kind!r}")


# --------------------------------------------------------------------------- export / load
def export_tree(est, positive_index: int = 1, *, regression: bool = False) -> dict:
    t = est.tree_
    if t.node_count > MAX_NODES_PER_TREE:
        raise InputInvalid(f"tree has {t.node_count} nodes; the limit is {MAX_NODES_PER_TREE}")
    if regression:
        value = t.value[:, 0, 0].astype(float)
    else:
        v = t.value[:, 0, :].astype(float)
        value = v[:, positive_index] / np.maximum(v.sum(axis=1), 1e-300)
    return {
        "left": t.children_left.astype(int).tolist(),
        "right": t.children_right.astype(int).tolist(),
        "feature": t.feature.astype(int).tolist(),
        "threshold": [float(x) for x in t.threshold],
        "value": [float(x) for x in value],
        "cover": [float(x) for x in t.weighted_n_node_samples],
    }


def validate_tree(tree: dict, n_features: int) -> None:
    keys = ("left", "right", "feature", "threshold", "value", "cover")
    if any(k not in tree for k in keys):
        raise Corrupt(f"tree record needs {keys}")
    n = len(tree["left"])
    if n == 0 or n > MAX_NODES_PER_TREE or any(len(tree[k]) != n for k in keys):
        raise Corrupt("tree arrays are empty, too large or of different lengths")
    for i in range(n):
        lft, rgt = tree["left"][i], tree["right"][i]
        if lft == -1:
            if rgt != -1:
                raise Corrupt(f"node {i}: half a leaf")
            continue
        # children always come after their parent: this rules out cycles and bounds the traversal
        if not (i < lft < n and i < rgt < n):
            raise Corrupt(f"node {i}: child index out of order or range")
        if not (0 <= tree["feature"][i] < n_features):
            raise Corrupt(f"node {i}: split feature {tree['feature'][i]} out of range")
        if not np.isfinite(tree["threshold"][i]):
            raise Corrupt(f"node {i}: non-finite threshold")
    if not all(np.isfinite(tree["value"])):
        raise Corrupt("non-finite leaf value")


def tree_depth(tree: dict) -> int:
    depth = [0] * len(tree["left"])
    for i in range(len(depth)):
        if tree["left"][i] != -1:
            depth[tree["left"][i]] = depth[tree["right"][i]] = depth[i] + 1
    return max(depth)


def tree_predict(tree: dict, X: np.ndarray) -> np.ndarray:
    """Vectorised traversal with at most depth+1 steps. Matches scikit-learn's `x <= threshold` rule."""
    left = np.asarray(tree["left"])
    right = np.asarray(tree["right"])
    feat = np.asarray(tree["feature"])
    thr = np.asarray(tree["threshold"], dtype=np.float64)
    val = np.asarray(tree["value"], dtype=np.float64)
    Xd = X.astype(np.float32).astype(np.float64)
    node = np.zeros(len(X), dtype=np.int64)
    rows = np.arange(len(X))
    for _ in range(tree_depth(tree) + 1):
        internal = left[node] != -1
        if not internal.any():
            break
        f = np.where(internal, feat[node], 0)
        go_left = Xd[rows, f] <= thr[node]
        node = np.where(internal, np.where(go_left, left[node], right[node]), node)
    return val[node]


def validate_model(params: dict, n_features: int) -> None:
    if params.get("kind") == "majority":
        if not (0.0 <= params["prior"] <= 1.0):
            raise Corrupt("majority prior out of range")
        return
    if params.get("kind") not in ("tree", "forest") or not params.get("trees"):
        raise Corrupt("classical model record has no trees")
    if params.get("n_features") != n_features:
        raise Corrupt(f"model expects {params.get('n_features')} features, transform gives {n_features}")
    for t in params["trees"]:
        validate_tree(t, n_features)


def predict_proba(params: dict, X: np.ndarray) -> np.ndarray:
    if params["kind"] == "majority":
        return np.full(len(X), params["prior"], dtype=np.float64)
    out = np.zeros(len(X), dtype=np.float64)
    for t in params["trees"]:
        out += tree_predict(t, X)
    return out / len(params["trees"])


def prob_to_logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, PROB_CLIP, 1 - PROB_CLIP)
    return np.log(q / (1 - q))


def classical_logits(params: dict, X: np.ndarray) -> np.ndarray:
    return prob_to_logit(predict_proba(params, X))


# --------------------------------------------------------------------------- training
def train_classical(X: np.ndarray, y: np.ndarray, model: dict, seed: int, X_check: np.ndarray | None = None) -> dict:
    m = validate_params(model)
    if len(np.unique(y)) < 2:
        raise InputInvalid("training rows contain a single class")
    if m["kind"] == "majority":
        prior = float(y.mean())
        return {"kind": "majority", "prior": prior, "majority_class": int(prior >= 0.5),
                "train_rows": int(len(y)), "params": 1}
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier

    if m["kind"] == "tree":
        est = DecisionTreeClassifier(max_depth=m["max_depth"], min_samples_leaf=m["min_samples_leaf"],
                                     random_state=seed)
        est.fit(X, y)
        estimators = [est]
    else:
        est = RandomForestClassifier(n_estimators=m["n_estimators"], max_depth=m["max_depth"],
                                     min_samples_leaf=m["min_samples_leaf"], max_features=m["max_features"],
                                     random_state=seed, n_jobs=1)
        est.fit(X, y)
        estimators = est.estimators_
    pos = list(est.classes_).index(1)
    trees = [export_tree(e, pos) for e in estimators]
    params = {"kind": m["kind"], "n_features": int(X.shape[1]), "trees": trees,
              "hyperparameters": {k: v for k, v in m.items() if k != "kind"},
              "train_rows": int(len(y)), "params": int(sum(len(t["left"]) for t in trees)),
              "max_depth_reached": int(max(tree_depth(t) for t in trees)),
              "persistence": "data-only node arrays (no pickle)"}
    validate_model(params, X.shape[1])
    # the stored arrays must reproduce the native estimator before they are accepted
    check = X if X_check is None else np.vstack([X, X_check])
    native = est.predict_proba(check)[:, pos]
    ours = predict_proba(params, check)
    diff = float(np.max(np.abs(native - ours)))
    if not np.isfinite(diff) or diff > PARITY_TOL:
        raise NonFinite(f"reconstructed forest differs from the native estimator by {diff:.2e}")
    params["reconstruction_max_diff"] = diff
    return params


# --------------------------------------------------------------------------- regression lab
def ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float = 1e-3) -> dict:
    """Closed-form ridge with an unpenalised intercept (centred solve)."""
    xm, ym = X.mean(axis=0), y.mean()
    Xc, yc = X - xm, y - ym
    A = Xc.T @ Xc + alpha * np.eye(X.shape[1])
    coef = np.linalg.solve(A, Xc.T @ yc)
    return {"kind": "ridge", "coef": coef.tolist(), "intercept": float(ym - xm @ coef), "alpha": alpha}


def ridge_predict(params: dict, X: np.ndarray) -> np.ndarray:
    return X @ np.asarray(params["coef"]) + params["intercept"]


def regression_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - y
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "r2": None if ss_tot == 0 else float(1 - np.sum(err ** 2) / ss_tot), "n": int(len(y))}


def regression_fixture(n: int = 1200, seed: int = 11) -> tuple[np.ndarray, np.ndarray, dict]:
    """y = 4 + 3*x0 - 2*x1 + 0.5*x2 + 0*x3 + N(0, 0.3). x3 is pure noise."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    truth = {"intercept": 4.0, "coef": [3.0, -2.0, 0.5, 0.0], "noise_sd": 0.3}
    y = truth["intercept"] + X @ np.array(truth["coef"]) + rng.normal(0, truth["noise_sd"], n)
    return X, y, truth


def regression_lab(n: int = 1200, seed: int = 11) -> dict:
    """Mean baseline vs ridge vs regression tree on a fixture with known coefficients (plan T05.2)."""
    from sklearn.tree import DecisionTreeRegressor

    X, y, truth = regression_fixture(n, seed)
    rng = np.random.default_rng(seed + 1)
    order = rng.permutation(n)
    tr, va = order[: int(0.7 * n)], order[int(0.7 * n):]
    mean_pred = np.full(len(va), y[tr].mean())
    ridge = ridge_fit(X[tr], y[tr])
    reg = DecisionTreeRegressor(max_depth=6, min_samples_leaf=10, random_state=seed).fit(X[tr], y[tr])
    tree = export_tree(reg, regression=True)
    validate_tree(tree, X.shape[1])
    tree_va = tree_predict(tree, X[va])
    if float(np.max(np.abs(tree_va - reg.predict(X[va])))) > PARITY_TOL:
        raise NonFinite("regression tree reconstruction mismatch")
    coef_err = float(np.max(np.abs(np.array(ridge["coef"]) - np.array(truth["coef"]))))
    return {
        "truth": truth,
        "ridge": {"coef": [round(c, 4) for c in ridge["coef"]], "intercept": round(ridge["intercept"], 4),
                  "max_coef_error": coef_err},
        "validation": {"mean_baseline": regression_metrics(y[va], mean_pred),
                       "ridge": regression_metrics(y[va], ridge_predict(ridge, X[va])),
                       "tree": regression_metrics(y[va], tree_va)},
        "rows": {"train": int(len(tr)), "validation": int(len(va))},
        "tree_nodes": len(tree["left"]),
    }
