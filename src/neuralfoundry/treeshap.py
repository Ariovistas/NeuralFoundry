"""Exact path-dependent TreeSHAP for the data-only tree records (capability C14).

This is the polynomial-time algorithm of Lundberg et al. (2018, "Consistent individualized feature attribution
for tree ensembles", Algorithm 2), written against NeuralFoundry's own node arrays. The output scale is the
tree's raw output: the positive-class probability for classifiers. For every explained row

    base_value + sum(phi) == model probability          (additivity, checked and reported)

The background is the training cover stored in each node, so no validation or test rows influence it.
Encoded columns are summed back to their source field (one-hot levels -> `contract`, and so on).
Explanations are associations in the model, not causal effects.
"""

from __future__ import annotations

import numpy as np

from .errors import InputInvalid, UnsupportedModel

MAX_ROWS = 500
MAX_TREES = 300
ADDITIVITY_TOL = 1e-6


class _Elem:
    __slots__ = ("d", "o", "w", "z")

    def __init__(self, d: int, z: float, o: float, w: float):
        self.d, self.z, self.o, self.w = d, z, o, w

    def copy(self) -> _Elem:
        return _Elem(self.d, self.z, self.o, self.w)


def _extend(m: list[_Elem], pz: float, po: float, pi: int) -> list[_Elem]:
    m = [e.copy() for e in m]
    depth = len(m)
    m.append(_Elem(pi, pz, po, 1.0 if depth == 0 else 0.0))
    for i in range(depth - 1, -1, -1):
        m[i + 1].w += po * m[i].w * (i + 1) / (depth + 1)
        m[i].w = pz * m[i].w * (depth - i) / (depth + 1)
    return m


def _unwind(m: list[_Elem], idx: int) -> list[_Elem]:
    m = [e.copy() for e in m]
    depth = len(m) - 1
    one, zero = m[idx].o, m[idx].z
    nxt = m[depth].w
    for i in range(depth - 1, -1, -1):
        if one != 0:
            tmp = m[i].w
            m[i].w = nxt * (depth + 1) / ((i + 1) * one)
            nxt = tmp - m[i].w * zero * (depth - i) / (depth + 1)
        else:
            m[i].w = m[i].w * (depth + 1) / (zero * (depth - i))
    for i in range(idx, depth):
        m[i].d, m[i].z, m[i].o = m[i + 1].d, m[i + 1].z, m[i + 1].o
    return m[:depth]


def _unwound_sum(m: list[_Elem], idx: int) -> float:
    depth = len(m) - 1
    one, zero = m[idx].o, m[idx].z
    nxt = m[depth].w
    total = 0.0
    if one != 0:
        for i in range(depth - 1, -1, -1):
            tmp = nxt / ((i + 1) * one)
            total += tmp
            nxt = m[i].w - tmp * zero * (depth - i)
    else:
        for i in range(depth - 1, -1, -1):
            total += m[i].w / (zero * (depth - i))
    return total * (depth + 1)


def tree_shap_row(tree: dict, x: np.ndarray, n_features: int) -> np.ndarray:
    left, right, feat = tree["left"], tree["right"], tree["feature"]
    thr, val, cover = tree["threshold"], tree["value"], tree["cover"]
    phi = np.zeros(n_features)
    xd = x.astype(np.float32).astype(np.float64)

    def recurse(j: int, m: list[_Elem], pz: float, po: float, pi: int) -> None:
        m = _extend(m, pz, po, pi)
        if left[j] == -1:
            for i in range(1, len(m)):
                w = _unwound_sum(m, i)
                phi[m[i].d] += w * (m[i].o - m[i].z) * val[j]
            return
        d = feat[j]
        hot, cold = (left[j], right[j]) if xd[d] <= thr[j] else (right[j], left[j])
        iz = io = 1.0
        k = next((i for i in range(1, len(m)) if m[i].d == d), None)
        if k is not None:
            iz, io = m[k].z, m[k].o
            m = _unwind(m, k)
        recurse(hot, m, iz * cover[hot] / cover[j], io, d)
        recurse(cold, m, iz * cover[cold] / cover[j], 0.0, d)

    recurse(0, [], 1.0, 1.0, -1)
    return phi


def expected_value(tree: dict) -> float:
    """Cover-weighted mean leaf value: the prediction with no feature known."""
    leaves = [i for i, lft in enumerate(tree["left"]) if lft == -1]
    c = np.array([tree["cover"][i] for i in leaves])
    v = np.array([tree["value"][i] for i in leaves])
    return float((c * v).sum() / c.sum())


def explain(params: dict, X: np.ndarray, groups: dict[str, list[int]] | None = None,
            feature_names: list[str] | None = None) -> dict:
    """SHAP values for up to MAX_ROWS rows. Returns per-row attributions, a global summary and an
    additivity check. Raises UnsupportedModel for anything that is not a tree ensemble."""
    if params.get("kind") not in ("tree", "forest"):
        raise UnsupportedModel(f"TreeSHAP needs a tree or forest, not {params.get('kind')!r}; "
                               "use permutation importance for this model")
    if len(X) > MAX_ROWS:
        raise InputInvalid(f"explanation budget is {MAX_ROWS} rows; got {len(X)}")
    if len(params["trees"]) > MAX_TREES:
        raise InputInvalid(f"explanation budget is {MAX_TREES} trees")
    nf = params["n_features"]
    trees = params["trees"]
    phi = np.zeros((len(X), nf))
    for t in trees:
        for r in range(len(X)):
            phi[r] += tree_shap_row(t, X[r], nf)
    phi /= len(trees)
    base = float(np.mean([expected_value(t) for t in trees]))
    from .classical import predict_proba

    pred = predict_proba(params, X)
    gap = float(np.max(np.abs(base + phi.sum(axis=1) - pred))) if len(X) else 0.0
    out = {"output": "probability of the positive class", "base_value": base, "rows": int(len(X)),
           "additivity_max_gap": gap, "additivity_ok": gap <= ADDITIVITY_TOL,
           "background": "training cover stored in the tree nodes (path-dependent)",
           "algorithm": "exact path-dependent TreeSHAP (Lundberg et al. 2018, Algorithm 2)"}
    if groups:
        names = sorted(groups)
        G = np.stack([phi[:, groups[g]].sum(axis=1) for g in names], axis=1)
    else:
        names = feature_names or [f"f{i}" for i in range(nf)]
        G = phi
    order = np.argsort(-np.abs(G).mean(axis=0))
    out["global"] = [{"feature": names[i], "mean_abs_shap": float(np.abs(G[:, i]).mean()),
                      "mean_shap": float(G[:, i].mean())} for i in order]
    out["features"] = names
    out["values"] = G
    out["prediction"] = pred
    return out


def brute_force_shap(tree: dict, x: np.ndarray, n_features: int) -> np.ndarray:
    """Exponential reference used by the tests: exact Shapley values of the path-dependent conditional
    expectation. Only for tiny feature counts."""
    from itertools import combinations
    from math import factorial

    xd = x.astype(np.float32).astype(np.float64)

    def value(S: frozenset) -> float:
        def walk(j: int) -> float:
            if tree["left"][j] == -1:
                return tree["value"][j]
            d = tree["feature"][j]
            lft, rgt = tree["left"][j], tree["right"][j]
            if d in S:
                return walk(lft if xd[d] <= tree["threshold"][j] else rgt)
            c = tree["cover"]
            return (c[lft] * walk(lft) + c[rgt] * walk(rgt)) / c[j]
        return walk(0)

    phi = np.zeros(n_features)
    feats = list(range(n_features))
    for i in feats:
        others = [f for f in feats if f != i]
        for k in range(len(others) + 1):
            for S in combinations(others, k):
                w = factorial(k) * factorial(n_features - k - 1) / factorial(n_features)
                phi[i] += w * (value(frozenset(S) | {i}) - value(frozenset(S)))
    return phi
