"""Unsupervised clustering with seed-stability evidence (capability C06).

K-means runs on an explicitly unlabeled cohort: the target column is dropped and the same train-only
transform as supervised runs is fitted on the clustering rows. Reported: memberships, centroids (in the
transformed space and mapped back to original numeric units), inertia, a deterministic-sample silhouette,
seed stability (adjusted Rand index between seeds on the shared rows) and a 2-D PCA projection that is
clearly labelled as a visualisation. No accuracy is reported because there are no labels.
"""

from __future__ import annotations

import numpy as np

from .errors import InputInvalid

MAX_K = 20
SILHOUETTE_SAMPLE = 1500


def blobs(n_per: int = 150, centers: list[list[float]] | None = None, sd: float = 0.6, seed: int = 5):
    """Well-separated Gaussian blobs with known membership (the T06.1 fixture)."""
    centers = centers or [[0.0, 0.0, 0.0], [6.0, 6.0, 0.0], [0.0, 7.0, 6.0]]
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(c, sd, size=(n_per, len(c))) for c in centers])
    y = np.repeat(np.arange(len(centers)), n_per)
    order = rng.permutation(len(X))
    return X[order], y[order]


def kmeans(X: np.ndarray, k: int, seed: int, n_init: int = 10) -> dict:
    from sklearn.cluster import KMeans

    if not isinstance(k, int) or k < 1 or k > MAX_K:
        raise InputInvalid(f"k must be an integer in 1..{MAX_K}")
    if k > len(X):
        raise InputInvalid(f"k={k} is larger than the {len(X)} rows to cluster")
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)
    return {"labels": km.labels_.astype(int), "centroids": km.cluster_centers_, "inertia": float(km.inertia_),
            "iterations": int(km.n_iter_)}


def silhouette(X: np.ndarray, labels: np.ndarray, seed: int = 0) -> dict:
    from sklearn.metrics import silhouette_score

    k = len(np.unique(labels))
    if k < 2:
        return {"value": None, "reason": "silhouette is undefined for a single cluster"}
    if k >= len(X):
        return {"value": None, "reason": "silhouette is undefined when every point is its own cluster"}
    if np.allclose(X, X[0]):
        return {"value": None, "reason": "all points are identical"}
    n = min(len(X), SILHOUETTE_SAMPLE)
    value = silhouette_score(X, labels, sample_size=n if n < len(X) else None, random_state=seed)
    return {"value": float(value), "sample": n, "method": "exact" if n == len(X) else "deterministic sample"}


def pca_2d(X: np.ndarray) -> dict:
    Xc = X - X.mean(axis=0)
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    comps = vt[:2]
    var = (s ** 2) / max((s ** 2).sum(), 1e-300)
    return {"points": Xc @ comps.T, "explained_variance": [float(v) for v in var[:2]],
            "note": "PCA projection fitted on the clustering rows, for display only"}


def stability(X: np.ndarray, k: int, seeds: list[int]) -> dict:
    from sklearn.metrics import adjusted_rand_score

    runs = [kmeans(X, k, s)["labels"] for s in seeds]
    aris = [adjusted_rand_score(runs[0], r) for r in runs[1:]]
    return {"seeds": seeds, "ari_vs_first": [float(a) for a in aris],
            "min_ari": float(min(aris)) if aris else None,
            "same_seed_repeat_identical": bool(np.array_equal(kmeans(X, k, seeds[0])["labels"], runs[0]))}


def sweep(X: np.ndarray, ks: list[int], seed: int) -> list[dict]:
    out = []
    for k in ks:
        r = kmeans(X, k, seed)
        out.append({"k": k, "inertia": r["inertia"], "silhouette": silhouette(X, r["labels"], seed)["value"]})
    return out


def cluster_report(X: np.ndarray, k: int, seed: int, *, ks: list[int] | None = None,
                   feature_names: list[str] | None = None, max_points: int = 600) -> dict:
    r = kmeans(X, k, seed)
    sizes = np.bincount(r["labels"], minlength=k).tolist()
    proj = pca_2d(X)
    rng = np.random.default_rng(seed)
    show = np.sort(rng.choice(len(X), size=min(max_points, len(X)), replace=False))
    return {
        "k": k,
        "rows": int(len(X)),
        "sizes": sizes,
        "inertia": r["inertia"],
        "silhouette": silhouette(X, r["labels"], seed),
        "stability": stability(X, k, [seed, seed + 1, seed + 2, seed + 3]),
        "sweep": sweep(X, ks or list(range(2, 7)), seed),
        "centroids": [[round(float(v), 4) for v in c] for c in r["centroids"]],
        "feature_names": feature_names or [f"f{i}" for i in range(X.shape[1])],
        "projection": {"points": [[round(float(a), 4), round(float(b), 4), int(lab)]
                                  for (a, b), lab in zip(proj["points"][show], r["labels"][show])],
                       "explained_variance": proj["explained_variance"], "note": proj["note"]},
        "labels": r["labels"],
        "caution": "clusters are groupings in feature space; they are not real categories or causes",
    }
