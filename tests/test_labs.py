"""Clustering, chronological forecasting and the image pipeline (plan T07, T08)."""
import numpy as np
import pytest

from neuralfoundry import cluster, forecast, images
from neuralfoundry.errors import InputInvalid


# ------------------------------------------------------------------ clustering
@pytest.fixture(scope="module")
def blob_data():
    return cluster.blobs(n_per=60, seed=2)


def _X(b):
    return b[0] if isinstance(b, tuple) else b


def test_kmeans_recovers_blobs(blob_data):
    X = _X(blob_data)
    r = cluster.kmeans(X, 3, seed=0)
    assert sorted(np.bincount(r["labels"]).tolist()) == [60, 60, 60]


def test_kmeans_is_seed_deterministic(blob_data):
    X = _X(blob_data)
    assert np.array_equal(cluster.kmeans(X, 3, 5)["labels"], cluster.kmeans(X, 3, 5)["labels"])


@pytest.mark.parametrize("k", [0, -1, 21, 2.5, "3"])
def test_kmeans_rejects_bad_k(blob_data, k):
    with pytest.raises(InputInvalid):
        cluster.kmeans(_X(blob_data), k, 0)


def test_kmeans_k_larger_than_rows():
    with pytest.raises(InputInvalid, match="larger"):
        cluster.kmeans(np.zeros((3, 2)), 4, 0)


def test_silhouette_degenerate_cases():
    X = np.random.default_rng(0).normal(size=(10, 2))
    assert cluster.silhouette(X, np.zeros(10, dtype=int))["value"] is None
    assert cluster.silhouette(X, np.arange(10))["value"] is None
    assert cluster.silhouette(np.ones((10, 2)), np.array([0, 1] * 5))["reason"] == "all points are identical"


def test_silhouette_high_for_separated_blobs(blob_data):
    X = _X(blob_data)
    s = cluster.silhouette(X, cluster.kmeans(X, 3, 0)["labels"])
    assert s["value"] > 0.7 and s["method"] == "exact"


def test_silhouette_samples_large_inputs():
    X = np.random.default_rng(1).normal(size=(cluster.SILHOUETTE_SAMPLE + 100, 2))
    lab = (X[:, 0] > 0).astype(int)
    s = cluster.silhouette(X, lab, seed=3)
    assert s["method"] == "deterministic sample" and s == cluster.silhouette(X, lab, seed=3)


def test_pca_projection_explains_variance(blob_data):
    p = cluster.pca_2d(_X(blob_data))
    assert p["points"].shape[1] == 2 and 0.9 < sum(p["explained_variance"]) <= 1.0 + 1e-9


def test_stability_and_sweep_pick_three(blob_data):
    X = _X(blob_data)
    st = cluster.stability(X, 3, [1, 2, 3])
    assert st["min_ari"] > 0.99 and st["same_seed_repeat_identical"]
    sw = cluster.sweep(X, [2, 3, 4, 5], 0)
    assert max(sw, key=lambda r: r["silhouette"])["k"] == 3


def test_cluster_report_shape(blob_data):
    rep = cluster.cluster_report(_X(blob_data), 3, 0, max_points=50)
    assert len(rep["projection"]["points"]) == 50 and sum(rep["sizes"]) == rep["rows"]
    assert "not real categories" in rep["caution"]


# ------------------------------------------------------------------ forecasting
def _csv(rows):
    return "timestamp,value\n" + "\n".join(f"{t},{v}" for t, v in rows) + "\n"


@pytest.fixture(scope="module")
def series():
    return forecast.synthetic_series(n=200, seed=1)


def test_series_round_trip(series):
    t, y, cad = forecast.parse_series(forecast.series_csv(series))
    assert cad == 86400 and len(y) == 200 and np.all(np.diff(t) == 86400)


@pytest.mark.parametrize("mutate, msg", [
    (lambda r: [("2024-01-01", 1.0)] + r[1:], "UTC"),
    (lambda r: r[:5] + [(r[4][0], 9.0)] + r[6:], "duplicate"),
    (lambda r: [r[1], r[0]] + r[2:], "sorted"),
    (lambda r: r[:10] + r[11:], "irregular"),
    (lambda r: r[:3] + [(r[3][0], "")] + r[4:], "not a number"),
    (lambda r: r[:3] + [(r[3][0], "inf")] + r[4:], "non-finite"),
    (lambda r: r[:3] + [("yesterday", 1.0)] + r[4:], "bad timestamp"),
    (lambda r: r[:20], "at least 30"),
])
def test_parse_series_rejects(series, mutate, msg):
    with pytest.raises(InputInvalid, match=msg):
        forecast.parse_series(_csv(mutate(list(series))))


def test_parse_series_header_required(series):
    with pytest.raises(InputInvalid, match="header"):
        forecast.parse_series(_csv(series).replace("timestamp,value", "time,y"))


def test_parse_series_accepts_plus_zero_offset(series):
    rows = [(t.replace("Z", "+00:00"), v) for t, v in series[:40]]
    assert len(forecast.parse_series(_csv(rows))[1]) == 40


def test_windows_layout():
    y = np.arange(20, dtype=float)
    X, lab, o = forecast.make_windows(y, lags=3, horizon=2)
    assert X[0].tolist() == [0, 1, 2] and lab[0] == 4 and o[0] == 2
    assert np.all(lab == o + 2)


@pytest.mark.parametrize("lags, horizon", [(0, 1), (1, 0), (15, 10)])
def test_windows_reject_bad_shapes(lags, horizon):
    with pytest.raises(InputInvalid):
        forecast.make_windows(np.arange(20, dtype=float), lags, horizon)


def test_roles_are_chronological_with_embargo():
    y = np.arange(300, dtype=float)
    _, _, o = forecast.make_windows(y, 14, 7)
    roles = forecast.chronological_roles(o, 7, 300)
    lt = o + 7
    assert lt[roles == "train"].max() < lt[roles == "validation"].min() - 7 + 1
    assert lt[roles == "validation"].max() < lt[roles == "test"].min()
    assert (roles == "").sum() > 0  # embargoed examples are dropped
    leak = forecast.check_no_leakage(o, roles, 14, 7)
    assert leak["ok"] and leak["validation"]["embargo"] >= 7


def test_leakage_check_catches_a_shuffled_split():
    y = np.arange(300, dtype=float)
    _, _, o = forecast.make_windows(y, 14, 7)
    roles = np.array(["train", "validation", "test"] * (len(o) // 3 + 1), dtype=object)[: len(o)]
    assert not forecast.check_no_leakage(o, roles, 14, 7)["ok"]


def test_seasonal_naive_and_metrics():
    y = np.tile(np.arange(7, dtype=float), 10) + 10
    _, lab, o = forecast.make_windows(y, 7, 3)
    p = forecast.seasonal_naive(y, o, 3, 7)
    assert forecast.metrics(lab, p)["mae"] == 0
    m = forecast.metrics(np.array([10.0, 20.0]), np.array([11.0, 18.0]))
    assert m["mae"] == 1.5 and m["n"] == 2 and abs(m["mape_pct"] - 10.0) < 1e-9


def test_forecast_lab_small_run(series):
    out = forecast.forecast_lab(forecast.series_csv(forecast.synthetic_series(n=260, seed=4)), lags=14,
                                horizon=3, epochs=8)
    assert out["leakage_check"]["ok"]
    assert set(out["results"]) == {"seasonal_naive", "lagged_ridge", "gru"}
    assert out["chosen_on_validation"] in out["results"]
    assert out["results"]["lagged_ridge"]["test"]["mae"] < 2 * out["results"]["seasonal_naive"]["test"]["mae"]


# ------------------------------------------------------------------ images
@pytest.fixture(scope="module")
def shapes(tmp_path_factory):
    return images.write_shapes_fixture(tmp_path_factory.mktemp("img"), per_class=12, seed=3, duplicates=2)


def test_fixture_and_manifest(shapes):
    m = images.read_manifest(shapes)
    assert m["classes"] == images.CLASSES and len(m["X"]) == 38 and m["X"].shape[1:] == (24, 24, 3)
    assert not m["rejected"]


def test_manifest_rejects_escape_missing_and_bad_magic(shapes, tmp_path):
    d = shapes.parent
    (d / "img" / "fake.png").write_bytes(b"MZ\x90\x00not an image")
    (d / "img" / "trunc.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    text = shapes.read_text() + "../outside.png,circle,x1\nimg/nope.png,circle,x2\nimg/fake.png,square,x3\nimg/trunc.png,square,x4\n"
    (d / "m2.csv").write_text(text)
    m = images.read_manifest(d / "m2.csv")
    reasons = {r["path"]: r["reason"] for r in m["rejected"]}
    assert "escapes" in reasons["../outside.png"] and "not found" in reasons["img/nope.png"]
    assert "not a PNG" in reasons["img/fake.png"] and "cannot decode" in reasons["img/trunc.png"]
    assert len(m["X"]) == 38


def test_manifest_header_and_labels(tmp_path):
    (tmp_path / "m.csv").write_text("file,label\n")
    with pytest.raises(InputInvalid, match="header"):
        images.read_manifest(tmp_path / "m.csv")


def test_pixel_cap(tmp_path, monkeypatch):
    p = tmp_path / "big.png"
    p.write_bytes(images.to_png(np.zeros((40, 40, 3))))
    monkeypatch.setattr(images, "MAX_PIXELS", 100)
    with pytest.raises(InputInvalid, match="pixel cap"):
        images.load_image(p)


def test_group_split_keeps_groups_together():
    groups = [f"g{i // 3}" for i in range(60)]
    roles = images.group_split(groups, seed=1)
    for g in set(groups):
        assert len({roles[i] for i, x in enumerate(groups) if x == g}) == 1
    assert set(roles) == {"train", "validation", "test"}


def test_duplicate_audit_and_repair():
    hashes = ["a", "b", "a", "c"]
    roles = np.array(["train", "test", "test", "validation"], dtype=object)
    audit = images.duplicate_audit(hashes, roles, ["x", "y", "z", "w"])
    assert audit["status"] == "warn" and audit["identical_files"] == 1
    fixed = images.resolve_duplicates(hashes, roles)
    assert fixed[2] == "train" and images.duplicate_audit(hashes, fixed, ["x", "y", "z", "w"])["status"] == "pass"


def test_augment_is_seeded_and_label_preserving_shape():
    import torch

    batch = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).reshape(2, 3, 4, 4)
    a = images.augment(batch, torch.Generator().manual_seed(1))
    b = images.augment(batch, torch.Generator().manual_seed(1))
    assert torch.equal(a, b) and a.shape == batch.shape
    assert torch.equal(a.sum(dim=(2, 3)).sort().values, batch.sum(dim=(2, 3)).sort().values)


def test_confusion_counts():
    assert images.confusion(np.array([0, 1, 1, 2]), np.array([0, 1, 2, 2]), 3) == [[1, 0, 0], [0, 1, 1], [0, 0, 1]]


def test_cnn_graph_compiles():
    from neuralfoundry.graph import analyze

    a = analyze(images.cnn_graph(3), [3, 24, 24])
    assert a["output_shape"] == ["N", 3] and a["params"] > 1000
