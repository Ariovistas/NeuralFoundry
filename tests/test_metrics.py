import numpy as np
import pytest
from sklearn import metrics as skm

from neuralfoundry.metrics import average_precision, brier, classification_report, jsd, log_loss, paired_bootstrap, roc_auc


@pytest.fixture()
def data():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p = np.clip(0.3 * y + rng.random(400) * 0.7, 0, 1).round(2)  # ties on purpose
    return y, p


def test_metrics_agree_with_independent_implementation(data):
    y, p = data
    assert roc_auc(y, p) == pytest.approx(skm.roc_auc_score(y, p))
    assert average_precision(y, p) == pytest.approx(skm.average_precision_score(y, p))
    assert log_loss(y, p) == pytest.approx(skm.log_loss(y, np.clip(p, 1e-15, 1 - 1e-15)))
    assert brier(y, p) == pytest.approx(skm.brier_score_loss(y, p))
    r = classification_report(y, p)
    pred = (p >= 0.5).astype(int)
    assert r["confusion_matrix"] == skm.confusion_matrix(y, pred, labels=[0, 1]).tolist()
    assert r["macro_f1"] == pytest.approx(skm.f1_score(y, pred, average="macro"))
    assert r["balanced_accuracy"] == pytest.approx(skm.balanced_accuracy_score(y, pred))


def test_undefined_values_are_none_not_invented():
    y = np.zeros(10, dtype=int)
    p = np.linspace(0, 1, 10)
    assert roc_auc(y, p) is None and average_precision(y, p) is None
    r = classification_report(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4]))
    assert r["per_class"]["1"]["precision"] is None and r["macro_f1"] is None


def test_jsd_oracles():
    assert jsd(np.array([3, 1, 0]), np.array([3, 1, 0])) == 0
    assert jsd(np.array([1, 0]), np.array([0, 1])) == pytest.approx(1.0)
    a, b = np.array([5, 3, 2, 0]), np.array([1, 1, 4, 4])
    assert jsd(a, b) == pytest.approx(jsd(b, a))
    assert 0 < jsd(a, b) < 1


def test_calibration_bins_cover_all_rows(data):
    y, p = data
    cal = classification_report(y, p)["calibration"]
    assert sum(b["count"] for b in cal["bins"]) == len(y)


def test_paired_bootstrap_detects_a_real_difference_and_small_samples(data):
    y, p = data
    noisy = np.clip(p + np.random.default_rng(1).normal(0, 0.4, len(p)), 0, 1)
    res = paired_bootstrap(y, p, noisy, "roc_auc", n_boot=300)
    assert res["verdict"] == "A better" and res["ci95"][0] > 0
    same = paired_bootstrap(y, p, p, "roc_auc", n_boot=100)
    assert same["delta"] == 0 and same["verdict"] == "no clear difference"
    assert paired_bootstrap(y[:50], p[:50], p[:50])["status"] == "insufficient_support"
