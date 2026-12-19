"""Releases, INT8 compression, delayed labels, registry, tracking export, labs storage, verify/gc/backup/restore."""
import io
import json
import tarfile

import pytest
from conftest import FAST_TRAINING

from neuralfoundry import ops, quantize
from neuralfoundry import service as S
from neuralfoundry.data import synthetic
from neuralfoundry.errors import Blocked, Corrupt, InputInvalid, NotFound
from neuralfoundry.graph import mlp_graph
from neuralfoundry.store import Workspace


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("ops")
    ws = Workspace.init(root / "ws")
    v = S.import_dataset(ws, synthetic.churn_csv(n=1500, seed=4).encode(), name="churn", target="churned")
    sp = S.create_split(ws, v["id"], exclude=["customer_id"])
    base = {"dataset_version": v["id"], "split_id": sp["id"], "excluded_columns": ["customer_id"]}
    forest = S.submit_run(ws, S.create_experiment(ws, {
        **base, "model": {"kind": "forest", "n_estimators": 20, "max_depth": 5},
        "calibration": {"method": "temperature"}, "threshold": {"selected_on": "validation", "objective": "macro_f1"}})["id"])
    mlp = S.submit_run(ws, S.create_experiment(ws, {**base, "model": {"kind": "graph", "graph": mlp_graph([32, 16]),
                                                                       "training": FAST_TRAINING}})["id"])
    logistic = S.submit_run(ws, S.create_experiment(ws, {**base, "model": {"kind": "logistic"}})["id"])
    rel = S.export_release(ws, mlp["id"])
    frel = S.export_release(ws, forest["id"])
    feats, labels = synthetic.labeled_batch(n=300, seed=9)
    batch = S.drift_report(ws, rel["release_id"], feats.encode())
    yield {"ws": ws, "root": root, "v": v, "sp": sp, "base": base, "forest": forest, "mlp": mlp,
           "logistic": logistic, "rel": rel, "frel": frel, "batch": batch, "labels": labels}
    ws.close()


# ------------------------------------------------------------------ calibrated forest + SHAP
def test_forest_decision_rule_comes_from_validation(world):
    d = world["forest"]["summary"]["decision"]
    assert d["threshold_selected_on"] == "validation" and d["temperature"] > 0
    assert world["forest"]["holdout_state"] == "sealed"


def test_explain_shap_service(world):
    out = S.explain_shap(world["ws"], world["forest"]["id"], rows=60)
    assert out["additivity_ok"] and out["cohort"] == "validation" and len(out["examples"]) == 5
    assert "values" not in out and json.dumps(out)
    assert {g["feature"] for g in out["global"]} == set(out["features"])


def test_explain_shap_refuses_neural_runs(world):
    with pytest.raises(Blocked):
        S.explain_shap(world["ws"], world["mlp"]["id"])


def test_data_only_release_parity(world):
    m = world["frel"]["manifest"]
    assert m["export_profile"] == "data-only" and m["parity"]["passed"] and m["parity"]["decision_flips"] == 0


# ------------------------------------------------------------------ compression
@pytest.mark.parametrize("budget", [{"max_metric_drop": 2}, {"max_metric_drop": -0.1}, {"speed": 0.1},
                                    {"max_decision_flip_rate": True}, {"max_abs_prob_diff": "0.1"}])
def test_budget_validation(budget):
    with pytest.raises(InputInvalid):
        quantize.check_budget(budget)


def test_budget_defaults_merge():
    b = quantize.check_budget({"max_metric_drop": 0.2})
    assert b["max_metric_drop"] == 0.2 and b["max_decision_flip_rate"] == quantize.DEFAULT_BUDGET["max_decision_flip_rate"]


def test_quantize_method_and_calibration_checks():
    with pytest.raises(InputInvalid):
        quantize.quantize_bytes(b"", "fp4")
    with pytest.raises(InputInvalid, match="16 calibration rows"):
        quantize.quantize_bytes(b"\x08\x01", "static", None)


def test_dynamic_compression_report(world):
    c = S.compress_release(world["ws"], world["rel"]["release_id"], method="dynamic")
    assert c["metric"] == "roc_auc" and c["evaluated_on"]["cohort"] == "validation"
    assert c["size_bytes"]["ratio"] == round(c["size_bytes"]["int8"] / c["size_bytes"]["float"], 3)
    assert c["decision"] in ("accepted", "rejected") and set(c["checks"]) == {"metric_drop", "decision_flip_rate", "max_abs_prob_diff"}
    assert (c["decision"] == "accepted") == all(x["ok"] for x in c["checks"].values())
    assert c["artifact"]["path"].endswith("model.int8.dynamic.onnx")


def test_static_compression_calibrates_on_training_rows(world):
    c = S.compress_release(world["ws"], world["rel"]["release_id"], method="static")
    assert c["calibration"]["cohort"] == "train" and c["calibration"]["rows"] >= 16
    train_ids = {i for i, r in enumerate(S.split_roles(world["ws"], world["sp"])) if r == "train"}
    assert set(c["calibration"]["row_ids"]) <= train_ids


def test_zero_budget_rejects(world):
    c = S.compress_release(world["ws"], world["rel"]["release_id"], method="dynamic",
                           budget={"max_metric_drop": 0, "max_decision_flip_rate": 0, "max_abs_prob_diff": 0})
    assert c["decision"] == "rejected"


def test_compression_needs_onnx_release(world):
    with pytest.raises((Blocked, InputInvalid)):
        S.compress_release(world["ws"], world["frel"]["release_id"])


def test_list_compression(world):
    rows = S.list_compression(world["ws"], world["rel"]["release_id"])
    assert len(rows) >= 1 and all(r["release_id"] == world["rel"]["release_id"] for r in rows)


# ------------------------------------------------------------------ delayed labels
def test_label_join_counts(world):
    out = ops.record_labels(world["ws"], world["batch"]["batch_id"], world["labels"].encode())
    c = out["counts"]
    assert c["unknown_row"] == 3 and c["conflicting"] == 1 and c["duplicate_same"] == 1
    assert c["matched"] == 240 - 1 and c["unlabeled_predictions"] == 300 - 240
    assert 0.79 < out["coverage"] < 0.81 and out["metrics"]["roc_auc"] > 0.6
    assert out["alert"] == (out["auc_drop_vs_validation"] > 0.05)


def test_label_join_rejects_header_and_bad_values(world):
    with pytest.raises(InputInvalid):
        ops.record_labels(world["ws"], world["batch"]["batch_id"], b"id,y\n1,0\n")
    out = ops.record_labels(world["ws"], world["batch"]["batch_id"], b"row_id,label\nabc,1\n1,7\n2,1\n")
    assert out["counts"]["bad_row_id"] == 1 and out["counts"]["bad_label"] == 1
    assert out["metrics"] is None  # under 30 matched rows: no metrics, no guesses


def test_label_join_unknown_batch(world):
    with pytest.raises(NotFound):
        ops.record_labels(world["ws"], "ib_nope", b"row_id,label\n")


def test_batches_list_label_joins(world):
    bs = ops.list_batches(world["ws"], world["rel"]["release_id"])
    assert any(b["label_joins"] for b in bs)


# ------------------------------------------------------------------ registry, comparability, tracking
def test_registry_filters(world):
    ws = world["ws"]
    assert len(ops.list_releases(ws)) == 2
    assert [r["model_kind"] for r in ops.list_releases(ws, model_kind="forest")] == ["forest"]
    assert ops.list_releases(ws, min_val_auc=0.99) == []


def test_comparability(world):
    ws = world["ws"]
    ok = ops.comparability(ws, world["forest"]["id"], world["mlp"]["id"])
    assert ok["comparable"] and ok["reasons"] == []
    with pytest.raises(NotFound):
        ops.comparability(ws, world["forest"]["id"], "run_nope")


def test_comparability_flags_different_split(world):
    ws = world["ws"]
    sp2 = S.create_split(ws, world["v"]["id"], seed=7, exclude=["customer_id"])
    r = S.submit_run(ws, S.create_experiment(ws, {**world["base"], "split_id": sp2["id"], "model": {"kind": "logistic"}})["id"])
    out = ops.comparability(ws, r["id"], world["logistic"]["id"])
    assert not out["comparable"] and any("split_id" in x for x in out["reasons"])


def test_tracking_export_layout_and_failure_isolation(world, tmp_path):
    ws = world["ws"]
    out = ops.export_tracking(ws, tmp_path / "mlruns", fail_on={world["logistic"]["id"]})
    failed = [f if isinstance(f, str) else f.get("run_id") for f in out["failed"]]
    assert world["logistic"]["id"] in failed
    metas = list((tmp_path / "mlruns").rglob("meta.yaml"))
    assert len(metas) >= 2
    run_dir = next(p.parent for p in metas if p.parent.name == world["mlp"]["id"])
    assert (run_dir / "metrics" / "val_roc_auc").is_file() and (run_dir / "params").is_dir()
    logged = ws.q("SELECT ok FROM export_log")
    assert {r["ok"] for r in logged} == {0, 1}


# ------------------------------------------------------------------ labs storage
def test_lab_cluster_on_dataset_excludes_identifiers(world):
    lab = S.lab_cluster(world["ws"], vid=world["v"]["id"], k=3)
    cols = lab["result"]["source"]["columns"]
    assert "customer_id" not in cols and "churned" not in cols
    assert "memberships.csv" in lab["artifacts"]


def test_lab_cluster_fixture_truth(world):
    lab = S.lab_cluster(world["ws"], k=3, seed=1)
    assert lab["result"]["fixture_truth_ari"] > 0.99


def test_lab_listing_and_get(world):
    labs = S.list_labs(world["ws"], kind="cluster")
    assert labs and S.get_lab(world["ws"], labs[0]["id"])["kind"] == "cluster"
    with pytest.raises(NotFound):
        S.get_lab(world["ws"], "lab_nope")


def test_lab_forecast_stores_series(world):
    data = synthetic.series_csv(n=220, seed=2).encode()
    lab = S.lab_forecast(world["ws"], data=data, lags=14, horizon=3, epochs=5)
    assert lab["result"]["leakage_check"]["ok"] and "series.csv" in lab["artifacts"]
    assert world["ws"].get_bytes(lab["artifacts"]["series.csv"]) == data


# ------------------------------------------------------------------ verify / gc / backup / restore
def test_verify_clean_workspace(world):
    assert ops.verify_workspace(world["ws"])["ok"]


def test_gc_dry_run_finds_planted_orphan(world):
    ws = world["ws"]
    with ws.tx() as conn:
        sha = ws.put_bytes(b"orphaned bytes nobody references", "scratch", conn)
    dry = ops.gc(ws)
    assert sha in dry.get("orphan_digests", []) or dry["orphans"] >= 1
    assert ws.get_bytes(sha)  # dry run deletes nothing
    applied = ops.gc(ws, apply=True)
    assert applied["orphans"] >= 1 and ops.verify_workspace(ws)["ok"]


def test_backup_restore_round_trip(world, tmp_path):
    ws = world["ws"]
    b = ops.backup(ws, tmp_path / "b.tar.gz")
    assert b["files"] > 5
    with pytest.raises(InputInvalid):
        ops.backup(ws, tmp_path / "b.tar.gz")
    r = ops.restore(tmp_path / "b.tar.gz", tmp_path / "restored")
    assert r["verify"]["ok"]
    w2 = Workspace.open(tmp_path / "restored") if hasattr(Workspace, "open") else Workspace(tmp_path / "restored")
    assert len(S.list_runs(w2)) == len(S.list_runs(ws))


def test_restore_refuses_non_empty_target(world, tmp_path):
    b = ops.backup(world["ws"], tmp_path / "b.tar.gz")
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "x").write_text("x")
    with pytest.raises(InputInvalid):
        ops.restore(tmp_path / "b.tar.gz", tmp_path / "busy")
    assert b


def _tar(path, members):
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


@pytest.mark.parametrize("members, msg", [
    ({"../evil.txt": b"x"}, "unsafe"),
    ({"/abs.txt": b"x"}, "unsafe"),
    ({"objects/aa": b"x"}, "manifest"),
    ({"C:/evil.txt": b"x"}, "unsafe"),
    ({"..\\evil.txt": b"x"}, "unsafe"),
])
def test_restore_rejects_hostile_archives(tmp_path, members, msg):
    _tar(tmp_path / "bad.tar.gz", members)
    with pytest.raises(Corrupt, match=msg):
        ops.restore(tmp_path / "bad.tar.gz", tmp_path / "out")


def test_restore_detects_tampered_object(world, tmp_path):
    src = tmp_path / "good.tar.gz"
    ops.backup(world["ws"], src)
    bad = tmp_path / "tampered.tar.gz"
    with tarfile.open(src) as tin, tarfile.open(bad, "w:gz") as tout:
        flipped = False
        for m in tin.getmembers():
            data = tin.extractfile(m).read() if m.isfile() else None
            if data is not None and m.name.startswith("objects/") and not flipped:
                data = bytes([data[0] ^ 0xFF]) + data[1:]
                flipped = True
            if data is None:
                tout.addfile(m)
            else:
                m.size = len(data)
                tout.addfile(m, io.BytesIO(data))
    with pytest.raises(Corrupt):
        ops.restore(bad, tmp_path / "out2")
