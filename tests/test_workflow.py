"""End-to-end behaviour on one shared small workspace (see conftest.trained). Order matters for the holdout."""

import json
import os
import subprocess
import sys

import pytest

from neuralfoundry import service as S
from neuralfoundry.data.synthetic import inference_csv
from neuralfoundry.errors import Blocked, Corrupt


def test_runs_succeed_with_artifacts_and_metrics(trained):
    for key in ("logistic", "mlp"):
        run = trained[key]
        assert run["state"] == "SUCCEEDED"
        assert {"transform.json", "validation_report.json", "predictions_validation.csv",
                "run_manifest.json"} <= set(run["artifacts"])
        assert 0.6 < run["summary"]["validation"]["roc_auc"] <= 1.0
    assert {"weights.pt", "graph.json", "history.json"} <= set(trained["mlp"]["artifacts"])


def test_prediction_csv_has_row_ids_and_identifier_passthrough(trained):
    ws, run = trained["ws"], trained["logistic"]
    text = ws.get_bytes(run["artifacts"]["predictions_validation.csv"]).decode().splitlines()
    assert text[0] == "dataset_version,row_id,cohort,customer_id,y_true,prob_1,pred"
    assert all(line.split(",")[2] == "validation" for line in text[1:])


def test_interrupted_run_resumes_to_identical_predictions(trained):
    ws = trained["ws"]
    r = S.submit_run(ws, trained["mlp_exp"]["id"], stop_after_epoch=3)
    assert r["state"] == "INTERRUPTED" and r["error"]["last_committed_epoch"] == 3
    with pytest.raises(Blocked):
        S.final_test(ws, r["id"], acknowledge=True)
    done = S.resume_run(ws, r["id"])
    assert done["state"] == "SUCCEEDED" and done["summary"]["resumed"]
    assert done["summary"]["predictions_validation_sha256"] == trained["mlp"]["summary"]["predictions_validation_sha256"]
    with pytest.raises(Blocked):
        S.resume_run(ws, r["id"])


def test_same_seed_reproduces(trained):
    again = S.submit_run(trained["ws"], trained["mlp_exp"]["id"])
    assert again["summary"]["predictions_validation_sha256"] == trained["mlp"]["summary"]["predictions_validation_sha256"]


def test_compare_and_importance(trained):
    ws = trained["ws"]
    c = S.compare_runs(ws, trained["mlp"]["id"], trained["logistic"]["id"], n_boot=200)
    assert {r["metric"] for r in c["results"]} == {"roc_auc", "log_loss", "brier"}
    imp = S.importance(ws, trained["mlp"]["id"], repeats=2)
    names = [i["feature"] for i in imp]
    assert "customer_id" not in names and set(names[:3]) <= {"tenure_months", "contract", "usage_gb",
                                                              "monthly_charges", "support_calls"}


def test_verify_restores_and_detects_corruption(trained):
    ws, run = trained["ws"], trained["logistic"]
    ok = S.verify_run(ws, run["id"])
    assert ok["ok"] and ok["restored_predictions_match"]
    path = ws.object_path(run["artifacts"]["model.json"])
    original = path.read_bytes()
    try:
        os.chmod(path, 0o644)
        path.write_bytes(original.replace(b"coef", b"COEF"))
        bad = S.verify_run(ws, run["id"])
        assert not bad["ok"]
        with pytest.raises(Corrupt):
            S.export_release(ws, run["id"])
    finally:
        path.write_bytes(original)
    assert S.verify_run(ws, run["id"])["ok"]


def test_mlp_restores_in_a_fresh_process(trained):
    """A new Python process (default thread settings) must rebuild the MLP and reproduce its predictions."""
    ws, run = trained["ws"], trained["mlp"]
    out = subprocess.run([sys.executable, "-m", "neuralfoundry", "--workspace", str(ws.root), "--json",
                          "run", "verify", run["id"]], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    report = json.loads(out.stdout)
    assert report["ok"] and report["restored_predictions_match"] and report["max_prob_diff"] <= 1e-6


def test_final_test_is_one_time(trained):
    ws = trained["ws"]
    with pytest.raises(Blocked, match="acknowledge"):
        S.final_test(ws, trained["mlp"]["id"], acknowledge=False)
    rep = S.final_test(ws, trained["mlp"]["id"], acknowledge=True)
    assert rep["cohort"] == "test" and not rep["already_recorded"]
    assert S.final_test(ws, trained["mlp"]["id"], acknowledge=True)["already_recorded"]
    with pytest.raises(Blocked, match="already consumed"):
        S.final_test(ws, trained["logistic"]["id"], acknowledge=True)
    assert S.get_split(ws, trained["split"]["id"])["holdout_state"] == "consumed"
    late = S.submit_run(ws, trained["mlp_exp"]["id"])
    assert late["exploratory"] == 1 and late["holdout_state"] == "consumed_before_run"


def test_export_parity_infer_and_tamper_detection(trained, tmp_path):
    ws = trained["ws"]
    rel = S.export_release(ws, trained["mlp"]["id"], dest=tmp_path / "bundle")
    m = rel["manifest"]
    assert m["parity"]["passed"] and m["parity"]["decision_flips"] == 0
    assert m["status"] == "qualified_candidate"
    lg = S.export_release(ws, trained["logistic"]["id"])
    assert lg["manifest"]["status"] == "candidate" and lg["manifest"]["parity"]["passed"]

    batch = tmp_path / "batch.csv"
    batch.write_text(inference_csv(n=250, seed=9))
    out = S.infer_to_csv(tmp_path / "bundle", batch.read_bytes(), tmp_path / "preds.csv")
    assert out["rows"] == 250
    header = (tmp_path / "preds.csv").read_text().splitlines()[0]
    assert header.startswith("row_id,customer_id")

    with pytest.raises(Exception, match="missing required columns"):
        S.infer_to_csv(tmp_path / "bundle", b"tenure_months\n3\n", tmp_path / "x.csv")

    onnx_path = tmp_path / "bundle" / "model.onnx"
    onnx_path.write_bytes(onnx_path.read_bytes() + b"\x00")
    with pytest.raises(Corrupt, match="manifest hash"):
        S.infer_to_csv(tmp_path / "bundle", batch.read_bytes(), tmp_path / "y.csv")


def test_drift_needs_two_windows_and_minimum_batch(trained):
    ws = trained["ws"]
    rel = S.export_release(ws, trained["mlp"]["id"])["release_id"]
    small = S.drift_report(ws, rel, inference_csv(n=50, seed=1, drift=0.9).encode())
    assert not small["eligible"] and all(e["status"] == "insufficient_samples" for e in small["features"].values())
    w1 = S.drift_report(ws, rel, inference_csv(n=400, seed=2).encode())
    assert w1["alerts"] == [] and all(e["status"] == "ok" for e in w1["features"].values())
    w2 = S.drift_report(ws, rel, inference_csv(n=400, seed=3, drift=0.9).encode())
    assert w2["alerts"] == [] and w2["features"]["monthly_charges"]["status"] in ("warning", "critical")
    assert w2["features"]["region"]["unknown_count"] > 0
    w3 = S.drift_report(ws, rel, inference_csv(n=400, seed=4, drift=0.9).encode())
    assert "monthly_charges" in w3["alerts"]
    assert len(S.list_drift(ws, rel)) == 4
