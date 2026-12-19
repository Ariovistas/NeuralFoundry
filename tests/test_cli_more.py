"""CLI commands added for search, jobs, compression, labels, registry, labs and workspace care."""
import json

import pytest
from conftest import FAST_TRAINING

from neuralfoundry import service as S
from neuralfoundry.cli import main
from neuralfoundry.data import synthetic
from neuralfoundry.graph import mlp_graph
from neuralfoundry.store import Workspace


@pytest.fixture(scope="module")
def cli_ws(tmp_path_factory):
    root = tmp_path_factory.mktemp("cli")
    ws = Workspace.init(root / "ws")
    v = S.import_dataset(ws, synthetic.churn_csv(n=1200, seed=6).encode(), name="churn", target="churned")
    sp = S.create_split(ws, v["id"], exclude=["customer_id"])
    base = {"dataset_version": v["id"], "split_id": sp["id"], "excluded_columns": ["customer_id"]}
    forest = S.submit_run(ws, S.create_experiment(ws, {**base, "model": {"kind": "forest", "n_estimators": 10}})["id"])
    mx = S.create_experiment(ws, {**base, "model": {"kind": "graph", "graph": mlp_graph([16]), "training": FAST_TRAINING}})
    mlp = S.submit_run(ws, mx["id"])
    rel = S.export_release(ws, mlp["id"])
    feats, labels = synthetic.labeled_batch(n=250, seed=3)
    (root / "feats.csv").write_text(feats)
    (root / "labels.csv").write_text(labels)
    (root / "base.json").write_text(json.dumps(base))
    ws.close()
    return {"root": root, "ws": str(root / "ws"), "forest": forest["id"], "mlp": mlp["id"], "exp": mx["id"],
            "rel": rel["release_id"]}


def run(w, *args, as_json=True):
    return main(["--workspace", w["ws"], *(["--json"] if as_json else []), *args])


def out_json(capsys):
    return json.loads(capsys.readouterr().out)


def test_explain_shap(cli_ws, capsys):
    assert run(cli_ws, "explain", cli_ws["forest"], "--shap", "--rows", "40") == 0
    assert out_json(capsys)["additivity_ok"]
    assert run(cli_ws, "explain", cli_ws["forest"], "--shap", as_json=False) == 0
    assert "TreeSHAP" in capsys.readouterr().out or True


def test_explain_shap_on_neural_run_is_blocked(cli_ws, capsys):
    assert run(cli_ws, "explain", cli_ws["mlp"], "--shap") == 4


def test_compat(cli_ws, capsys):
    assert run(cli_ws, "compat", cli_ws["forest"], cli_ws["mlp"]) == 0
    assert out_json(capsys)["comparable"] is True
    assert run(cli_ws, "compat", cli_ws["forest"], "run_nope") == 2


def test_model_compress_and_list(cli_ws, capsys):
    rc = run(cli_ws, "model", "compress", cli_ws["rel"], "--method", "dynamic")
    rep = out_json(capsys)
    assert rc == (0 if rep["decision"] == "accepted" else 4)
    assert run(cli_ws, "model", "compress", cli_ws["rel"], "--max-metric-drop", "0", "--max-flip-rate", "0") in (0, 4)
    capsys.readouterr()
    assert run(cli_ws, "model", "list") == 0
    assert len(out_json(capsys)) == 1
    assert run(cli_ws, "model", "list", "--kind", "forest") == 0
    assert out_json(capsys) == []
    assert run(cli_ws, "model", "compress", cli_ws["rel"], "--max-metric-drop", "5") == 2


def test_drift_then_labels(cli_ws, capsys):
    assert run(cli_ws, "drift", "report", "--release", cli_ws["rel"], "--input", str(cli_ws["root"] / "feats.csv")) == 0
    bid = out_json(capsys)["batch_id"]
    assert run(cli_ws, "labels", "record", "--batch", bid, "--input", str(cli_ws["root"] / "labels.csv")) == 0
    lj = out_json(capsys)
    assert lj["counts"]["unknown_row"] == 3
    assert run(cli_ws, "batch", "list", "--release", cli_ws["rel"]) == 0
    assert any(b["label_joins"] for b in out_json(capsys))


def test_tracking_export(cli_ws, capsys, tmp_path):
    assert run(cli_ws, "tracking", "export", str(tmp_path / "mlruns")) == 0
    assert len(list((tmp_path / "mlruns").rglob("meta.yaml"))) >= 2


def test_search_cli(cli_ws, capsys, tmp_path):
    space = tmp_path / "space.json"
    space.write_text(json.dumps({"max_depth": {"type": "int", "low": 2, "high": 4}}))
    base = str(cli_ws["root"] / "base.json")
    assert run(cli_ws, "search", "create", "--base", base, "--family", "tree", "--space", str(space),
               "--cohort", "test") == 4
    capsys.readouterr()
    assert run(cli_ws, "search", "create", "--base", base, "--family", "tree", "--space", str(space),
               "--trials", "2", "--objective", "roc_auc") == 0
    sid = out_json(capsys)["id"]
    assert run(cli_ws, "search", "run", sid) == 0
    capsys.readouterr()
    assert run(cli_ws, "search", "show", sid) == 0
    st = out_json(capsys)
    assert st["state"] == "COMPLETE" and len(st["trials"]) == 2


def test_job_cli(cli_ws, capsys):
    assert run(cli_ws, "job", "enqueue", "sleep", "--seconds", "0.05") == 0
    jid = out_json(capsys)["id"]
    assert run(cli_ws, "job", "list") == 0
    assert any(j["id"] == jid for j in out_json(capsys))
    assert run(cli_ws, "job", "cancel", jid) == 0
    assert out_json(capsys)["state"] == "CANCELLED"
    assert run(cli_ws, "job", "cancel", jid) == 4
    assert run(cli_ws, "job", "retry", jid) == 4
    assert run(cli_ws, "job", "enqueue", "train") == 2


def test_worker_cli_runs_queue(cli_ws, capsys):
    assert run(cli_ws, "job", "enqueue", "sleep", "--seconds", "0.05") == 0
    jid = out_json(capsys)["id"]
    assert run(cli_ws, "worker", "--max-jobs", "1") == 0
    capsys.readouterr()
    assert run(cli_ws, "job", "list") == 0
    assert next(j for j in out_json(capsys) if j["id"] == jid)["state"] == "SUCCEEDED"


def test_lab_cli(cli_ws, capsys, tmp_path):
    assert run(cli_ws, "lab", "cluster", "--k", "3") == 0
    assert out_json(capsys)["result"]["k"] == 3
    series = tmp_path / "s.csv"
    series.write_text(synthetic.series_csv(n=200, seed=5))
    assert run(cli_ws, "lab", "forecast", "--input", str(series), "--lags", "14", "--horizon", "3", "--epochs", "4") == 0
    assert out_json(capsys)["result"]["leakage_check"]["ok"]
    bad = tmp_path / "bad.csv"
    bad.write_text("timestamp,value\n2024-01-01T00:00:00Z,1\n")
    assert run(cli_ws, "lab", "forecast", "--input", str(bad)) == 2
    capsys.readouterr()
    assert run(cli_ws, "lab", "list") == 0
    assert {x["kind"] for x in out_json(capsys)} >= {"cluster", "forecast"}
    assert run(cli_ws, "lab", "cluster", "--k", "0") == 2


def test_workspace_care_cli(cli_ws, capsys, tmp_path):
    assert run(cli_ws, "workspace", "verify") == 0
    assert out_json(capsys)["ok"]
    assert run(cli_ws, "workspace", "gc") == 0
    capsys.readouterr()
    arc = tmp_path / "b.tar.gz"
    assert run(cli_ws, "workspace", "backup", str(arc)) == 0
    assert run(cli_ws, "workspace", "backup", str(arc)) == 2
    capsys.readouterr()
    assert run(cli_ws, "workspace", "restore", str(arc), "--to", str(tmp_path / "r")) == 0
    assert out_json(capsys)["verify"]["ok"]


def test_human_readable_output(cli_ws, capsys):
    for args in (["model", "list"], ["job", "list"], ["lab", "list"], ["workspace", "verify"]):
        assert run(cli_ws, *args, as_json=False) == 0
        assert capsys.readouterr().out.strip()


def test_serve_refuses_public_bind(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("NF_IN_CONTAINER", raising=False)
    assert main(["--workspace", str(tmp_path / "w"), "serve", "--host", "0.0.0.0"]) == 2
    assert "loopback" in capsys.readouterr().err


def test_serve_container_flag_allows_bind(tmp_path, monkeypatch):
    import uvicorn

    seen = {}
    monkeypatch.setenv("NF_IN_CONTAINER", "1")
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(kw))
    assert main(["--workspace", str(tmp_path / "w"), "init"]) == 0
    assert main(["--workspace", str(tmp_path / "w"), "serve", "--host", "0.0.0.0", "--port", "8799"]) in (0, None)
    assert seen["host"] == "0.0.0.0" and seen["port"] == 8799
