import io
import json
import pickle

import pytest
import torch
from fastapi.testclient import TestClient

from neuralfoundry.api import create_app
from neuralfoundry.cli import main
from neuralfoundry.errors import Corrupt
from neuralfoundry.serving import load_bundle
from neuralfoundry.train import load_checkpoint
from neuralfoundry.util import canonical_json, spreadsheet_safe


def test_formula_cells_are_neutralised():
    assert spreadsheet_safe("=HYPERLINK(\"x\")") == "'=HYPERLINK(\"x\")"
    assert spreadsheet_safe("@SUM(A1)") == "'@SUM(A1)"
    assert spreadsheet_safe("-3.5") == "-3.5" and spreadsheet_safe("C100123") == "C100123"


def test_canonical_json_refuses_non_finite():
    with pytest.raises(ValueError):
        canonical_json({"a": float("nan")})


class Evil:
    def __reduce__(self):
        return (print, ("pwned",))


def test_checkpoints_refuse_pickled_code(tmp_path):
    path = tmp_path / "checkpoint.pt"
    buf = io.BytesIO()
    torch.save({"x": Evil()}, buf)
    path.write_bytes(buf.getvalue())
    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(path)


def test_bundle_rejects_symlinked_files(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"artifacts": {}}))
    (tmp_path / "elsewhere").write_text("x")
    (tmp_path / "model.onnx").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(Corrupt):
        load_bundle(tmp_path)


def test_cli_exit_codes(tmp_path, capsys):
    ws = str(tmp_path / "ws")
    data = tmp_path / "d.csv"
    assert main(["--workspace", ws, "init"]) == 0
    assert main(["--workspace", ws, "fixture", "--out", str(data), "--rows", "500"]) == 0
    capsys.readouterr()
    assert main(["--workspace", ws, "--json", "dataset", "import", str(data), "--target", "churned"]) == 0
    vid = json.loads(capsys.readouterr().out)["id"]
    assert main(["--workspace", ws, "split", "create", "--dataset", vid]) == 4            # identifier not excluded
    assert main(["--workspace", ws, "split", "create", "--dataset", vid, "--exclude", "customer_id"]) == 0
    assert main(["--workspace", ws, "dataset", "import", str(tmp_path / "missing.csv"), "--target", "y"]) == 2
    assert main(["--workspace", ws, "run", "status", "run_nope"]) == 2
    assert main(["--workspace", str(tmp_path / "nowhere"), "run", "list"]) == 2


def test_cli_spec_flow(tmp_path, capsys):
    ws = str(tmp_path / "ws")
    data = tmp_path / "d.csv"
    main(["--workspace", ws, "init"])
    main(["--workspace", ws, "fixture", "--out", str(data), "--rows", "500"])
    capsys.readouterr()
    main(["--workspace", ws, "--json", "dataset", "import", str(data), "--target", "churned"])
    vid = json.loads(capsys.readouterr().out)["id"]
    main(["--workspace", ws, "--json", "split", "create", "--dataset", vid, "--exclude", "customer_id"])
    sid = json.loads(capsys.readouterr().out)["id"]
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"dataset_version": vid, "split_id": sid, "excluded_columns": ["customer_id"],
                                "model": {"kind": "logistic"}, "transform": {"fit_on": "test"}}))
    assert main(["--workspace", ws, "experiment", "validate", str(spec)]) == 2
    spec.write_text(json.dumps({"dataset_version": vid, "split_id": sid, "excluded_columns": ["customer_id"],
                                "model": {"kind": "logistic"}}))
    capsys.readouterr()
    assert main(["--workspace", ws, "--json", "experiment", "create", str(spec)]) == 0
    eid = json.loads(capsys.readouterr().out)["id"]
    assert main(["--workspace", ws, "--json", "run", "submit", "--experiment", eid]) == 0
    rid = json.loads(capsys.readouterr().out)["id"]
    assert main(["--workspace", ws, "final-test", rid]) == 4                              # needs acknowledgement
    assert main(["--workspace", ws, "run", "verify", rid]) == 0

    app = create_app(__import__("neuralfoundry.store", fromlist=["Workspace"]).Workspace(ws))
    client = TestClient(app)
    assert client.get("/api/v1/health").json()["ok"]
    assert client.get(f"/api/v1/runs/{rid}").json()["state"] == "SUCCEEDED"
    assert client.get("/api/v1/runs/run_missing").status_code == 404
    assert client.post("/api/v1/runs").status_code == 405
    assert client.get("/api/v1/runs", headers={"host": "attacker.example"}).status_code == 403
    assert "NeuralFoundry" in client.get("/").text
