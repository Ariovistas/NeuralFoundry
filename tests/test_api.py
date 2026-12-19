"""HTTP surface: read endpoints, the guarded POST actions (Host, Origin, CSRF token, body cap) and file serving."""
import pytest
from fastapi.testclient import TestClient

from neuralfoundry import jobs
from neuralfoundry import service as S
from neuralfoundry.api import create_app
from neuralfoundry.graph import mlp_graph

TOKEN = "test-token-not-a-secret"


@pytest.fixture(scope="module")
def client(trained):
    ws = trained["ws"]
    S.export_release(ws, trained["mlp"]["id"])
    S.lab_cluster(ws, k=3, seed=2)
    S.lab_images(ws, epochs=2)
    return TestClient(create_app(ws, token=TOKEN)), trained


def _post(c, path, body=None, **headers):
    h = {"X-NF-Token": TOKEN, **headers}
    return c.post(path, json=body or {}, headers=h)


@pytest.mark.parametrize("path", ["/api/v1/health", "/api/v1/overview", "/api/v1/datasets", "/api/v1/experiments",
                                  "/api/v1/runs", "/api/v1/studies", "/api/v1/jobs", "/api/v1/releases", "/api/v1/labs",
                                  "/api/v1/workspace/verify"])
def test_read_endpoints(client, path):
    c, _ = client
    r = c.get(path)
    assert r.status_code == 200, r.text
    assert r.headers["x-content-type-options"] == "nosniff"


def test_index_has_csp(client):
    c, _ = client
    r = c.get("/")
    assert r.status_code == 200 and "NeuralFoundry" in r.text
    assert "default-src" in r.headers["content-security-policy"]


def test_overview_counts(client):
    c, _t = client
    o = c.get("/api/v1/overview").json()
    assert o["runs"] >= 2 and o["releases"] >= 1 and o["labs"] >= 2 and o["version"]


def test_session_returns_token(client):
    c, _ = client
    assert c.get("/api/v1/session").json()["token"] == TOKEN


def test_run_detail_has_reports(client):
    c, t = client
    r = c.get(f"/api/v1/runs/{t['mlp']['id']}").json()
    assert r["validation_report"]["cohort"] == "validation" and r["history"]
    assert r["spec"]["model"]["kind"] == "graph"
    assert c.get("/api/v1/runs/run_nope").status_code == 404


def test_compare_endpoint(client):
    c, t = client
    out = c.get(f"/api/v1/compare?a={t['mlp']['id']}&b={t['logistic']['id']}").json()
    assert out["comparable"] and out["results"][0]["metric"] == "roc_auc"


def test_shap_endpoint_refuses_neural_run(client):
    c, t = client
    assert c.get(f"/api/v1/runs/{t['mlp']['id']}/shap").status_code == 409


def test_releases_carry_manifest_and_summary(client):
    c, _ = client
    rels = c.get("/api/v1/releases").json()
    assert rels and rels[0]["manifest"]["parity"]["passed"] and "summary" in rels[0]


def test_lab_gallery_file(client):
    c, _ = client
    lab = next(x for x in c.get("/api/v1/labs").json() if x["kind"] == "images")
    name = lab["result"]["gallery"][0]["name"]
    r = c.get(f"/api/v1/labs/{lab['id']}/files/gallery/{name}")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.content[:4] == b"\x89PNG"


@pytest.mark.parametrize("suffix", ["memberships.csv", "gallery/../memberships.csv", "gallery/x.png", "model.onnx"])
def test_lab_files_only_serve_gallery_images(client, suffix):
    c, _ = client
    lab = next(x for x in c.get("/api/v1/labs").json() if x["kind"] == "images")
    assert c.get(f"/api/v1/labs/{lab['id']}/files/{suffix}").status_code == 404


# ------------------------------------------------------------------ guarded actions
def test_post_without_token_is_refused(client):
    c, _ = client
    r = c.post("/api/v1/graph/check", json={"graph": mlp_graph([4]), "input_shape": [3]})
    assert r.status_code == 403 and r.json()["error"] == "CSRF"


def test_post_with_wrong_token(client):
    c, _ = client
    r = c.post("/api/v1/graph/check", json={}, headers={"X-NF-Token": "nope"})
    assert r.status_code == 403


def test_post_cross_origin_refused(client):
    c, _ = client
    r = _post(c, "/api/v1/graph/check", {"graph": mlp_graph([4]), "input_shape": [3]}, origin="http://evil.example")
    assert r.status_code == 403 and r.json()["error"] == "FORBIDDEN_ORIGIN"


def test_post_same_origin_allowed(client):
    c, _ = client
    r = _post(c, "/api/v1/graph/check", {"graph": mlp_graph([4]), "input_shape": [3]}, origin="http://testserver")
    assert r.status_code == 200 and r.json()["output_shape"] == ["N", 1]


def test_bad_host_refused_for_reads_and_writes(client):
    c, _ = client
    assert c.get("/api/v1/health", headers={"host": "evil.example"}).status_code == 403
    assert _post(c, "/api/v1/jobs", {}, host="evil.example").status_code == 403


@pytest.mark.parametrize("path", ["/api/v1/runs", "/api/v1/releases", "/api/v1/datasets"])
def test_other_writes_are_read_only(client, path):
    c, _ = client
    assert c.post(path, json={}, headers={"X-NF-Token": TOKEN}).status_code == 405
    assert c.delete(path).status_code == 405


def test_body_cap(client):
    c, _ = client
    r = c.post("/api/v1/graph/check", content=b"x" * (300 * 1024),
               headers={"X-NF-Token": TOKEN, "content-type": "application/json"})
    assert r.status_code == 413


@pytest.mark.parametrize("shape", [[], [0], [1, 2, 3, 4], ["3"], [5000], "3"])
def test_graph_check_validates_shape(client, shape):
    c, _ = client
    r = _post(c, "/api/v1/graph/check", {"graph": mlp_graph([4]), "input_shape": shape})
    assert r.status_code == 422


def test_graph_check_reports_compile_errors(client):
    c, _ = client
    bad = {"nodes": [{"id": "x", "op": "Input"}, {"id": "y", "op": "Linear", "in": ["nope"], "out_features": 1}],
           "output": "y", "head": "binary"}
    r = _post(c, "/api/v1/graph/check", {"graph": bad, "input_shape": [3]})
    assert r.status_code == 422 and "nope" in r.text


def test_validate_experiment_action(client):
    c, t = client
    ok = _post(c, "/api/v1/experiments/validate", {**t["base"], "model": {"kind": "logistic"}})
    assert ok.status_code == 200, ok.text
    bad = _post(c, "/api/v1/experiments/validate", {**t["base"], "model": {"kind": "forest", "max_depth": 99}})
    assert bad.status_code == 422
    leaky = _post(c, "/api/v1/experiments/validate", {**t["base"], "model": {"kind": "logistic"},
                                                       "transform": {"fit_on": "test"}})
    assert leaky.status_code == 422 and leaky.json()["error"] == "SPLIT_LEAKAGE"


def test_enqueue_and_cancel_job(client):
    c, t = client
    assert _post(c, "/api/v1/jobs", {}).status_code == 422
    j = _post(c, "/api/v1/jobs", {"experiment_id": t["mlp_exp"]["id"]})
    assert j.status_code == 200 and j.json()["state"] == "QUEUED"
    jid = j.json()["id"]
    assert any(x["id"] == jid for x in c.get("/api/v1/jobs").json())
    cx = _post(c, f"/api/v1/jobs/{jid}/cancel")
    assert cx.status_code == 200 and cx.json()["state"] == "CANCELLED"
    assert _post(c, f"/api/v1/jobs/{jid}/cancel").status_code == 409
    assert jobs.get_job(t["ws"], jid)["cancel_requested"] == 1


def test_enqueue_unknown_experiment(client):
    c, _ = client
    assert _post(c, "/api/v1/jobs", {"experiment_id": "ex_nope"}).status_code == 404
