import pytest

from neuralfoundry import service as S
from neuralfoundry.compiler import normalize_spec
from neuralfoundry.data.synthetic import churn_csv
from neuralfoundry.errors import SplitLeakage, UnsupportedModel
from neuralfoundry.graph import mlp_graph
from neuralfoundry.util import sha256_json


@pytest.fixture()
def base(ws):
    v = S.import_dataset(ws, churn_csv(n=600, seed=4).encode(), name="c", target="churned")
    sp = S.create_split(ws, v["id"], exclude=["customer_id"])
    return {"dataset_version": v["id"], "split_id": sp["id"], "excluded_columns": ["customer_id"]}


def test_valid_spec_compiles_to_role_typed_plan(ws, base):
    c = S.validate_experiment(ws, {**base, "model": {"kind": "graph", "graph": mlp_graph([8])}})
    ids = [n["id"] for n in c["plan"]["nodes"]]
    assert ids[:4] == ["snapshot", "split", "fit_transform", "train"] and "early_stopping" in ids
    assert "customer_id" not in c["plan"]["features"]
    assert all("split:test" not in n["reads"] for n in c["plan"]["nodes"])


@pytest.mark.parametrize("override, message", [
    ({"transform": {"fit_on": "test"}}, "TEST cohort"),
    ({"transform": {"fit_on": "validation"}}, "accepts TRAIN only"),
    ({"threshold": {"value": 0.5, "selected_on": "test"}}, "TEST cohort"),
    ({"threshold": {"value": 0.5, "selected_on": "train"}}, "VALIDATION only"),
    ({"objective": {"metric": "log_loss", "cohort": "test"}}, "TEST cohort"),
])
def test_leaky_edges_are_rejected_before_any_job(ws, base, override, message):
    with pytest.raises(SplitLeakage, match=message):
        S.validate_experiment(ws, {**base, "model": {"kind": "logistic"}, **override})
    assert ws.q1("SELECT COUNT(*) AS n FROM run")["n"] == 0


def test_early_stopping_on_test_is_rejected(ws, base):
    spec = {**base, "model": {"kind": "graph", "graph": mlp_graph([4]), "early_stopping_on": "test"}}
    with pytest.raises(SplitLeakage):
        S.validate_experiment(ws, spec)


def test_identifier_must_stay_excluded(ws, base):
    with pytest.raises(SplitLeakage, match="must stay excluded"):
        S.validate_experiment(ws, {**base, "excluded_columns": [], "model": {"kind": "logistic"}})


def test_unknown_model_kind(ws, base):
    with pytest.raises(UnsupportedModel):
        S.validate_experiment(ws, {**base, "model": {"kind": "pickle_file", "path": "x.pkl"}})


def test_blocked_split_cannot_be_used(ws, base):
    bad = S.create_split(ws, base["dataset_version"])
    with pytest.raises(SplitLeakage, match="blocked"):
        S.validate_experiment(ws, {**base, "split_id": bad["id"], "model": {"kind": "logistic"}})


def test_canonical_hash_ignores_key_and_list_order(base):
    a = normalize_spec({**base, "excluded_columns": ["customer_id", "region"], "model": {"kind": "logistic"}})
    b = normalize_spec({"model": {"kind": "logistic"}, "excluded_columns": ["region", "customer_id"],
                        "split_id": base["split_id"], "dataset_version": base["dataset_version"]})
    assert sha256_json(a) == sha256_json(b)
    c = normalize_spec({**base, "model": {"kind": "logistic", "C": 0.5}})
    assert sha256_json(a) != sha256_json(c)
