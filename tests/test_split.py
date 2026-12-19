from neuralfoundry import service as S
from neuralfoundry.data.synthetic import churn_csv


def _version(ws, n=900, seed=5):
    return S.import_dataset(ws, churn_csv(n=n, seed=seed).encode(), name="c", target="churned")


def test_identifier_not_excluded_blocks_the_split(ws):
    v = _version(ws)
    sp = S.create_split(ws, v["id"])
    assert sp["status"] == "blocked"
    assert any(f["code"] == "IDENTIFIER_FEATURE" for f in sp["audit"]["findings"])


def test_duplicates_crossing_roles_need_acknowledgement(ws):
    v = _version(ws)
    sp = S.create_split(ws, v["id"], exclude=["customer_id"], group_duplicates=False)
    assert sp["status"] == "needs_acknowledgement"
    assert sp["audit"]["duplicate_groups_crossing"] > 0
    acked = S.create_split(ws, v["id"], exclude=["customer_id"], group_duplicates=False, acknowledge_warnings=True)
    assert acked["id"] == sp["id"] and acked["status"] == "ready"


def test_grouped_split_is_clean_disjoint_and_stratified(ws):
    v = _version(ws)
    sp = S.create_split(ws, v["id"], exclude=["customer_id"])
    assert sp["status"] == "ready" and sp["audit"]["status"] == "pass"
    assert sp["audit"]["duplicate_groups"] > 0 and sp["audit"]["duplicate_groups_crossing"] == 0
    roles = S.split_roles(ws, sp)
    sets = {r: {i for i, x in enumerate(roles) if x == r} for r in ("train", "validation", "test")}
    assert not (sets["train"] & sets["validation"]) and not (sets["train"] & sets["test"])
    assert sum(len(s) for s in sets.values()) == v["n_rows"]
    dist = sp["audit"]["distribution"]
    rates = [d["labels"]["1"] / d["rows"] for d in dist.values()]
    assert max(rates) - min(rates) < 0.03
    assert abs(dist["train"]["rows"] / v["n_rows"] - 0.6) < 0.02


def test_split_is_deterministic(ws):
    v = _version(ws)
    a = S.create_split(ws, v["id"], exclude=["customer_id"], seed=9)
    b = S.create_split(ws, v["id"], exclude=["customer_id"], seed=9)
    c = S.create_split(ws, v["id"], exclude=["customer_id"], seed=10)
    assert a["membership_hash"] == b["membership_hash"] != c["membership_hash"]
