import pytest

from neuralfoundry import service as S
from neuralfoundry.data.synthetic import churn_csv
from neuralfoundry.errors import InputInvalid


def test_same_bytes_same_version_and_new_bytes_new_version(ws):
    data = churn_csv(n=300, seed=1).encode()
    a = S.import_dataset(ws, data, name="a", target="churned")
    b = S.import_dataset(ws, data, name="renamed", target="churned")
    c = S.import_dataset(ws, churn_csv(n=300, seed=2).encode(), name="a", target="churned")
    assert a["id"] == b["id"] and b["reused"] and not a["reused"]
    assert c["id"] != a["id"]
    assert len(S.list_versions(ws)) == 2


def test_profile_flags_identifier_and_missing(ws):
    v = S.import_dataset(ws, churn_csv(n=400, seed=1).encode(), name="a", target="churned")
    prof = v["profile"]
    assert prof["identifier_suspects"] == ["customer_id"]
    assert prof["columns"]["monthly_charges"]["missing"] > 0
    assert prof["columns"]["contract"]["dtype"] == "categorical"
    assert sum(prof["label_counts"].values()) == v["n_rows"]


@pytest.mark.parametrize("payload, message", [
    (b"a,b,y\n1,2,0\n1,2\n", "expected 3 fields"),
    (b"a,a,y\n1,2,0\n", "unique"),
    (b"a,y\n1,0\n2,1\n3,2\n", "exactly 2 target classes"),
    (b"a,y\n1,0\ninf,1\n", "non-finite"),
    (b"a,y\n1,\n2,1\n", "missing values"),
    (b"\xff\xfe\x00a", "not UTF-8"),
    (b"a,y\n", "no rows"),
])
def test_bad_inputs_are_rejected(ws, payload, message):
    with pytest.raises(InputInvalid, match=message):
        S.import_dataset(ws, payload, name="bad", target="y")


def test_unknown_target(ws):
    with pytest.raises(InputInvalid, match="target column"):
        S.import_dataset(ws, b"a,b\n1,2\n", name="x", target="nope")
