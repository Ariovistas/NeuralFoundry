import warnings

import pytest

from neuralfoundry import service as S
from neuralfoundry.data.synthetic import churn_csv
from neuralfoundry.graph import mlp_graph
from neuralfoundry.store import Workspace

warnings.filterwarnings("ignore")

FAST_TRAINING = {"epochs": 25, "patience": 6, "batch_size": 64, "lr": 0.003}


@pytest.fixture()
def ws(tmp_path):
    w = Workspace.init(tmp_path / "ws")
    yield w
    w.close()


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One small end-to-end workspace shared by the workflow tests (logistic + MLP on the same split)."""
    w = Workspace.init(tmp_path_factory.mktemp("flow") / "ws")
    v = S.import_dataset(w, churn_csv(n=1500, seed=3).encode(), name="churn", target="churned")
    sp = S.create_split(w, v["id"], exclude=["customer_id"])
    base = {"dataset_version": v["id"], "split_id": sp["id"], "excluded_columns": ["customer_id"]}
    lg = S.create_experiment(w, {**base, "model": {"kind": "logistic"}})
    mx = S.create_experiment(w, {**base, "model": {"kind": "graph", "graph": mlp_graph([32, 16]),
                                                   "training": FAST_TRAINING}})
    r_log = S.submit_run(w, lg["id"])
    r_mlp = S.submit_run(w, mx["id"])
    yield {"ws": w, "version": v, "split": sp, "base": base, "logistic": r_log, "mlp": r_mlp, "mlp_exp": mx}
    w.close()
