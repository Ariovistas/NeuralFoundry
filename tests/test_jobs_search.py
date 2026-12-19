"""Durable job queue (leases, fencing tokens, cancel, retry, recovery) and validation-only search."""
import pytest

from neuralfoundry import jobs, search
from neuralfoundry.errors import Blocked, InputInvalid, NotFound


# ------------------------------------------------------------------ queue semantics
def test_enqueue_validates(ws):
    with pytest.raises(InputInvalid):
        jobs.enqueue(ws, "mine_bitcoin", {})
    with pytest.raises(InputInvalid):
        jobs.enqueue(ws, "sleep", {}, max_seconds=0)
    with pytest.raises(InputInvalid):
        jobs.enqueue(ws, "sleep", {}, max_seconds=jobs.MAX_SECONDS + 1)
    with pytest.raises(InputInvalid, match="experiment_id"):
        jobs.enqueue(ws, "train", {})


def test_train_job_gets_preassigned_run_id(ws):
    j = jobs.enqueue(ws, "train", {"experiment_id": "ex_x"})
    assert j["state"] == "QUEUED" and j["payload"]["run_id"].startswith("run_")


def test_claim_is_fifo_and_bumps_token(ws):
    a = jobs.enqueue(ws, "sleep", {"seconds": 0})
    b = jobs.enqueue(ws, "sleep", {"seconds": 0})
    c1 = jobs.claim(ws, "w1", now=100.0)
    assert c1["id"] == a["id"] and c1["state"] == "RUNNING" and c1["lease_token"] == 1 and c1["attempts"] == 1
    assert jobs.claim(ws, "w2", now=100.0)["id"] == b["id"]
    assert jobs.claim(ws, "w3", now=100.0) is None


def test_stale_token_cannot_finish(ws):
    jobs.enqueue(ws, "sleep", {})
    j = jobs.claim(ws, "w1", now=0.0, lease=5)
    assert jobs.reconcile(ws, now=10.0) == [j["id"]]
    assert jobs.get_job(ws, j["id"])["state"] == "INTERRUPTED"
    with pytest.raises(jobs.StaleLease):
        jobs.complete(ws, j["id"], j["lease_token"], {"late": True})


def test_heartbeat_extends_lease_only_for_current_token(ws):
    jobs.enqueue(ws, "sleep", {})
    j = jobs.claim(ws, "w1", now=0.0, lease=5)
    assert jobs.heartbeat(ws, j["id"], j["lease_token"], lease=5, now=4.0)
    assert jobs.reconcile(ws, now=8.0) == []  # extended to 9.0
    assert not jobs.heartbeat(ws, j["id"], j["lease_token"] + 1, now=4.0)


def test_complete_and_fail_record_results(ws):
    jobs.enqueue(ws, "sleep", {})
    jobs.enqueue(ws, "sleep", {})
    a = jobs.claim(ws, "w")
    b = jobs.claim(ws, "w")
    jobs.complete(ws, a["id"], a["lease_token"], {"ok": 1})
    jobs.fail(ws, b["id"], b["lease_token"], {"error": "BOOM"})
    assert jobs.get_job(ws, a["id"])["result"] == {"ok": 1}
    assert jobs.get_job(ws, b["id"])["error"]["error"] == "BOOM"
    with pytest.raises(jobs.StaleLease):
        jobs.complete(ws, a["id"], a["lease_token"], {"twice": 1})


def test_cancel_queued_and_running(ws):
    q = jobs.enqueue(ws, "sleep", {})
    assert jobs.request_cancel(ws, q["id"])["state"] == "CANCELLED"
    with pytest.raises(Blocked):
        jobs.request_cancel(ws, q["id"])
    jobs.enqueue(ws, "sleep", {})
    r = jobs.claim(ws, "w")
    after = jobs.request_cancel(ws, r["id"])
    assert after["state"] == "RUNNING" and after["cancel_requested"] == 1


def test_cancelled_job_is_never_claimed(ws):
    q = jobs.enqueue(ws, "sleep", {})
    jobs.request_cancel(ws, q["id"])
    assert jobs.claim(ws, "w") is None


def test_retry_rules(ws):
    jobs.enqueue(ws, "sleep", {"seconds": 1})
    j = jobs.claim(ws, "w")
    with pytest.raises(Blocked):
        jobs.retry(ws, j["id"])
    jobs.fail(ws, j["id"], j["lease_token"], {"error": "X"})
    again = jobs.retry(ws, j["id"])
    assert again["id"] != j["id"] and again["state"] == "QUEUED" and again["payload"] == {"seconds": 1}


def test_unknown_job(ws):
    with pytest.raises(NotFound):
        jobs.get_job(ws, "job_nope")


def test_execute_sleep_in_process(ws):
    j = jobs.enqueue(ws, "sleep", {"seconds": 0.01})
    assert jobs.execute(ws, j) == {"slept": 0.01}


def test_supervised_timeout_kills_child(ws):
    jobs.enqueue(ws, "sleep", {"seconds": 30}, max_seconds=0.5)
    j = jobs.claim(ws, "sup", lease=5)
    out = jobs.run_supervised(ws, j, lease=5, poll=0.05, grace=1)
    assert out["state"] == "FAILED" and out["error"]["error"] == "TIMEOUT"


def test_worker_runs_a_real_train_job(trained):
    ws = trained["ws"]
    j = jobs.enqueue(ws, "train", {"experiment_id": trained["mlp_exp"]["id"]})
    done = jobs.run_worker(ws, max_jobs=1, lease=10)
    got = next(d for d in done if d["id"] == j["id"])
    assert got["state"] == "SUCCEEDED" and got["result"]["run_id"] == j["payload"]["run_id"]
    assert got["result"]["state"] == "SUCCEEDED"


# ------------------------------------------------------------------ search
@pytest.mark.parametrize("family, space, msg", [
    ("svm", {"C": {"type": "float", "low": 0, "high": 1}}, "unknown family"),
    ("forest", {}, "empty"),
    ("forest", {"learning_rate": {"type": "float", "low": 0, "high": 1}}, "not a searchable"),
    ("forest", {"max_depth": {"type": "int", "low": 5, "high": 2}}, "low < high"),
    ("forest", {"max_depth": {"type": "int", "low": 1.5, "high": 4}}, "integers"),
    ("mlp", {"lr": {"type": "log_float", "low": 0, "high": 1}}, "low > 0"),
    ("mlp", {"hidden": {"type": "categorical", "choices": []}}, "non-empty"),
    ("mlp", {"lr": {"type": "uniform", "low": 0.1, "high": 1}}, "type must be"),
])
def test_space_validation(family, space, msg):
    with pytest.raises(InputInvalid, match=msg):
        search.validate_space(family, space)


def test_proposals_are_deterministic_and_in_range():
    space = search.validate_space("mlp", {"lr": {"type": "log_float", "low": 1e-4, "high": 1e-1},
                                          "dropout": {"type": "float", "low": 0.0, "high": 0.5},
                                          "batch_size": {"type": "int", "low": 16, "high": 128},
                                          "hidden": {"type": "categorical", "choices": [[16], [32, 16]]}})
    ps = [search.propose(space, 7, i) for i in range(20)]
    assert ps == [search.propose(space, 7, i) for i in range(20)]
    assert all(1e-4 <= p["lr"] <= 1e-1 and 16 <= p["batch_size"] <= 128 and p["hidden"] in ([16], [32, 16]) for p in ps)
    assert len({p["lr"] for p in ps}) > 10


def test_trial_spec_builds_mlp_graph():
    spec = search.trial_spec({"model": {"training": {"epochs": 5}}}, "mlp", {"hidden": [8], "lr": 0.01})
    assert spec["model"]["kind"] == "graph" and spec["model"]["training"] == {"epochs": 5, "lr": 0.01}
    f = search.trial_spec({}, "forest", {"max_depth": 3})
    assert f["model"] == {"kind": "forest", "max_depth": 3}


def test_test_cohort_objective_is_refused(trained):
    with pytest.raises(Blocked, match="validation cohort only"):
        search.create_study(trained["ws"], trained["base"], "forest",
                            {"max_depth": {"type": "int", "low": 2, "high": 4}}, cohort="test")


@pytest.mark.parametrize("kw", [{"objective": "accuracy"}, {"n_trials": 0}, {"n_trials": 51},
                                {"max_seconds": 0}, {"pruner": "hyperband"}])
def test_study_config_validation(trained, kw):
    with pytest.raises(InputInvalid):
        search.create_study(trained["ws"], trained["base"], "forest",
                            {"max_depth": {"type": "int", "low": 2, "high": 4}}, **kw)


def test_study_is_idempotent_and_runs(trained):
    ws = trained["ws"]
    space = {"max_depth": {"type": "int", "low": 2, "high": 5}, "n_estimators": {"type": "int", "low": 5, "high": 20}}
    a = search.create_study(ws, trained["base"], "forest", space, n_trials=3, objective="roc_auc", seed=2)
    b = search.create_study(ws, trained["base"], "forest", space, n_trials=3, objective="roc_auc", seed=2)
    assert a["id"] == b["id"]
    out = search.run_study(ws, a["id"])
    st = search.get_study(ws, a["id"])
    assert st["state"] == "COMPLETE" and len(st["trials"]) == 3
    best = search.best_trial(st)
    assert best["value"] == max(t["value"] for t in st["trials"] if t["state"] == "COMPLETE")
    assert out is not None and a["id"] in [s["id"] for s in search.list_studies(ws)]


def test_median_pruning_helper():
    trials = [{"state": "COMPLETE", "intermediate": [1.0, 0.8, 0.6]}, {"state": "COMPLETE", "intermediate": [1.2, 1.0]},
              {"state": "PRUNED", "intermediate": [9.0, 9.0, 9.0]}]
    assert search._median_at(trials, 2) == pytest.approx(0.9)
    assert search._median_at(trials, 3) is None  # one completed trial is not enough to prune against
