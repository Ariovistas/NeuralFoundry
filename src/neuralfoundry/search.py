"""Bounded hyper-parameter search on the validation cohort (capability C12).

A study fixes the dataset version, the split, the model family and a typed search space. Trials are proposed
by a seeded sampler in a recorded order, each trial is an ordinary experiment + run (so the registry keeps
every one of them, including failed and pruned trials), and the winner is chosen only from COMPLETE trials.

* Objective: a validation metric. A test-cohort objective is refused before anything runs.
* Budgets: a trial cap and a wall-clock cap; whichever comes first stops proposing.
* Pruning (neural family): after `warmup` epochs, a trial whose validation loss is worse than the median of
  completed trials at the same epoch is stopped and recorded as PRUNED.
* Resumable: re-running a study skips finished trial numbers and regenerates the same proposals.

This is a small, dependency-free sampler (seeded random search with median pruning) rather than Optuna; the
plan's Optuna integration would slot in behind the same study and trial records.
"""

from __future__ import annotations

import copy
import json
import math
import time

import numpy as np

from .errors import Blocked, InputInvalid, NFError, NotFound
from .graph import mlp_graph
from .store import Workspace
from .util import sha256_json, short_id, utc_now

FAMILIES = {
    "logistic": {"C"},
    "forest": {"n_estimators", "max_depth", "min_samples_leaf"},
    "tree": {"max_depth", "min_samples_leaf"},
    "mlp": {"hidden", "dropout", "lr", "weight_decay", "batch_size"},
}
OBJECTIVES = {"log_loss": "minimize", "brier": "minimize", "roc_auc": "maximize", "macro_f1": "maximize",
              "balanced_accuracy": "maximize"}
MAX_TRIALS = 50
MAX_STUDY_SECONDS = 3600


def validate_space(family: str, space: dict) -> dict:
    if family not in FAMILIES:
        raise InputInvalid(f"unknown family {family!r}; one of {sorted(FAMILIES)}")
    if not space:
        raise InputInvalid("search space is empty")
    out = {}
    for name, spec in space.items():
        if name not in FAMILIES[family]:
            raise InputInvalid(f"{name!r} is not a searchable parameter of {family} ({sorted(FAMILIES[family])})")
        t = spec.get("type")
        if t == "categorical":
            if not spec.get("choices"):
                raise InputInvalid(f"{name}: categorical needs a non-empty choices list")
            out[name] = {"type": t, "choices": list(spec["choices"])}
        elif t in ("int", "float", "log_float"):
            lo, hi = spec.get("low"), spec.get("high")
            if not isinstance(lo, (int, float)) or not isinstance(hi, (int, float)) or lo >= hi:
                raise InputInvalid(f"{name}: needs numeric low < high")
            if t == "log_float" and lo <= 0:
                raise InputInvalid(f"{name}: log_float needs low > 0")
            if t == "int" and (int(lo) != lo or int(hi) != hi):
                raise InputInvalid(f"{name}: int bounds must be integers")
            out[name] = {"type": t, "low": lo, "high": hi}
        else:
            raise InputInvalid(f"{name}: type must be categorical, int, float or log_float")
    return out


def propose(space: dict, seed: int, number: int) -> dict:
    """Deterministic proposal for trial `number` (independent of how many trials ran before)."""
    rng = np.random.default_rng([seed, number])
    out = {}
    for name in sorted(space):
        s = space[name]
        if s["type"] == "categorical":
            out[name] = s["choices"][int(rng.integers(0, len(s["choices"])))]
        elif s["type"] == "int":
            out[name] = int(rng.integers(int(s["low"]), int(s["high"]) + 1))
        elif s["type"] == "float":
            out[name] = float(round(rng.uniform(s["low"], s["high"]), 6))
        else:
            out[name] = float(f"{math.exp(rng.uniform(math.log(s['low']), math.log(s['high']))):.6g}")
    return out


def trial_spec(base: dict, family: str, params: dict) -> dict:
    spec = copy.deepcopy(base)
    if family == "mlp":
        hidden = params.get("hidden", [32, 16])
        hidden = [int(h) for h in (hidden if isinstance(hidden, list) else [hidden])]
        graph = mlp_graph(hidden, dropout=float(params.get("dropout", 0.1)))
        training = dict(spec.get("model", {}).get("training", {}))
        for k in ("lr", "weight_decay", "batch_size"):
            if k in params:
                training[k] = params[k]
        spec["model"] = {"kind": "graph", "graph": graph, "training": training}
    else:
        spec["model"] = {**spec.get("model", {}), "kind": family, **params}
    return spec


def create_study(ws: Workspace, base: dict, family: str, space: dict, *, objective: str = "log_loss",
                 cohort: str = "validation", n_trials: int = 8, max_seconds: float = 600, seed: int = 0,
                 pruner: str = "median", warmup_epochs: int = 5) -> dict:
    if cohort != "validation":
        raise Blocked(f"search objectives read the validation cohort only; {cohort!r} is refused "
                      "(the test cohort opens once, through the final test)")
    if objective not in OBJECTIVES:
        raise InputInvalid(f"objective must be one of {sorted(OBJECTIVES)}")
    if not (1 <= n_trials <= MAX_TRIALS):
        raise InputInvalid(f"n_trials must be in 1..{MAX_TRIALS}")
    if not (0 < max_seconds <= MAX_STUDY_SECONDS):
        raise InputInvalid(f"max_seconds must be in (0, {MAX_STUDY_SECONDS}]")
    if pruner not in ("median", "none"):
        raise InputInvalid("pruner must be 'median' or 'none'")
    space = validate_space(family, space)
    from . import service as S

    # compile one proposal now so a bad base spec fails before any trial is recorded
    S.validate_experiment(ws, trial_spec(base, family, propose(space, seed, 0)))
    config = {"family": family, "objective": objective, "direction": OBJECTIVES[objective], "cohort": cohort,
              "n_trials": n_trials, "max_seconds": max_seconds, "seed": seed, "pruner": pruner,
              "warmup_epochs": warmup_epochs, "sampler": "seeded random (numpy PCG64, per-trial stream)"}
    sid = short_id("st", sha256_json({"base": base, "space": space, "config": config}))
    if not ws.q1("SELECT id FROM study WHERE id=?", (sid,)):
        with ws.tx() as conn:
            conn.execute("INSERT INTO study(id, experiment_base_json, space_json, config_json, state, created_at) "
                         "VALUES (?,?,?,?,?,?)", (sid, json.dumps(base), json.dumps(space), json.dumps(config),
                                                 "CREATED", utc_now()))
            ws.event(sid, "study.created", {"family": family, "objective": objective}, conn)
    return get_study(ws, sid)


def get_study(ws: Workspace, sid: str) -> dict:
    r = ws.q1("SELECT * FROM study WHERE id=?", (sid,))
    if not r:
        raise NotFound(f"study {sid} not found")
    d = dict(r)
    d["base"] = json.loads(d.pop("experiment_base_json"))
    d["space"] = json.loads(d.pop("space_json"))
    d["config"] = json.loads(d.pop("config_json"))
    d["trials"] = []
    for t in ws.q("SELECT * FROM trial WHERE study_id=? ORDER BY number", (sid,)):
        td = dict(t)
        td["params"] = json.loads(td.pop("params_json"))
        td["intermediate"] = json.loads(td.pop("intermediate_json") or "[]")
        d["trials"].append(td)
    return d


def list_studies(ws: Workspace) -> list[dict]:
    return [get_study(ws, r["id"]) for r in ws.q("SELECT id FROM study ORDER BY created_at")]


def _record(ws: Workspace, sid: str, number: int, params: dict, state: str, value=None, run_id=None,
            intermediate=None, reason=None) -> None:
    with ws.tx() as conn:
        conn.execute("INSERT OR REPLACE INTO trial(study_id, number, params_json, state, value, run_id, "
                     "intermediate_json, reason) VALUES (?,?,?,?,?,?,?,?)",
                     (sid, number, json.dumps(params), state, value, run_id, json.dumps(intermediate or []), reason))
        ws.event(sid, f"trial.{state.lower()}", {"number": number, "value": value}, conn)


def _median_at(trials: list[dict], epoch: int) -> float | None:
    vals = [t["intermediate"][epoch - 1] for t in trials
            if t["state"] == "COMPLETE" and len(t["intermediate"]) >= epoch]
    return float(np.median(vals)) if len(vals) >= 2 else None


def best_trial(study: dict) -> dict | None:
    done = [t for t in study["trials"] if t["state"] == "COMPLETE" and t["value"] is not None]
    if not done:
        return None
    sign = 1 if study["config"]["direction"] == "minimize" else -1
    return min(done, key=lambda t: (sign * t["value"], t["number"]))


def run_study(ws: Workspace, sid: str, progress=None) -> dict:
    from . import service as S
    from .train import Pruned

    say = progress or (lambda _m: None)
    study = get_study(ws, sid)
    cfg = study["config"]
    with ws.tx() as conn:
        conn.execute("UPDATE study SET state='RUNNING' WHERE id=?", (sid,))
    t0 = time.time()
    done_numbers = {t["number"] for t in study["trials"] if t["state"] in ("COMPLETE", "PRUNED", "FAILED")}
    stop_reason = "trial budget reached"
    for number in range(cfg["n_trials"]):
        if number in done_numbers:
            continue
        if time.time() - t0 > cfg["max_seconds"]:
            stop_reason = "wall-clock budget reached"
            break
        params = propose(study["space"], cfg["seed"], number)
        spec = trial_spec(study["base"], cfg["family"], params)
        curve: list[float] = []
        finished = [t for t in get_study(ws, sid)["trials"]]

        def hook(epoch: int, _tl: float, vl: float, curve=curve, finished=finished) -> None:
            curve.append(vl)
            if cfg["pruner"] == "median" and epoch > cfg["warmup_epochs"]:
                med = _median_at(finished, epoch)
                if med is not None and vl > med:
                    raise Pruned(epoch, f"validation loss {vl:.4f} > median {med:.4f} of completed trials")

        try:
            exp = S.create_experiment(ws, spec)
            run = S.submit_run(ws, exp["id"], epoch_hook=hook)
        except NFError as exc:
            _record(ws, sid, number, params, "FAILED", reason=f"{exc.code}: {exc.message[:200]}")
            say(f"trial {number}: FAILED ({exc.code})")
            continue
        if run["state"] == "CANCELLED" and (run["error"] or {}).get("error") == "PRUNED":
            _record(ws, sid, number, params, "PRUNED", run_id=run["id"], intermediate=curve,
                    reason=run["error"]["message"])
            say(f"trial {number}: PRUNED at epoch {run['error']['epoch']}  {params}")
            continue
        if run["state"] != "SUCCEEDED":
            _record(ws, sid, number, params, "FAILED", run_id=run["id"], reason=f"run ended {run['state']}")
            continue
        value = run["summary"]["validation"].get(cfg["objective"])
        if run["model_kind"] == "graph" and not curve:
            curve = [h["val_loss"] for h in json.loads(ws.get_bytes(run["artifacts"]["history.json"]))]
        _record(ws, sid, number, params, "COMPLETE", value=value, run_id=run["id"], intermediate=curve)
        say(f"trial {number}: {cfg['objective']} {value:.4f}  {params}")
    study = get_study(ws, sid)
    best = best_trial(study)
    with ws.tx() as conn:
        conn.execute("UPDATE study SET state='COMPLETE', best_trial=?, finished_at=? WHERE id=?",
                     (best["number"] if best else None, utc_now(), sid))
        ws.event(sid, "study.complete", {"best": best["number"] if best else None, "stop": stop_reason}, conn)
    counts: dict[str, int] = {}
    for t in study["trials"]:
        counts[t["state"]] = counts.get(t["state"], 0) + 1
    return {"study_id": sid, "best": best, "counts": counts, "stop_reason": stop_reason,
            "seconds": round(time.time() - t0, 2)}
