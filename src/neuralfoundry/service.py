"""Application services shared by the CLI and the HTTP API. Business rules live here, not in either front end."""

from __future__ import annotations

import csv
import io
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .calibration import fit_temperature, select_threshold
from .classical import classical_logits, train_classical, validate_model
from .compiler import check_holdout, compile_experiment, require_compatible
from .data import importer
from .data.split import DEFAULT_FRACTIONS, ROLES, audit_split, make_split, membership_hash
from .errors import Blocked, Corrupt, InputInvalid, JobFailed, NFError, NotFound, SplitLeakage
from .features import apply_transform, feature_groups, fit_transform_state
from .metrics import classification_report, paired_bootstrap, permutation_importance
from .serving import (
    bundle_files,
    data_only_parity,
    drift_reference,
    drift_window,
    export_onnx,
    load_bundle,
    logistic_as_module,
    mark_alerts,
    parity_check,
    score_batch,
)
from .store import Workspace
from .train import Interrupted, Pruned, environment, graph_logits, load_graph_module, logistic_logits, sigmoid, train_graph, train_logistic
from .util import (
    atomic_write_bytes,
    atomic_write_json,
    canonical_json,
    random_id,
    sha256_file,
    sha256_json,
    short_id,
    spreadsheet_safe,
    utc_now,
)

Progress = Callable[[str], None] | None


def _row(r) -> dict:
    return dict(r) if r is not None else {}


# =========================================================================== datasets
def import_dataset(ws: Workspace, data: bytes, *, name: str, target: str,
                   task: str = "binary_classification") -> dict:
    table = importer.parse_csv(data)
    schema = importer.build_schema(table, target, task)
    prof = importer.profile(table, schema)
    src = importer.source_digest(data)
    manifest = importer.dataset_manifest(src, schema)
    vid, mhash = importer.version_id_for(manifest)
    existing = ws.q1("SELECT * FROM dataset_version WHERE id=?", (vid,))
    if existing:
        out = get_version(ws, vid)
        out["reused"] = True
        return out
    with ws.tx() as conn:
        ws.put_bytes(data, "dataset_source", conn)
        conn.execute(
            "INSERT INTO dataset_version(id, name, task, target, manifest_hash, source_sha256, schema_json, "
            "profile_json, n_rows, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (vid, name, task, target, mhash, src, json.dumps(schema), json.dumps(prof), table.n_rows, utc_now()))
        ws.event(vid, "dataset.imported", {"rows": table.n_rows, "source_sha256": src}, conn)
    out = get_version(ws, vid)
    out["reused"] = False
    return out


def get_version(ws: Workspace, vid: str) -> dict:
    r = ws.q1("SELECT * FROM dataset_version WHERE id=?", (vid,))
    if not r:
        raise NotFound(f"dataset version {vid} not found")
    d = _row(r)
    d["schema"] = json.loads(d.pop("schema_json"))
    d["profile"] = json.loads(d.pop("profile_json"))
    return d


def list_versions(ws: Workspace) -> list[dict]:
    return [_row(r) for r in ws.q("SELECT id, name, task, target, n_rows, created_at FROM dataset_version "
                                   "ORDER BY created_at")]


def load_table(ws: Workspace, vid: str) -> importer.Table:
    v = get_version(ws, vid)
    return importer.parse_csv(ws.get_bytes(v["source_sha256"]))


# =========================================================================== splits
def create_split(ws: Workspace, vid: str, *, seed: int = 42, exclude: list[str] | None = None,
                 fractions: dict | None = None, group_duplicates: bool = True, stratify: bool = True,
                 acknowledge_warnings: bool = False) -> dict:
    v = get_version(ws, vid)
    fr = fractions or DEFAULT_FRACTIONS
    if abs(sum(fr.values()) - 1.0) > 1e-9 or set(fr) != set(ROLES) or min(fr.values()) <= 0:
        raise InputInvalid("fractions must cover train/validation/test, be positive and sum to 1")
    policy = {"kind": "stratified_iid" if stratify else "iid", "seed": seed, "fractions": fr,
              "exclude": sorted(set(exclude or [])), "group_duplicates": group_duplicates, "stratify": stratify}
    sid = short_id("sp", sha256_json({"version": vid, "policy": policy}))
    table = load_table(ws, vid)
    roles = make_split(table, v["schema"], policy)
    audit = audit_split(table, v["schema"], v["profile"], policy, roles)
    status = {"pass": "ready", "warn": "ready" if acknowledge_warnings else "needs_acknowledgement",
              "fail": "blocked"}[audit["status"]]
    existing = ws.q1("SELECT * FROM split WHERE id=?", (sid,))
    if existing:
        if existing["status"] == "needs_acknowledgement" and status == "ready":
            with ws.tx() as conn:
                conn.execute("UPDATE split SET status='ready' WHERE id=?", (sid,))
                ws.event(sid, "split.warnings_acknowledged", {}, conn)
        return get_split(ws, sid)
    mh = membership_hash(vid, roles)
    with ws.tx() as conn:
        msha = ws.put_json({"version": vid, "roles": roles}, "split_membership", conn)
        conn.execute("INSERT INTO split(id, version_id, policy_json, membership_hash, membership_sha256, audit_json, "
                     "status, created_at) VALUES (?,?,?,?,?,?,?,?)",
                     (sid, vid, json.dumps(policy), mh, msha, json.dumps(audit), status, utc_now()))
        ws.event(sid, "split.created", {"status": status, "audit": audit["status"]}, conn)
    return get_split(ws, sid)


def get_split(ws: Workspace, sid: str) -> dict:
    r = ws.q1("SELECT * FROM split WHERE id=?", (sid,))
    if not r:
        raise NotFound(f"split {sid} not found")
    d = _row(r)
    d["policy"] = json.loads(d.pop("policy_json"))
    d["audit"] = json.loads(d.pop("audit_json"))
    return d


def split_roles(ws: Workspace, split: dict) -> list[str]:
    m = ws.get_json(split["membership_sha256"])
    if membership_hash(split["version_id"], m["roles"]) != split["membership_hash"]:
        raise Corrupt(f"split {split['id']} membership does not match its hash")
    return m["roles"]


# =========================================================================== experiments
def validate_experiment(ws: Workspace, spec: dict) -> dict:
    for key in ("dataset_version", "split_id", "model"):
        if key not in spec:
            raise InputInvalid(f"spec is missing {key!r}")
    v = get_version(ws, spec["dataset_version"])
    split = get_split(ws, spec["split_id"])
    return compile_experiment(spec, schema=v["schema"], profile=v["profile"], split=split)


def create_experiment(ws: Workspace, spec: dict) -> dict:
    compiled = validate_experiment(ws, spec)
    s, plan = compiled["spec"], compiled["plan"]
    eid = short_id("ex", plan["spec_hash"])
    if not ws.q1("SELECT id FROM experiment WHERE id=?", (eid,)):
        with ws.tx() as conn:
            conn.execute("INSERT INTO experiment(id, version_id, split_id, spec_json, spec_hash, plan_json, created_at) "
                         "VALUES (?,?,?,?,?,?,?)",
                         (eid, s["dataset_version"], s["split_id"], canonical_json(s), plan["spec_hash"],
                          json.dumps(plan), utc_now()))
            ws.event(eid, "experiment.created", {"plan_hash": plan["plan_hash"]}, conn)
    return get_experiment(ws, eid)


def get_experiment(ws: Workspace, eid: str) -> dict:
    r = ws.q1("SELECT * FROM experiment WHERE id=?", (eid,))
    if not r:
        raise NotFound(f"experiment {eid} not found")
    d = _row(r)
    d["spec"] = json.loads(d.pop("spec_json"))
    d["plan"] = json.loads(d.pop("plan_json"))
    return d


# =========================================================================== runs
def submit_run(ws: Workspace, eid: str, *, stop_after_epoch: int | None = None, progress: Progress = None,
               run_id: str | None = None, epoch_hook: Callable[[int, float, float], None] | None = None) -> dict:
    exp = get_experiment(ws, eid)
    split = get_split(ws, exp["split_id"])
    if split["status"] != "ready":
        raise SplitLeakage(f"split {split['id']} is {split['status']}")
    holdout = check_holdout(split)
    env = environment()
    rid = run_id or random_id("run")
    if ws.q1("SELECT id FROM run WHERE id=?", (rid,)):
        raise Blocked(f"run id {rid} already exists")
    with ws.tx() as conn:
        conn.execute("INSERT INTO run(id, experiment_id, model_kind, seed, state, holdout_state, exploratory, "
                     "environment_json, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                     (rid, eid, exp["spec"]["model"]["kind"], exp["spec"]["seed"], "QUEUED", holdout,
                      int(holdout != "sealed"), json.dumps(env), utc_now()))
        ws.event(rid, "run.queued", {"experiment": eid}, conn)
    return _execute(ws, rid, resume=False, stop_after_epoch=stop_after_epoch, progress=progress,
                    epoch_hook=epoch_hook)


def resume_run(ws: Workspace, rid: str, *, progress: Progress = None) -> dict:
    run = get_run(ws, rid)
    if run["state"] != "INTERRUPTED":
        raise Blocked(f"run {rid} is {run['state']}; only INTERRUPTED runs can resume")
    if run["model_kind"] != "graph":
        raise Blocked("only neural runs keep epoch checkpoints; re-submit the experiment instead")
    if environment()["environment_hash"] != run["environment"]["environment_hash"]:
        raise Blocked("environment changed since the run started; resume would not be reproducible")
    return _execute(ws, rid, resume=True, progress=progress)


def _prepare(ws: Workspace, exp: dict) -> dict:
    spec = exp["spec"]
    v = get_version(ws, spec["dataset_version"])
    split = get_split(ws, spec["split_id"])
    table = load_table(ws, v["id"])
    roles = split_roles(ws, split)
    idx = {r: np.array([i for i, x in enumerate(roles) if x == r], dtype=np.int64) for r in ROLES}
    labels = table.raw[v["schema"]["target"]]
    pos = v["schema"]["positive_class"]
    y = np.array([1 if lab == pos else 0 for lab in labels], dtype=np.int64)
    features = exp["plan"]["features"]
    tr = spec["transform"]
    state = fit_transform_state(table.raw, v["schema"], features, idx["train"], standardize=tr["standardize"],
                                missing_indicators=tr["missing_indicators"],
                                membership_hash=split["membership_hash"])
    return {"spec": spec, "version": v, "split": split, "table": table, "idx": idx, "y": y,
            "state": state, "features": features}


def _execute(ws: Workspace, rid: str, *, resume: bool, stop_after_epoch: int | None = None,
             progress: Progress = None, epoch_hook: Callable[[int, float, float], None] | None = None) -> dict:
    run = get_run(ws, rid)
    exp = get_experiment(ws, run["experiment_id"])
    ws.transition_run(rid, run["state"], "RUNNING")
    say = progress or (lambda _m: None)
    try:
        p = _prepare(ws, exp)
        spec, idx, y, state = p["spec"], p["idx"], p["y"], p["state"]
        Xtr, _ = apply_transform(state, p["table"].raw, idx["train"])
        Xva, _ = apply_transform(state, p["table"].raw, idx["validation"])
        staging = ws.staging_dir(rid)
        model = spec["model"]
        artifacts: dict[str, bytes] = {}
        summary: dict[str, Any] = {}
        if model["kind"] == "logistic":
            params = train_logistic(Xtr, y[idx["train"]], model, spec["seed"])
            va_logits = logistic_logits(params, Xva)
            artifacts["model.json"] = (json.dumps(params, indent=1) + "\n").encode()
            summary.update(n_iter=params["n_iter"], params=len(params["coef"]) + 1)
        elif model["kind"] in ("majority", "tree", "forest"):
            params = train_classical(Xtr, y[idx["train"]], model, spec["seed"], X_check=Xva)
            va_logits = classical_logits(params, Xva)
            artifacts["model.json"] = (json.dumps(params) + "\n").encode()
            summary.update(params=params["params"], persistence="data-only JSON")
            if model["kind"] != "majority":
                summary.update(max_depth_reached=params["max_depth_reached"], trees=len(params["trees"]),
                               reconstruction_max_diff=params["reconstruction_max_diff"])
        else:
            lineage = {"version": p["version"]["manifest_hash"], "membership": p["split"]["membership_hash"],
                       "transform": state["state_hash"], "spec": exp["spec_hash"],
                       "environment": run["environment"]["environment_hash"], "seed": spec["seed"]}
            result = train_graph(Xtr, y[idx["train"]], Xva, y[idx["validation"]], model, spec["seed"], staging,
                                 lineage, stop_after_epoch=stop_after_epoch, resume=resume,
                                 on_epoch=lambda e, tl, vl: (say(f"epoch {e:3d}  train {tl:.4f}  val {vl:.4f}"),
                                                             epoch_hook and epoch_hook(e, tl, vl)))
            va_logits = graph_logits(result["module"], Xva)
            artifacts["weights.pt"] = result["weights"]
            artifacts["graph.json"] = (json.dumps(model["graph"], indent=1) + "\n").encode()
            artifacts["history.json"] = (json.dumps(result["history"], indent=1) + "\n").encode()
            summary.update(best_epoch=result["best_epoch"], best_val_loss=result["best_val_loss"],
                           stopped=result["stopped"], epochs_run=len(result["history"]),
                           params=result["graph_report"]["params"], graph_hash=result["graph_report"]["graph_hash"],
                           layers=result["graph_report"]["layers"], resumed=resume)
        if not np.all(np.isfinite(va_logits)):
            raise JobFailed("model produced non-finite validation outputs")
        yva = y[idx["validation"]]
        temperature = 1.0
        if spec["calibration"]["method"] == "temperature":
            cal = fit_temperature(va_logits, yva)
            temperature = cal["temperature"]
            artifacts["calibration.json"] = (json.dumps(cal, indent=1) + "\n").encode()
            summary["calibration"] = cal
        va_prob = sigmoid(va_logits / temperature)
        thr = float(spec["threshold"]["value"])
        if spec["threshold"]["selected_on"] == "validation":
            sel = select_threshold(va_prob, yva, spec["threshold"]["objective"],
                                   cost_fp=spec["threshold"].get("cost_fp", 1.0),
                                   cost_fn=spec["threshold"].get("cost_fn", 1.0))
            thr = sel["threshold"]
            artifacts["threshold.json"] = (json.dumps(sel, indent=1) + "\n").encode()
        summary["decision"] = {"threshold": thr, "temperature": temperature,
                               "threshold_selected_on": spec["threshold"]["selected_on"]}
        report = classification_report(yva, va_prob, thr)
        report["cohort"] = "validation"
        artifacts["transform.json"] = (json.dumps(state, indent=1) + "\n").encode()
        artifacts["validation_report.json"] = (json.dumps(report, indent=1) + "\n").encode()
        artifacts["predictions_validation.csv"] = predictions_csv(
            p, idx["validation"], "validation", va_prob, thr).encode()
        summary["validation"] = {k: report[k] for k in
                                 ("roc_auc", "log_loss", "brier", "macro_f1", "balanced_accuracy", "accuracy")}
        summary["validation"]["ece"] = report["calibration"]["ece"]
        summary["predictions_validation_sha256"] = sha256_json(va_prob.round(10).tolist())
    except Pruned as stop:
        ws.transition_run(rid, "RUNNING", "CANCELLED",
                          error_json=json.dumps({"error": "PRUNED", "message": str(stop), "epoch": stop.epoch}),
                          finished_at=utc_now())
        shutil.rmtree(ws.root / "staging" / rid, ignore_errors=True)
        return get_run(ws, rid)
    except Interrupted as stop:
        ws.transition_run(rid, "RUNNING", "INTERRUPTED",
                          error_json=json.dumps({"error": "WORKER_LOST", "message": str(stop),
                                                 "last_committed_epoch": stop.epoch}))
        return get_run(ws, rid)
    except NFError as exc:
        ws.transition_run(rid, "RUNNING", "FAILED", error_json=json.dumps(exc.to_dict()), finished_at=utc_now())
        raise
    except Exception as exc:  # never label an unexpected crash a success
        ws.transition_run(rid, "RUNNING", "FAILED",
                          error_json=json.dumps({"error": "JOB_FAILED", "message": f"{type(exc).__name__}: {exc}"}),
                          finished_at=utc_now())
        raise JobFailed(f"run failed: {type(exc).__name__}: {exc}") from exc

    # commit: bytes into the content store, then references + state change in one transaction
    with ws.tx() as conn:
        refs = {role: ws.put_bytes(data, role, conn) for role, data in artifacts.items()}
        manifest = run_manifest(rid, exp, p, run, refs, summary)
        refs["run_manifest.json"] = ws.put_json(manifest, "run_manifest", conn)
        for role, sha in refs.items():
            conn.execute("INSERT OR REPLACE INTO run_artifact(run_id, role, sha256) VALUES (?,?,?)", (rid, role, sha))
        for name, value in summary["validation"].items():
            conn.execute("INSERT OR REPLACE INTO metric(run_id, cohort, name, step, value) VALUES (?,?,?,?,?)",
                         (rid, "validation", name, 0, value))
        if model["kind"] == "graph":
            for h in result["history"]:
                for name in ("train_loss", "val_loss"):
                    conn.execute("INSERT OR REPLACE INTO metric(run_id, cohort, name, step, value) VALUES (?,?,?,?,?)",
                                 (rid, "train" if name == "train_loss" else "validation", name, h["epoch"], h[name]))
        cur = conn.execute("UPDATE run SET state='SUCCEEDED', summary_json=?, finished_at=?, error_json=NULL "
                           "WHERE id=? AND state='RUNNING'", (json.dumps(summary), utc_now(), rid))
        if cur.rowcount != 1:
            raise Blocked("run state changed during commit; result discarded")
        ws.event(rid, "run.succeeded", {"artifacts": len(refs)}, conn)
    shutil.rmtree(ws.root / "staging" / rid, ignore_errors=True)
    return get_run(ws, rid)


def run_manifest(rid: str, exp: dict, p: dict, run: dict, refs: dict, summary: dict) -> dict:
    return {
        "format_version": 1,
        "neuralfoundry": __version__,
        "run_id": rid,
        "experiment_id": exp["id"],
        "spec_hash": exp["spec_hash"],
        "plan_hash": exp["plan"]["plan_hash"],
        "dataset_version": p["version"]["id"],
        "dataset_manifest_hash": p["version"]["manifest_hash"],
        "split_id": p["split"]["id"],
        "membership_hash": p["split"]["membership_hash"],
        "transform_hash": p["state"]["state_hash"],
        "environment": run["environment"],
        "seed": exp["spec"]["seed"],
        "model_kind": exp["spec"]["model"]["kind"],
        "holdout_state": run["holdout_state"],
        "artifacts": refs,
        "predictions_validation_sha256": summary["predictions_validation_sha256"],
        "metric_definitions": "binary_v1 (definition_version 1)",
    }


def predictions_csv(p: dict, rows: np.ndarray, cohort: str, prob: np.ndarray, thr: float) -> str:
    v = p["version"]
    passthrough = [c for c in p["spec"]["excluded_columns"] if c in p["table"].raw]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["dataset_version", "row_id", "cohort", *passthrough, "y_true", f"prob_{v['schema']['positive_class']}",
                "pred"])
    for r, pr in zip(rows, prob):
        w.writerow([v["id"], int(r), cohort, *[spreadsheet_safe(p["table"].raw[c][r]) for c in passthrough],
                    int(p["y"][r]), f"{pr:.6f}", int(pr >= thr)])
    return buf.getvalue()


def get_run(ws: Workspace, rid: str) -> dict:
    r = ws.q1("SELECT * FROM run WHERE id=?", (rid,))
    if not r:
        raise NotFound(f"run {rid} not found")
    d = _row(r)
    d["environment"] = json.loads(d.pop("environment_json"))
    d["summary"] = json.loads(d.pop("summary_json") or "null")
    d["error"] = json.loads(d.pop("error_json") or "null")
    d["artifacts"] = {a["role"]: a["sha256"] for a in ws.q("SELECT role, sha256 FROM run_artifact WHERE run_id=?",
                                                          (rid,))}
    exp = ws.q1("SELECT version_id, split_id FROM experiment WHERE id=?", (d["experiment_id"],))
    d["version_id"], d["split_id"] = exp["version_id"], exp["split_id"]
    return d


def list_runs(ws: Workspace) -> list[dict]:
    out = []
    for r in ws.q("SELECT id FROM run ORDER BY created_at, rowid"):
        run = get_run(ws, r["id"])
        run.pop("environment")
        out.append(run)
    return out


def _validation_predictions(ws: Workspace, run: dict) -> dict[int, tuple[int, float]]:
    data = ws.get_bytes(run["artifacts"]["predictions_validation.csv"]).decode()
    rows = list(csv.DictReader(io.StringIO(data)))
    prob_col = next(c for c in rows[0] if c.startswith("prob_"))
    return {int(r["row_id"]): (int(r["y_true"]), float(r[prob_col])) for r in rows}


def _need_success(run: dict) -> None:
    if run["state"] != "SUCCEEDED":
        raise Blocked(f"run {run['id']} is {run['state']}")


def compare_runs(ws: Workspace, a: str, b: str, *, n_boot: int = 1000) -> dict:
    ra, rb = get_run(ws, a), get_run(ws, b)
    _need_success(ra)
    _need_success(rb)
    ma = json.loads(ws.get_bytes(ra["artifacts"]["run_manifest.json"]))
    mb = json.loads(ws.get_bytes(rb["artifacts"]["run_manifest.json"]))
    require_compatible({"version_id": ra["version_id"], "split_id": ra["split_id"],
                        "membership_hash": ma["membership_hash"], "target": ma["dataset_manifest_hash"]},
                       {"version_id": rb["version_id"], "split_id": rb["split_id"],
                        "membership_hash": mb["membership_hash"], "target": mb["dataset_manifest_hash"]})
    pa, pb = _validation_predictions(ws, ra), _validation_predictions(ws, rb)
    if set(pa) != set(pb):
        raise Blocked("validation row ids differ; runs are not comparable")
    ids = sorted(pa)
    y = np.array([pa[i][0] for i in ids])
    xa = np.array([pa[i][1] for i in ids])
    xb = np.array([pb[i][1] for i in ids])
    return {"a": a, "b": b, "cohort": "validation", "rows": len(ids),
            "results": [paired_bootstrap(y, xa, xb, m, n_boot=n_boot) for m in ("roc_auc", "log_loss", "brier")],
            "note": "validation cohort only; the test cohort stays sealed"}


def decision(run: dict) -> tuple[float, float]:
    """(temperature, threshold) frozen in the run summary at training time."""
    d = (run.get("summary") or {}).get("decision") or {}
    return float(d.get("temperature", 1.0)), float(d.get("threshold", 0.5))


def _raw_model(ws: Workspace, run: dict):
    """Return (transform state, raw logits function, model object) rebuilt only from stored artifacts."""
    state = json.loads(ws.get_bytes(run["artifacts"]["transform.json"]))
    if run["model_kind"] == "logistic":
        params = json.loads(ws.get_bytes(run["artifacts"]["model.json"]))
        return state, (lambda X: logistic_logits(params, X)), params
    if run["model_kind"] in ("majority", "tree", "forest"):
        params = json.loads(ws.get_bytes(run["artifacts"]["model.json"]))
        validate_model(params, state["n_features"])
        return state, (lambda X: classical_logits(params, X)), params
    graph = json.loads(ws.get_bytes(run["artifacts"]["graph.json"]))
    module = load_graph_module(graph, state["n_features"], ws.get_bytes(run["artifacts"]["weights.pt"]), run["seed"])
    return state, (lambda X: graph_logits(module, X)), module


def _rebuild(ws: Workspace, run: dict, p: dict | None = None):
    """Like _raw_model, but the logits already include the run's frozen temperature."""
    state, raw, obj = _raw_model(ws, run)
    t, _ = decision(run)
    return state, (lambda X: raw(X) / t), obj


def importance(ws: Workspace, rid: str, repeats: int = 5) -> list[dict]:
    run = get_run(ws, rid)
    _need_success(run)
    p = _prepare(ws, get_experiment(ws, run["experiment_id"]))
    state, logits, _ = _rebuild(ws, run, p)
    Xva, _ = apply_transform(state, p["table"].raw, p["idx"]["validation"])
    return permutation_importance(lambda X: logits(X), Xva, p["y"][p["idx"]["validation"]],
                                  feature_groups(state), repeats=repeats)


def verify_run(ws: Workspace, rid: str) -> dict:
    """Re-hash every referenced artifact and restore the run from its manifest: rebuild the model from stored
    bytes, re-apply the stored transform to the raw rows, and check the validation predictions match."""
    run = get_run(ws, rid)
    _need_success(run)
    checks = []
    for role, sha in sorted(run["artifacts"].items()):
        checks.append({"artifact": role, "ok": ws.verify_object(sha)})
    if not all(c["ok"] for c in checks):
        return {"run": rid, "ok": False, "artifacts": checks, "reason": "an artifact is missing or corrupt"}
    manifest = json.loads(ws.get_bytes(run["artifacts"]["run_manifest.json"]))
    p = _prepare(ws, get_experiment(ws, run["experiment_id"]))
    state, logits, _ = _rebuild(ws, run, p)
    same_transform = state["state_hash"] == p["state"]["state_hash"] == manifest["transform_hash"]
    Xva, _ = apply_transform(state, p["table"].raw, p["idx"]["validation"])
    prob = sigmoid(logits(Xva))
    exact = sha256_json(prob.round(10).tolist()) == manifest["predictions_validation_sha256"]
    # Another CPU or library build can move float32 results in the last bits, so a hash miss falls back to the
    # stored prediction file: every probability within 1e-6 and no decision flipped still counts as restored.
    rows = list(csv.reader(io.StringIO(ws.get_bytes(run["artifacts"]["predictions_validation.csv"]).decode())))
    stored = np.array([float(r[-2]) for r in rows[1:]])
    stored_pred = np.array([int(r[-1]) for r in rows[1:]])
    _, thr = decision(run)
    max_diff = float(np.max(np.abs(stored - prob))) if len(stored) == len(prob) else float("inf")
    close = max_diff <= 1e-6 and np.array_equal(stored_pred, (prob >= thr).astype(int))
    match = exact or close
    return {"run": rid, "ok": same_transform and match, "artifacts": checks, "transform_refit_matches": same_transform,
            "restored_predictions_match": match, "bit_identical": exact, "max_prob_diff": max_diff}


# =========================================================================== holdout
def final_test(ws: Workspace, rid: str, *, acknowledge: bool) -> dict:
    run = get_run(ws, rid)
    _need_success(run)
    done = ws.q1("SELECT * FROM final_test WHERE split_id=?", (run["split_id"],))
    if done:
        if done["run_id"] == rid:
            out = json.loads(done["report_json"])
            out["already_recorded"] = True
            return out
        raise Blocked(f"the test cohort of split {run['split_id']} was already consumed by run {done['run_id']}; "
                      "create a new split (new held-out cohort) to test another candidate")
    if run["exploratory"]:
        raise Blocked("this run was created after the holdout was consumed; it is exploratory")
    if not acknowledge:
        raise Blocked("the final test opens the sealed test cohort once and records it. "
                      "Re-run with --acknowledge-final when this is your chosen candidate")
    exp = get_experiment(ws, run["experiment_id"])
    p = _prepare(ws, exp)
    state, logits, _ = _rebuild(ws, run, p)
    Xte, _ = apply_transform(state, p["table"].raw, p["idx"]["test"])
    prob = sigmoid(logits(Xte))
    temperature, thr = decision(run)
    report = classification_report(p["y"][p["idx"]["test"]], prob, thr)
    report["decision"] = {"threshold": thr, "temperature": temperature, "frozen_from": "validation"}
    report.update(cohort="test", run_id=rid, split_id=run["split_id"], consumed_at=utc_now())
    with ws.tx() as conn:
        sha = ws.put_bytes(predictions_csv(p, p["idx"]["test"], "test", prob, thr).encode(), "predictions_test", conn)
        conn.execute("INSERT OR REPLACE INTO run_artifact(run_id, role, sha256) VALUES (?,?,?)",
                     (rid, "predictions_test.csv", sha))
        conn.execute("INSERT INTO final_test(split_id, run_id, report_json, created_at) VALUES (?,?,?,?)",
                     (run["split_id"], rid, json.dumps(report), utc_now()))
        cur = conn.execute("UPDATE split SET holdout_state='consumed' WHERE id=? AND holdout_state='sealed'",
                           (run["split_id"],))
        if cur.rowcount != 1:
            raise Blocked("holdout state changed concurrently")
        for k in ("roc_auc", "log_loss", "brier", "macro_f1", "balanced_accuracy", "accuracy"):
            conn.execute("INSERT OR REPLACE INTO metric(run_id, cohort, name, step, value) VALUES (?,?,?,?,?)",
                         (rid, "test", k, 0, report[k]))
        ws.event(run["split_id"], "holdout.consumed", {"run": rid}, conn)
    report["already_recorded"] = False
    return report


# =========================================================================== release / bundle
def export_release(ws: Workspace, rid: str, dest: Path | None = None) -> dict:
    run = get_run(ws, rid)
    _need_success(run)
    exp = get_experiment(ws, run["experiment_id"])
    p = _prepare(ws, exp)
    state, raw_logits, obj = _raw_model(ws, run)
    temperature, thr = decision(run)
    Xva, _ = apply_transform(state, p["table"].raw, p["idx"]["validation"])
    if run["model_kind"] in ("majority", "tree", "forest"):
        # data-only profile: the bundle carries the validated node arrays and scores with NumPy
        profile = "data-only"
        model_file, model_bytes = "model.json", (json.dumps(obj) + "\n").encode()
        parity = data_only_parity(obj, raw_logits(Xva), Xva, thr, temperature)
    else:
        profile = "onnx"
        module = logistic_as_module(obj) if run["model_kind"] == "logistic" else obj
        model_file, model_bytes = "model.onnx", export_onnx(module, state["n_features"])
        parity = parity_check(model_bytes, raw_logits(Xva), Xva, thr, temperature=temperature)
    if not parity["passed"]:
        raise Blocked(f"export parity failed: {parity}")
    Xtr, _ = apply_transform(state, p["table"].raw, p["idx"]["train"])
    ref = drift_reference(p["table"].raw, p["features"], p["version"]["schema"], p["idx"]["train"],
                          sigmoid(raw_logits(Xtr) / temperature))
    ft = ws.q1("SELECT * FROM final_test WHERE run_id=?", (rid,))
    test_report = json.loads(ft["report_json"]) if ft else None
    rel_id = short_id("rel", sha256_json({"run": rid, "artifacts": run["artifacts"]}))
    out_dir = ws.exports_dir(rel_id)
    files = {
        model_file: model_bytes,
        "transform.json": (json.dumps(state, indent=1) + "\n").encode(),
        "drift_reference.json": (json.dumps(ref, indent=1) + "\n").encode(),
    }
    val = run["summary"]["validation"]
    files["model_card.md"] = model_card(rel_id, run, exp, p, val, test_report, parity).encode()
    for name, data in files.items():
        atomic_write_bytes(out_dir / name, data)
    dtypes = {f["name"]: f["dtype"] for f in p["version"]["schema"]["fields"]}
    status = "qualified_candidate" if test_report else "candidate"
    manifest = {
        "format_version": 1,
        "release_id": rel_id,
        "status": status,
        "model_kind": run["model_kind"],
        "task": "binary_classification",
        "input_schema": [{"name": c, "dtype": dtypes[c]} for c in p["features"]],
        "transform_hash": state["state_hash"],
        "output": {"name": "logit", "probability": "sigmoid(logit / temperature)",
                   "positive_class": p["version"]["schema"]["positive_class"],
                   "classes": p["version"]["schema"]["classes"]},
        "threshold": thr,
        "temperature": temperature,
        "export_profile": profile,
        "onnx_opset": 17 if profile == "onnx" else None,
        "environment": run["environment"],
        "lineage": {"run_id": rid, "experiment_id": exp["id"], "spec_hash": exp["spec_hash"],
                    "dataset_version": p["version"]["id"], "dataset_manifest_hash": p["version"]["manifest_hash"],
                    "split_id": p["split"]["id"], "membership_hash": p["split"]["membership_hash"]},
        "evaluation": {"validation": val, "test": None if not test_report else
                       {k: test_report[k] for k in ("roc_auc", "log_loss", "brier", "macro_f1", "accuracy")}},
        "parity": parity,
        "artifacts": {name: sha256_file(out_dir / name) for name in bundle_files(profile)},
        "license_note": "Trained on NeuralFoundry's synthetic fixture only. Code: Apache-2.0.",
        "created_at": utc_now(),
    }
    atomic_write_json(out_dir / "manifest.json", manifest)
    with ws.tx() as conn:
        conn.execute("INSERT OR REPLACE INTO release(id, run_id, status, manifest_json, created_at) VALUES (?,?,?,?,?)",
                     (rel_id, rid, status, json.dumps(manifest), utc_now()))
        ws.event(rel_id, "release.exported", {"run": rid, "status": status}, conn)
    if dest:
        dest = Path(dest)
        if dest.exists() and any(dest.iterdir()):
            raise InputInvalid(f"{dest} exists and is not empty; refusing to overwrite")
        shutil.copytree(out_dir, dest, dirs_exist_ok=True)
    return {"release_id": rel_id, "path": str(dest or out_dir), "manifest": manifest}


def model_card(rel_id, run, exp, p, val, test_report, parity) -> str:
    v = p["version"]
    lines = [
        f"# Model card: {rel_id}",
        "",
        f"- **Model:** {run['model_kind']} ({run['summary'].get('params', '?')} parameters), run `{run['id']}`",
        f"- **Task:** binary classification of `{v['target']}` (positive class `{v['schema']['positive_class']}`)",
        f"- **Data:** dataset version `{v['id']}` ({v['n_rows']} rows), split `{p['split']['id']}`, "
        f"features: {', '.join(p['features'])}",
        f"- **Excluded columns:** {', '.join(exp['spec']['excluded_columns']) or 'none'}",
        "",
        "## Intended use",
        "Demonstration and teaching on NeuralFoundry's synthetic churn fixture. Not for decisions about real people.",
        "",
        "## Metrics (definition version 1)",
        f"- Validation: ROC-AUC {val['roc_auc']:.3f}, log loss {val['log_loss']:.3f}, Brier {val['brier']:.3f}, "
        f"ECE {val['ece']:.3f}",
    ]
    if test_report:
        lines.append(f"- Test (one-time, consumed {test_report['consumed_at']}): ROC-AUC {test_report['roc_auc']:.3f}, "
                     f"log loss {test_report['log_loss']:.3f}, macro F1 {test_report['macro_f1']:.3f}")
    else:
        lines.append("- Test: not run. This bundle is a candidate, not a qualified model.")
    lines += [
        "",
        "## Portability",
        f"- Runtime: {parity['runtime']}. Parity on {parity['rows']} validation rows: max |logit diff| "
        f"{parity['max_abs_logit_diff']:.2e}, decision flips {parity['decision_flips']}.",
        f"- Decision rule: probability = sigmoid(logit / {run['summary'].get('decision', {}).get('temperature', 1.0):.4f}), "
        f"positive when >= {run['summary'].get('decision', {}).get('threshold', 0.5):.2f} "
        f"(threshold {run['summary'].get('decision', {}).get('threshold_selected_on', 'fixed')}).",
        "",
        "## Limitations",
        "- Synthetic data with a planted signal; results say nothing about real customers.",
        "- Permutation importance and drift scores are descriptive; they do not show causation or lost accuracy.",
        "- CPU profile only; other hardware or library versions may give slightly different numbers.",
        "",
    ]
    return "\n".join(lines)


def get_release(ws: Workspace, rel_id: str) -> dict:
    r = ws.q1("SELECT * FROM release WHERE id=?", (rel_id,))
    if not r:
        raise NotFound(f"release {rel_id} not found")
    d = _row(r)
    d["manifest"] = json.loads(d.pop("manifest_json"))
    return d


# =========================================================================== inference & drift
def read_batch(data: bytes) -> dict[str, list[str]]:
    table = importer.parse_csv(data)
    return table.raw


def infer_to_csv(bundle_dir: Path, data: bytes, out: Path) -> dict:
    """Standalone scoring: needs only the bundle folder and a CSV, no workspace."""
    bundle = load_bundle(bundle_dir)
    raw = read_batch(data)
    scored = score_batch(bundle, raw)
    m = bundle["manifest"]
    pos = m["output"]["positive_class"]
    passthrough = [c for c in raw if c not in {f["name"] for f in m["input_schema"]}][:3]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["row_id", *passthrough, f"prob_{pos}", "pred"])
    for i, (pr, pd) in enumerate(zip(scored["prob"], scored["pred"])):
        w.writerow([i, *[spreadsheet_safe(raw[c][i]) for c in passthrough], f"{pr:.6f}", int(pd)])
    atomic_write_bytes(Path(out), buf.getvalue().encode())
    return {"rows": len(scored["prob"]), "out": str(out), "positive_rate": float(scored["pred"].mean()),
            "unknown_categories": scored["diagnostics"]["unknown_categories"], "release_id": m["release_id"]}


def drift_report(ws: Workspace, rel_id: str, data: bytes) -> dict:
    rel = get_release(ws, rel_id)
    bundle = load_bundle(ws.root / "exports" / rel_id)
    raw = read_batch(data)
    scored = score_batch(bundle, raw)
    dtypes = {f["name"]: f["dtype"] for f in rel["manifest"]["input_schema"]}
    window = drift_window(bundle["drift_reference"], raw, scored["prob"], dtypes)
    prev_row = ws.q1("SELECT report_json FROM drift_report WHERE release_id=? ORDER BY window_no DESC LIMIT 1",
                     (rel_id,))
    previous = json.loads(prev_row["report_json"]) if prev_row else None
    alerts = mark_alerts(window, previous)
    window_no = (previous or {}).get("window", 0) + 1
    window.update(window=window_no, alerts=alerts, release_id=rel_id,
                  policy="alert after two consecutive eligible windows over the warning threshold; "
                         "never retrains or promotes automatically")
    src = importer.source_digest(data)
    bid = short_id("ib", sha256_json({"release": rel_id, "source": src, "window": window_no}))
    did = short_id("dr", sha256_json({"batch": bid}))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["row_id", "prob", "pred"])
    w.writerows([i, f"{pr:.6f}", int(pd)] for i, (pr, pd) in enumerate(zip(scored["prob"], scored["pred"])))
    with ws.tx() as conn:
        pred_sha = ws.put_bytes(buf.getvalue().encode(), "batch_predictions", conn)
        conn.execute("INSERT INTO inference_batch(id, release_id, source_sha256, n_rows, summary_json, created_at) "
                     "VALUES (?,?,?,?,?,?)",
                     (bid, rel_id, src, window["rows"],
                      json.dumps({"positive_rate": float(scored["pred"].mean()), "predictions": pred_sha,
                                  "unknown_categories": scored["diagnostics"]["unknown_categories"]}), utc_now()))
        conn.execute("INSERT INTO drift_report(id, release_id, batch_id, window_no, report_json, created_at) "
                     "VALUES (?,?,?,?,?,?)", (did, rel_id, bid, window_no, json.dumps(window), utc_now()))
        ws.event(rel_id, "drift.window", {"window": window_no, "alerts": alerts}, conn)
    window["id"] = did
    window["batch_id"] = bid
    return window


def list_drift(ws: Workspace, rel_id: str | None = None) -> list[dict]:
    sql = "SELECT id, release_id, window_no, report_json, created_at FROM drift_report"
    rows = ws.q(sql + (" WHERE release_id=?" if rel_id else "") + " ORDER BY window_no",
                (rel_id,) if rel_id else ())
    out = []
    for r in rows:
        d = _row(r)
        d["report"] = json.loads(d.pop("report_json"))
        out.append(d)
    return out


def doctor() -> dict:
    checks = {}
    for mod in ("numpy", "sklearn", "torch", "onnx", "onnxruntime", "fastapi"):
        try:
            m = __import__(mod)
            checks[mod] = getattr(m, "__version__", "ok")
        except Exception as exc:  # pragma: no cover - environment dependent
            checks[mod] = f"missing ({type(exc).__name__})"
    return {"neuralfoundry": __version__, "packages": checks,
            "ok": all(not str(v).startswith("missing") for v in checks.values())}


# =========================================================================== explanations, compression, labs
def explain_shap(ws: Workspace, rid: str, *, rows: int = 200) -> dict:
    """Exact TreeSHAP for tree and forest runs on validation rows, grouped back to source columns.
    Attributions explain the model's probability output, not the world."""
    from .treeshap import explain

    run = get_run(ws, rid)
    _need_success(run)
    if run["model_kind"] not in ("tree", "forest"):
        raise Blocked(f"exact TreeSHAP needs a tree or forest run; {rid} is {run['model_kind']} "
                      "(use permutation importance instead)")
    p = _prepare(ws, get_experiment(ws, run["experiment_id"]))
    state, _, params = _raw_model(ws, run)
    Xva, _ = apply_transform(state, p["table"].raw, p["idx"]["validation"][:rows])
    rep = explain(params, Xva, feature_groups(state), [f["name"] for f in state["feature_map"]])
    rep.update(run_id=rid, cohort="validation", rows=int(len(Xva)), output="probability of the positive class",
               caution="attributions describe this model, not causes in the data")
    values, pred = rep.pop("values"), rep.pop("prediction")
    rep["examples"] = [{"row": int(p["idx"]["validation"][i]), "probability": float(pred[i]),
                        "contributions": {f: round(float(values[i, j]), 5) for j, f in enumerate(rep["features"])}}
                       for i in range(min(5, len(Xva)))]
    return rep


def compress_release(ws: Workspace, rel_id: str, *, method: str = "dynamic", budget: dict | None = None,
                     calib_rows: int = 128) -> dict:
    from .quantize import compress

    rel = get_release(ws, rel_id)
    m = rel["manifest"]
    if m.get("export_profile", "onnx") != "onnx":
        raise Blocked("only ONNX releases can be quantised; data-only tree bundles are already small")
    run = get_run(ws, rel["run_id"])
    p = _prepare(ws, get_experiment(ws, run["experiment_id"]))
    bundle = load_bundle(ws.root / "exports" / rel_id)
    state = bundle["transform"]
    Xva, _ = apply_transform(state, p["table"].raw, p["idx"]["validation"])
    calib_idx = p["idx"]["train"][:calib_rows]
    Xcal, _ = apply_transform(state, p["table"].raw, calib_idx)
    rep = compress(bundle["onnx"], Xva, p["y"][p["idx"]["validation"]], method=method, calib=Xcal,
                   calib_ids=[int(i) for i in calib_idx], threshold=m["threshold"],
                   temperature=float(m.get("temperature", 1.0)), budget=budget)
    q = rep.pop("_bytes")
    out_dir = ws.root / "exports" / rel_id / "compressed"
    atomic_write_bytes(out_dir / f"model.int8.{method}.onnx", q)
    rep["artifact"] = {"path": f"compressed/model.int8.{method}.onnx", "sha256": sha256_file(out_dir /
                                                                                               f"model.int8.{method}.onnx")}
    cid = short_id("cr", sha256_json({"release": rel_id, "method": method, "budget": rep["budget"]}))
    with ws.tx() as conn:
        conn.execute("INSERT OR REPLACE INTO compression_report(id, release_id, report_json, decision, created_at) "
                     "VALUES (?,?,?,?,?)", (cid, rel_id, json.dumps(rep), rep["decision"], utc_now()))
        ws.event(rel_id, "compression." + rep["decision"], {"method": method}, conn)
    rep["id"] = cid
    rep["release_id"] = rel_id
    return rep


def list_compression(ws: Workspace, rel_id: str | None = None) -> list[dict]:
    rows = ws.q("SELECT * FROM compression_report" + (" WHERE release_id=?" if rel_id else "") +
                " ORDER BY created_at", (rel_id,) if rel_id else ())
    out = []
    for r in rows:
        d = _row(r)
        d["report"] = json.loads(d.pop("report_json"))
        out.append(d)
    return out


def _store_lab(ws: Workspace, kind: str, config: dict, result: dict, blobs: dict[str, bytes]) -> dict:
    lid = short_id("lab", sha256_json({"kind": kind, "config": config, "t": utc_now()}))
    with ws.tx() as conn:
        arts = {name: ws.put_bytes(data, f"lab_{kind}", conn) for name, data in blobs.items()}
        conn.execute("INSERT INTO lab_run(id, kind, config_json, result_json, artifacts_json, created_at) "
                     "VALUES (?,?,?,?,?,?)", (lid, kind, json.dumps(config), json.dumps(result), json.dumps(arts),
                                             utc_now()))
        ws.event(lid, f"lab.{kind}", {"config": config}, conn)
    return {"id": lid, "kind": kind, "config": config, "result": result, "artifacts": arts}


def lab_cluster(ws: Workspace, *, k: int = 3, seed: int = 7, vid: str | None = None) -> dict:
    """K-means on the blobs fixture, or on the numeric columns of a dataset version with the target dropped."""
    from .cluster import blobs, cluster_report

    if vid:
        v = get_version(ws, vid)
        table = load_table(ws, vid)
        suspects = set((v.get("profile") or {}).get("identifier_suspects", []))
        cols = [f["name"] for f in v["schema"]["fields"]
                if f["dtype"] == "numeric" and f["name"] != v["schema"]["target"] and f["name"] not in suspects]
        if len(cols) < 2:
            raise InputInvalid("need at least two numeric non-target columns to cluster")
        X = np.array([[float(table.raw[c][i]) if table.raw[c][i] not in ("", None) else np.nan for c in cols]
                      for i in range(v["n_rows"])])
        keep = ~np.isnan(X).any(axis=1)
        X = X[keep]
        mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-12
        Xs = (X - mu) / sd
        source = {"dataset_version": vid, "columns": cols, "dropped_rows_with_missing": int((~keep).sum()),
                  "target_excluded": v["schema"]["target"], "scaling": "z-score on the clustering rows"}
    else:
        Xs, truth = blobs()
        cols = ["x0", "x1", "x2"]
        source = {"fixture": "three gaussian blobs", "rows": int(len(Xs))}
    rep = cluster_report(Xs, k, seed, feature_names=cols)
    labels = rep.pop("labels")
    if not vid:
        from sklearn.metrics import adjusted_rand_score

        rep["fixture_truth_ari"] = float(adjusted_rand_score(truth, labels))
    rep["source"] = source
    members = "row,cluster\n" + "".join(f"{i},{int(c)}\n" for i, c in enumerate(labels))
    return _store_lab(ws, "cluster", {"k": k, "seed": seed, "vid": vid}, rep, {"memberships.csv": members.encode()})


def lab_forecast(ws: Workspace, *, data: bytes | None = None, lags: int = 28, horizon: int = 7, season: int = 7,
                 seed: int = 3, epochs: int = 120) -> dict:
    from .forecast import forecast_lab, series_csv, synthetic_series

    text = data.decode("utf-8-sig") if data else series_csv(synthetic_series())
    rep = forecast_lab(text, lags=lags, horizon=horizon, season=season, seed=seed, epochs=epochs)
    module = rep.pop("_module")
    import torch

    buf = io.BytesIO()
    torch.save(module.state_dict(), buf)
    return _store_lab(ws, "forecast", {"lags": lags, "horizon": horizon, "season": season, "seed": seed,
                                       "source": "upload" if data else "synthetic"}, rep,
                      {"series.csv": text.encode(), "gru_weights.pt": buf.getvalue()})


def lab_images(ws: Workspace, *, manifest: Path | None = None, seed: int = 4, epochs: int = 25) -> dict:
    import tempfile

    from .images import image_lab, write_shapes_fixture

    with tempfile.TemporaryDirectory() as d:
        mpath = Path(manifest) if manifest else write_shapes_fixture(Path(d) / "shapes")
        rep = image_lab(mpath, seed=seed, epochs=epochs)
        gallery_png = {}
        for g in rep["gallery"]:
            gallery_png[g["name"]] = (mpath.parent / g["name"]).read_bytes()
    onnx_bytes = rep.pop("_onnx")
    res = _store_lab(ws, "images", {"seed": seed, "epochs": epochs, "source": "manifest" if manifest else "shapes"},
                     rep, {"model.onnx": onnx_bytes, **{f"gallery/{k}": v for k, v in gallery_png.items()}})
    return res


def list_labs(ws: Workspace, kind: str | None = None) -> list[dict]:
    rows = ws.q("SELECT * FROM lab_run" + (" WHERE kind=?" if kind else "") + " ORDER BY created_at",
                (kind,) if kind else ())
    out = []
    for r in rows:
        d = _row(r)
        d["config"] = json.loads(d.pop("config_json"))
        d["result"] = json.loads(d.pop("result_json"))
        d["artifacts"] = json.loads(d.pop("artifacts_json"))
        out.append(d)
    return out


def get_lab(ws: Workspace, lid: str) -> dict:
    for lab in list_labs(ws):
        if lab["id"] == lid:
            return lab
    raise NotFound(f"lab run {lid} not found")
