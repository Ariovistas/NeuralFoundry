"""Durable job queue with leases, fencing tokens, a process supervisor and crash recovery (capability C11).

States: QUEUED -> RUNNING -> SUCCEEDED | FAILED | CANCELLED | INTERRUPTED (-> QUEUED on retry).

* `claim` is one `BEGIN IMMEDIATE` transaction: exactly one caller gets a queued job, and the job's
  `lease_token` goes up by one. The token is the fencing token: every later write (heartbeat, complete, fail)
  must present it, so a worker that lost its lease can never publish a final state.
* The supervisor runs each job in a fresh child process (`python -m neuralfoundry.worker`), renews the lease
  while the child is alive, and enforces cancellation and the wall-clock budget by terminating the child and
  waiting for it to exit.
* `reconcile` runs at supervisor start-up and before every claim: RUNNING jobs whose lease expired are marked
  INTERRUPTED (their owner is gone), and a training run they held is moved to INTERRUPTED so it can resume
  from its last committed epoch.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any

from .errors import Blocked, InputInvalid, NotFound
from .store import Workspace
from .util import random_id, utc_now

KINDS = {"train", "resume", "verify", "search", "sleep"}
TERMINAL = {"SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED"}
DEFAULT_LEASE = 15.0
MAX_SECONDS = 3600.0


class StaleLease(Blocked):
    code = "STALE_LEASE"


def enqueue(ws: Workspace, kind: str, payload: dict, *, max_seconds: float = 600.0) -> dict:
    if kind not in KINDS:
        raise InputInvalid(f"unknown job kind {kind!r}; one of {sorted(KINDS)}")
    if not (0 < max_seconds <= MAX_SECONDS):
        raise InputInvalid(f"max_seconds must be in (0, {MAX_SECONDS}]")
    payload = dict(payload)
    if kind == "train":
        if not payload.get("experiment_id"):
            raise InputInvalid("a train job needs experiment_id")
        payload.setdefault("run_id", random_id("run"))  # pre-assigned so the supervisor can recover it
    jid = random_id("job")
    with ws.tx() as conn:
        conn.execute("INSERT INTO job(id, kind, payload_json, state, max_seconds, created_at) VALUES (?,?,?,?,?,?)",
                     (jid, kind, json.dumps(payload, sort_keys=True), "QUEUED", max_seconds, utc_now()))
        ws.event(jid, "job.queued", {"kind": kind}, conn)
    return get_job(ws, jid)


def get_job(ws: Workspace, jid: str) -> dict:
    r = ws.q1("SELECT * FROM job WHERE id=?", (jid,))
    if not r:
        raise NotFound(f"job {jid} not found")
    d = dict(r)
    d["payload"] = json.loads(d.pop("payload_json"))
    d["result"] = json.loads(d.pop("result_json") or "null")
    d["error"] = json.loads(d.pop("error_json") or "null")
    return d


def list_jobs(ws: Workspace, limit: int = 100) -> list[dict]:
    return [get_job(ws, r["id"]) for r in ws.q("SELECT id FROM job ORDER BY created_at DESC, rowid DESC LIMIT ?",
                                                 (limit,))]


def claim(ws: Workspace, owner: str, *, lease: float = DEFAULT_LEASE, now: float | None = None) -> dict | None:
    now = time.time() if now is None else now
    with ws.tx() as conn:
        row = conn.execute("SELECT id, lease_token FROM job WHERE state='QUEUED' AND cancel_requested=0 "
                           "ORDER BY created_at, rowid LIMIT 1").fetchone()
        if not row:
            return None
        cur = conn.execute("UPDATE job SET state='RUNNING', lease_token=lease_token+1, lease_owner=?, "
                           "lease_expires=?, heartbeat_at=?, attempts=attempts+1 WHERE id=? AND state='QUEUED' "
                           "AND lease_token=?", (owner, now + lease, now, row["id"], row["lease_token"]))
        if cur.rowcount != 1:  # pragma: no cover - BEGIN IMMEDIATE makes this unreachable
            return None
        ws.event(row["id"], "job.claimed", {"owner": owner, "token": row["lease_token"] + 1}, conn)
    return get_job(ws, row["id"])


def heartbeat(ws: Workspace, jid: str, token: int, *, lease: float = DEFAULT_LEASE, now: float | None = None) -> bool:
    now = time.time() if now is None else now
    with ws.tx() as conn:
        cur = conn.execute("UPDATE job SET lease_expires=?, heartbeat_at=? WHERE id=? AND lease_token=? "
                           "AND state='RUNNING'", (now + lease, now, jid, token))
    return cur.rowcount == 1


def _finish(ws: Workspace, jid: str, token: int, state: str, *, result: Any = None, error: Any = None) -> None:
    with ws.tx() as conn:
        cur = conn.execute("UPDATE job SET state=?, result_json=?, error_json=?, finished_at=?, lease_expires=NULL "
                           "WHERE id=? AND lease_token=? AND state='RUNNING'",
                           (state, json.dumps(result) if result is not None else None,
                            json.dumps(error) if error is not None else None, utc_now(), jid, token))
        if cur.rowcount != 1:
            raise StaleLease(f"job {jid}: lease token {token} is no longer current; result discarded")
        ws.event(jid, f"job.{state.lower()}", {"token": token}, conn)


def complete(ws: Workspace, jid: str, token: int, result: dict) -> None:
    _finish(ws, jid, token, "SUCCEEDED", result=result)


def fail(ws: Workspace, jid: str, token: int, error: dict, state: str = "FAILED") -> None:
    _finish(ws, jid, token, state, error=error)


def request_cancel(ws: Workspace, jid: str) -> dict:
    job = get_job(ws, jid)
    if job["state"] in TERMINAL:
        raise Blocked(f"job {jid} is already {job['state']}")
    with ws.tx() as conn:
        if job["state"] == "QUEUED":
            conn.execute("UPDATE job SET state='CANCELLED', cancel_requested=1, finished_at=? WHERE id=? "
                         "AND state='QUEUED'", (utc_now(), jid))
        else:
            conn.execute("UPDATE job SET cancel_requested=1 WHERE id=?", (jid,))
        ws.event(jid, "job.cancel_requested", {}, conn)
    return get_job(ws, jid)


def retry(ws: Workspace, jid: str) -> dict:
    job = get_job(ws, jid)
    if job["state"] not in ("INTERRUPTED", "FAILED"):
        raise Blocked(f"only INTERRUPTED or FAILED jobs can be retried; {jid} is {job['state']}")
    payload = dict(job["payload"])
    kind = job["kind"]
    if kind == "train":  # the interrupted run resumes from its checkpoint instead of starting over
        from . import service as S

        rid = payload.get("run_id")
        try:
            run = S.get_run(ws, rid)
        except NotFound:
            run = None
        if run and run["state"] == "INTERRUPTED" and run["model_kind"] == "graph":
            kind, payload = "resume", {"run_id": rid}
        else:
            payload["run_id"] = random_id("run")
    return enqueue(ws, kind, payload, max_seconds=job["max_seconds"])


def _release_run(ws: Workspace, job: dict, new_state: str, reason: str) -> None:
    """Move the training run a dead or cancelled job held out of RUNNING."""
    rid = job["payload"].get("run_id")
    if not rid:
        return
    r = ws.q1("SELECT state, model_kind FROM run WHERE id=?", (rid,))
    if r and r["state"] == "RUNNING":
        target = new_state if r["model_kind"] == "graph" else "CANCELLED"
        ws.transition_run(rid, "RUNNING", target, error_json=json.dumps({"error": "WORKER_LOST", "message": reason}))


def reconcile(ws: Workspace, *, now: float | None = None) -> list[str]:
    """Mark RUNNING jobs with an expired lease as INTERRUPTED. Returns the affected job ids."""
    now = time.time() if now is None else now
    lost = []
    for r in ws.q("SELECT id, lease_token FROM job WHERE state='RUNNING' AND lease_expires < ?", (now,)):
        job = get_job(ws, r["id"])
        try:
            fail(ws, r["id"], r["lease_token"], {"error": "WORKER_LOST", "message": "lease expired; owner gone"},
                 state="INTERRUPTED")
        except StaleLease:
            continue
        _release_run(ws, job, "INTERRUPTED", "worker lease expired")
        lost.append(r["id"])
    return lost


# --------------------------------------------------------------------------- execution
def execute(ws: Workspace, job: dict, emit=None) -> dict:
    """Run one job's body in the current process. Used by the child worker and by tests."""
    from . import service as S

    p = job["payload"]
    emit = emit or (lambda _e: None)
    if job["kind"] == "train":
        run = S.submit_run(ws, p["experiment_id"], run_id=p["run_id"],
                           progress=lambda m: emit({"type": "progress", "message": m}))
        return {"run_id": run["id"], "state": run["state"], "validation": (run["summary"] or {}).get("validation")}
    if job["kind"] == "resume":
        run = S.resume_run(ws, p["run_id"], progress=lambda m: emit({"type": "progress", "message": m}))
        return {"run_id": run["id"], "state": run["state"]}
    if job["kind"] == "verify":
        return S.verify_run(ws, p["run_id"])
    if job["kind"] == "search":
        from .search import run_study

        return run_study(ws, p["study_id"], progress=lambda m: emit({"type": "progress", "message": m}))
    if job["kind"] == "sleep":  # diagnostic job used to exercise cancellation and timeouts
        end = time.time() + float(p.get("seconds", 1.0))
        while time.time() < end:
            time.sleep(0.05)
        return {"slept": p.get("seconds", 1.0)}
    raise InputInvalid(f"unknown job kind {job['kind']}")


def run_supervised(ws: Workspace, job: dict, *, lease: float = DEFAULT_LEASE, poll: float = 0.1,
                   grace: float = 3.0) -> dict:
    """Launch the job in a child process and supervise it until it ends."""
    token = job["lease_token"]
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    cmd = [sys.executable, "-m", "neuralfoundry.worker", "--workspace", str(ws.root), "--job", job["id"],
           "--token", str(token)]
    started = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env)
    last_beat = 0.0
    reason = None
    while proc.poll() is None:
        now = time.time()
        if now - last_beat >= lease / 3:
            if not heartbeat(ws, job["id"], token, lease=lease):
                reason = "lease_lost"
            last_beat = now
        row = ws.q1("SELECT cancel_requested FROM job WHERE id=?", (job["id"],))
        if row and row["cancel_requested"]:
            reason = "cancelled"
        elif now - started > job["max_seconds"]:
            reason = "timeout"
        if reason:
            proc.terminate()
            try:
                proc.wait(grace)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            break
        time.sleep(poll)
    stderr = (proc.stderr.read() if proc.stderr else b"").decode(errors="replace")[-2000:]
    if proc.stderr:
        proc.stderr.close()
    current = get_job(ws, job["id"])
    if current["state"] == "RUNNING" and current["lease_token"] == token:
        if reason == "cancelled":
            _release_run(ws, current, "INTERRUPTED", "cancelled by the user")
            fail(ws, job["id"], token, {"error": "CANCELLED", "message": "cancelled by the user"}, state="CANCELLED")
        elif reason == "timeout":
            _release_run(ws, current, "INTERRUPTED", "wall-clock budget exceeded")
            fail(ws, job["id"], token, {"error": "TIMEOUT", "message": f"exceeded {job['max_seconds']} s"})
        else:
            _release_run(ws, current, "INTERRUPTED", "worker exited without a result")
            fail(ws, job["id"], token, {"error": "WORKER_LOST", "exit_code": proc.returncode,
                                        "stderr_tail": stderr[-500:]})
    return get_job(ws, job["id"])


def run_worker(ws: Workspace, *, owner: str | None = None, max_jobs: int | None = None, idle_exit: bool = True,
               lease: float = DEFAULT_LEASE, poll: float = 0.2, say=None) -> list[dict]:
    """Supervisor loop: reconcile, claim, supervise. Returns the finished jobs."""
    owner = owner or f"supervisor-{os.getpid()}"
    say = say or (lambda _m: None)
    done: list[dict] = []
    lost = reconcile(ws)
    if lost:
        say(f"recovered {len(lost)} job(s) whose worker disappeared: {', '.join(lost)}")
    while max_jobs is None or len(done) < max_jobs:
        job = claim(ws, owner, lease=lease)
        if job is None:
            if idle_exit:
                break
            time.sleep(poll)
            reconcile(ws)
            continue
        say(f"{job['id']} ({job['kind']}) claimed with lease token {job['lease_token']}")
        finished = run_supervised(ws, job, lease=lease)
        say(f"{job['id']} -> {finished['state']}")
        done.append(finished)
    return done
