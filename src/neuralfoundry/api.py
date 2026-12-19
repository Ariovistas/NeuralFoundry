"""Loopback-only HTTP API and workbench page.

Reads are open to the local browser. A small set of actions (queue a training job, cancel a job, check a graph,
validate a spec) are POSTs that need all three of: an allowed Host header (DNS-rebinding guard), a same-origin
Origin header when the browser sends one, and the per-process session token from GET /api/v1/session in the
X-NF-Token header (CSRF guard). Everything else that changes state goes through the `nf` CLI.
"""

from __future__ import annotations

import json
import secrets
import threading
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from . import __version__, jobs, ops, search
from . import service as S
from .errors import GraphCompileError, InputInvalid, NFError, NotFound, SplitLeakage, UnsupportedModel
from .graph import analyze
from .store import Workspace

STATIC = Path(__file__).parent / "static"
ALLOWED_HOSTS = {"127.0.0.1", "localhost", "[::1]", "testserver"}
ACTIONS = {"/api/v1/jobs", "/api/v1/graph/check", "/api/v1/experiments/validate"}
MAX_BODY = 256 * 1024
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                               "script-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'",
}


def _host(value: str) -> str:
    if value.startswith("["):
        return value.split("]")[0] + "]"
    return value.rsplit(":", 1)[0]


def _is_action(path: str) -> bool:
    return path in ACTIONS or (path.startswith("/api/v1/jobs/") and path.endswith("/cancel"))


def create_app(ws: Workspace, *, token: str | None = None, worker: bool = False) -> FastAPI:
    app = FastAPI(title="NeuralFoundry", version=__version__, docs_url="/api/docs", redoc_url=None)
    app.state.token = token or secrets.token_urlsafe(24)
    app.state.lock = threading.RLock()
    app.state.shap_cache = {}

    @app.middleware("http")
    async def guard(request: Request, call_next):
        host_header = request.headers.get("host") or ""
        if _host(host_header) not in ALLOWED_HOSTS:  # blocks DNS-rebinding style access
            return JSONResponse({"error": "FORBIDDEN_HOST"}, status_code=403)
        if request.method not in ("GET", "HEAD"):
            if request.method != "POST" or not _is_action(request.url.path):
                return JSONResponse({"error": "READ_ONLY", "message": "use the nf CLI for this change"},
                                    status_code=405)
            origin = request.headers.get("origin")
            if origin is not None:
                o = origin.split("://", 1)[-1]
                if _host(o) not in ALLOWED_HOSTS or o != host_header:
                    return JSONResponse({"error": "FORBIDDEN_ORIGIN"}, status_code=403)
            if not secrets.compare_digest(request.headers.get("x-nf-token", ""), app.state.token):
                return JSONResponse({"error": "CSRF", "message": "missing or wrong X-NF-Token"}, status_code=403)
            if int(request.headers.get("content-length") or 0) > MAX_BODY:
                return JSONResponse({"error": "TOO_LARGE"}, status_code=413)
        resp = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            resp.headers.setdefault(k, v)
        return resp

    @app.exception_handler(NFError)
    async def nf_error(_req, exc: NFError):
        status = 404 if isinstance(exc, NotFound) else 422 if isinstance(exc, (InputInvalid, GraphCompileError, SplitLeakage, UnsupportedModel)) else 409
        return JSONResponse(exc.to_dict(), status_code=status)

    def locked(fn, *a, **kw):
        with app.state.lock:  # one SQLite connection per app: serialise the handlers that touch it
            return fn(*a, **kw)

    # ------------------------------------------------------------------ page
    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/v1/health")
    def health():
        return {"ok": True, "version": __version__, "workspace": ws.root.name, "worker": worker}

    @app.get("/api/v1/session")
    def session():
        return {"token": app.state.token, "worker": worker}

    @app.get("/api/v1/overview")
    def overview():
        def count(t, where=""):
            return locked(ws.q1, f"SELECT COUNT(*) AS n FROM {t} {where}")["n"]

        return {"datasets": count("dataset_version"), "splits": count("split"), "experiments": count("experiment"),
                "runs": count("run"), "succeeded": count("run", "WHERE state='SUCCEEDED'"),
                "releases": count("release"), "jobs_queued": count("job", "WHERE state='QUEUED'"),
                "studies": count("study"), "labs": count("lab_run"), "batches": count("inference_batch"),
                "version": __version__, "worker": worker}

    # ------------------------------------------------------------------ data and runs
    @app.get("/api/v1/datasets")
    def datasets():
        out = []
        for v in locked(S.list_versions, ws):
            full = locked(S.get_version, ws, v["id"])
            ids = locked(ws.q, "SELECT id FROM split WHERE version_id=? ORDER BY created_at", (v["id"],))
            out.append({**v, "profile": full["profile"], "schema": full["schema"],
                        "splits": [locked(S.get_split, ws, r["id"]) for r in ids]})
        return out

    @app.get("/api/v1/experiments")
    def experiments():
        rows = locked(ws.q, "SELECT id FROM experiment ORDER BY created_at")
        out = []
        for r in rows:
            e = locked(S.get_experiment, ws, r["id"])
            out.append({"id": e["id"], "model": e["spec"]["model"].get("kind"), "spec": e["spec"],
                        "created_at": e["created_at"]})
        return out

    @app.get("/api/v1/runs")
    def runs():
        return locked(S.list_runs, ws)

    @app.get("/api/v1/runs/{rid}")
    def run(rid: str):
        r = locked(S.get_run, ws, rid)
        for name in ("validation_report.json", "history.json", "threshold.json", "calibration.json"):
            if name in r["artifacts"]:
                r[name.split(".")[0]] = json.loads(locked(ws.get_bytes, r["artifacts"][name]))
        ft = locked(ws.q1, "SELECT report_json FROM final_test WHERE run_id=?", (rid,))
        r["final_test"] = json.loads(ft["report_json"]) if ft else None
        r["spec"] = locked(S.get_experiment, ws, r["experiment_id"])["spec"]
        return r

    @app.get("/api/v1/runs/{rid}/shap")
    def shap(rid: str):
        if rid not in app.state.shap_cache:
            app.state.shap_cache[rid] = locked(S.explain_shap, ws, rid, rows=120)
        return app.state.shap_cache[rid]

    @app.get("/api/v1/runs/{rid}/events")
    def events(rid: str):
        rows = locked(ws.q, "SELECT seq, type, payload, at FROM event WHERE entity_id=? ORDER BY seq LIMIT 200",
                      (rid,))
        return [{"seq": r["seq"], "type": r["type"], "payload": json.loads(r["payload"]), "at": r["at"]} for r in rows]

    @app.get("/api/v1/compare")
    def compare(a: str, b: str):
        if a == b:
            raise HTTPException(422, "pick two different runs")
        why = locked(ops.comparability, ws, a, b)
        if not why["comparable"]:
            return {"a": a, "b": b, "comparable": False, "reasons": why["reasons"], "results": []}
        return {**locked(S.compare_runs, ws, a, b, n_boot=500), "comparable": True}

    # ------------------------------------------------------------------ search, jobs
    @app.get("/api/v1/studies")
    def studies():
        return [locked(search.get_study, ws, s["id"]) for s in locked(search.list_studies, ws)]

    @app.get("/api/v1/jobs")
    def list_jobs():
        return locked(jobs.list_jobs, ws)

    @app.post("/api/v1/jobs")
    def enqueue(body: dict = Body(...)):
        exp = body.get("experiment_id")
        if not isinstance(exp, str):
            raise InputInvalid("experiment_id is required")
        locked(S.get_experiment, ws, exp)
        return locked(jobs.enqueue, ws, "train", {"experiment_id": exp}, max_seconds=600)

    @app.post("/api/v1/jobs/{jid}/cancel")
    def cancel(jid: str):
        return locked(jobs.request_cancel, ws, jid)

    # ------------------------------------------------------------------ checks (no state change)
    @app.post("/api/v1/graph/check")
    def graph_check(body: dict = Body(...)):
        shape = body.get("input_shape")
        if not isinstance(shape, list) or not 1 <= len(shape) <= 3 or \
                not all(isinstance(d, int) and not isinstance(d, bool) and 0 < d <= 4096 for d in shape):
            raise InputInvalid("input_shape must be a list of 1 to 3 positive integers")
        return analyze(body.get("graph") or {}, shape)

    @app.post("/api/v1/experiments/validate")
    def validate(body: dict = Body(...)):
        return locked(S.validate_experiment, ws, body)

    # ------------------------------------------------------------------ releases and monitoring
    @app.get("/api/v1/releases")
    def releases():
        out = []
        for r in locked(ops.list_releases, ws):
            rel = locked(S.get_release, ws, r["id"])
            rel["summary"] = r
            rel["drift"] = locked(S.list_drift, ws, r["id"])
            rel["compression"] = [c["report"] for c in locked(S.list_compression, ws, r["id"])]
            rel["batches"] = locked(ops.list_batches, ws, r["id"])
            out.append(rel)
        return out

    # ------------------------------------------------------------------ labs
    @app.get("/api/v1/labs")
    def labs():
        return locked(S.list_labs, ws)

    @app.get("/api/v1/labs/{lid}/files/{name:path}")
    def lab_file(lid: str, name: str):
        lab = locked(S.get_lab, ws, lid)
        digest = lab["artifacts"].get(name)
        if not digest or not name.startswith("gallery/") or not name.endswith(".png"):
            raise NotFound("no such lab image")
        return Response(locked(ws.get_bytes, digest), media_type="image/png")

    @app.get("/api/v1/workspace/verify")
    def verify():
        return locked(ops.verify_workspace, ws)

    if worker:
        _start_worker(ws.root, app)
    return app


def _start_worker(root: Path, app: FastAPI) -> None:
    """Background supervisor for jobs queued from the page. It opens its own connection and runs each job in a
    child process, exactly like `nf worker`."""
    stop = threading.Event()
    app.state.stop_worker = stop

    def loop():
        wws = Workspace(root)
        while not stop.is_set():
            try:
                done = jobs.run_worker(wws, max_jobs=1, idle_exit=True)
            except NFError:
                done = []
            if not done:
                stop.wait(1.0)

    threading.Thread(target=loop, name="nf-worker", daemon=True).start()
