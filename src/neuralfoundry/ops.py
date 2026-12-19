"""Workspace operations: delayed-label joins (C18), registry views and export (C15), backup / restore /
verify / garbage collection (C19). Business rules only; the CLI and API call these."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
import sqlite3
import tarfile
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np

from . import __version__
from .errors import Blocked, Corrupt, InputInvalid, NotFound
from .metrics import classification_report
from .store import SCHEMA_VERSION, Workspace
from .util import atomic_write_bytes, sha256_file, sha256_json, short_id, utc_now

MIN_LABELED = 30
PERF_ALERT_AUC_DROP = 0.05


# =========================================================================== delayed labels (C18)
def record_labels(ws: Workspace, batch_id: str, data: bytes) -> dict:
    """Join late-arriving outcomes to a stored inference batch by row_id. Unknown, duplicate and conflicting
    rows are counted and skipped, never guessed. Metrics are computed only on matched rows and only once
    there are enough of them; the comparison is against the release's own validation numbers."""
    b = ws.q1("SELECT * FROM inference_batch WHERE id=?", (batch_id,))
    if not b:
        raise NotFound(f"inference batch {batch_id} not found")
    summary = json.loads(b["summary_json"])
    if "predictions" not in summary:
        raise Blocked("this batch was scored before predictions were stored; it cannot be joined")
    preds = {int(r["row_id"]): (float(r["prob"]), int(r["pred"]))
             for r in csv.DictReader(io.StringIO(ws.get_bytes(summary["predictions"]).decode()))}
    rel = ws.q1("SELECT manifest_json FROM release WHERE id=?", (b["release_id"],))
    manifest = json.loads(rel["manifest_json"])
    classes = manifest["output"]["classes"]
    pos = manifest["output"]["positive_class"]
    rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig"))))
    if not rows or [h.strip() for h in rows[0]] != ["row_id", "label"]:
        raise InputInvalid("labels CSV needs the header: row_id,label")
    seen: dict[int, int] = {}
    counts = {"received": 0, "matched": 0, "unknown_row": 0, "duplicate_same": 0, "conflicting": 0,
              "bad_label": 0, "bad_row_id": 0}
    for r in rows[1:]:
        if not r:
            continue
        counts["received"] += 1
        try:
            rid = int(r[0])
        except (ValueError, IndexError):
            counts["bad_row_id"] += 1
            continue
        lab = r[1].strip() if len(r) > 1 else ""
        if lab not in classes:
            counts["bad_label"] += 1
            continue
        y = int(lab == pos)
        if rid not in preds:
            counts["unknown_row"] += 1
            continue
        if rid in seen:
            counts["duplicate_same" if seen[rid] == y else "conflicting"] += 1
            if seen[rid] != y:
                seen[rid] = -1
            continue
        seen[rid] = y
    good = {k: v for k, v in seen.items() if v >= 0}
    counts["matched"] = len(good)
    counts["conflicting_rows_dropped"] = sum(1 for v in seen.values() if v < 0)
    counts["unlabeled_predictions"] = len(preds) - len(seen)
    report = {"batch_id": batch_id, "release_id": b["release_id"], "counts": counts,
              "coverage": round(len(good) / max(len(preds), 1), 4)}
    if len(good) >= MIN_LABELED and len(set(good.values())) == 2:
        ids = sorted(good)
        y = np.array([good[i] for i in ids])
        p = np.array([preds[i][0] for i in ids])
        m = classification_report(y, p, manifest["threshold"])
        val = manifest["evaluation"]["validation"]
        report["metrics"] = {k: m[k] for k in ("roc_auc", "log_loss", "brier", "macro_f1", "accuracy")}
        report["validation"] = {k: val.get(k) for k in ("roc_auc", "log_loss", "brier", "macro_f1")}
        drop = val["roc_auc"] - m["roc_auc"]
        report["auc_drop_vs_validation"] = drop
        report["alert"] = bool(drop > PERF_ALERT_AUC_DROP)
    else:
        report["metrics"] = None
        report["reason"] = (f"need at least {MIN_LABELED} matched rows with both classes before scoring; "
                            f"have {len(good)}")
        report["alert"] = False
    jid = short_id("lj", sha256_json({"batch": batch_id, "labels": hashlib.sha256(data).hexdigest()}))
    with ws.tx() as conn:
        conn.execute("INSERT OR REPLACE INTO label_join(id, batch_id, report_json, created_at) VALUES (?,?,?,?)",
                     (jid, batch_id, json.dumps(report), utc_now()))
        ws.event(b["release_id"], "labels.joined", {"batch": batch_id, "matched": len(good),
                                                    "alert": report["alert"]}, conn)
    report["id"] = jid
    return report


def list_batches(ws: Workspace, release_id: str | None = None) -> list[dict]:
    sql = "SELECT id, release_id, n_rows, summary_json, created_at FROM inference_batch"
    rows = ws.q(sql + (" WHERE release_id=?" if release_id else "") + " ORDER BY created_at",
                (release_id,) if release_id else ())
    out = []
    for r in rows:
        d = dict(r)
        s = json.loads(d.pop("summary_json"))
        d["positive_rate"] = s.get("positive_rate")
        joins = ws.q("SELECT report_json FROM label_join WHERE batch_id=? ORDER BY created_at", (d["id"],))
        d["label_joins"] = [json.loads(j["report_json"]) for j in joins]
        out.append(d)
    return out


# =========================================================================== registry (C15)
def list_releases(ws: Workspace, *, status: str | None = None, model_kind: str | None = None,
                  min_val_auc: float | None = None) -> list[dict]:
    out = []
    for r in ws.q("SELECT id, run_id, status, manifest_json, created_at FROM release ORDER BY created_at"):
        m = json.loads(r["manifest_json"])
        val = m["evaluation"]["validation"]
        if status and r["status"] != status:
            continue
        if model_kind and m["model_kind"] != model_kind:
            continue
        if min_val_auc is not None and val["roc_auc"] < min_val_auc:
            continue
        comp = ws.q1("SELECT decision FROM compression_report WHERE release_id=? ORDER BY created_at DESC LIMIT 1",
                     (r["id"],))
        out.append({"id": r["id"], "run_id": r["run_id"], "status": r["status"], "model_kind": m["model_kind"],
                    "export_profile": m.get("export_profile", "onnx"), "val_roc_auc": val["roc_auc"],
                    "test_roc_auc": (m["evaluation"]["test"] or {}).get("roc_auc"),
                    "threshold": m["threshold"], "temperature": m.get("temperature", 1.0),
                    "dataset_version": m["lineage"]["dataset_version"], "split_id": m["lineage"]["split_id"],
                    "compression": comp["decision"] if comp else None, "created_at": r["created_at"]})
    return out


def comparability(ws: Workspace, a: str, b: str) -> dict:
    """Explain, field by field, whether two runs can be compared on the same validation rows."""
    ra = ws.q1("SELECT * FROM run WHERE id=?", (a,))
    rb = ws.q1("SELECT * FROM run WHERE id=?", (b,))
    if not ra or not rb:
        raise NotFound("both runs must exist")
    reasons = []
    ea = ws.q1("SELECT * FROM experiment WHERE id=?", (ra["experiment_id"],))
    eb = ws.q1("SELECT * FROM experiment WHERE id=?", (rb["experiment_id"],))
    for field in ("version_id", "split_id"):
        if ea[field] != eb[field]:
            reasons.append(f"{field} differs ({ea[field]} vs {eb[field]})")
    sa, sb = json.loads(ea["spec_json"]), json.loads(eb["spec_json"])
    if sa.get("target") != sb.get("target"):
        reasons.append("target column differs")
    if sorted(sa.get("excluded_columns", [])) != sorted(sb.get("excluded_columns", [])):
        reasons.append("feature set differs (different excluded columns)")
    for r, name in ((ra, a), (rb, b)):
        if r["state"] != "SUCCEEDED":
            reasons.append(f"run {name} is {r['state']}")
    return {"a": a, "b": b, "comparable": not reasons, "reasons": reasons}


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def export_tracking(ws: Workspace, dest: Path, *, fail_on: set[str] | None = None) -> dict:
    """Write succeeded runs as an MLflow-style file tree (mlruns/<experiment>/<run>/{meta.yaml,params,metrics,
    tags}). This is a one-way copy for viewing elsewhere: the workspace stays the source of truth, and a failed
    export of one run is logged and skipped without touching the run itself. `fail_on` is a test hook."""
    dest = Path(dest)
    ok, failed = [], []
    for r in ws.q("SELECT run.*, experiment.version_id, experiment.split_id FROM run JOIN experiment "
                  "ON experiment.id = run.experiment_id WHERE run.state='SUCCEEDED' ORDER BY run.created_at"):
        rid = r["id"]
        try:
            if fail_on and rid in fail_on:
                raise OSError("simulated export target failure")
            summary = json.loads(r["summary_json"] or "{}")
            base = dest / "mlruns" / r["experiment_id"] / rid
            _write(base / "meta.yaml", "\n".join([
                f"run_id: {rid}", f"experiment_id: {r['experiment_id']}", "status: FINISHED",
                f"start_time: {r['created_at']}", "lifecycle_stage: active", ""]))
            params = {"model_kind": r["model_kind"], "seed": r["seed"], "dataset_version": r["version_id"],
                      "split_id": r["split_id"]}
            for k, v in params.items():
                _write(base / "params" / k, str(v))
            for k, v in (summary.get("validation") or {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    _write(base / "metrics" / f"val_{k}", f"0 {float(v)!r} 0\n")
            _write(base / "tags" / "neuralfoundry.source", "neuralfoundry " + __version__)
            _write(base / "tags" / "neuralfoundry.test_cohort", "sealed" if not ws.q1(
                "SELECT 1 FROM final_test WHERE run_id=?", (rid,)) else "consumed")
            ok.append(rid)
            status, detail = 1, "exported"
        except OSError as exc:
            failed.append(rid)
            status, detail = 0, f"{type(exc).__name__}: {exc}"
        with ws.tx() as conn:
            conn.execute("INSERT INTO export_log(target, entity_id, ok, detail, at) VALUES (?,?,?,?,?)",
                         ("mlflow-files", rid, status, detail, utc_now()))
    return {"dest": str(dest), "exported": ok, "failed": failed,
            "note": "file-format copy only; no tracking server is contacted"}


# =========================================================================== backup / restore / gc (C19)
def verify_workspace(ws: Workspace) -> dict:
    bad, missing, total = [], [], 0
    for r in ws.q("SELECT sha256, relative_path FROM artifact"):
        total += 1
        path = ws.root / r["relative_path"]
        if not path.exists():
            missing.append(r["sha256"])
        elif sha256_file(path) != r["sha256"]:
            bad.append(r["sha256"])
    integrity = ws.q1("PRAGMA integrity_check")[0]
    return {"objects": total, "missing": missing, "corrupt": bad, "sqlite_integrity": integrity,
            "ok": not bad and not missing and integrity == "ok"}


def _referenced(ws: Workspace) -> set[str]:
    """Every digest mentioned by any catalog row (runs, datasets, splits, batches, labs...)."""
    refs: set[str] = set()
    tables = [r["name"] for r in ws.q("SELECT name FROM sqlite_master WHERE type='table'")]
    for t in tables:
        if t in ("artifact", "event", "meta", "export_log"):
            continue
        for row in ws.q(f"SELECT * FROM {t}"):
            for v in row:
                if isinstance(v, str):
                    refs.update(_digests(v))
    return refs


def _digests(text: str) -> set[str]:
    import re

    return set(re.findall(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])", text))


def gc(ws: Workspace, *, apply: bool = False) -> dict:
    """List (and with apply=True delete) objects no catalog row refers to. Dry run by default."""
    refs = _referenced(ws)
    orphans = [dict(r) for r in ws.q("SELECT sha256, size, kind, relative_path FROM artifact")
               if r["sha256"] not in refs]
    freed = 0
    if apply:
        with ws.tx() as conn:
            for o in orphans:
                p = ws.root / o["relative_path"]
                if p.exists():
                    freed += p.stat().st_size
                    p.unlink()
                conn.execute("DELETE FROM artifact WHERE sha256=?", (o["sha256"],))
            ws.event("workspace", "gc.applied", {"removed": len(orphans), "bytes": freed}, conn)
    return {"orphans": len(orphans), "bytes": sum(o["size"] for o in orphans), "applied": apply,
            "removed_bytes": freed, "examples": [o["sha256"][:12] for o in orphans[:5]]}


def backup(ws: Workspace, dest: Path) -> dict:
    """Consistent snapshot: SQLite online backup API for the catalog, plus every object and export, in one
    tar.gz with a manifest of hashes."""
    dest = Path(dest)
    if dest.exists():
        raise InputInvalid(f"{dest} already exists; refusing to overwrite a backup")
    with tempfile.TemporaryDirectory() as d:
        snap = Path(d) / "catalog.sqlite"
        target = sqlite3.connect(snap)
        ws._conn.backup(target)
        target.close()
        files = {"db/catalog.sqlite": sha256_file(snap)}
        for sub in ("objects", "exports"):
            for p in sorted((ws.root / sub).rglob("*")):
                if p.is_file():
                    files[p.relative_to(ws.root).as_posix()] = sha256_file(p)
        manifest = {"format": "neuralfoundry-backup", "version": 1, "schema_version": SCHEMA_VERSION,
                    "created_at": utc_now(), "files": files}
        mpath = Path(d) / "backup_manifest.json"
        mpath.write_text(json.dumps(manifest, indent=1))
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(dest, "w:gz") as tar:
            tar.add(mpath, "backup_manifest.json")
            tar.add(snap, "db/catalog.sqlite")
            for rel in files:
                if rel != "db/catalog.sqlite":
                    tar.add(ws.root / rel, rel)
    return {"path": str(dest), "files": len(files), "bytes": dest.stat().st_size}


def restore(archive: Path, root: Path) -> dict:
    """Restore into an empty folder. Every member path is checked (no absolute paths, no '..', no links) and
    every file must match the manifest hash before the workspace is opened."""
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise InputInvalid(f"{root} is not empty; restore only into a new folder")
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for m in members:
            # Check both path flavours so "/x", "C:\\x" and "..\\x" are refused on every OS.
            posix, win = PurePosixPath(m.name), PureWindowsPath(m.name)
            if (posix.is_absolute() or win.drive or win.root or ".." in posix.parts or ".." in win.parts
                    or not (m.isfile() or m.isdir())):
                raise Corrupt(f"unsafe member in backup: {m.name!r}")
        try:
            mf = tar.extractfile("backup_manifest.json")
        except KeyError:
            mf = None
        if mf is None:
            raise Corrupt("backup has no manifest")
        manifest = json.loads(mf.read())
        if manifest.get("format") != "neuralfoundry-backup":
            raise Corrupt("not a NeuralFoundry backup")
        names = {m.name for m in members if m.isfile()} - {"backup_manifest.json"}
        if names != set(manifest["files"]):
            raise Corrupt("backup contents do not match its manifest")
        for m in members:
            if m.isfile() and m.name != "backup_manifest.json":
                data = tar.extractfile(m).read()
                if hashlib.sha256(data).hexdigest() != manifest["files"][m.name]:
                    raise Corrupt(f"{m.name} failed its hash check")
                atomic_write_bytes(root / m.name, data)
    for sub in ("staging", "exports", "objects/sha256"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    ws = Workspace(root)
    check = verify_workspace(ws)
    ws.close()
    if not check["ok"]:
        shutil.rmtree(root / "db", ignore_errors=True)
        raise Corrupt(f"restored workspace failed verification: {check}")
    return {"root": str(root), "files": len(names), "verify": check}
