"""`nf` command line. Every command calls the same service layer as the HTTP API.

Exit codes (plan S05): 0 success, 2 invalid input, 3 failed or interrupted job, 4 blocked by a
qualification or governance rule (sealed holdout, failed audit, parity failure, incompatible comparison).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from . import __version__, jobs, ops, search
from . import service as S
from .data import synthetic
from .errors import EXIT_JOB_FAILED, NFError
from .graph import analyze, mlp_graph
from .store import Workspace, default_workspace
from .util import fmt


def _out(args, obj, text: str | None = None) -> None:
    if args.json:
        print(json.dumps(obj, indent=2, default=str))
    elif text is not None:
        print(text)


def _ws(args) -> Workspace:
    return Workspace(args.workspace)


def _read(path: str) -> bytes:
    p = Path(path)
    if not p.is_file():
        raise NFError(f"file not found: {path}")
    return p.read_bytes()


def _spec(path: str) -> dict:
    try:
        return json.loads(_read(path))
    except json.JSONDecodeError as exc:
        raise NFError(f"{path} is not valid JSON: {exc}") from exc


# ------------------------------------------------------------------ pretty printers
def layer_table(layers: list[dict]) -> str:
    lines = [f"    {'node':<10} {'op':<10} {'output shape':<16} {'params':>7}"]
    for layer in layers:
        shape = "(" + ", ".join(str(s) for s in layer["shape"]) + ")"
        lines.append(f"    {layer['id']:<10} {layer['op']:<10} {shape:<16} {layer['params']:>7,}")
    return "\n".join(lines)


def confusion_text(cm: list[list[int]], indent: int = 6) -> str:
    pad = " " * indent
    return (f"{pad}         pred 0   pred 1\n"
            f"{pad}true 0  {cm[0][0]:>7}  {cm[0][1]:>7}\n"
            f"{pad}true 1  {cm[1][0]:>7}  {cm[1][1]:>7}")


def reliability_text(cal: dict) -> str:
    rows = []
    for b in cal["bins"]:
        if b["count"] == 0:
            continue
        bar = "#" * int(round(b["observed_rate"] * 20))
        rows.append(f"      {b['lo']:.1f}-{b['hi']:.1f}  n={b['count']:<4} predicted {b['mean_predicted']:.2f}  "
                    f"observed {b['observed_rate']:.2f}  {bar}")
    return "\n".join(rows)


def metrics_line(m: dict) -> str:
    return (f"ROC-AUC {fmt(m['roc_auc'])}  log loss {fmt(m['log_loss'])}  Brier {fmt(m['brier'])}  "
            f"macro F1 {fmt(m['macro_f1'])}  ECE {fmt(m.get('ece', m.get('calibration', {}).get('ece')))}")


# ------------------------------------------------------------------ commands
def cmd_init(args):
    ws = Workspace.open_or_init(args.workspace)
    _out(args, {"workspace": str(ws.root)}, f"workspace ready at {ws.root}")


def cmd_doctor(args):
    d = S.doctor()
    _out(args, d, "\n".join([f"neuralfoundry {d['neuralfoundry']}"] +
                            [f"  {k:<12} {v}" for k, v in d["packages"].items()] +
                            ["all required packages import" if d["ok"] else "some packages are missing"]))
    return 0 if d["ok"] else 2


def cmd_fixture(args):
    if args.batch:
        text = synthetic.inference_csv(n=args.rows or 400, seed=args.seed, drift=args.drift)
    else:
        text = synthetic.churn_csv(n=args.rows or 3000, seed=args.seed)
    Path(args.out).write_text(text)
    _out(args, {"out": args.out}, f"wrote {args.out} ({text.count(chr(10)) - 1} rows, synthetic)")


def cmd_dataset_import(args):
    ws = _ws(args)
    v = S.import_dataset(ws, _read(args.file), name=args.name or Path(args.file).stem, target=args.target)
    p = v["profile"]
    text = (f"{'reused' if v['reused'] else 'created'} dataset version {v['id']}  ({v['n_rows']} rows, "
            f"{p['n_columns']} columns, source sha256 {v['source_sha256'][:16]}...)\n"
            f"  labels: {p['label_counts']}\n"
            f"  identifier suspects: {p['identifier_suspects'] or 'none'}")
    _out(args, v, text)


def cmd_dataset_show(args):
    v = S.get_version(_ws(args), args.id)
    lines = [f"{v['id']}  {v['name']}  target={v['target']}  rows={v['n_rows']}"]
    for name, c in v["profile"]["columns"].items():
        extra = f"mean {c['mean']}" if c["dtype"] == "numeric" else f"top {c['top'][:3]}"
        flag = "  <- identifier suspect" if c.get("identifier_suspect") else ""
        lines.append(f"  {name:<16} {c['dtype']:<12} missing {c['missing_rate']:.1%}  unique {c['unique']:<5} {extra}{flag}")
    _out(args, v, "\n".join(lines))


def cmd_dataset_list(args):
    rows = S.list_versions(_ws(args))
    _out(args, rows, "\n".join(f"{r['id']}  {r['name']:<12} rows={r['n_rows']}  target={r['target']}" for r in rows)
         or "no datasets yet")


def split_text(sp: dict) -> str:
    a = sp["audit"]
    lines = [f"split {sp['id']}  status={sp['status']}  audit={a['status']}  membership {sp['membership_hash'][:16]}..."]
    for role, d in a["distribution"].items():
        lines.append(f"  {role:<10} {d['rows']:>5} rows  labels {d['labels']}")
    lines.append(f"  duplicate feature groups: {a['duplicate_groups']} (crossing roles: {a['duplicate_groups_crossing']})")
    for f in a["findings"]:
        lines.append(f"  [{f['level'].upper()}] {f['code']}: {f['message']}")
    return "\n".join(lines)


def cmd_split_create(args):
    sp = S.create_split(_ws(args), args.dataset, seed=args.seed, exclude=args.exclude,
                        group_duplicates=not args.no_group_duplicates, acknowledge_warnings=args.ack_warnings)
    _out(args, sp, split_text(sp))
    return 0 if sp["status"] == "ready" else 4


def cmd_split_show(args):
    sp = S.get_split(_ws(args), args.id)
    _out(args, sp, split_text(sp))


def cmd_experiment_validate(args):
    c = S.validate_experiment(_ws(args), _spec(args.spec))
    _out(args, c, f"valid: spec {c['plan']['spec_hash'][:16]}...  plan {c['plan']['plan_hash'][:16]}...\n"
                  f"  features: {', '.join(c['plan']['features'])}\n"
                  f"  tasks: {' -> '.join(n['id'] for n in c['plan']['nodes'])}")


def cmd_experiment_create(args):
    e = S.create_experiment(_ws(args), _spec(args.spec))
    _out(args, e, f"experiment {e['id']}  ({e['spec']['model']['kind']})")


def cmd_graph_check(args):
    g = _spec(args.graph)
    try:
        shape = [int(x) for x in args.input_shape.split(",")]
    except ValueError as exc:
        raise NFError("--input-shape takes comma-separated integers, e.g. 15 or 3,32,32") from exc
    r = analyze(g, shape)
    _out(args, r, f"graph ok: {r['params']:,} parameters, output {r['output_shape']}\n{layer_table(r['layers'])}")


def run_text(run: dict) -> str:
    lines = [f"run {run['id']}  {run['model_kind']}  state={run['state']}"
             + ("  (exploratory)" if run["exploratory"] else "")]
    s = run.get("summary") or {}
    if s.get("validation"):
        lines.append(f"  validation: {metrics_line(s['validation'])}")
    if s.get("best_epoch"):
        lines.append(f"  best epoch {s['best_epoch']} of {s['epochs_run']} ({s['stopped']}), {s['params']:,} parameters"
                     + ("  [resumed]" if s.get("resumed") else ""))
    if run.get("error"):
        lines.append(f"  {run['error'].get('error')}: {run['error'].get('message')}")
    return "\n".join(lines)


def cmd_run_submit(args):
    ws = _ws(args)
    say = (lambda m: print("  " + m, file=sys.stderr)) if args.verbose else None
    run = S.submit_run(ws, args.experiment, stop_after_epoch=args.stop_after_epoch, progress=say)
    _out(args, run, run_text(run))
    return EXIT_JOB_FAILED if run["state"] != "SUCCEEDED" else 0


def cmd_run_resume(args):
    run = S.resume_run(_ws(args), args.run)
    _out(args, run, run_text(run))


def cmd_run_status(args):
    run = S.get_run(_ws(args), args.run)
    _out(args, run, run_text(run))


def cmd_run_list(args):
    runs = S.list_runs(_ws(args))
    _out(args, runs, "\n".join(run_text(r).splitlines()[0] for r in runs) or "no runs yet")


def cmd_run_verify(args):
    v = S.verify_run(_ws(args), args.run)
    _out(args, v, f"run {v['run']}: {'OK' if v['ok'] else 'FAILED'}  ({len(v['artifacts'])} artifacts re-hashed, "
                  f"restored predictions match: {v.get('restored_predictions_match')})")
    return 0 if v["ok"] else 4


def compare_text(c: dict) -> str:
    lines = [f"compare A={c['a']} vs B={c['b']} on {c['rows']} validation rows (paired bootstrap, 95% interval)"]
    for r in c["results"]:
        if r["status"] != "ok":
            lines.append(f"  {r['metric']:<9} {r['status']}")
            continue
        lines.append(f"  {r['metric']:<9} A-B {r['delta']:+.4f}  [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]  "
                     f"({r['direction']} is better)  {r['verdict']}")
    return "\n".join(lines)


def cmd_compare(args):
    c = S.compare_runs(_ws(args), args.a, args.b)
    _out(args, c, compare_text(c))


def cmd_final_test(args):
    r = S.final_test(_ws(args), args.run, acknowledge=args.acknowledge_final)
    _out(args, r, f"final test on {r['n']} sealed rows{' (already recorded)' if r['already_recorded'] else ''}: "
                  f"{metrics_line(r)}\n{confusion_text(r['confusion_matrix'])}")


def cmd_model_export(args):
    r = S.export_release(_ws(args), args.run, Path(args.out) if args.out else None)
    m = r["manifest"]
    _out(args, r, f"release {r['release_id']} ({m['status']}) -> {r['path']}\n"
                  f"  ONNX parity: max |logit diff| {m['parity']['max_abs_logit_diff']:.2e}, "
                  f"decision flips {m['parity']['decision_flips']}")


def cmd_infer(args):
    r = S.infer_to_csv(Path(args.bundle), _read(args.input), Path(args.out))
    _out(args, r, f"scored {r['rows']} rows with {r['release_id']} -> {r['out']}  "
                  f"(positive rate {r['positive_rate']:.1%}, unknown categories {r['unknown_categories'] or 'none'})")


def drift_text(w: dict) -> str:
    lines = [f"drift window {w['window']} ({w['rows']} rows{'' if w['eligible'] else ', below minimum batch'}): "
             f"alerts {w['alerts'] or 'none'}"]
    for col, e in w["features"].items():
        extra = ""
        if e.get("unknown_count"):
            extra = f"  unknown categories {e['unknown_count']}"
        if e.get("missing_rate_delta"):
            extra += f"  missing-rate delta {e['missing_rate_delta']:+.3f}"
        lines.append(f"  {col:<16} JSD {fmt(e['jsd'])}  {e['status']}{'  ALERT' if e.get('alert') else ''}{extra}")
    ps = w["prediction_shift"]
    lines.append(f"  predictions      JSD {ps['jsd']:.3f}  mean score {ps['mean_score']:.3f} ({ps['note']})")
    return "\n".join(lines)


def cmd_drift_report(args):
    w = S.drift_report(_ws(args), args.release, _read(args.input))
    _out(args, w, drift_text(w))


def _in_container() -> bool:
    import os

    return os.environ.get("NF_IN_CONTAINER") == "1"


def cmd_serve(args):
    import uvicorn

    from .api import create_app

    if args.host not in ("127.0.0.1", "localhost", "::1") and not _in_container():
        print("refusing to bind outside loopback: NeuralFoundry is a single-user local tool "
              "(inside the Docker image NF_IN_CONTAINER=1 allows 0.0.0.0; publish the port on 127.0.0.1 only)",
              file=sys.stderr)
        return 2
    app = create_app(_ws(args), worker=args.worker)
    print(f"NeuralFoundry workbench on http://{args.host}:{args.port}  (Ctrl+C to stop)"
          + ("  [job worker on]" if args.worker else ""))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


# ------------------------------------------------------------------ 1.0 commands: explain, compress, registry
def shap_text(r: dict) -> str:
    lines = [f"exact TreeSHAP on {r['rows']} validation rows of {r['run_id']} (probability output, base "
             f"{r['base_value']:.4f}); additivity gap {r['additivity_max_gap']:.1e} -> "
             f"{'OK' if r['additivity_ok'] else 'FAILED'}"]
    for g in r["global"]:
        lines.append(f"  {g['feature']:<16} mean |SHAP| {g['mean_abs_shap']:.4f}   mean {g['mean_shap']:+.4f}")
    lines.append("  (attributions describe the model, not causes in the data)")
    return "\n".join(lines)


def cmd_explain(args):
    ws = _ws(args)
    if args.shap:
        r = S.explain_shap(ws, args.run, rows=args.rows)
        _out(args, r, shap_text(r))
        return
    imp = S.importance(ws, args.run)
    lines = ["permutation importance on validation (drop in ROC-AUC when a field is shuffled; descriptive, not causal)"]
    for i in imp:
        lines.append(f"  {i['feature']:<16} {i['mean_drop']:+.4f} ± {i['std']:.4f}")
    _out(args, imp, "\n".join(lines))


def compress_text(c: dict) -> str:
    lines = [f"INT8 {c['method']} quantisation of {c.get('release_id', 'model')}: {c['decision'].upper()}",
             f"  size {c['size_bytes']['float']:,} -> {c['size_bytes']['int8']:,} bytes (x{c['size_bytes']['ratio']}); "
             f"median latency {c['latency']['float']['median_ms']:.3f} -> {c['latency']['int8']['median_ms']:.3f} ms "
             f"(batch {c['latency']['float']['batch']}, this CPU)",
             f"  {c['metric']} on {c['evaluated_on']['rows']} validation rows: {c['float_metric']:.4f} -> "
             f"{c['int8_metric']:.4f}; decision flips {c['decision_flips']}"]
    for k, v in c["checks"].items():
        lines.append(f"    {k:<20} {v['value']:.4f}  (limit {v['limit']})  {'ok' if v['ok'] else 'OVER BUDGET'}")
    if c.get("calibration"):
        lines.append(f"  calibration: {c['calibration']['rows']} training rows (ids recorded in the report)")
    return "\n".join(lines)


def cmd_model_compress(args):
    budget = {k: v for k, v in (("max_metric_drop", args.max_metric_drop),
                                ("max_decision_flip_rate", args.max_flip_rate)) if v is not None}
    c = S.compress_release(_ws(args), args.release, method=args.method, budget=budget)
    _out(args, c, compress_text(c))
    return 0 if c["decision"] == "accepted" else 4


def cmd_model_list(args):
    rows = ops.list_releases(_ws(args), status=args.status, model_kind=args.kind, min_val_auc=args.min_auc)
    lines = [f"{'release':<18} {'kind':<8} {'profile':<10} {'status':<20} {'val AUC':>7} {'test AUC':>8}  int8"]
    for r in rows:
        lines.append(f"{r['id']:<18} {r['model_kind']:<8} {r['export_profile']:<10} {r['status']:<20} "
                     f"{r['val_roc_auc']:>7.3f} {fmt(r['test_roc_auc']):>8}  {r['compression'] or '-'}")
    _out(args, rows, "\n".join(lines) if rows else "no releases yet")


def cmd_compat(args):
    r = ops.comparability(_ws(args), args.a, args.b)
    _out(args, r, f"{args.a} vs {args.b}: " + ("comparable" if r["comparable"] else
                                               "NOT comparable\n  - " + "\n  - ".join(r["reasons"])))
    return 0 if r["comparable"] else 4


def cmd_tracking_export(args):
    r = ops.export_tracking(_ws(args), Path(args.out))
    _out(args, r, f"wrote {len(r['exported'])} runs to {r['dest']}/mlruns (MLflow file layout); "
                  f"failed {len(r['failed'])}")


# ------------------------------------------------------------------ search and jobs
def cmd_search_create(args):
    st = search.create_study(_ws(args), _spec(args.base), args.family, _spec(args.space), objective=args.objective,
                             cohort=args.cohort, n_trials=args.trials, max_seconds=args.max_seconds, seed=args.seed,
                             pruner=args.pruner)
    _out(args, st, f"study {st['id']} ({st['config']['family']}, {st['config']['objective']} on validation, "
                   f"{st['config']['n_trials']} trials, pruner {st['config']['pruner']})")


def study_text(st: dict) -> str:
    lines = [f"study {st['id']}: {st['state']}"]
    for t in st["trials"]:
        val = f"{t['value']:.4f}" if t.get("value") is not None else "-"
        lines.append(f"  #{t['number']:<3} {t['state']:<9} {val:>8}  {json.dumps(t['params'])}"
                     + (f"  ({t['reason'][:60]})" if t.get("reason") and t["state"] != "COMPLETE" else ""))
    return "\n".join(lines)


def cmd_search_run(args):
    ws = _ws(args)
    r = search.run_study(ws, args.study, progress=lambda m: print("  " + m, file=sys.stderr))
    st = search.get_study(ws, args.study)
    _out(args, r, study_text(st) + f"\n  best: #{r['best']['number'] if r['best'] else '-'}  ({r['stop_reason']}, "
                  f"{r['seconds']}s)")


def cmd_search_show(args):
    st = search.get_study(_ws(args), args.study)
    _out(args, st, study_text(st))


def job_text(j: dict) -> str:
    extra = (j.get("error") or {}).get("error") or ""
    return f"{j['id']}  {j['kind']:<7} {j['state']:<10} attempts {j['attempts']}  {extra}"


def cmd_job_enqueue(args):
    payload = {"experiment_id": args.experiment} if args.kind == "train" else {}
    if args.kind == "sleep":
        payload = {"seconds": args.seconds}
    if args.kind in ("resume", "verify"):
        payload = {"run_id": args.run}
    if args.kind == "search":
        payload = {"study_id": args.study}
    j = jobs.enqueue(_ws(args), args.kind, payload, max_seconds=args.max_seconds)
    _out(args, j, f"queued {job_text(j)}")


def cmd_job_list(args):
    js = jobs.list_jobs(_ws(args))
    _out(args, js, "\n".join(job_text(j) for j in js) or "no jobs")


def cmd_job_cancel(args):
    j = jobs.request_cancel(_ws(args), args.job)
    _out(args, j, f"cancel requested: {job_text(j)}")


def cmd_job_retry(args):
    j = jobs.retry(_ws(args), args.job)
    _out(args, j, f"retry queued: {job_text(j)}")


def cmd_worker(args):
    done = jobs.run_worker(_ws(args), max_jobs=args.max_jobs, idle_exit=True,
                           say=lambda m: print("  " + m, file=sys.stderr))
    _out(args, done, "\n".join(job_text(j) for j in done) or "queue empty")
    return EXIT_JOB_FAILED if any(j["state"] != "SUCCEEDED" for j in done) else 0


# ------------------------------------------------------------------ monitoring, labs, workspace
def labels_text(r: dict) -> str:
    c = r["counts"]
    lines = [f"labels for batch {r['batch_id']}: {c['matched']} matched of {c['received']} received "
             f"(coverage {r['coverage']:.0%}); unknown rows {c['unknown_row']}, duplicates {c['duplicate_same']}, "
             f"conflicts {c['conflicting']} (dropped {c['conflicting_rows_dropped']}), bad labels {c['bad_label']}"]
    if r["metrics"]:
        m = r["metrics"]
        lines.append(f"  live: ROC-AUC {m['roc_auc']:.3f}  log loss {m['log_loss']:.3f}  Brier {m['brier']:.3f}  "
                     f"vs validation ROC-AUC {r['validation']['roc_auc']:.3f}  -> "
                     f"{'ALERT' if r['alert'] else 'no performance alert'}")
    else:
        lines.append("  " + r["reason"])
    return "\n".join(lines)


def cmd_labels_record(args):
    r = ops.record_labels(_ws(args), args.batch, _read(args.input))
    _out(args, r, labels_text(r))


def cmd_batch_list(args):
    rows = ops.list_batches(_ws(args), args.release)
    _out(args, rows, "\n".join(f"{b['id']}  {b['release_id']}  {b['n_rows']} rows  positive rate "
                               f"{b['positive_rate']:.1%}  label joins {len(b['label_joins'])}" for b in rows)
         or "no scored batches")


def cmd_lab_cluster(args):
    r = S.lab_cluster(_ws(args), k=args.k, seed=args.seed, vid=args.dataset)
    x = r["result"]
    sil = x["silhouette"]["value"]
    _out(args, r, f"lab {r['id']}: k-means k={x['k']} on {x['rows']} rows; sizes {x['sizes']}; silhouette "
                  f"{fmt(sil)}; seed stability min ARI {x['stability']['min_ari']:.3f}")


def cmd_lab_forecast(args):
    r = S.lab_forecast(_ws(args), data=_read(args.input) if args.input else None, lags=args.lags,
                       horizon=args.horizon, season=args.season, epochs=args.epochs)
    x = r["result"]
    lines = [f"lab {r['id']}: {x['points']} points, horizon {x['horizon']}, examples {x['examples']}"]
    for k, v in x["results"].items():
        lines.append(f"  {k:<15} validation MAE {v['validation']['mae']:.3f}   test MAE {v['test']['mae']:.3f}")
    lines.append(f"  chosen on validation: {x['chosen_on_validation']}")
    _out(args, r, "\n".join(lines))


def cmd_lab_images(args):
    r = S.lab_images(_ws(args), manifest=Path(args.manifest) if args.manifest else None, epochs=args.epochs)
    x = r["result"]
    _out(args, r, f"lab {r['id']}: {x['images']} images, classes {x['classes']}; validation accuracy "
                  f"{x['metrics']['validation']['accuracy']:.3f}, test {x['metrics']['test']['accuracy']:.3f}; "
                  f"ONNX parity {'passed' if x['onnx_parity']['passed'] else 'FAILED'}")


def cmd_lab_list(args):
    labs = S.list_labs(_ws(args))
    _out(args, labs, "\n".join(f"{lab['id']}  {lab['kind']:<9} {lab['created_at']}" for lab in labs) or "no lab runs")


def cmd_ws_verify(args):
    r = ops.verify_workspace(_ws(args))
    _out(args, r, f"{r['objects']} objects re-hashed; missing {len(r['missing'])}, corrupt {len(r['corrupt'])}; "
                  f"SQLite integrity {r['sqlite_integrity']} -> {'OK' if r['ok'] else 'FAILED'}")
    return 0 if r["ok"] else 4


def cmd_ws_gc(args):
    r = ops.gc(_ws(args), apply=args.apply)
    _out(args, r, f"{r['orphans']} unreferenced objects ({r['bytes']:,} bytes)" +
         (f"; removed {r['removed_bytes']:,} bytes" if r["applied"] else "; dry run (add --apply to delete)"))


def cmd_ws_backup(args):
    r = ops.backup(_ws(args), Path(args.out))
    _out(args, r, f"backup {r['path']}: {r['files']} files, {r['bytes']:,} bytes")


def cmd_ws_restore(args):
    r = ops.restore(Path(args.archive), Path(args.to))
    _out(args, r, f"restored {r['files']} files into {r['root']}; verify {'OK' if r['verify']['ok'] else 'FAILED'}")


# ------------------------------------------------------------------ demo
def cmd_demo(args):
    root = Path(args.workspace)
    if args.fresh and root.exists():
        shutil.rmtree(root)
    ws = Workspace.open_or_init(root)
    out = root / "demo"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p = print

    p("NeuralFoundry demo: synthetic customer-churn fixture, CPU only, no network\n")
    csv_path = out / "churn_synthetic.csv"
    csv_path.write_text(synthetic.churn_csv())
    v = S.import_dataset(ws, csv_path.read_bytes(), name="churn", target="churned")
    again = S.import_dataset(ws, csv_path.read_bytes(), name="churn-again", target="churned")
    p(f"1. Import       {v['id']}  {v['n_rows']} rows, {v['profile']['n_columns']} columns, "
      f"labels {v['profile']['label_counts']}")
    p(f"                re-import of the same bytes -> {again['id']} (same version, reused={again['reused']})")
    p(f"                identifier suspects: {v['profile']['identifier_suspects']}\n")

    bad = S.create_split(ws, v["id"])
    p("2. Split audit  without excluding the id column:")
    for f in bad["audit"]["findings"]:
        p(f"                [{f['level'].upper()}] {f['code']}: {f['message'][:88]}...")
    p(f"                -> status {bad['status']} (runs cannot use it)")
    nog = S.create_split(ws, v["id"], exclude=["customer_id"], group_duplicates=False)
    p(f"                excluding the id but not grouping duplicates: "
      f"{nog['audit']['duplicate_groups_crossing']} duplicate groups cross roles -> {nog['status']}")
    sp = S.create_split(ws, v["id"], exclude=["customer_id"])
    p(f"                excluding the id and grouping duplicates: {sp['id']} -> {sp['status']} "
      f"({sp['audit']['duplicate_groups']} duplicate groups kept inside one role)")
    for role, d in sp["audit"]["distribution"].items():
        p(f"                  {role:<10} {d['rows']:>5} rows  labels {d['labels']}")
    p("")

    base = {"dataset_version": v["id"], "split_id": sp["id"], "excluded_columns": ["customer_id"]}
    p("3. Compiler     a spec that fits the transform on TEST rows:")
    try:
        S.validate_experiment(ws, {**base, "model": {"kind": "logistic"}, "transform": {"fit_on": "test"}})
    except NFError as exc:
        p(f"                rejected before any job: {exc.code}: {exc.message[:90]}")
    p("")

    lg = S.create_experiment(ws, {**base, "model": {"kind": "logistic"}})
    r_log = S.submit_run(ws, lg["id"])
    p(f"4. Baseline     logistic regression  run {r_log['id']}")
    p(f"                validation: {metrics_line(r_log['summary']['validation'])}")
    val_report = json.loads(ws.get_bytes(r_log["artifacts"]["validation_report.json"]))
    p("                confusion matrix (validation, threshold 0.5):")
    p(confusion_text(val_report["confusion_matrix"], 18))
    p("")

    graph = mlp_graph([64, 32], dropout=0.1)
    mx = S.create_experiment(ws, {**base, "model": {"kind": "graph", "graph": graph}})
    r_mlp = S.submit_run(ws, mx["id"])
    s = r_mlp["summary"]
    p(f"5. MLP          graph compiled to PyTorch, {s['params']:,} parameters (estimate = runtime, dry run passed)")
    p(layer_table(s["layers"]).replace("\n    ", "\n                    ").replace("    node", "                    node", 1))
    p(f"                run {r_mlp['id']}: best epoch {s['best_epoch']} of {s['epochs_run']} ({s['stopped']})")
    p(f"                validation: {metrics_line(s['validation'])}\n")

    r_int = S.submit_run(ws, mx["id"], stop_after_epoch=6)
    p(f"6. Recovery     same experiment, worker stopped after epoch 6 -> {r_int['state']}")
    r_res = S.resume_run(ws, r_int["id"])
    same = r_res["summary"]["predictions_validation_sha256"] == s["predictions_validation_sha256"]
    p(f"                resumed from the committed epoch -> {r_res['state']}; predictions identical to the "
      f"uninterrupted run: {same}\n")

    c = S.compare_runs(ws, r_mlp["id"], r_log["id"])
    p("7. Compare      " + compare_text(c).replace("\n", "\n               "))
    p("")

    imp = S.importance(ws, r_mlp["id"])
    p("8. Explain      permutation importance (validation, drop in ROC-AUC):")
    for i in imp:
        p(f"                  {i['feature']:<16} {i['mean_drop']:+.4f} ± {i['std']:.4f}")
    p("                (customer_id never reaches the model; region and noise_score carry no planted signal)\n")

    try:
        S.final_test(ws, r_mlp["id"], acknowledge=False)
    except NFError as exc:
        p(f"9. Final test   without acknowledgement -> {exc.code}")
    ft = S.final_test(ws, r_mlp["id"], acknowledge=True)
    p(f"                opened once for the chosen MLP: {metrics_line(ft)}")
    p(confusion_text(ft["confusion_matrix"], 18))
    p("                calibration (test):")
    p(reliability_text(ft["calibration"]).replace("      ", "                  "))
    try:
        S.final_test(ws, r_log["id"], acknowledge=True)
    except NFError as exc:
        p(f"                testing the baseline too -> {exc.code}: holdout already consumed")
    p("")

    vr = S.verify_run(ws, r_mlp["id"])
    p(f"10. Verify      {len(vr['artifacts'])} artifacts re-hashed; model rebuilt from its manifest; "
      f"restored predictions match: {vr['restored_predictions_match']}\n")

    rel = S.export_release(ws, r_mlp["id"])
    m = rel["manifest"]
    p(f"11. Export      bundle {rel['release_id']} ({m['status']}): manifest.json, model.onnx, transform.json, "
      f"model_card.md")
    p(f"                ONNX Runtime parity on {m['parity']['rows']} rows: max |logit diff| "
      f"{m['parity']['max_abs_logit_diff']:.1e}, decision flips {m['parity']['decision_flips']}")
    batch = out / "batch_normal.csv"
    batch.write_text(synthetic.inference_csv(n=400, seed=101))
    inf = S.infer_to_csv(ws.root / "exports" / rel["release_id"], batch.read_bytes(), out / "predictions.csv")
    p(f"                scored {inf['rows']} new rows from the bundle alone -> {out / 'predictions.csv'}\n")

    p("12. Drift       three scoring windows against the frozen training reference (JSD, base 2):")
    windows = [("normal batch", synthetic.inference_csv(n=400, seed=102)),
               ("shifted batch", synthetic.inference_csv(n=400, seed=103, drift=0.8)),
               ("shifted again", synthetic.inference_csv(n=400, seed=104, drift=0.8))]
    for label, text in windows:
        w = S.drift_report(ws, rel["release_id"], text.encode())
        worst = sorted(w["features"].items(), key=lambda kv: -(kv[1]["jsd"] or 0))[:3]
        tops = ", ".join(f"{k} {e['jsd']:.3f} {e['status']}" for k, e in worst)
        p(f"                window {w['window']} ({label}): {tops}; alerts {w['alerts'] or 'none'}")
    p("                (an alert needs two consecutive windows over the warning line; nothing retrains itself)\n")

    p("13. Trees      random forest (data-only weights, no pickle), temperature + validation-chosen threshold:")
    fx = S.create_experiment(ws, {**base, "model": {"kind": "forest", "n_estimators": 60, "max_depth": 6},
                                  "calibration": {"method": "temperature"},
                                  "threshold": {"selected_on": "validation", "objective": "macro_f1"}})
    r_for = S.submit_run(ws, fx["id"])
    dec = r_for["summary"]["decision"]
    p(f"                run {r_for['id']}: {metrics_line(r_for['summary']['validation'])}")
    p(f"                temperature {dec['temperature']:.3f} (fitted on validation), threshold {dec['threshold']:.2f} "
      f"(chosen on validation for macro F1)")
    sh = S.explain_shap(ws, r_for["id"], rows=150)
    p(f"                exact TreeSHAP on {sh['rows']} rows, additivity gap {sh['additivity_max_gap']:.1e}:")
    for g in sh["global"][:5]:
        p(f"                  {g['feature']:<16} mean |SHAP| {g['mean_abs_shap']:.4f}")
    frel = S.export_release(ws, r_for["id"])
    p(f"                data-only bundle {frel['release_id']}: NumPy parity diff "
      f"{frel['manifest']['parity']['max_abs_logit_diff']:.1e}\n")

    p("14. Search     seeded random search, 6 MLP trials, median pruning on validation loss:")
    try:
        search.create_study(ws, base, "mlp", {"lr": {"type": "log_float", "low": 1e-3, "high": 3e-2}},
                            cohort="test")
    except NFError as exc:
        p(f"                objective on the test cohort -> {exc.code}")
    st = search.create_study(ws, base, "mlp", {"hidden": {"type": "categorical", "choices": [[16], [32, 16], [64, 32]]},
                                               "lr": {"type": "log_float", "low": 1e-3, "high": 3e-2},
                                               "dropout": {"type": "float", "low": 0.0, "high": 0.3}},
                             n_trials=6, seed=1, warmup_epochs=4)
    sr = search.run_study(ws, st["id"])
    p(f"                study {st['id']}: {sr['counts']} in {sr['seconds']}s; best trial #{sr['best']['number']} "
      f"log loss {sr['best']['value']:.4f}\n")

    p("15. Jobs       durable queue; each job runs in a supervised child process with a lease:")
    j1 = jobs.enqueue(ws, "train", {"experiment_id": lg["id"]})
    j2 = jobs.enqueue(ws, "sleep", {"seconds": 30}, max_seconds=1.0)
    for j in jobs.run_worker(ws, max_jobs=2):
        why = (j.get("error") or {}).get("error") or "ok"
        p(f"                {j['id']} {j['kind']:<5} -> {j['state']} ({why})")
    del j1, j2
    p("")

    p("16. Compress   INT8 candidates judged against a quality budget on validation:")
    for method in ("dynamic", "static"):
        c = S.compress_release(ws, rel["release_id"], method=method)
        p(f"                {method:<8} {c['decision']:<8} size x{c['size_bytes']['ratio']}, ROC-AUC "
          f"{c['float_metric']:.4f} -> {c['int8_metric']:.4f}, flips {c['decision_flips']}")
    p("                (small models gain little and can even run slower; the image CNN in step 19 shows a bigger cut)\n")

    p("17. Labels     delayed outcomes joined to a scored batch by row id:")
    feats, labels = synthetic.labeled_batch(n=400, seed=105)
    w = S.drift_report(ws, rel["release_id"], feats.encode())
    lj = ops.record_labels(ws, w["batch_id"], labels.encode())
    p("                " + labels_text(lj).replace("\n", "\n              "))
    p("")

    p("18. Registry   releases, comparability and an MLflow-style file export:")
    for r in ops.list_releases(ws):
        p(f"                {r['id']}  {r['model_kind']:<6} {r['export_profile']:<9} {r['status']:<19} "
          f"val AUC {r['val_roc_auc']:.3f}  int8 {r['compression'] or '-'}")
    cp = ops.comparability(ws, r_mlp["id"], r_for["id"])
    p(f"                MLP vs forest comparable on the same rows: {cp['comparable']}")
    te = ops.export_tracking(ws, out / "tracking")
    p(f"                exported {len(te['exported'])} runs to {out / 'tracking' / 'mlruns'}\n")

    p("19. Labs       other model families on their own fixtures:")
    cl = S.lab_cluster(ws)["result"]
    p(f"                k-means: sizes {cl['sizes']}, silhouette {cl['silhouette']['value']:.3f}, seed stability "
      f"min ARI {cl['stability']['min_ari']:.2f}")
    fc = S.lab_forecast(ws, epochs=60)["result"]
    maes = ", ".join(f"{k} {v['test']['mae']:.2f}" for k, v in fc["results"].items())
    p(f"                forecast (h={fc['horizon']}, embargo {fc['embargo_steps']}): test MAE {maes}; "
      f"chosen on validation: {fc['chosen_on_validation']}")
    im = S.lab_images(ws, epochs=15)["result"]
    p(f"                image CNN: {im['images']} PNGs, {len(im['duplicate_audit']['crossing_roles'])} duplicate "
      f"file(s) across roles repaired; test accuracy {im['metrics']['test']['accuracy']:.3f} "
      f"(majority {im['metrics']['majority_baseline_validation_accuracy']:.3f})")
    ic = im["compression"]
    p(f"                CNN INT8 static: size x{ic['size_bytes']['ratio']}, accuracy {ic['float_metric']:.3f} -> "
      f"{ic['int8_metric']:.3f}, {ic['decision']}\n")

    vw = ops.verify_workspace(ws)
    bk = ops.backup(ws, out / f"backup-{int(time.time())}.tar.gz")
    p(f"20. Operations verify: {vw['objects']} objects re-hashed, SQLite {vw['sqlite_integrity']}; "
      f"backup {bk['files']} files ({bk['bytes'] // 1024} KiB); gc dry run: {ops.gc(ws)['orphans']} orphans\n")

    p(f"Done in {time.time() - t0:.1f}s. Workspace: {ws.root}")
    p(f"Look around:  nf --workspace {args.workspace} serve   then open http://127.0.0.1:8770")


# ------------------------------------------------------------------ parser
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="nf", description="NeuralFoundry: local, leakage-aware ML workbench")
    ap.add_argument("--workspace", default=str(default_workspace()), help="workspace folder (default .neuralfoundry "
                    "or $NEURALFOUNDRY_HOME)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--version", action="version", version=f"neuralfoundry {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="create a workspace").set_defaults(fn=cmd_init)
    sub.add_parser("doctor", help="check the environment").set_defaults(fn=cmd_doctor)
    d = sub.add_parser("demo", help="run the end-to-end walkthrough on synthetic data")
    d.add_argument("--fresh", action="store_true", help="delete the workspace first")
    d.set_defaults(fn=cmd_demo)

    f = sub.add_parser("fixture", help="write the synthetic churn CSV (or an unlabeled scoring batch)")
    f.add_argument("--out", required=True)
    f.add_argument("--rows", type=int)
    f.add_argument("--seed", type=int, default=7)
    f.add_argument("--batch", action="store_true", help="unlabeled batch for scoring")
    f.add_argument("--drift", type=float, default=0.0, help="0..1 population shift for --batch")
    f.set_defaults(fn=cmd_fixture)

    ds = sub.add_parser("dataset").add_subparsers(dest="sub", required=True)
    x = ds.add_parser("import")
    x.add_argument("file")
    x.add_argument("--target", required=True)
    x.add_argument("--name")
    x.set_defaults(fn=cmd_dataset_import)
    x = ds.add_parser("show")
    x.add_argument("id")
    x.set_defaults(fn=cmd_dataset_show)
    ds.add_parser("list").set_defaults(fn=cmd_dataset_list)

    sp = sub.add_parser("split").add_subparsers(dest="sub", required=True)
    x = sp.add_parser("create")
    x.add_argument("--dataset", required=True)
    x.add_argument("--exclude", nargs="*", default=[], help="identifier or forbidden columns")
    x.add_argument("--seed", type=int, default=42)
    x.add_argument("--no-group-duplicates", action="store_true")
    x.add_argument("--ack-warnings", action="store_true", help="accept audit warnings")
    x.set_defaults(fn=cmd_split_create)
    x = sp.add_parser("show")
    x.add_argument("id")
    x.set_defaults(fn=cmd_split_show)

    ex = sub.add_parser("experiment").add_subparsers(dest="sub", required=True)
    for name, fn in (("validate", cmd_experiment_validate), ("create", cmd_experiment_create)):
        x = ex.add_parser(name)
        x.add_argument("spec", help="ExperimentSpec JSON file")
        x.set_defaults(fn=fn)

    g = sub.add_parser("graph").add_subparsers(dest="sub", required=True)
    x = g.add_parser("check", help="shape and parameter table for a model graph")
    x.add_argument("graph")
    x.add_argument("--input-shape", required=True, help="without the batch dim: 15 (tabular) or 3,32,32 (image)")
    x.set_defaults(fn=cmd_graph_check)

    rn = sub.add_parser("run").add_subparsers(dest="sub", required=True)
    x = rn.add_parser("submit")
    x.add_argument("--experiment", required=True)
    x.add_argument("--stop-after-epoch", type=int, help="simulate a worker crash after this epoch")
    x.add_argument("--verbose", action="store_true", help="print epoch losses")
    x.set_defaults(fn=cmd_run_submit)
    for name, fn in (("resume", cmd_run_resume), ("status", cmd_run_status), ("verify", cmd_run_verify)):
        x = rn.add_parser(name)
        x.add_argument("run")
        x.set_defaults(fn=fn)
    rn.add_parser("list").set_defaults(fn=cmd_run_list)

    x = sub.add_parser("compare", help="paired bootstrap of two runs on validation rows")
    x.add_argument("a")
    x.add_argument("b")
    x.set_defaults(fn=cmd_compare)
    x = sub.add_parser("explain", help="permutation importance, or exact TreeSHAP for tree/forest runs")
    x.add_argument("run")
    x.add_argument("--shap", action="store_true", help="exact TreeSHAP (tree and forest runs)")
    x.add_argument("--rows", type=int, default=200, help="validation rows to explain (max 500)")
    x.set_defaults(fn=cmd_explain)
    x = sub.add_parser("compat", help="explain whether two runs can be compared")
    x.add_argument("a")
    x.add_argument("b")
    x.set_defaults(fn=cmd_compat)
    x = sub.add_parser("final-test", help="open the sealed test cohort once for a chosen run")
    x.add_argument("run")
    x.add_argument("--acknowledge-final", action="store_true")
    x.set_defaults(fn=cmd_final_test)

    md = sub.add_parser("model").add_subparsers(dest="sub", required=True)
    x = md.add_parser("export", help="write an ONNX bundle with manifest and model card")
    x.add_argument("run")
    x.add_argument("--out", help="also copy the bundle to this (empty) folder")
    x.set_defaults(fn=cmd_model_export)
    x = md.add_parser("compress", help="INT8 quantisation judged against a quality budget")
    x.add_argument("release")
    x.add_argument("--method", choices=["dynamic", "static"], default="dynamic")
    x.add_argument("--max-metric-drop", type=float)
    x.add_argument("--max-flip-rate", type=float)
    x.set_defaults(fn=cmd_model_compress)
    x = md.add_parser("list", help="registry view of exported releases")
    x.add_argument("--status")
    x.add_argument("--kind")
    x.add_argument("--min-auc", type=float)
    x.set_defaults(fn=cmd_model_list)

    tr = sub.add_parser("tracking").add_subparsers(dest="sub", required=True)
    x = tr.add_parser("export", help="write runs in the MLflow file layout (no server contacted)")
    x.add_argument("out")
    x.set_defaults(fn=cmd_tracking_export)

    se = sub.add_parser("search").add_subparsers(dest="sub", required=True)
    x = se.add_parser("create", help="bounded seeded random search on the validation cohort")
    x.add_argument("--base", required=True, help="base ExperimentSpec JSON (dataset, split, exclusions)")
    x.add_argument("--family", required=True, choices=sorted(search.FAMILIES))
    x.add_argument("--space", required=True, help="search space JSON")
    x.add_argument("--objective", default="log_loss", choices=sorted(search.OBJECTIVES))
    x.add_argument("--cohort", default="validation")
    x.add_argument("--trials", type=int, default=8)
    x.add_argument("--max-seconds", type=float, default=600)
    x.add_argument("--seed", type=int, default=0)
    x.add_argument("--pruner", choices=["median", "none"], default="median")
    x.set_defaults(fn=cmd_search_create)
    for name, fn in (("run", cmd_search_run), ("show", cmd_search_show)):
        x = se.add_parser(name)
        x.add_argument("study")
        x.set_defaults(fn=fn)

    jb = sub.add_parser("job").add_subparsers(dest="sub", required=True)
    x = jb.add_parser("enqueue")
    x.add_argument("kind", choices=sorted(jobs.KINDS))
    x.add_argument("--experiment")
    x.add_argument("--run")
    x.add_argument("--study")
    x.add_argument("--seconds", type=float, default=1.0, help="for the sleep job")
    x.add_argument("--max-seconds", type=float, default=600)
    x.set_defaults(fn=cmd_job_enqueue)
    jb.add_parser("list").set_defaults(fn=cmd_job_list)
    for name, fn in (("cancel", cmd_job_cancel), ("retry", cmd_job_retry)):
        x = jb.add_parser(name)
        x.add_argument("job")
        x.set_defaults(fn=fn)
    x = sub.add_parser("worker", help="supervise queued jobs in child processes until the queue is empty")
    x.add_argument("--max-jobs", type=int)
    x.set_defaults(fn=cmd_worker)

    lb = sub.add_parser("labels").add_subparsers(dest="sub", required=True)
    x = lb.add_parser("record", help="join delayed outcomes (row_id,label) to a scored batch")
    x.add_argument("--batch", required=True)
    x.add_argument("--input", required=True)
    x.set_defaults(fn=cmd_labels_record)
    bt = sub.add_parser("batch").add_subparsers(dest="sub", required=True)
    x = bt.add_parser("list")
    x.add_argument("--release")
    x.set_defaults(fn=cmd_batch_list)

    lab = sub.add_parser("lab").add_subparsers(dest="sub", required=True)
    x = lab.add_parser("cluster", help="k-means with seed stability (fixture or a dataset's numeric columns)")
    x.add_argument("--dataset")
    x.add_argument("--k", type=int, default=3)
    x.add_argument("--seed", type=int, default=7)
    x.set_defaults(fn=cmd_lab_cluster)
    x = lab.add_parser("forecast", help="seasonal naive vs lagged ridge vs GRU on one series")
    x.add_argument("--input", help="CSV timestamp,value (default: synthetic daily series)")
    x.add_argument("--lags", type=int, default=28)
    x.add_argument("--horizon", type=int, default=7)
    x.add_argument("--season", type=int, default=7)
    x.add_argument("--epochs", type=int, default=120)
    x.set_defaults(fn=cmd_lab_forecast)
    x = lab.add_parser("images", help="CNN on a validated image manifest (default: generated shapes)")
    x.add_argument("--manifest")
    x.add_argument("--epochs", type=int, default=25)
    x.set_defaults(fn=cmd_lab_images)
    lab.add_parser("list").set_defaults(fn=cmd_lab_list)

    wsp = sub.add_parser("workspace").add_subparsers(dest="sub", required=True)
    wsp.add_parser("verify", help="re-hash every object and check SQLite integrity").set_defaults(fn=cmd_ws_verify)
    x = wsp.add_parser("gc", help="find objects nothing refers to (dry run unless --apply)")
    x.add_argument("--apply", action="store_true")
    x.set_defaults(fn=cmd_ws_gc)
    x = wsp.add_parser("backup")
    x.add_argument("out")
    x.set_defaults(fn=cmd_ws_backup)
    x = wsp.add_parser("restore")
    x.add_argument("archive")
    x.add_argument("--to", required=True)
    x.set_defaults(fn=cmd_ws_restore)

    x = sub.add_parser("infer", help="score a CSV with a bundle (no workspace needed)")
    x.add_argument("--bundle", required=True)
    x.add_argument("--input", required=True)
    x.add_argument("--out", required=True)
    x.set_defaults(fn=cmd_infer)

    dr = sub.add_parser("drift").add_subparsers(dest="sub", required=True)
    x = dr.add_parser("report")
    x.add_argument("--release", required=True)
    x.add_argument("--input", required=True)
    x.set_defaults(fn=cmd_drift_report)

    x = sub.add_parser("serve", help="local workbench page (loopback only)")
    x.add_argument("--worker", action="store_true", help="also run queued jobs in the background")
    x.add_argument("--host", default="127.0.0.1")
    x.add_argument("--port", type=int, default=8770)
    x.set_defaults(fn=cmd_serve)
    return ap


def main(argv: list[str] | None = None) -> int:
    import warnings

    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    args = build_parser().parse_args(argv)
    try:
        rc = args.fn(args)
        return int(rc or 0)
    except NFError as exc:
        if args.json:
            print(json.dumps(exc.to_dict(), indent=2))
        else:
            print(f"error [{exc.code}]: {exc.message}", file=sys.stderr)
        return exc.exit_code
