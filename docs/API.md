# HTTP API

`nf serve` starts a FastAPI app on `127.0.0.1:8770` (loopback only; see [SECURITY.md](../SECURITY.md)). Interactive
OpenAPI docs are at `/api/docs` while it runs. All responses are JSON unless noted.

## Guards on every request

| Check | Result when it fails |
|---|---|
| `Host` header must be `127.0.0.1`, `localhost` or `[::1]` (any port) | `403 FORBIDDEN_HOST` (blocks DNS rebinding) |
| Method must be `GET`/`HEAD`, or `POST` to one of the action routes below | `405 READ_ONLY` |
| On POST: if an `Origin` header is sent it must equal the Host | `403 FORBIDDEN_ORIGIN` |
| On POST: `X-NF-Token` must equal the per-process session token | `403 CSRF` |
| On POST: body at most 256 KiB | `413 TOO_LARGE` |

Responses carry `Content-Security-Policy` (`default-src 'self'`, no framing), `X-Content-Type-Options: nosniff`,
`X-Frame-Options: DENY` and `Referrer-Policy: no-referrer`. The app sends no CORS headers, so other sites cannot
read any response, including the session token.

Errors use one shape: `{"error": "CODE", "message": "...", "details": {...}}`. Status codes: `404` unknown id,
`422` invalid input (`INPUT_INVALID`, `GRAPH_COMPILE`, `SPLIT_LEAKAGE`, `UNSUPPORTED_MODEL`), `409` blocked by a
rule (`BLOCKED`, `CORRUPT`, `EXPORT_MISMATCH`).

## Read endpoints

| Method and path | Returns |
|---|---|
| `GET /` | The workbench page |
| `GET /api/v1/health` | `{"ok": true, "version", "workspace", "worker"}` |
| `GET /api/v1/session` | `{"token", "worker"}`: the token for the POST actions |
| `GET /api/v1/overview` | Counts of datasets, splits, experiments, runs, releases, queued jobs, studies, labs, batches |
| `GET /api/v1/datasets` | Dataset versions with profile, schema and every split with its audit |
| `GET /api/v1/experiments` | Experiments with their normalized specs |
| `GET /api/v1/runs` | Runs with state, model kind and headline validation metrics |
| `GET /api/v1/runs/{id}` | One run: validation report, learning history, threshold, calibration, final test (if opened), spec |
| `GET /api/v1/runs/{id}/shap` | Exact TreeSHAP on 120 validation rows (tree and forest runs; `409` otherwise) |
| `GET /api/v1/runs/{id}/events` | The run's event log (first 200) |
| `GET /api/v1/compare?a=&b=` | Paired bootstrap on validation rows, or `comparable: false` with reasons |
| `GET /api/v1/studies` | Search studies with every trial and its curve |
| `GET /api/v1/jobs` | The job queue |
| `GET /api/v1/releases` | Releases with drift windows, INT8 reports and labeled batches |
| `GET /api/v1/labs` | Lab runs (cluster, forecast, images) with their reports |
| `GET /api/v1/labs/{id}/files/gallery/*.png` | Gallery images from an image lab (`image/png`); anything else is `404` |
| `GET /api/v1/workspace/verify` | Re-hash every object and run SQLite's integrity check |

## Actions (POST, need `X-NF-Token`)

| Path | Body | Effect |
|---|---|---|
| `POST /api/v1/graph/check` | `{"graph": {...}, "input_shape": [15]}` | Shapes and parameter counts; changes nothing |
| `POST /api/v1/experiments/validate` | An experiment spec | Normalized spec and compiled plan, or the rule it breaks; changes nothing |
| `POST /api/v1/jobs` | `{"experiment_id": "ex_..."}` | Queues a train job (600 s budget). Runs when `nf worker` or `nf serve --worker` is running |
| `POST /api/v1/jobs/{id}/cancel` | none | Cancels a queued job, or asks the supervisor to stop a running one |

Example:

```bash
TOKEN=$(curl -s http://127.0.0.1:8770/api/v1/session | python -c "import sys,json; print(json.load(sys.stdin)['token'])")
curl -s -X POST http://127.0.0.1:8770/api/v1/graph/check \
  -H "X-NF-Token: $TOKEN" -H "Content-Type: application/json" \
  -d @<(python -c "import json; print(json.dumps({'graph': json.load(open('examples/mlp_graph.json')), 'input_shape': [15]}))")
```
