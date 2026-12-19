# Architecture

NeuralFoundry is one Python package with three front doors: the `nf` CLI, a small FastAPI app, and a single-page
web workbench served by that app. All three call the same service layer, which owns every rule about data, cohorts,
runs and releases. Nothing talks to the network.

```mermaid
flowchart TB
  CLI[nf CLI] --> SVC
  UI[Web workbench<br/>static/index.html] -->|GET + 3 guarded POSTs| API[FastAPI app<br/>api.py]
  API --> SVC
  subgraph SVC[Service layer]
    direction LR
    IMP[import + profile] --> SPL[split + audit] --> CMPL[compiler] --> RUN[training]
    RUN --> EV[evaluation, calibration] --> REL[release + export]
    REL --> MON[drift, labels]
  end
  SVC --> JOBS[Job queue<br/>jobs.py]
  JOBS --> WK[worker.py<br/>child process]
  WK --> SVC
  SVC --> WS
  subgraph WS[Workspace folder]
    OBJ[(objects/sha256/..<br/>immutable blobs)]
    DB[(db/catalog.sqlite<br/>WAL, foreign keys)]
    EXP[exports/rel_*<br/>bundles]
  end
```

## Workspace

A workspace is a folder (default `.neuralfoundry`, or `--workspace`, or `NEURALFOUNDRY_HOME`):

| Path | Contents |
|---|---|
| `objects/sha256/ab/cdef...` | Every dataset snapshot, split membership, transform, model weight file, checkpoint, prediction file and report, named by its SHA-256. Written to `staging/` first and renamed into place, so a crash never leaves a half-written object. |
| `db/catalog.sqlite` | The catalog: what each object is and how objects relate. WAL mode, foreign keys on, one writer transaction per change. |
| `exports/rel_*/` | Release bundles: `manifest.json`, `model.onnx` or `model.json` (data-only trees), `transform.json`, `model_card.md`. |

Catalog tables: `dataset_version`, `split`, `experiment`, `run`, `run_artifact`, `metric`, `final_test`,
`release`, `inference_batch`, `drift_report`, `label_join`, `job`, `study`, `trial`, `lab_run`,
`compression_report`, `export_log`, `artifact` and an append-only `event` log. `nf workspace verify` re-hashes
every object and runs SQLite's integrity check; `nf workspace gc` finds objects nothing refers to.

## Lineage

```mermaid
flowchart LR
  SRC[source bytes] --> DV[dataset_version dv_]
  DV --> SP[split sp_]
  DV & SP --> EXPT[experiment ex_<br/>spec + compiled plan]
  EXPT --> R[run run_]
  R --> CK[checkpoints]
  R --> M[metrics, predictions]
  R --> FT[final_test<br/>once per split]
  R --> RL[release rel_]
  RL --> IB[inference_batch ib_]
  IB --> DR[drift_report dr_]
  IB --> LJ[label_join]
  RL --> CR[compression_report cr_]
```

Ids are derived from content where the thing is deterministic (`dv_`, `sp_`, `ex_`, `ib_`), so importing the same
file twice or recreating the same split returns the existing record. Runs, jobs and releases get random ids.

## Experiment compiler

`compiler.py` turns a spec into a small task graph. Each node says which cohort it reads and whether it fits,
selects or evaluates:

| Node | Kind | Allowed cohorts |
|---|---|---|
| `fit_transform` | fit | train |
| `train` | fit | train |
| `early_stopping` (graph models) | select | validation |
| `calibrate` (temperature) | select | validation |
| `threshold` | select | validation |
| `evaluate` | score | validation |
| `predictions` | export | (output of `evaluate`) |

No node may read `test`. A spec that asks for one is rejected with `SPLIT_LEAKAGE` before any job is queued. The
test cohort is opened only by `nf final-test`, once per split, for one chosen run.

## Models

| Family | Where | Stored as |
|---|---|---|
| Majority baseline | `classical.py` | JSON |
| Logistic regression | `train.py` | PyTorch state dict, exported to ONNX |
| JSON graph (MLP, residual, CNN) | `graph.py`, `train.py` | PyTorch state dict, exported to ONNX |
| Decision tree, random forest | `classical.py` | Arrays in JSON with a digest (no pickle), exported as data-only bundles scored with NumPy |
| k-means, PCA | `cluster.py` | lab report |
| Seasonal naive, lagged ridge, GRU | `forecast.py` | lab report |
| Small CNN on images | `images.py` | lab report + ONNX + INT8 check |

The graph format has a fixed operator list (`Input`, `Linear`, `ReLU`, `GELU`, `Dropout`, `BatchNorm`, `Add`,
`Concat`, `Conv2d`, `MaxPool2d`, `Flatten`), at most 32 nodes and 1M parameters. `analyze` infers every shape and
counts parameters without allocating tensors; the compiler then runs a dry forward pass and checks the two agree.

## Jobs and the worker

```mermaid
stateDiagram-v2
  [*] --> QUEUED: enqueue
  QUEUED --> CANCELLED: cancel
  QUEUED --> RUNNING: claim (lease_token + 1)
  RUNNING --> SUCCEEDED: complete(token)
  RUNNING --> FAILED: error / TIMEOUT / WORKER_LOST
  RUNNING --> CANCELLED: cancel requested
  RUNNING --> INTERRUPTED: lease expired (reconcile)
  INTERRUPTED --> QUEUED: retry (resume job)
  FAILED --> QUEUED: retry (new job)
  SUCCEEDED --> [*]
```

- `claim` bumps a **fencing token**. Every later write (`heartbeat`, `complete`, `fail`) must quote that token, so a
  worker that lost its lease cannot overwrite the result of the worker that took over (`STALE_LEASE`).
- `run_supervised` starts `python -m neuralfoundry.worker` as a child process, heartbeats a third of the way through
  each lease, and terminates the child on cancel or when the wall-clock budget runs out.
- A training run interrupted this way is marked `INTERRUPTED`; `retry` turns it into a `resume` job that continues
  from the last committed epoch checkpoint instead of starting over.
- `reconcile` marks `RUNNING` jobs whose lease expired (the worker died or the machine slept) as `INTERRUPTED`, along with their runs, so nothing is reported as finished that did not finish.

## Search

`search.py` runs seeded random search. Proposal `n` depends only on the study seed and `n`, so a study can be
rerun or resumed and propose the same trials. Graph trials report validation loss per epoch; the median pruner stops
a trial whose loss at an epoch is worse than the median of completed trials at that epoch (it needs two completed
trials before it prunes). A study whose objective cohort is anything but `validation` is refused.

## Export and monitoring

- **ONNX export** writes the model, then runs ONNX Runtime and PyTorch on the validation rows. A logit gap over 1e-4
  or any decision flip blocks the release.
- **Data-only bundles** for trees and forests are scored with NumPy and checked the same way.
- **INT8** (`quantize.py`) builds dynamic or static (calibrated on train rows) INT8 copies with ONNX Runtime and
  judges them on validation against a budget: metric drop, decision-flip rate and largest probability change.
- **Drift** compares each scoring batch to a frozen training reference with Jensen-Shannon distance per feature. A
  feature alerts only after two consecutive windows of at least 200 rows over the warning line.
- **Delayed labels** are joined to a scored batch by row id; unknown rows, duplicates and conflicting labels are
  counted and dropped, and live metrics are compared to validation.

## Web workbench

`static/index.html` is plain HTML and JavaScript with hand-written SVG charts (line, bar, reliability, confusion,
scatter, heatmap). It has no build step and loads nothing from other hosts; the Content Security Policy enforces
that. It reads `/api/v1/*` and gets a per-session token from `/api/v1/session` for its three POST actions.
