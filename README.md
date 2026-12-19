# NeuralFoundry

![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white) ![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white) ![PyTorch CPU](https://img.shields.io/badge/PyTorch-CPU%20only-EE4C2C?logo=pytorch&logoColor=white) ![ONNX](https://img.shields.io/badge/ONNX-Runtime-005CED?logo=onnx&logoColor=white) ![Tests](https://img.shields.io/badge/tests-275%20passing-brightgreen) ![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)

**A local, leakage-aware machine-learning workbench.** It runs on a laptop CPU, keeps every dataset, split, model
and prediction as a content-addressed artifact, and refuses the mistakes that make ML results look better than they
are: training on an ID column, fitting preprocessing on validation or test rows, tuning against the test set,
peeking at the test set twice, or shipping a model whose exported copy disagrees with the trained one.

One command (`nf demo --fresh`) walks 20 steps in about 20 seconds: import, audited split, a compiler that rejects a
leaky plan, logistic baseline, PyTorch MLP from a JSON graph, crash and resume, paired bootstrap comparison,
one-time final test, ONNX export with a parity check, drift monitoring, a random forest with exact TreeSHAP and
calibration, hyperparameter search with pruning, a supervised job queue, INT8 compression with a quality budget,
delayed labels, a model registry, clustering, forecasting and image labs, and workspace backup and verification.
Then `nf serve` opens a web workbench over all of it.

Everything uses **synthetic data** generated on your machine. No network calls, no accounts, no telemetry, no GPU.

![Runs view: metrics, confusion matrix, learning curve, reliability diagram and the compiled graph](docs/screenshots/runs.png)

## Contents

- [Architecture](#architecture)
- [Quick start](#quick-start)
- [What the demo shows](#what-the-demo-shows)
- [The web workbench](#the-web-workbench)
- [How it keeps results honest](#how-it-keeps-results-honest)
- [CLI tour](#cli-tour)
- [Docker](#docker)
- [Tests and CI](#tests-and-ci)
- [Project layout](#project-layout)
- [Scope and limits](#scope-and-limits)

## Architecture

```mermaid
flowchart LR
  CSV[CSV import<br/>profile + ID detection] --> SPLIT[Frozen split<br/>+ independent audit]
  SPLIT --> COMP[Experiment compiler<br/>cohort rules]
  COMP -->|plan| Q[Job queue<br/>leases + fencing]
  Q --> W[Supervised worker<br/>child process]
  W --> TR[Training<br/>logistic / MLP / CNN / tree / forest]
  TR --> EVAL[Validation metrics<br/>calibration, threshold]
  EVAL --> CMP[Paired bootstrap<br/>compare]
  EVAL --> SEARCH[Random search<br/>median pruning]
  EVAL --> FT[Final test<br/>opens once]
  FT --> EXP[Export<br/>ONNX or data-only + parity]
  EXP --> INT8[INT8 compression<br/>quality budget]
  EXP --> REG[Registry +<br/>MLflow-layout export]
  EXP --> INF[Standalone inference]
  INF --> DRIFT[Drift windows<br/>JSD, two-window rule]
  INF --> LAB[Delayed labels<br/>live metrics]
  subgraph Store[Workspace]
    OBJ[(Content-addressed<br/>object store)]
    DB[(SQLite catalog<br/>WAL + events)]
  end
  TR -.-> Store
  EXP -.-> Store
  DRIFT -.-> Store
  Store --> API[FastAPI<br/>loopback, Host + CSRF guards]
  API --> UI[Web workbench<br/>9 views, SVG charts]
```

More detail, including the data model and the job state machine, is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate

pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only PyTorch, much smaller
pip install -e ".[dev]"

nf doctor                              # checks numpy, scikit-learn, torch, onnx, onnxruntime, fastapi, pillow
nf demo --fresh                        # builds ./.neuralfoundry and walks all 20 steps
nf serve --worker                      # web workbench at http://127.0.0.1:8770
```

Or run `scripts/demo.sh`, or with `make`: `make install demo serve`. Or with Docker: `docker compose up --build` (see [Docker](#docker)).

`--workspace PATH` (or `NEURALFOUNDRY_HOME`) puts the workspace somewhere else. `--json` on any command prints
machine-readable output.

## What the demo shows

Output from `nf demo --fresh` on a laptop CPU, trimmed in a few places:

```
1. Import       dv_97877ffa61dc  3030 rows, 9 columns, labels {'0': 2370, '1': 660}
                re-import of the same bytes -> dv_97877ffa61dc (same version, reused=True)
                identifier suspects: ['customer_id']

2. Split audit  without excluding the id column:
                [FAIL] IDENTIFIER_FEATURE: 'customer_id' looks like a row identifier ...
                -> status blocked (runs cannot use it)
                excluding the id but not grouping duplicates: 19 duplicate groups cross roles -> needs_acknowledgement
                excluding the id and grouping duplicates: sp_cffdb9879030 -> ready

3. Compiler     a spec that fits the transform on TEST rows:
                rejected before any job: SPLIT_LEAKAGE: node 'fit_transform' (fit) would read the TEST cohort

4. Baseline     logistic regression
                validation: ROC-AUC 0.722  log loss 0.471  Brier 0.148  macro F1 0.628  ECE 0.046

5. MLP          graph compiled to PyTorch, 3,137 parameters (estimate = runtime, dry run passed)
                best epoch 43 of 58 (early_stopping)
                validation: ROC-AUC 0.806  log loss 0.414  Brier 0.130  macro F1 0.666  ECE 0.036

6. Recovery     worker stopped after epoch 6 -> INTERRUPTED; resumed -> SUCCEEDED
                predictions identical to the uninterrupted run: True

7. Compare      paired bootstrap on 606 validation rows, 95% interval
                 roc_auc   A-B +0.0839  [+0.0449, +0.1258]  (higher is better)  A better

9. Final test   without acknowledgement -> BLOCKED
                opened once for the chosen MLP: ROC-AUC 0.766  log loss 0.463  Brier 0.142
                testing the baseline too -> BLOCKED: holdout already consumed

11. Export      ONNX Runtime parity on 606 rows: max |logit diff| 9.5e-07, decision flips 0

12. Drift       window 3 (shifted again): monthly_charges 0.142 warning, region 0.114 warning
                alerts ['monthly_charges', 'region']   (two consecutive windows; nothing retrains itself)

13. Trees       random forest (data-only weights, no pickle), temperature + validation-chosen threshold
                ROC-AUC 0.808  macro F1 0.734; exact TreeSHAP additivity gap 2.2e-16

14. Search      6 MLP trials, median pruning on validation loss
                objective on the test cohort -> BLOCKED
                {'COMPLETE': 2, 'PRUNED': 4}; best trial log loss 0.4173

15. Jobs        job train -> SUCCEEDED; job sleep -> FAILED (TIMEOUT, killed by the supervisor)

16. Compress    dynamic INT8 accepted size x0.569, ROC-AUC 0.8057 -> 0.8053, flips 1
                static  INT8 rejected size x0.593: one probability moved 0.087, over the 0.05 limit

17. Labels      319 matched of 325 received; unknown rows 3, duplicates 1, conflicts 1 (dropped)
                live ROC-AUC 0.793 vs validation 0.806 -> no performance alert

18. Registry    2 releases; MLP vs forest comparable on the same rows: True; 7 runs exported (MLflow layout)

19. Labs        k-means silhouette 0.844, seed stability min ARI 1.00
                forecast (h=7, embargo 7): lagged_ridge chosen on validation, test MAE 1.75 vs naive 2.31
                image CNN: 242 PNGs, 1 duplicate across roles repaired; INT8 static x0.311, accuracy kept

20. Operations  verify: 55 objects re-hashed, SQLite ok; backup 68 files; gc dry run: 0 orphans

Done in 20.9s.
```

The test ROC-AUC (0.766) is lower than validation (0.806). That is the honest result: the MLP was chosen on
validation, so validation is optimistic, and the test cohort was opened exactly once to measure by how much.

The fixture is built so the right answers are known: churn depends on tenure, contract, support calls, charges and
usage (with a nonlinear interaction the MLP finds and logistic regression cannot), `region` and `noise_score` carry
no signal, `customer_id` is a pure row identifier, and 30 rows are planted duplicates. Both permutation importance
and TreeSHAP rank the planted features first and the noise features last.

## The web workbench

`nf serve` (add `--worker` to run queued jobs in the background) serves a single page with nine views. All charts
are hand-written SVG, so the page has no build step and makes no external requests.

| Overview and registry | Data and split audit |
|---|---|
| ![Overview](docs/screenshots/overview.png) | ![Data](docs/screenshots/data.png) |
| **Paired comparison** | **Hyperparameter search** |
| ![Compare](docs/screenshots/compare.png) | ![Search](docs/screenshots/search.png) |
| **Releases: drift, INT8, delayed labels** | **Labs: clustering, forecasting, images** |
| ![Releases](docs/screenshots/releases.png) | ![Labs](docs/screenshots/labs.png) |
| **Job queue** | **Graph check** |
| ![Jobs](docs/screenshots/jobs.png) | ![Graph](docs/screenshots/graph.png) |

The page reads everything and can do three safe actions: check a model graph, validate an experiment spec, and
queue or cancel a job. Every other change goes through the `nf` CLI. The API refuses unknown Host headers (DNS
rebinding), cross-origin POSTs, POSTs without the per-session `X-NF-Token`, any other method, and bodies over 256 KiB.
See [docs/API.md](docs/API.md) and [SECURITY.md](SECURITY.md).

## How it keeps results honest

| Rule | How it is enforced |
|---|---|
| Data versions never change | A version is the hash of the source bytes plus parser, task and target; re-imports reuse it. |
| IDs never reach a model | Columns unique per row that look like IDs are flagged; a split that lets one through is `blocked`. |
| Duplicates stay in one role | Exact-duplicate feature rows are grouped; an independent audit checks overlap, coverage and stratification. |
| Fit on TRAIN, select on VALIDATION | The compiler builds a task graph and checks each node's cohort before any job is queued. |
| Preprocessing is train-only | Imputation, scaling and one-hot levels are learned from training rows and stored as JSON. |
| Calibration and thresholds use VALIDATION | Temperature scaling and the threshold are fitted on validation and recorded with the run. |
| Search never sees TEST | A study whose objective cohort is not `validation` is refused (exit 4). |
| The test set opens once | Opening needs `--acknowledge-final`, is recorded, and blocks every later attempt on that split. |
| Runs are reproducible | Seeds, deterministic CPU kernels, an environment hash and atomic per-epoch checkpoints; `run verify` rebuilds in a fresh process. |
| Exports match the model | ONNX Runtime (or NumPy for data-only trees) is checked against the trained model; any flip blocks the release. |
| Compression has a budget | INT8 candidates are rejected if the metric drop or decision-flip rate is over budget. |
| Drift alerts need evidence | Jensen-Shannon distance per feature; an alert needs two consecutive windows of 200+ rows over the line. |
| No pickles | Trees and forests are stored as arrays in JSON with a digest; loading never executes code. |

The full list, with the exit codes each rule produces, is in [docs/EVALUATION.md](docs/EVALUATION.md).

## CLI tour

```bash
nf fixture --out churn.csv                                    # synthetic labelled data
nf dataset import churn.csv --target churned --name churn     # -> dv_...
nf split create --dataset dv_... --exclude customer_id        # -> sp_..., audited

nf experiment validate examples/leaky_spec.json               # rejected: fits on TEST rows (exit 2)
nf experiment create examples/forest_spec.json                # after putting your dv_ and sp_ ids in
nf run submit --experiment ex_...
nf explain run_... --shap                                     # exact TreeSHAP for tree and forest runs
nf compare run_A run_B                                        # paired bootstrap on validation rows

nf search create --base base.json --family mlp --space examples/search_space_mlp.json --trials 12
nf search run st_...

nf job enqueue train --experiment ex_...                      # durable queue
nf worker                                                     # supervised child processes, leases, timeouts

nf final-test run_... --acknowledge-final                     # once per split
nf model export run_... --out bundle
nf model compress rel_... --method dynamic                    # INT8 with a quality budget
nf infer --bundle bundle --input batch.csv --out preds.csv    # no workspace needed
nf drift report --release rel_... --input batch.csv
nf labels record --batch ib_... --input labels.csv            # delayed outcomes

nf lab forecast --input examples/daily_series.csv
nf workspace verify && nf workspace backup backup.tar.gz
```

Every command and option is listed in [docs/CLI.md](docs/CLI.md). Exit codes: `0` ok, `2` invalid input or spec,
`3` a job failed, `4` blocked (holdout, integrity, export parity, budget).

## Docker

The image is CPU-only (PyTorch from the CPU wheel index), runs as a non-root user, keeps the workspace in a volume
and seeds the demo workspace on first start.

```bash
docker compose up --build              # then open http://127.0.0.1:8770
```

Compose publishes the port on `127.0.0.1` only. Inside the container the server binds `0.0.0.0` because
`NF_IN_CONTAINER=1` is set; outside a container `nf serve` refuses any non-loopback address. Set `NF_SEED_DEMO=0` to
start with an empty workspace.

## Tests and CI

```bash
ruff check .
pytest -q                              # 275 tests, under a minute on a laptop CPU
```

The tests cover import limits and identifier detection, split audits, the train-only transform, graph shapes and
parameter counts, the compiler's cohort rules, metrics against scikit-learn, trees and forests against
scikit-learn, TreeSHAP against brute-force Shapley values, calibration and thresholds, the job queue's leases and
fencing, supervised timeouts, search and pruning, INT8 budgets, delayed-label joins, registry filters, tracking
export, backup and restore against hostile archives, the labs, every API guard, CLI exit codes, and that the files
in `examples/` stay valid.

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs lint, the tests on Python 3.11 to 3.13 and Windows, the
demo and a workspace check, a served-page smoke test (including a 403 for a foreign Host header), and a Docker build.

## Project layout

```
src/neuralfoundry/
  cli.py              nf command and the 20-step demo
  service.py          workflow: import, split, experiments, runs, final test, export, drift, labs
  store.py            content-addressed objects + SQLite catalog (WAL)
  data/               synthetic fixtures, CSV importer and profiler, split and audit
  compiler.py         experiment plan and cohort checks
  features.py         train-only transform
  graph.py            JSON graph -> PyTorch, shape and parameter accounting
  train.py            logistic baseline, MLP/CNN training loop, checkpoints
  classical.py        decision tree and random forest stored as arrays (no pickle)
  treeshap.py         exact TreeSHAP
  calibration.py      temperature scaling, threshold selection
  metrics.py          metrics, calibration bins, bootstrap, permutation importance, JSD
  serving.py          ONNX export, parity, bundles, inference, drift windows
  quantize.py         INT8 dynamic and static quantization with a quality budget
  jobs.py, worker.py  durable job queue, leases, fencing tokens, supervised child processes
  search.py           seeded random search with median pruning
  cluster.py, forecast.py, images.py   labs
  ops.py              delayed labels, registry, tracking export, verify, gc, backup, restore
  api.py, static/     FastAPI app and the single-page workbench
tests/                275 pytest tests
examples/             graphs, experiment specs, search spaces, a daily series
docs/                 architecture, evaluation rules, CLI, API, roadmap, screenshots
```

## Scope and limits

This is a portfolio build of the NeuralFoundry design plan, sized to run on a laptop CPU. It covers tabular
binary classification end to end and the plan's clustering, forecasting and image paths as labs on synthetic data.
It does not include GPU training, a distributed scheduler, signed bundles or desktop installers. What is built and
what is left, by plan milestone, is in [docs/ROADMAP.md](docs/ROADMAP.md).

The demo data is synthetic and says nothing about real customers. Attributions (permutation importance, TreeSHAP)
describe the model, not causes in the data. A `qualified_candidate` release means this tool's checks passed, not
that the model is fit for a real decision about people; that needs a review of real data, fairness checks across
groups and human sign-off.

## License

Apache-2.0. See [LICENSE](LICENSE).

---

Part of [my software portfolio](https://ariovistas.github.io): projects across AI, security, cloud, DevOps, backend and web.
