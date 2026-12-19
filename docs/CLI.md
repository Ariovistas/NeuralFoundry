# CLI reference

Generated from the parser with `python scripts/gen_cli_docs.py > docs/CLI.md`.

Global options go before the command: `nf --workspace PATH --json <command> ...`.

Exit codes: `0` ok, `2` invalid input, spec or unknown id, `3` a job failed, `4` blocked (holdout already used, integrity failure, export parity, budget, refused cohort).

## `nf`

```
usage: nf [-h] [--workspace WORKSPACE] [--json] [--version]
          {init,doctor,demo,fixture,dataset,split,experiment,graph,run,compare,explain,compat,final-test,model,tracking,search,job,worker,labels,batch,lab,workspace,infer,drift,serve} ...

NeuralFoundry: local, leakage-aware ML workbench

positional arguments:
  {init,doctor,demo,fixture,dataset,split,experiment,graph,run,compare,explain,compat,final-test,model,tracking,search,job,worker,labels,batch,lab,workspace,infer,drift,serve}
    init                create a workspace
    doctor              check the environment
    demo                run the end-to-end walkthrough on synthetic data
    fixture             write the synthetic churn CSV (or an unlabeled scoring batch)
    compare             paired bootstrap of two runs on validation rows
    explain             permutation importance, or exact TreeSHAP for tree/forest runs
    compat              explain whether two runs can be compared
    final-test          open the sealed test cohort once for a chosen run
    worker              supervise queued jobs in child processes until the queue is empty
    infer               score a CSV with a bundle (no workspace needed)
    serve               local workbench page (loopback only)

options:
  -h, --help            show this help message and exit
  --workspace WORKSPACE
                        workspace folder (default .neuralfoundry or $NEURALFOUNDRY_HOME)
  --json                machine-readable output
  --version             show program's version number and exit
```

## Commands

### `init`

```
usage: nf init [-h]

options:
  -h, --help  show this help message and exit
```

### `doctor`

```
usage: nf doctor [-h]

options:
  -h, --help  show this help message and exit
```

### `demo`

```
usage: nf demo [-h] [--fresh]

options:
  -h, --help  show this help message and exit
  --fresh     delete the workspace first
```

### `fixture`

```
usage: nf fixture [-h] --out OUT [--rows ROWS] [--seed SEED] [--batch] [--drift DRIFT]

options:
  -h, --help     show this help message and exit
  --out OUT
  --rows ROWS
  --seed SEED
  --batch        unlabeled batch for scoring
  --drift DRIFT  0..1 population shift for --batch
```

### `dataset`

```
usage: nf dataset [-h] {import,show,list} ...

positional arguments:
  {import,show,list}

options:
  -h, --help          show this help message and exit
```

### `dataset import`

```
usage: nf dataset import [-h] --target TARGET [--name NAME] file

positional arguments:
  file

options:
  -h, --help       show this help message and exit
  --target TARGET
  --name NAME
```

### `dataset show`

```
usage: nf dataset show [-h] id

positional arguments:
  id

options:
  -h, --help  show this help message and exit
```

### `dataset list`

```
usage: nf dataset list [-h]

options:
  -h, --help  show this help message and exit
```

### `split`

```
usage: nf split [-h] {create,show} ...

positional arguments:
  {create,show}

options:
  -h, --help     show this help message and exit
```

### `split create`

```
usage: nf split create [-h] --dataset DATASET [--exclude [EXCLUDE ...]] [--seed SEED]
                       [--no-group-duplicates] [--ack-warnings]

options:
  -h, --help            show this help message and exit
  --dataset DATASET
  --exclude [EXCLUDE ...]
                        identifier or forbidden columns
  --seed SEED
  --no-group-duplicates
  --ack-warnings        accept audit warnings
```

### `split show`

```
usage: nf split show [-h] id

positional arguments:
  id

options:
  -h, --help  show this help message and exit
```

### `experiment`

```
usage: nf experiment [-h] {validate,create} ...

positional arguments:
  {validate,create}

options:
  -h, --help         show this help message and exit
```

### `experiment validate`

```
usage: nf experiment validate [-h] spec

positional arguments:
  spec        ExperimentSpec JSON file

options:
  -h, --help  show this help message and exit
```

### `experiment create`

```
usage: nf experiment create [-h] spec

positional arguments:
  spec        ExperimentSpec JSON file

options:
  -h, --help  show this help message and exit
```

### `graph`

```
usage: nf graph [-h] {check} ...

positional arguments:
  {check}
    check     shape and parameter table for a model graph

options:
  -h, --help  show this help message and exit
```

### `graph check`

```
usage: nf graph check [-h] --input-shape INPUT_SHAPE graph

positional arguments:
  graph

options:
  -h, --help            show this help message and exit
  --input-shape INPUT_SHAPE
                        without the batch dim: 15 (tabular) or 3,32,32 (image)
```

### `run`

```
usage: nf run [-h] {submit,resume,status,verify,list} ...

positional arguments:
  {submit,resume,status,verify,list}

options:
  -h, --help            show this help message and exit
```

### `run submit`

```
usage: nf run submit [-h] --experiment EXPERIMENT [--stop-after-epoch STOP_AFTER_EPOCH] [--verbose]

options:
  -h, --help            show this help message and exit
  --experiment EXPERIMENT
  --stop-after-epoch STOP_AFTER_EPOCH
                        simulate a worker crash after this epoch
  --verbose             print epoch losses
```

### `run resume`

```
usage: nf run resume [-h] run

positional arguments:
  run

options:
  -h, --help  show this help message and exit
```

### `run status`

```
usage: nf run status [-h] run

positional arguments:
  run

options:
  -h, --help  show this help message and exit
```

### `run verify`

```
usage: nf run verify [-h] run

positional arguments:
  run

options:
  -h, --help  show this help message and exit
```

### `run list`

```
usage: nf run list [-h]

options:
  -h, --help  show this help message and exit
```

### `compare`

```
usage: nf compare [-h] a b

positional arguments:
  a
  b

options:
  -h, --help  show this help message and exit
```

### `explain`

```
usage: nf explain [-h] [--shap] [--rows ROWS] run

positional arguments:
  run

options:
  -h, --help   show this help message and exit
  --shap       exact TreeSHAP (tree and forest runs)
  --rows ROWS  validation rows to explain (max 500)
```

### `compat`

```
usage: nf compat [-h] a b

positional arguments:
  a
  b

options:
  -h, --help  show this help message and exit
```

### `final-test`

```
usage: nf final-test [-h] [--acknowledge-final] run

positional arguments:
  run

options:
  -h, --help           show this help message and exit
  --acknowledge-final
```

### `model`

```
usage: nf model [-h] {export,compress,list} ...

positional arguments:
  {export,compress,list}
    export              write an ONNX bundle with manifest and model card
    compress            INT8 quantisation judged against a quality budget
    list                registry view of exported releases

options:
  -h, --help            show this help message and exit
```

### `model export`

```
usage: nf model export [-h] [--out OUT] run

positional arguments:
  run

options:
  -h, --help  show this help message and exit
  --out OUT   also copy the bundle to this (empty) folder
```

### `model compress`

```
usage: nf model compress [-h] [--method {dynamic,static}] [--max-metric-drop MAX_METRIC_DROP]
                         [--max-flip-rate MAX_FLIP_RATE]
                         release

positional arguments:
  release

options:
  -h, --help            show this help message and exit
  --method {dynamic,static}
  --max-metric-drop MAX_METRIC_DROP
  --max-flip-rate MAX_FLIP_RATE
```

### `model list`

```
usage: nf model list [-h] [--status STATUS] [--kind KIND] [--min-auc MIN_AUC]

options:
  -h, --help         show this help message and exit
  --status STATUS
  --kind KIND
  --min-auc MIN_AUC
```

### `tracking`

```
usage: nf tracking [-h] {export} ...

positional arguments:
  {export}
    export    write runs in the MLflow file layout (no server contacted)

options:
  -h, --help  show this help message and exit
```

### `tracking export`

```
usage: nf tracking export [-h] out

positional arguments:
  out

options:
  -h, --help  show this help message and exit
```

### `search`

```
usage: nf search [-h] {create,run,show} ...

positional arguments:
  {create,run,show}
    create           bounded seeded random search on the validation cohort

options:
  -h, --help         show this help message and exit
```

### `search create`

```
usage: nf search create [-h] --base BASE --family {forest,logistic,mlp,tree} --space SPACE
                        [--objective {balanced_accuracy,brier,log_loss,macro_f1,roc_auc}] [--cohort COHORT]
                        [--trials TRIALS] [--max-seconds MAX_SECONDS] [--seed SEED] [--pruner {median,none}]

options:
  -h, --help            show this help message and exit
  --base BASE           base ExperimentSpec JSON (dataset, split, exclusions)
  --family {forest,logistic,mlp,tree}
  --space SPACE         search space JSON
  --objective {balanced_accuracy,brier,log_loss,macro_f1,roc_auc}
  --cohort COHORT
  --trials TRIALS
  --max-seconds MAX_SECONDS
  --seed SEED
  --pruner {median,none}
```

### `search run`

```
usage: nf search run [-h] study

positional arguments:
  study

options:
  -h, --help  show this help message and exit
```

### `search show`

```
usage: nf search show [-h] study

positional arguments:
  study

options:
  -h, --help  show this help message and exit
```

### `job`

```
usage: nf job [-h] {enqueue,list,cancel,retry} ...

positional arguments:
  {enqueue,list,cancel,retry}

options:
  -h, --help            show this help message and exit
```

### `job enqueue`

```
usage: nf job enqueue [-h] [--experiment EXPERIMENT] [--run RUN] [--study STUDY] [--seconds SECONDS]
                      [--max-seconds MAX_SECONDS]
                      {resume,search,sleep,train,verify}

positional arguments:
  {resume,search,sleep,train,verify}

options:
  -h, --help            show this help message and exit
  --experiment EXPERIMENT
  --run RUN
  --study STUDY
  --seconds SECONDS     for the sleep job
  --max-seconds MAX_SECONDS
```

### `job list`

```
usage: nf job list [-h]

options:
  -h, --help  show this help message and exit
```

### `job cancel`

```
usage: nf job cancel [-h] job

positional arguments:
  job

options:
  -h, --help  show this help message and exit
```

### `job retry`

```
usage: nf job retry [-h] job

positional arguments:
  job

options:
  -h, --help  show this help message and exit
```

### `worker`

```
usage: nf worker [-h] [--max-jobs MAX_JOBS]

options:
  -h, --help           show this help message and exit
  --max-jobs MAX_JOBS
```

### `labels`

```
usage: nf labels [-h] {record} ...

positional arguments:
  {record}
    record    join delayed outcomes (row_id,label) to a scored batch

options:
  -h, --help  show this help message and exit
```

### `labels record`

```
usage: nf labels record [-h] --batch BATCH --input INPUT

options:
  -h, --help     show this help message and exit
  --batch BATCH
  --input INPUT
```

### `batch`

```
usage: nf batch [-h] {list} ...

positional arguments:
  {list}

options:
  -h, --help  show this help message and exit
```

### `batch list`

```
usage: nf batch list [-h] [--release RELEASE]

options:
  -h, --help         show this help message and exit
  --release RELEASE
```

### `lab`

```
usage: nf lab [-h] {cluster,forecast,images,list} ...

positional arguments:
  {cluster,forecast,images,list}
    cluster             k-means with seed stability (fixture or a dataset's numeric columns)
    forecast            seasonal naive vs lagged ridge vs GRU on one series
    images              CNN on a validated image manifest (default: generated shapes)

options:
  -h, --help            show this help message and exit
```

### `lab cluster`

```
usage: nf lab cluster [-h] [--dataset DATASET] [--k K] [--seed SEED]

options:
  -h, --help         show this help message and exit
  --dataset DATASET
  --k K
  --seed SEED
```

### `lab forecast`

```
usage: nf lab forecast [-h] [--input INPUT] [--lags LAGS] [--horizon HORIZON] [--season SEASON]
                       [--epochs EPOCHS]

options:
  -h, --help         show this help message and exit
  --input INPUT      CSV timestamp,value (default: synthetic daily series)
  --lags LAGS
  --horizon HORIZON
  --season SEASON
  --epochs EPOCHS
```

### `lab images`

```
usage: nf lab images [-h] [--manifest MANIFEST] [--epochs EPOCHS]

options:
  -h, --help           show this help message and exit
  --manifest MANIFEST
  --epochs EPOCHS
```

### `lab list`

```
usage: nf lab list [-h]

options:
  -h, --help  show this help message and exit
```

### `workspace`

```
usage: nf workspace [-h] {verify,gc,backup,restore} ...

positional arguments:
  {verify,gc,backup,restore}
    verify              re-hash every object and check SQLite integrity
    gc                  find objects nothing refers to (dry run unless --apply)

options:
  -h, --help            show this help message and exit
```

### `workspace verify`

```
usage: nf workspace verify [-h]

options:
  -h, --help  show this help message and exit
```

### `workspace gc`

```
usage: nf workspace gc [-h] [--apply]

options:
  -h, --help  show this help message and exit
  --apply
```

### `workspace backup`

```
usage: nf workspace backup [-h] out

positional arguments:
  out

options:
  -h, --help  show this help message and exit
```

### `workspace restore`

```
usage: nf workspace restore [-h] --to TO archive

positional arguments:
  archive

options:
  -h, --help  show this help message and exit
  --to TO
```

### `infer`

```
usage: nf infer [-h] --bundle BUNDLE --input INPUT --out OUT

options:
  -h, --help       show this help message and exit
  --bundle BUNDLE
  --input INPUT
  --out OUT
```

### `drift`

```
usage: nf drift [-h] {report} ...

positional arguments:
  {report}

options:
  -h, --help  show this help message and exit
```

### `drift report`

```
usage: nf drift report [-h] --release RELEASE --input INPUT

options:
  -h, --help         show this help message and exit
  --release RELEASE
  --input INPUT
```

### `serve`

```
usage: nf serve [-h] [--worker] [--host HOST] [--port PORT]

options:
  -h, --help   show this help message and exit
  --worker     also run queued jobs in the background
  --host HOST
  --port PORT
```

