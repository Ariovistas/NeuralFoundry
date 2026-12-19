# Evaluation rules

NeuralFoundry's main job is to stop results from looking better than they are. Each rule below is enforced in code
and covered by tests. The CLI exit code is in brackets: `2` invalid input, `4` blocked.

## Data and splits

| Rule | Where | What happens |
|---|---|---|
| A dataset version is the hash of the bytes, parser, task and target | `data/importer.py` | Re-importing the same file returns the same `dv_` id (`reused: true`) |
| Inputs are bounded | `data/importer.py` | Files over the 64 MiB or 100,000-row caps, malformed CSVs and unusable targets are rejected [2] |
| Columns that look like row identifiers are flagged | `data/importer.py` | A split that lets one reach the model gets status `blocked` [4 on use] |
| Exact-duplicate feature rows stay in one role | `data/split.py` | Grouped before splitting; if not grouped, the split needs acknowledgement |
| The split is audited independently | `data/split.py` | Overlap, coverage, stratification and duplicates crossing roles are rechecked |
| Image near-copies stay in one role | `images.py` | Identical files that land in different roles are moved into one role and reported |
| Time series use an embargo | `forecast.py` | Examples are assigned by label time with an embargo between cohorts; a leakage check confirms no training window reads past its cut |

## Experiments

| Rule | Where | What happens |
|---|---|---|
| Fitting reads only TRAIN | `compiler.py` | A transform or model fitted on validation or test is rejected with `SPLIT_LEAKAGE` before any job [2] |
| Selection reads only VALIDATION | `compiler.py` | Early stopping, temperature scaling and threshold choice must name `validation` [2] |
| Nothing reads TEST | `compiler.py` | No plan node may read the test cohort [2] |
| Preprocessing state is learned from TRAIN rows and stored | `features.py` | Export and inference apply the same JSON transform |
| Search optimizes on VALIDATION only | `search.py` | A study with any other objective cohort is refused [4] |
| Model graphs are bounded and checked | `graph.py` | Fixed operator list, at most 32 nodes and 1M parameters; the estimate must equal the runtime count |

## Training and reproducibility

| Rule | Where | What happens |
|---|---|---|
| Seeds and deterministic CPU kernels | `train.py` | Two runs of the same spec give identical predictions |
| Atomic per-epoch checkpoints | `train.py` | A stopped run resumes from the last committed epoch and matches an uninterrupted one |
| Environment hash | `train.py` | Resuming under different package versions is blocked [4] |
| Non-finite loss stops a run | `train.py` | The run fails with `NONFINITE` instead of saving garbage [3] |
| `run verify` rebuilds in a fresh process | `service.py` | Re-hashes artifacts and compares predictions to the manifest |
| No pickles | `classical.py` | Trees and forests are arrays in JSON with a digest; a tampered file is `CORRUPT` [4] |

## Evaluation

| Rule | Where | What happens |
|---|---|---|
| Metrics are checked against scikit-learn | `tests/test_metrics.py` | ROC-AUC, log loss, Brier, macro F1, ECE |
| Comparisons are paired | `metrics.py` | Bootstrap over the same validation rows, 95% interval, direction-aware |
| Incomparable runs are not compared | `ops.py` | Different dataset version, split or cohort gives `comparable: false` with reasons |
| The test cohort opens once per split | `service.py` | Needs `--acknowledge-final`; a second opening on that split is blocked [4] |
| TreeSHAP is exact and checked | `treeshap.py` | Matches brute-force Shapley values in tests; additivity gap is reported with every explanation |
| Attributions are labeled as descriptive | CLI and UI | "attributions describe the model, not causes in the data" |

## Release and monitoring

| Rule | Where | What happens |
|---|---|---|
| Export parity | `serving.py` | ONNX Runtime vs PyTorch (or NumPy for data-only trees) on validation rows; a logit gap over 1e-4 or any flip blocks the release [4] |
| INT8 has a quality budget | `quantize.py` | Metric drop at most 0.01, decision-flip rate at most 2%, largest probability change at most 0.05, all on validation |
| Drift needs evidence | `serving.py` | JSD per feature; alert only after two consecutive windows of 200+ rows over the warning line |
| Nothing retrains or promotes itself | `serving.py`, `ops.py` | Drift and label alerts are reports only |
| Delayed labels are joined carefully | `ops.py` | Unknown row ids, duplicates and conflicting labels are counted; conflicts are dropped |

## What the numbers mean

The demo's MLP scores ROC-AUC 0.806 on validation and 0.766 on test. Validation was used to choose the model, so it
is optimistic; the test cohort, opened once, measures by how much. That gap is the point of the tool.

A `qualified_candidate` release means the checks above passed. It does not mean the model is fair, robust to
real-world shift, or fit for a decision about people.
