# Roadmap and plan coverage

NeuralFoundry follows the design plan, which defines 18 capabilities (C01 to C18), six work
packages (W1 to W6) and eight acceptance criteria (A01 to A08). This build is sized for a laptop CPU and synthetic
fixtures. The table says what is working end to end today and what is left.

| Capability | Status | Notes |
|---|---|---|
| C01 Dataset import and versioning | Working | CSV, content-addressed versions, re-import reuse |
| C02 Profiling and data quality | Working | Column profiles, missing values, identifier detection |
| C03 Split generation and leakage audit | Working | Stratified split, duplicate grouping, independent audit; time-ordered split in the forecast lab |
| C04 Feature pipeline | Working | Train-only imputation, indicators, scaling, one-hot; JSON state |
| C05 Classical supervised training | Working | Majority, logistic, decision tree, random forest (no pickle); ridge in the regression helper |
| C06 Clustering | Lab | k-means with silhouette, seed stability (ARI) and a k sweep |
| C07 Temporal forecasting | Lab | Seasonal naive, lagged ridge, GRU; embargoed cohorts; chosen on validation |
| C08 Image ingestion and augmentation | Lab | Validated manifest (path escape, magic bytes, pixel cap), duplicate audit, seeded flips |
| C09 Neural graph compiler | Working | JSON graphs, shape inference, parameter accounting, dry run; graph check in the UI |
| C10 Neural training and checkpoints | Working | Deterministic CPU training, early stopping, atomic checkpoints, resume |
| C11 Job scheduling and recovery | Working | SQLite queue, leases, fencing tokens, supervised child processes, cancel, retry as resume |
| C12 Hyperparameter optimization | Working | Seeded random search, median pruning, validation-only objective |
| C13 Evaluation and calibration | Working | Metrics, reliability, temperature scaling, validation-chosen threshold, one-time test |
| C14 Explanation | Working | Permutation importance; exact TreeSHAP for trees and forests |
| C15 Experiment registry and comparison | Working | Paired bootstrap, comparability rules, release registry, MLflow-layout export |
| C16 Model packaging and ONNX inference | Working | Bundles with model card, ONNX parity, data-only tree bundles, standalone `nf infer` |
| C17 Quantization and performance | Working | Dynamic and static INT8 with a quality budget; latency measured, not assumed |
| C18 Inference monitoring and drift | Working | JSD windows with a two-window rule, delayed labels, live vs validation metrics |

## Not built yet

- Multiclass and regression as first-class tasks in the main workflow (regression exists only as a helper).
- Group-aware and time-ordered splits for tabular data in the main workflow (time order is in the forecast lab).
- Training the image CNN and the GRU from the main experiment flow (they run as labs).
- GPU detection and training. Everything is CPU-only on purpose.
- Live updates in the web UI (it reloads on navigation) and editing in the UI; changes go through the CLI.
- Signed bundles, an SBOM and checksummed release archives (A08).
- Desktop installers for Windows and macOS (A07 asks for clean installs on both).
- A benchmark report on real public datasets (the plan's benchmark protocol).

## Acceptance criteria status

| Criterion | Status |
|---|---|
| A01 Data integrity | Covered by import, split and leakage tests on the bundled fixtures |
| A02 Model coverage | Supervised fixtures beat their baselines; forecast and cluster checks pass; graph estimate equals runtime |
| A03 Recovery | Resume, cancel, timeout, stale-lease and search-budget tests pass |
| A04 Evaluation | Metric fixtures agree with scikit-learn; incomparable runs blocked; test cohort consumed once |
| A05 Portability | MLP and CNN ONNX parity pass; CNN INT8 static cuts size to about 31% with no accuracy loss on the fixture |
| A06 Monitoring | JSD, small-batch, delayed-label tests pass; no auto-promotion |
| A07 Usability and security | CSRF, Host, input bounds, hostile archives and untrusted deserialization tested; installers not built |
| A08 Distribution | Not done: no lock file, SBOM or signed release yet |
