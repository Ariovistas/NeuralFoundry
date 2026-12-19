# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-18

The beta grew into a full workbench covering all 18 capabilities of the design plan on CPU.

### Added
- **Trees and forests** stored as arrays in JSON with a digest (no pickle), with data-only bundles scored by NumPy
  and a parity check against the trained model.
- **Exact TreeSHAP** for tree and forest runs (`nf explain --shap`), tested against brute-force Shapley values,
  with the additivity gap reported.
- **Calibration and thresholds**: temperature scaling and threshold selection, both fitted on validation only and
  enforced by the compiler.
- **Durable job queue** with leases, fencing tokens, cancellation, retry-as-resume, wall-clock budgets and a
  supervisor that runs each job in a child process (`nf job ...`, `nf worker`, `nf serve --worker`).
- **Hyperparameter search**: seeded random search over logistic, tree, forest and MLP families with median pruning;
  studies whose objective is not on validation are refused (`nf search ...`).
- **INT8 compression**: dynamic and static quantization with ONNX Runtime, judged on validation against a budget
  (metric drop, flip rate, largest probability change), with measured size and latency (`nf model compress`).
- **Delayed labels**: join outcomes to a scored batch by row id, count unknown, duplicate and conflicting rows, and
  compare live metrics with validation (`nf labels record`, `nf batch list`).
- **Registry**: release listing with filters, a comparability check between runs, and an MLflow-layout file export
  (`nf model list`, `nf compat`, `nf tracking export`).
- **Labs**: k-means clustering with silhouette and seed stability; forecasting with seasonal naive, lagged ridge and
  a GRU on embargoed cohorts; a small CNN on a validated image manifest with a duplicate audit and INT8 check.
- **Operations**: `nf workspace verify`, `gc`, `backup` and `restore` (restore refuses unsafe archive members).
- **Web workbench**: nine views (overview, data, runs, compare, search, jobs, releases, labs, graph check) with
  hand-written SVG charts and three guarded actions (graph check, spec validation, queue or cancel a job).
- **API guards** for POST: Origin check, per-session `X-NF-Token`, 256 KiB body cap; CSP and other security headers.
- The demo grew from 12 to 20 steps.
- Dockerfile (CPU-only, non-root, healthcheck, seeds the demo once), `docker-compose.yml` publishing on loopback
  only, a Makefile, and a GitHub Actions workflow (lint, Python 3.11 to 3.13 and Windows, demo, web smoke test,
  Docker build).
- Docs: architecture, evaluation rules, CLI reference (generated), API, roadmap; screenshots; SECURITY and
  CONTRIBUTING guides; more examples (forest spec, search spaces, a daily series).
- Tests: from 62 to 275.

### Changed
- Version 1.0.0; the package description and CLI no longer say beta.
- API errors for invalid specs, leakage and graph compile errors are `422` (were `409`).
- `nf serve` still refuses non-loopback addresses, except inside the Docker image (`NF_IN_CONTAINER=1`).
- `ruff` configuration added and the code base made lint-clean.

### Fixed
- `nf workspace restore` reports a backup with no manifest as corrupt instead of crashing.
- A train job with no experiment id is rejected when queued instead of failing in the worker.

## [0.1.0b1] - 2026-12-17

First beta: CSV import, identifier detection, audited splits, experiment compiler with cohort rules, logistic
baseline, JSON-graph MLP with checkpoints and resume, paired bootstrap comparison, permutation importance,
one-time final test, ONNX export with parity, standalone inference, JSD drift with a two-window rule, a read-only
local page, and 62 tests.
