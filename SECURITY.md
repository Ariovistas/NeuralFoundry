# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 1.0.x | Yes |
| < 1.0 | No |

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use GitHub's private vulnerability reporting on this
repository (Security tab, "Report a vulnerability") with steps to reproduce, the version, and what you expected.
You should get a first reply within a week.

## Threat model in short

NeuralFoundry is a single-user tool that runs on your own machine. The main risks it is built against:

| Risk | Defence |
|---|---|
| A web page you visit drives the local server (CSRF, DNS rebinding) | Loopback bind only; Host allowlist; GET-only except three POST actions; Origin check and a per-session `X-NF-Token` on POST; no CORS headers |
| Loading a model file runs code | No pickle anywhere: neural weights load with PyTorch's `weights_only`, trees and forests are plain arrays in JSON with a digest, ONNX is data |
| A tampered workspace gives wrong results | Every object is named by its SHA-256 and re-hashed on read and by `nf workspace verify`; tampered tree files are refused as `CORRUPT` |
| A hostile backup archive writes outside the target | `restore` refuses absolute paths, `..`, links and device files, and checks every file against the manifest |
| A hostile image manifest reads other files or huge images | Paths may not leave the manifest folder; magic bytes and a pixel cap are checked before decoding |
| Oversized inputs exhaust memory | Caps on CSV size and rows, graph size and parameters, POST bodies, search trials and job run time |
| The page loads remote script | `Content-Security-Policy: default-src 'self'`; the page has no third-party assets |

## Out of scope

- Multi-user or networked deployments. Do not expose `nf serve` beyond loopback; the Docker setup publishes the
  port on `127.0.0.1` only.
- Models trained on sensitive data: the workspace is not encrypted. Use disk encryption if you need it.

## Secrets

The project needs no credentials, API keys or paid services, and none are stored in this repository. The demo and
tests use synthetic data only.
