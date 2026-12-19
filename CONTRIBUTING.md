# Contributing

Thanks for taking a look. Small, focused pull requests are easiest to review.

## Set up

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Before you open a pull request

```bash
ruff check .
pytest -q
nf demo --fresh
```

If you change the CLI, regenerate the reference with `python scripts/gen_cli_docs.py > docs/CLI.md`.

## Ground rules

- Keep every rule in [docs/EVALUATION.md](docs/EVALUATION.md) intact. A change that lets a fit read validation or
  test rows, or opens the test cohort twice, will not be merged even if metrics improve.
- No pickle or other code-executing formats for model files.
- New features come with tests, and the demo must keep running on a laptop CPU in well under a minute.
- Use synthetic or clearly licensed public data in tests and examples, never real personal data, and never commit
  credentials.
