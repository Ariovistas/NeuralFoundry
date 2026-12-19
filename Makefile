.PHONY: install lint test demo serve docker docker-run clean screenshots

PY ?= python
WS ?= .neuralfoundry

install:  ## CPU torch first, then the package with dev tools
	$(PY) -m pip install torch --index-url https://download.pytorch.org/whl/cpu
	$(PY) -m pip install -e ".[dev]"

lint:
	ruff check .

test:
	pytest -q

demo:
	nf --workspace $(WS) demo --fresh

serve:
	nf --workspace $(WS) serve --worker

docker:
	docker build -t neuralfoundry:1.0.0 .

docker-run:
	docker compose up --build

clean:
	rm -rf $(WS) .pytest_cache .ruff_cache build dist *.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
