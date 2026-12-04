PY := .venv/bin/python
PIP := .venv/bin/pip
PYTEST := .venv/bin/pytest

# Every directory under mesh/, trust/, agents/, platform/gateway/ that defines a service
SERVICE_DIRS := $(shell for d in mesh/* trust/* agents/* platform/gateway/stub-llm; do \
	[ -f "$$d/pyproject.toml" ] && echo "$$d"; done)

.PHONY: venv install test lint demo-local demo-podman kind-up kind-deploy demo-k8s kind-down clean

venv:
	python3 -m venv .venv

install: venv
	$(PIP) install -U pip
	$(PIP) install -e 'common[otel,dev]'
	@for d in $(SERVICE_DIRS); do echo "install $$d"; $(PIP) install -e "$$d" || exit 1; done

test: install
	$(PYTEST) common mesh trust agents evals -q

lint:
	.venv/bin/ruff check common mesh trust agents platform demo evals

demo-local: install
	bash demo/run_local.sh

demo-podman:
	bash demo/run_demo.sh --mode podman

kind-up:
	bash platform/kind/up.sh

kind-deploy:
	bash platform/kind/deploy.sh

demo-k8s:
	bash demo/run_demo.sh --mode k8s

kind-down:
	bash platform/kind/down.sh

clean:
	rm -rf .venv .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	find . -name "*.egg-info" -type d -prune -exec rm -rf {} +
	rm -rf data
