# One-command entry points. `make run` builds the container and runs everything end-to-end.
IMAGE ?= yubival:1.0
DOCKER ?= docker
PY ?= .venv/bin/python

.PHONY: run test robustness serve local-setup local-run local-test clean

run:            ## build + run end-to-end in Docker (data -> fit -> backtest -> compare -> report), ~1-2 min
	$(DOCKER) build -q -t $(IMAGE) .
	mkdir -p output
	$(DOCKER) run --rm -v "$(CURDIR)/output:/app/output:z" $(IMAGE)

test:           ## full invariant / unit / API test suite in Docker
	$(DOCKER) build -q -t $(IMAGE) .
	$(DOCKER) run --rm $(IMAGE) python -m pytest -q

robustness:     ## rerun on 8 out-of-sample markets, ~8 min
	$(DOCKER) build -q -t $(IMAGE) .
	$(DOCKER) run --rm -v "$(CURDIR)/output:/app/output:z" $(IMAGE) python -m yubival.robustness output

serve:          ## HTTP API on :8000 over the engine fitted by `make run`
	$(DOCKER) run --rm -p 8000:8000 -v "$(CURDIR)/output:/app/output:z" $(IMAGE) python -m yubival serve --engine output/engine.pkl

local-setup:    ## same pinned environment without Docker (needs uv)
	uv venv --python 3.12 .venv && uv pip sync --python .venv/bin/python requirements.lock

local-run:
	PYTHONPATH=src $(PY) -m yubival run

local-test:
	$(PY) -m pytest

clean:
	rm -rf output data .pytest_cache
