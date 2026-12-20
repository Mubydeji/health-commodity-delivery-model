# make all   builds the environment, runs the tests and the experiment.
SHELL := /bin/bash
VENV := .venv
PY := $(VENV)/bin/python

.PHONY: all venv lint test experiment clean

all: test experiment

venv: $(VENV)/.installed

$(VENV)/.installed: requirements.lock
	python3 -m venv $(VENV)
	$(VENV)/bin/pip install --quiet -r requirements.lock
	touch $@

lint: venv
	$(VENV)/bin/ruff check .

test: lint
	$(PY) -m pytest -q

experiment: venv
	PYTHONPATH=src $(PY) scripts/run_experiment.py > /dev/null

clean:
	rm -rf $(VENV) .pytest_cache .ruff_cache
