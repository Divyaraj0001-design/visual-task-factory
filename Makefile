PY ?= .venv/bin/python
.PHONY: setup generate verify eval analyse demo test all clean

setup:
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	@test -f .env || cp .env.example .env
	@echo "Now edit .env and add your API keys."

generate:
	$(PY) -m generator.build_dataset

verify:
	$(PY) -m verify.run_all

eval:
	$(PY) -m eval.run_eval

analyse:
	$(PY) -m analysis.report_tables
	$(PY) -m analysis.plots

demo:
	$(PY) -m demo.app

test:
	$(PY) -m pytest -q tests

all: generate verify eval analyse

clean:
	rm -rf data/images data/dataset.jsonl results .cache
