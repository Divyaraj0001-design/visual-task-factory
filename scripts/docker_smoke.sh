#!/usr/bin/env bash
# Offline end-to-end check: unit tests, dataset generation, Gate 2 + Gate 3 (no API keys).
# Gate 1 (blind test) and model evaluation need API keys; see README.
set -euo pipefail
python -m pytest -q tests
python -m generator.build_dataset
python -m verify.run_all --skip-gate1
echo "---- funnel ----"
cat results/funnel.json | python -c "import json,sys; f=json.load(sys.stdin); print({k:f[k] for k in ('raw','gate2','gate3','verified')})"
