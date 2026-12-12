#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-.venv/bin/python}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg

echo "=== [1/4] Running unit and smoke test suite (pytest) ==="
"$python_bin" -m pytest -q

echo "=== [2/4] Running StatePlan-RSI 5-arm x 3-seed benchmark ==="
"$python_bin" scripts/run_experiments.py --mode full --seeds 42 123 2026 --device auto --save-seed-ckpt "$@"

echo "=== [3/4] Generating 300-DPI publication figures ==="
"$python_bin" scripts/plot_results.py --results-dir experiments/results --output-dir figures

echo "=== [4/4] Running deep statistical and leakage diagnostics ==="
"$python_bin" scripts/analyze_diagnostics.py --results-dir experiments/results --output figures/diagnostics_report.json
echo "=== Reproduction complete ==="
