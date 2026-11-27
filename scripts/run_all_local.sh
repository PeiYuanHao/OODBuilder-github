#!/usr/bin/env bash
set -euo pipefail

# Reproduce all local experiments (Phase 1) using the `ood_ei` Conda environment.
PYTHON="${CONDA_PYTHON:-/opt/miniconda3/envs/ood_ei/bin/python}"
export PYTHONPATH="$(cd "$(dirname "$0")/.." && pwd)/src"

echo "=== 1. Running unit & integration tests ==="
"$PYTHON" -m pytest -v

echo "=== 2. Building all 4 zero-overlap visual benchmarks ==="
"$PYTHON" -m ood_harness.cli build-data

echo "=== 3. Training 5-seed paired Shortcut & Normal models (30 runs) ==="
"$PYTHON" -m ood_harness.cli train-models --arch small_cnn

echo "=== 4. Running tool-suite, Audit Gate, and Naive-Perturb baselines ==="
"$PYTHON" -m ood_harness.cli run-local-benchmarks --arch small_cnn

echo "=== Done! To run live DeepSeek Harness eval, set DEEPSEEK_API_KEY in .env and run: ==="
echo "  PYTHONPATH=src $PYTHON -m ood_harness.cli run-deepseek-eval --arch small_cnn"
