#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_DIR"

if [ ! -d ".venv" ]; then
    echo "ERROR: .venv not found. Run ./setup.sh first."
    exit 1
fi

source .venv/bin/activate

mkdir -p results

echo "=== Starting benchmark ==="
python3 run_benchmark.py

echo ""
echo "Results saved to: $REPO_DIR/results/"
ls -lh results/
