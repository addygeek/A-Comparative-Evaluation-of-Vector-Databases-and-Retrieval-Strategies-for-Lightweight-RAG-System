#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_DIR"

echo "=== vectordb-test setup ==="

# Python 3.10+ required (code uses str | None union syntax)
python3 --version

# ── Step 1: Create venv if missing ───────────────────────────────────────────
if [ ! -d ".venv" ]; then
    echo "[1/3] Creating virtual environment..."
    python3 -m venv .venv
else
    echo "[1/3] Virtual environment already exists, skipping."
fi

source .venv/bin/activate

# ── Step 2: Upgrade pip (only if venv was just created or pip is outdated) ───
SENTINEL=".venv/.pip_upgraded"
if [ ! -f "$SENTINEL" ]; then
    echo "[2/3] Upgrading pip..."
    pip install --upgrade pip --quiet
    touch "$SENTINEL"
else
    echo "[2/3] pip already up-to-date, skipping."
fi

# ── Step 3: Install dependencies only when requirements.txt has changed ───────
REQ_HASH_FILE=".venv/.req_hash"
REQ_HASH=$(md5 -q requirements.txt 2>/dev/null || md5sum requirements.txt 2>/dev/null | awk '{print $1}')

if [ -f "$REQ_HASH_FILE" ] && [ "$(cat "$REQ_HASH_FILE")" = "$REQ_HASH" ]; then
    echo "[3/3] Dependencies already installed and up-to-date, skipping."
else
    echo "[3/3] Installing / updating dependencies..."
    pip install -r requirements.txt --quiet
    echo "$REQ_HASH" > "$REQ_HASH_FILE"
    echo "      Done."
fi

echo ""
echo "Setup complete. Run ./start.sh to execute the benchmark."
