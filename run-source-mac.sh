#!/bin/bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== Running Neuron-ARC from source (macOS) ==="

if [ ! -d "venv" ]; then
    echo "[SETUP] Creating virtual environment..."
    python3 -m venv venv
fi

source venv/bin/activate

if [ -f "requirements.txt" ]; then
    echo "[SETUP] Installing dependencies..."
    pip install -r requirements.txt -q
fi

echo "[START] Launching neuron.py..."
python neuron.py "$@"
