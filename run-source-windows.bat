@echo off
echo === Running Neuron-ARC from source (Windows) ===

if not exist "venv" (
    echo [SETUP] Creating virtual environment...
    python -m venv venv
)

call venv\Scripts\activate

if exist "requirements.txt" (
    echo [SETUP] Installing dependencies...
    pip install -r requirements.txt -q
)

echo [START] Launching neuron.py...
python neuron.py %*
