# Build and Compile

NEURON ARC is pure Python. There's nothing to compile. No C extensions, no Cython, no ahead-of-time compilation step.

## Setting up the environment

```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# Install core deps
pip install -r neuron_v0.0.1/requirements.txt
```

## Core deps install

```
numpy
scipy
scikit-learn
```

These pull in: `joblib` (bundled with sklearn), `scipy.ndimage`, `scipy.spatial.distance`.

## Optional deps for Module 4

```bash
pip install torch transformers
```

This downloads PyTorch (~700 MB for CPU) and the HuggingFace Transformers library.

On first run of `4_multimodal_ai_integration.py`, BERT downloads `bert-base-uncased` (~440 MB) to the HuggingFace cache (`~/.cache/huggingface/`).

## Freeze a reproducible environment

```bash
pip freeze > requirements-lock.txt
```

## Check what's installed

```bash
pip list | grep -E "numpy|scipy|scikit|torch|transformers"
```

## Running without install (dev mode)

Since there's no package structure, you can run scripts directly from the `neuron_v0.0.1/` directory:

```bash
cd neuron_v0.0.1
python neuron.py
```

Or from the project root using the shell script:

```bash
./neuron_v0.0.1/run-neuron.sh
```

## run-neuron.sh

The shell launcher is minimal:

```bash
#!/bin/bash
python neuron.py "$@"
```

It passes all arguments through to `neuron.py`. Currently `neuron.py` doesn't use `sys.argv`, but the passthrough is there for future flag support.

## No build artifacts

There are no build outputs to clean. If module 10 creates `arc_model.joblib` during a run, that's a model checkpoint - not a build artifact. Keep or delete it as needed.

## Python version compatibility

Tested against Python 3.8+. Type annotations use `List`, `Dict`, `Tuple` from `typing`, which is compatible from 3.5 onward. No walrus operator, no structural pattern matching - no 3.10+ syntax.
