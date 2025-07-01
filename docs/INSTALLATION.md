# Installation

## Requirements

- Python 3.8+
- pip

## Core dependencies

These are required for the main ensemble (`neuron.py`) and modules 1-3, 5-10:

```
numpy
scipy
scikit-learn
```

Install them:

```bash
pip install -r neuron_v0.0.1/requirements.txt
```

## Optional dependencies

Module 4 (`4_multimodal_ai_integration.py`) needs PyTorch and HuggingFace Transformers:

```bash
pip install torch transformers
```

The `SymbolicReasoner` in module 4 downloads `bert-base-uncased` on first run (about 440 MB). This requires an internet connection the first time.

Module 10 uses `joblib`, which is bundled with scikit-learn - no separate install needed.

## Recommended: virtual environment

```bash
python -m venv .venv
source .venv/bin/activate      # Linux / macOS
.venv\Scripts\activate.bat     # Windows

pip install -r neuron_v0.0.1/requirements.txt
```

## Conda

```bash
conda create -n neuron-arc python=3.10
conda activate neuron-arc
pip install -r neuron_v0.0.1/requirements.txt
```

## Verify

```bash
cd neuron_v0.0.1
python -c "import numpy, scipy, sklearn; print('OK')"
```

Expected output: `OK`

## Module 4 check

```bash
python -c "import torch; from transformers import BertTokenizer; print('torch + transformers OK')"
```

If this fails, module 4 won't work but all other modules still run fine.

## Model file (Module 10)

Module 10 saves a trained model to `arc_model.joblib` in whatever directory you run it from. If that file doesn't exist on first run, it creates a fresh `MLPClassifier`. The path is configurable:

```python
learner = ContinuousLearningFramework(model_path='/your/path/arc_model.joblib')
```
