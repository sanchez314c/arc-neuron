# Tech Stack

## Core

| Library | Version | Role |
|---|---|---|
| Python | 3.8+ | Language |
| NumPy | latest | Grid representation, vectorized ops, all array math |
| SciPy | latest | `ndimage.label` for connected component detection, `spatial.distance.cosine` for analogical similarity |
| scikit-learn | latest | `MLPRegressor`, `MLPClassifier`, `StandardScaler`, `joblib` for model persistence |

## Optional (Module 4 only)

| Library | Version | Role |
|---|---|---|
| PyTorch | latest | `VisualEncoder` CNN, `MultimodalFusion` MLP |
| HuggingFace Transformers | latest | `BertTokenizer`, `BertModel` (`bert-base-uncased`) |
| tiktoken | optional | Token estimation (mentioned in requirements but not used in any module) |

## Why these choices

**NumPy** - ARC grids are 2D integer arrays. NumPy is the obvious choice: `np.rot90`, `np.fliplr`, `np.flipud`, `np.vectorize`, `np.argwhere` are used directly across 8 of the 10 modules.

**SciPy ndimage** - Connected component labeling (`ndimage.label`) is used in modules 2, 6, 8, and 9. It's the standard tool for this. Also used: `ndimage.measurements.center_of_mass` for centroid computation, `generate_binary_structure` + `binary_erosion` for connectivity scoring.

**scikit-learn** - Two modules use MLP networks:
- Module 3: `MLPRegressor` for task embedding -> transformation index mapping.
- Module 10: `MLPClassifier` with `partial_fit` for online learning. Scikit-learn's `partial_fit` handles incremental updates without retraining from scratch each time.
- `StandardScaler` normalizes feature vectors before passing to both MLPs.
- `joblib` (bundled with sklearn) handles model serialization.

**PyTorch** (optional) - Module 4's `VisualEncoder` and `MultimodalFusion` are `nn.Module` subclasses. PyTorch was chosen because HuggingFace's BERT outputs are tensors, so the full pipeline stays in tensor space until the final argmax.

**BERT base uncased** - Module 4 uses BERT as the symbolic reasoning encoder. The `[CLS]` token gives a fixed 768-dim sentence embedding with no manual feature engineering. It's the simplest option that works for short task descriptions.

## What's not used (but mentioned)

The `requirements.txt` lists `openai`, `anthropic`, and `google-generativeai` as commented-out optional deps. The three `AIModel` subclasses in `neuron.py` simulate these APIs with `tanh`/`sin`/`cos` transforms. Real API integration is marked as a future goal in the project notes.

## No database, no web framework, no async

This is a research prototype. There's no HTTP API, no persistent store beyond a single joblib file (module 10), and no async processing. The CLI in `neuron.py` is synchronous.
