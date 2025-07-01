# Troubleshooting

## Import errors

### `ModuleNotFoundError: No module named 'torch'`

Module 4 requires PyTorch. Install it:

```bash
pip install torch transformers
```

All other modules run without torch.

### `ModuleNotFoundError: No module named 'sklearn'`

```bash
pip install scikit-learn
```

### `ModuleNotFoundError: No module named 'scipy'`

```bash
pip install scipy
```

---

## Module 10 errors

### `ValueError: Need at least two distinct class labels`

`MLPClassifier.partial_fit` can't train on a single class. This happens if all your training tasks happen to produce the same transformation class. Run more varied examples before calling `predict_transformation`, or pre-seed the model with synthetic examples covering multiple classes.

### `NotFittedError: This MLPClassifier instance is not fitted yet`

The scaler (`StandardScaler`) hasn't been fitted. This happens if `predict_transformation` is called before any `learn_from_task` calls. Run at least one `learn_from_task` first.

---

## Module 4 errors

### BERT download fails

Check your internet connection. The `bert-base-uncased` model downloads to `~/.cache/huggingface/` on first run. Make sure you have ~440 MB free.

### `RuntimeError: Expected 3D (unbatched) or 4D (batched) input to conv2d`

`VisualEncoder` expects input shape `(batch, 1, H, W)`. Wrap your grid:

```python
import torch
grid_tensor = torch.tensor(grid).unsqueeze(0).unsqueeze(0).float()
```

### `RuntimeError: mat1 and mat2 shapes cannot be multiplied`

The `VisualEncoder` FC layer is hardcoded for 10x10 input: `Linear(32 * 6 * 6, 128)`. If your grid is not 10x10, you'll get a shape mismatch after pooling. Either resize your grid to 10x10 or modify the FC layer dimensions to match your actual grid size after two MaxPool2d(2,2) operations.

---

## CLI issues

### Stuck waiting for input after entering the grid

The CLI expects a blank line to terminate each grid. Press Enter twice after the last row.

### `ValueError: invalid literal for int() with base 10`

`parse_grid` casts every cell to `int`. Make sure your grid contains only space-separated integers - no letters or special characters.

### Output grid is all zeros or random noise

This is expected behavior for `neuron.py` with simulated AI models. The main ensemble runs weighted neural activations with tanh/sin/cos. It's not doing symbolic reasoning. Use the individual modules (5, 6, 7) for actual problem-solving approaches.

---

## Performance

### Module 7 is slow with `max_depth=3`

At depth 3 with 6 primitive rules, `generate_composite_rules` creates 216 composite rules. For large grids or many tasks, reduce to `max_depth=2` (36 composites):

```python
inference.generate_composite_rules(max_depth=2)
```

### Main ensemble is slow

The default is 5 ensembles x 1,000 neurons x 10 steps. Reduce for faster runs:

```python
neuron_system = NEURON(ensemble_size=100, num_ensembles=2)
```

---

## Module 2: grid size clipping

`ObjectCentricAnalyzer.apply_transformation` writes to a hardcoded `np.zeros((10, 10))` grid. Objects with coordinates outside `[0, 10)` are silently clipped. If your grids are larger than 10x10, modify the source:

```python
def apply_transformation(self, transformation: callable) -> np.ndarray:
    # Replace (10, 10) with your actual grid dimensions
    new_grid = np.zeros((your_h, your_w), dtype=int)
```

---

## Module 9: global variable issue

`ReasoningModule.infer_rule` references `perception_module` as a module-level global defined at the bottom of `9_cognitive_architecture_integration.py`. If you import `ReasoningModule` into another file, you need to define `perception_module = PerceptionModule()` in that scope or the method will fail with `NameError: name 'perception_module' is not defined`.

Workaround:

```python
import importlib
mod9 = importlib.import_module('9_cognitive_architecture_integration')
# perception_module is now set as a global in mod9's namespace
arch = mod9.CognitiveArchitecture()
```

---

## Module 3: index out of range

`adapt_to_new_task` predicts a transformation index and uses it to index into `self.transformations`. If the meta model predicts an out-of-range index (possible with `MLPRegressor` rounding), you'll get an `IndexError`. Guard the call:

```python
predicted = meta_learner.adapt_to_new_task(input_grid, output_grid)
# Check that transformations list is non-empty before calling
```
