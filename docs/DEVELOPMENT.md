# Development

## Project structure

```
neuron_v0.0.1/
  neuron.py                              # Main entry + CLI
  1_system_2_reasoning.py
  2_object_centric_approach.py
  3_meta_learning_adaptation.py
  4_multimodal_ai_integration.py
  5_generative_test_framework.py
  6_spatial_reasoning_enhancement.py
  7_abstract_rule_inference.py
  8_analogical_reasoning.py
  9_cognitive_architecture_integration.py
  10_continuous_learning_framework.py
  requirements.txt
  run-neuron.sh
  LICENSE
```

## Adding a new reasoning module

1. Create a new file in `neuron_v0.0.1/`. Follow the naming pattern (`11_your_module.py`).
2. The module should accept `np.ndarray` grids and return `np.ndarray` grids.
3. Add a `__main__` block with a minimal working example.
4. Add core deps to `requirements.txt` if needed. Optional deps go in a comment.
5. Document the new class and methods in `docs/API.md`.

## Adding a new AIModel backend

In `neuron.py`, subclass `AIModel` and override `process`:

```python
class MyModel(AIModel):
    def process(self, input_data: np.ndarray) -> np.ndarray:
        # call real API or apply custom transform
        return result
```

Pass it into `NeuronEnsemble`:

```python
ai_models = [AnthropicModel(), GPTModel(), LlamaModel(), MyModel()]
ensemble = NeuronEnsemble(size=1000, ai_models=ai_models)
```

Neurons are randomly assigned one model at init time. Increasing the model list changes the probability distribution.

## Adding transformations to Module 5

```python
from 5_generative_test_framework import GenerativeTestFramework

def my_transform(grid: np.ndarray) -> np.ndarray:
    return ...

framework = GenerativeTestFramework()
framework.add_transformation(my_transform)
```

Transformations must be pure functions: `(np.ndarray) -> np.ndarray`, no side effects.

## Adding rules to Module 7

```python
from 7_abstract_rule_inference import AbstractRuleInference

inference = AbstractRuleInference()

# Add a new primitive
inference.primitive_rules['shift_right'] = lambda x: np.roll(x, 1, axis=1)

# Regenerate composites to include the new primitive
inference.generate_composite_rules(max_depth=2)
```

## Adding cases to Module 8

```python
from 8_analogical_reasoning import AnalogicalReasoner

reasoner = AnalogicalReasoner()
reasoner.add_case(input_grid, output_grid)
# Add more cases...
solution = reasoner.solve_by_analogy(new_input)
```

## Wiring modules into an ensemble

The 10 modules are independent. To build a voting ensemble:

```python
import numpy as np

solutions = []

# Module 5
solutions.append(framework.solve(input_grid, output_grid))

# Module 6
best_transform, _ = spatial_reasoner.solve_spatial_task(input_grid, output_grid)
solutions.append(spatial_reasoner.transformations[best_transform](input_grid))

# Module 7
best_rule, _ = rule_inference.infer_rule(input_grid, output_grid)
solutions.append(rule_inference.apply_rule(best_rule, input_grid))

# Majority vote cell by cell
solutions_array = np.array(solutions)
final = np.apply_along_axis(
    lambda x: np.bincount(x.astype(int)).argmax(),
    axis=0,
    arr=solutions_array
)
```

## Running a single module in isolation

Every module has executable example code at the bottom. Run any file directly:

```bash
python neuron_v0.0.1/6_spatial_reasoning_enhancement.py
```

## Code conventions

- Functions accept and return `np.ndarray` for grids.
- Types are annotated throughout using `typing` module.
- No cross-module imports. Each file is self-contained.
- Module 4 is the only one with optional imports (`torch`, `transformers`). If you add optional deps to other modules, guard them with `try/except ImportError`.

## Changing ensemble parameters

In `neuron.py`:

```python
neuron_system = NEURON(ensemble_size=500, num_ensembles=3)
```

Reducing `ensemble_size` speeds up processing significantly. The default (1000 neurons, 5 ensembles, 10 steps each) processes each task in about 0.5-2 seconds on a standard CPU, depending on grid size.
