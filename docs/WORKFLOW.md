# Workflow

## How the main ensemble processes a task

This traces what happens when you submit a grid pair to `neuron.py`.

### 1. CLI input

`run_neuron_cli()` reads lines from stdin until a blank line, for both the input and output grids.

### 2. Grid parsing

```python
input_array = parse_grid('\n'.join(input_lines))
output_array = parse_grid('\n'.join(output_lines))
```

`parse_grid` splits on newlines, then spaces, casting each cell to `int`. The result is a `np.ndarray` of shape `(rows, cols)`.

### 3. Task dict assembly

```python
arc_task = {'input': input_array, 'output': output_array}
```

Only `input` is used by `NEURON.solve_arc_task`. The `output` is kept for display comparison.

### 4. Ensemble chain

`NEURON.solve_arc_task` passes `task['input']` through 5 `NeuronEnsemble` instances in order:

```
input_array
  -> ensemble[0].process()  -> intermediate_0
  -> ensemble[1].process()  -> intermediate_1
  -> ensemble[2].process()  -> intermediate_2
  -> ensemble[3].process()  -> intermediate_3
  -> ensemble[4].process()  -> final_output
```

### 5. Inside a single ensemble

`NeuronEnsemble.process(input_data)`:

1. `encode_input` - flatten the 2D array to `{neuron_index: float}` for the first `len(neurons)` values.
2. Loop 10 times:
   - For each neuron, call `neuron.activate(current_activations)`.
   - Each `activate` computes a weighted sum of its connected neurons' current activations, passes through `ai_model.process`, updates state.
   - Replace `current_activations` with the new activation dict.
3. `decode_output` - reconstruct an array from the final activation dict.

### 6. Output display

```python
print(grid_to_string(solution.round().astype(int)))
print(grid_to_string(output_array))
```

The float activations from the final ensemble are rounded and cast to int before display.

---

## How individual modules approach a task

Each module has its own workflow. Here's the pattern for the most composable ones:

### System 2 Reasoning (Module 1)

```
train_pairs: [(input, output), ...]
  -> for each pair: generate_hypothesis() tries each meta_rule
  -> if hypothesis found: learn_rule(hypothesis)
  -> apply_rules(test_input): run all learned rules in sequence
```

### Generative Test (Module 5)

```
input_grid, output_grid
  -> generate_hypotheses(): apply all registered transforms to input
  -> test_hypotheses(): score each hypothesis vs output_grid
  -> return highest scorer
```

### Continuous Learning (Module 10)

```
learn phase:
  input + output -> encode_transformation() -> int class
  input -> extract_features() -> 6-dim vector
  partial_fit(features, class) -> update model
  save_model()

solve phase:
  new_input -> extract_features() -> predict_transformation() -> apply_transformation()

drift check (every N tasks):
  compare rolling performance windows
  if drift: prune memory, re-fit fresh model
```

---

## Data format between modules

No standard pipeline connects the 10 modules today. Each takes raw `np.ndarray` grids as input. To compose them, you'd need to write an outer loop that calls each module and aggregates results.

Example composition sketch:

```python
import numpy as np
from importlib import import_module

# Run both spatial and abstract rule inference, pick winner
spatial = SpatialReasoner()
rules = AbstractRuleInference()
rules.generate_composite_rules(max_depth=2)

sp_name, sp_score = spatial.solve_spatial_task(input_grid, output_grid)
rule_name, rule_score = rules.infer_rule(input_grid, output_grid)

if sp_score >= rule_score:
    result = spatial.transformations[sp_name](input_grid)
else:
    result = rules.apply_rule(rule_name, input_grid)
```
