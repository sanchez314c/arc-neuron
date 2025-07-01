# TODO

## Bugs to fix

- [ ] **Module 9: global variable** - `ReasoningModule.infer_rule` and `AttentionMechanism.focus` reference `perception_module` as a module-level global. Move it to a constructor parameter or method argument so the module is importable without side effects.
- [ ] **Module 2: hardcoded 10x10 grid** - `apply_transformation` uses `np.zeros((10, 10))`. Replace with dynamic sizing based on input grid shape.
- [ ] **Module 4: fixed VisualEncoder input size** - The FC layer `Linear(32 * 6 * 6, 128)` assumes 10x10 input. Use adaptive pooling or pass grid size as a constructor argument.

## Core framework

- [ ] Define a common `Solver` base class or `typing.Protocol` with a standard `solve(input_grid, output_grid, test_input) -> np.ndarray` signature so all modules can be composed uniformly.
- [ ] Build a module runner that calls all available solvers and returns results as a dict keyed by module name.
- [ ] Implement majority vote aggregation across modules.
- [ ] Add a module registry so new modules auto-register on import.

## ARC dataset integration

- [ ] Write an ARC JSON loader that reads the official ARC task format and converts to numpy arrays.
- [ ] Add a batch evaluation script that runs all modules against a set of ARC tasks and reports per-module accuracy.
- [ ] Report which task categories each module handles best.

## Main ensemble (neuron.py)

- [ ] Replace simulated `AnthropicModel`/`GPTModel`/`LlamaModel` with real API clients using the optional dep pattern already in `requirements.txt` comments.
- [ ] Add `sys.argv` support to `neuron.py` so tasks can be passed as JSON files rather than typed interactively.
- [ ] Make `ensemble_size` and `num_ensembles` configurable via CLI flags.
- [ ] Add a `--module` flag to run a specific reasoning module instead of the main ensemble.

## Module improvements

- [ ] **Module 3**: `adapt_to_new_task` can error if `predicted_transform_index` is out of range. Add bounds check.
- [ ] **Module 5**: Add more built-in transformations: rotate_180, rotate_270, transpose, scale_up, scale_down.
- [ ] **Module 7**: Add pruning to skip logically inverse rule chains (e.g., `invert_invert` which is identity). Reduces search space.
- [ ] **Module 8**: Make the case base serializable (save/load as JSON or numpy) so it persists across runs.
- [ ] **Module 10**: Make drift threshold and window size configurable via constructor arguments instead of hardcoded.
- [ ] **Module 10**: Evaluate whether pruning to 100 entries in `adapt_to_drift` is the right strategy vs. weighted forgetting.

## Testing

- [ ] Add unit tests for each module's core class.
- [ ] Add tests for `parse_grid` and `grid_to_string` round-trip correctness.
- [ ] Add tests for module 7 rule compositing at depth 2 and 3.
- [ ] Add tests for module 8 cosine similarity ranking with known case bases.
- [ ] Add tests for module 10 `encode_transformation` covering all 7 classes.

## Documentation

- [ ] Add usage examples to each module's docstring.
- [ ] Document the module 4 `apply_transformation` method - only two transformations (0 and 1) are implemented, the rest fall through to identity.

## Future research directions

- [ ] Explore DSL-based program synthesis as module 11.
- [ ] Explore LLM-guided hypothesis generation as module 12.
- [ ] Experiment with weighting module votes by confidence score.
- [ ] Test the continuous learning module on sequential ARC task batches to validate drift detection.
