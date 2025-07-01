# API Reference

All modules live in `neuron_v0.0.1/`. This covers every public class and method.

---

## neuron.py

### `AIModel`
Base class. Subclass and override `process(input_data)`.

### `AnthropicModel(AIModel)`
`process(input_data: np.ndarray) -> np.ndarray`
Applies `np.tanh(input_data + noise)` where noise is `N(0, 0.1)`.

### `GPTModel(AIModel)`
`process(input_data: np.ndarray) -> np.ndarray`
Applies `np.sin(input_data + noise)`.

### `LlamaModel(AIModel)`
`process(input_data: np.ndarray) -> np.ndarray`
Applies `np.cos(input_data + noise)`.

### `Neuron(id, ai_model)`
- `activate(inputs: Dict[int, float]) -> float` - Sums weighted inputs, passes through `ai_model.process`, updates and returns `self.state`.
- `connect(other_neuron, weight: float)` - Registers a weighted connection.

### `NeuronEnsemble(size, ai_models)`
- `connect_neurons()` - Wires each neuron to up to 10 random peers with weights from `N(0, 0.1)`.
- `process(input_data: Any) -> np.ndarray` - Runs 10 activation steps. Returns decoded output array.
- `encode_input(input_data) -> Dict[int, float]` - Flattens input to a dict keyed by neuron index.
- `decode_output(activations) -> np.ndarray` - Reconstructs array from activation dict.

### `NEURON(ensemble_size=1000, num_ensembles=5)`
- `solve_arc_task(task: Dict) -> Any` - Passes `task['input']` through all ensembles in sequence.

### `parse_grid(grid_str: str) -> np.ndarray`
Parses a newline/space-separated string into a 2D integer array.

### `grid_to_string(grid: np.ndarray) -> str`
Converts a 2D array to a space-separated, newline-delimited string.

### `run_neuron_cli()`
Starts the interactive CLI loop.

---

## 1_system_2_reasoning.py

### `System2Reasoner`
- `learn_rule(rule: Callable)` - Appends a grid-to-grid transform to the rule list.
- `learn_meta_rule(meta_rule: Callable)` - Appends a meta-rule (takes input+output grids, returns a rule or `None`).
- `apply_rules(grid: np.ndarray) -> np.ndarray` - Applies all rules sequentially.
- `generate_hypothesis(input_grid, output_grid) -> Callable | None` - Tries each meta-rule, returns first match.
- `solve_arc_task(train_pairs: List[Tuple], test_input: np.ndarray) -> np.ndarray` - Learns rules from train pairs, applies to test input.

---

## 2_object_centric_approach.py

### `Object(id, pixels, color)`
Properties: `id`, `pixels`, `color`, `min_y`, `max_y`, `min_x`, `max_x`, `height`, `width`, `area`.

### `ObjectCentricAnalyzer`
- `identify_objects(grid: np.ndarray) -> List[Object]` - Labels connected components via `ndimage.label`, builds `Object` instances.
- `get_object_relations() -> List[dict]` - Returns pairwise dicts with keys `objects`, `color_same`, `size_ratio`, `distance`.
- `calculate_distance(obj1, obj2) -> float` - Static. Euclidean distance between bounding box centers.
- `apply_transformation(transformation: callable) -> np.ndarray` - Writes transformed objects to a 10x10 grid.

---

## 3_meta_learning_adaptation.py

### `MetaLearner`
- `extract_task_features(input_grid, output_grid) -> np.ndarray` - Returns 5-element feature vector: `[mean_in, std_in, mean_out, std_out, diff_ratio]`.
- `learn_transformation(input_grid, output_grid) -> Callable` - Returns a closure that adds `output - input` delta, clipped to value range.
- `add_task(input_grid, output_grid)` - Extracts features and stores transformation.
- `train_meta_model()` - Fits `MLPRegressor(100, 50)` on stored task embeddings.
- `adapt_to_new_task(input_grid, output_grid) -> Callable` - Predicts transformation index, returns stored callable.

---

## 4_multimodal_ai_integration.py

### `VisualEncoder(nn.Module)`
CNN with layers: `Conv2d(1->16)`, `Conv2d(16->32)`, `MaxPool2d`, `Linear(32*6*6 -> 128)`.
`forward(x: Tensor) -> Tensor` - Returns 128-dim visual embedding. Input shape: `(batch, 1, H, W)`.

### `SymbolicReasoner`
Uses `bert-base-uncased`.
`encode(text: str) -> Tensor` - Returns `[CLS]` token embedding, shape `(1, 768)`.

### `MultimodalFusion(nn.Module)`
`forward(visual: Tensor, symbolic: Tensor) -> Tensor` - Concatenates inputs, applies three linear layers, returns logits over 10 classes.

### `MultimodalARC`
- `process(grid, description) -> int` - Returns predicted transformation index.
- `apply_transformation(grid, transformation: int) -> np.ndarray` - Applies the indexed transform (0: flip vertical, 1: flip horizontal, else: identity).
- `solve(input_grid, task_description) -> np.ndarray` - Predict + apply in one call.

---

## 5_generative_test_framework.py

### `GenerativeTestFramework`
- `add_transformation(transformation: Callable)` - Registers a grid -> grid function.
- `set_evaluation_function(fn: Callable)` - Sets the scorer `(hypothesis, target) -> float`.
- `generate_hypotheses(input_grid) -> List[np.ndarray]` - Applies all transformations.
- `test_hypotheses(hypotheses, output_grid) -> List[Tuple[np.ndarray, float]]` - Scores and sorts hypotheses descending.
- `solve(input_grid, output_grid) -> np.ndarray` - Returns highest-scoring hypothesis.

**Built-in transforms**: `flip_horizontal`, `flip_vertical`, `rotate_90`, `invert_colors`
**Built-in scorer**: `grid_similarity(hypothesis, target) -> float` (cell-wise accuracy)

---

## 6_spatial_reasoning_enhancement.py

### `SpatialReasoner`
- `identity(grid)`, `rotate_90(grid)`, `rotate_180(grid)`, `rotate_270(grid)`, `flip_horizontal(grid)`, `flip_vertical(grid)`, `transpose(grid)` - All return transformed arrays.
- `detect_symmetry(grid) -> List[str]` - Returns subset of `['horizontal', 'vertical', 'diagonal', '180_rotation']`.
- `find_objects(grid) -> List[np.ndarray]` - Returns list of binary object masks.
- `analyze_spatial_relations(grid) -> List[dict]` - Returns pairwise dicts with `objects`, `distance`, `angle` (radians).
- `solve_spatial_task(input_grid, output_grid) -> Tuple[str, float]` - Returns `(best_transform_name, score)`.

---

## 7_abstract_rule_inference.py

### `AbstractRuleInference`
Primitive rules (operate element-wise): `identity`, `invert`, `double`, `half`, `add_one`, `subtract_one`.

- `generate_composite_rules(max_depth: int = 2)` - Populates `self.composite_rules` with all rule chains up to `max_depth`.
- `create_composite_rule(rule_sequence: Tuple[str]) -> Callable` - Returns a function that applies rules in sequence.
- `infer_rule(input_grid, output_grid) -> Tuple[str, float]` - Scores all rules, returns `(best_rule_name, score)`.
- `apply_rule(rule: str, grid: np.ndarray) -> np.ndarray` - Applies named rule. Raises `ValueError` if unknown.

---

## 8_analogical_reasoning.py

### `AnalogicalReasoner`
Feature extractors: `color_distribution`, `object_count`, `symmetry_score`, `connectivity_score`.

- `add_case(input_grid, output_grid)` - Extracts features and stores case.
- `extract_features(input_grid, output_grid) -> Dict[str, float]` - Returns dict with `input_*`, `output_*`, `diff_*` keys for each extractor.
- `find_analogous_cases(input_grid, output_grid, k=3) -> List[Dict]` - Returns top-k most similar cases by cosine similarity.
- `compute_similarity(features1, features2) -> float` - Returns `1 - cosine(v1, v2)`.
- `apply_analogy(source_input, source_output, target_input) -> np.ndarray` - Transfers delta: `clip(target + (source_out - source_in), 0, max(target))`.
- `solve_by_analogy(input_grid) -> np.ndarray` - Finds best case, applies analogy.

---

## 9_cognitive_architecture_integration.py

### `PerceptionModule`
- `detect_colors(grid) -> Dict[int, int]` - Returns `{color_value: count}`.
- `detect_shapes(grid) -> List[Dict]` - Returns list of `{size, centroid}` dicts.
- `detect_patterns(grid) -> List[str]` - Returns subset of `['horizontal_symmetry', 'vertical_symmetry', 'diagonal_pattern']`.
- `perceive(grid) -> Dict` - Runs all three detectors, returns combined dict.

### `ReasoningModule`
- `color_change_rule(input_perception, output_perception) -> Callable | None`
- `shape_transform_rule(input_perception, output_perception) -> Callable | None` - Returns kron scaling transform if uniform size ratio.
- `pattern_application_rule(input_perception, output_perception) -> Callable | None` - Returns hstack/vstack if new symmetry pattern detected.
- `infer_rule(input_grid, output_grid) -> Callable` - Tries all three rules, returns first verified transform or identity.

### `WorkingMemory(capacity=5)`
- `add(item: Dict)` - Appends to deque (auto-evicts oldest when full).
- `get_recent(n=None) -> List[Dict]` - Returns last n items.

### `AttentionMechanism(working_memory)`
- `focus(grid) -> Tuple[np.ndarray, Dict]` - Perceives grid, writes to working memory, returns `(grid, perception)`.

### `CognitiveArchitecture`
- `solve_arc_task(input_grid, output_grid) -> Callable` - Infers transform between train pair.
- `apply_to_new_task(new_input) -> np.ndarray` - Applies inferred transform from working memory.

---

## 10_continuous_learning_framework.py

### `ContinuousLearningFramework(model_path='arc_model.joblib')`
Transformation classes: 0=no change, 1=color flip, 2=h-flip, 3=v-flip, 4=expansion (kron 2x2), 5=contraction (subsample 2x), 6=other.

- `load_or_create_model()` - Loads joblib file or creates fresh `MLPClassifier(100, 50)`.
- `save_model()` - Persists model with `joblib.dump`.
- `extract_features(grid) -> np.ndarray` - Returns 6-element feature: mean, std, zero ratio, one ratio, row-diff rate, col-diff rate.
- `encode_transformation(input_grid, output_grid) -> int` - Returns class integer for the observed transform.
- `learn_from_task(input_grid, output_grid)` - Extracts features, updates `task_memory`, calls `partial_fit`, saves model.
- `predict_transformation(input_grid) -> int` - Returns predicted class.
- `apply_transformation(grid, transformation: int) -> np.ndarray` - Applies the indexed transform.
- `solve_task(input_grid) -> np.ndarray` - Predict + apply.
- `evaluate_performance(input_grid, true_output_grid) -> float` - Solves, computes cell accuracy, appends to history.
- `get_average_performance(window=10) -> float` - Rolling mean of last N performance entries.
- `detect_concept_drift(threshold=0.1) -> bool` - Compares last two 10-step windows. Requires 20+ history entries.
- `adapt_to_drift()` - Prunes memory to 100 entries, re-fits fresh classifier.
