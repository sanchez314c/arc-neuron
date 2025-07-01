# Architecture

## Overview

NEURON ARC is built as a collection of 10 independent reasoning modules plus a main ensemble driver. Each module attacks the ARC problem from a different angle. They don't call each other directly - they're designed to run independently or to be composed by an outer orchestrator.

## Entry Point: neuron.py

`neuron.py` contains the top-level `NEURON` class plus a CLI loop.

### Class hierarchy

```
NEURON
  └── NeuronEnsemble (x5)
        └── Neuron (x1000 per ensemble)
              └── AIModel (one of: AnthropicModel, GPTModel, LlamaModel)
```

`NEURON.__init__` creates 5 ensembles, each with 1,000 neurons. Each neuron is randomly assigned one of three simulated model backends:

- `AnthropicModel` - applies `tanh` with Gaussian noise
- `GPTModel` - applies `sin` with Gaussian noise
- `LlamaModel` - applies `cos` with Gaussian noise

These are stand-ins for real API calls. They simulate diverse processing behaviors without requiring live credentials.

### Data flow in neuron.py

```
input grid (np.ndarray)
  -> NeuronEnsemble.process()
      -> encode_input(): flatten grid to {neuron_id: float} dict
      -> 10 activation steps: each Neuron.activate() sums weighted inputs, passes through its AIModel
      -> decode_output(): reconstruct array from activations
  -> repeat for all 5 ensembles in sequence
  -> final output rounded and cast to int
```

## The 10 Reasoning Modules

### Module 1: System 2 Reasoning (`1_system_2_reasoning.py`)

`System2Reasoner` maintains two separate lists: `rules` and `meta_rules`.

- Meta-rules are functions that take `(input_grid, output_grid)` and return a rule callable if the pattern matches, or `None`.
- Rules are applied sequentially to a grid.
- `solve_arc_task` iterates train pairs, runs each through meta-rules to generate hypotheses, appends confirmed hypotheses to the rule list, then applies all rules to test input.

### Module 2: Object-Centric Approach (`2_object_centric_approach.py`)

`ObjectCentricAnalyzer` uses `scipy.ndimage.label` to segment connected components.

- `Object` stores pixel list, bounding box (min/max y/x), height, width, and area.
- `get_object_relations` computes pairwise color equality, size ratio, and Euclidean distance between object centers.
- `apply_transformation` writes transformed objects back to a fresh grid.

### Module 3: Meta-Learning Adaptation (`3_meta_learning_adaptation.py`)

`MetaLearner` embeds tasks as 5-dimensional feature vectors:

```python
[mean(input), std(input), mean(output), std(output), diff_ratio]
```

- Transformations are stored as closures that apply `output - input` as a delta.
- `train_meta_model` fits an `MLPRegressor(100, 50)` on stored embeddings.
- `adapt_to_new_task` predicts which stored transformation to apply.

### Module 4: Multimodal AI Integration (`4_multimodal_ai_integration.py`)

Two-track encoding:

- **Visual track**: `VisualEncoder` is a PyTorch CNN with two `Conv2d` layers (1->16->32 channels), max pooling, and a linear projection to 128 dimensions.
- **Symbolic track**: `SymbolicReasoner` wraps `bert-base-uncased` and extracts the `[CLS]` token embedding (768 dims).
- **Fusion**: `MultimodalFusion` concatenates the 128-dim visual and 768-dim symbolic vectors, passes through three linear layers, and outputs logits over 10 transformation classes.

Requires `torch` and `transformers` (optional deps).

### Module 5: Generative Test Framework (`5_generative_test_framework.py`)

`GenerativeTestFramework` is pluggable by design:

- `add_transformation(fn)` registers a candidate transformation.
- `set_evaluation_function(fn)` sets the scorer.
- `solve` generates all hypotheses, scores each against the target, returns the highest scorer.

Built-in transformations: `flip_horizontal`, `flip_vertical`, `rotate_90`, `invert_colors`.
Default scorer: cell-wise accuracy (`sum(hypothesis == target) / target.size`).

### Module 6: Spatial Reasoning (`6_spatial_reasoning_enhancement.py`)

`SpatialReasoner` provides 7 named transforms in a dict: identity, rotate_90, rotate_180, rotate_270, flip_horizontal, flip_vertical, transpose.

- `detect_symmetry` checks all four symmetry types.
- `find_objects` uses `ndimage.label` to extract binary object masks.
- `analyze_spatial_relations` computes centroid distance and angle for each object pair.
- `solve_spatial_task` exhausts all 7 transforms, scores each, returns the best name and score.

### Module 7: Abstract Rule Inference (`7_abstract_rule_inference.py`)

`AbstractRuleInference` operates on 6 primitive scalar rules:

```
identity, invert (1-x), double (min(2x, 1)), half (x//2), add_one (min(x+1, 1)), subtract_one (max(x-1, 0))
```

- `generate_composite_rules(max_depth)` uses `itertools.product` to build all rule chains up to the given depth. At depth 3 with 6 primitives that's 6^3 = 216 composite rules.
- `infer_rule` scores all primitive and composite rules using vectorized application.

### Module 8: Analogical Reasoning (`8_analogical_reasoning.py`)

`AnalogicalReasoner` maintains a case base of `{input, output, features}` dicts.

Feature extraction runs 4 extractors across both input and output grids, plus a diff:

- `color_distribution`: std of color frequency ratios
- `object_count`: labeled component count
- `symmetry_score`: sum of horizontal + vertical symmetry flags
- `connectivity_score`: ratio of eroded pixels to total non-zero

`find_analogous_cases` computes cosine similarity between feature vectors using `scipy.spatial.distance.cosine`. Returns top-k cases.

`apply_analogy` transfers the `output - input` diff from the best case to the target input.

### Module 9: Cognitive Architecture (`9_cognitive_architecture_integration.py`)

Composed of four cooperating classes:

- `PerceptionModule`: detects colors (unique value counts), shapes (labeled components with centroids), and patterns (symmetry flags, diagonal check).
- `ReasoningModule`: three rule generators that compare input and output perceptions to produce transform callables.
- `WorkingMemory`: a `deque` with a capacity of 5, storing `{grid, perception}` dicts.
- `AttentionMechanism`: wraps perception and memory writes.
- `CognitiveArchitecture`: orchestrates all four. `solve_arc_task` infers the transform; `apply_to_new_task` pulls from working memory.

### Module 10: Continuous Learning (`10_continuous_learning_framework.py`)

`ContinuousLearningFramework` uses scikit-learn's `MLPClassifier` with `partial_fit` for online updates.

7 transformation classes are encoded as integers (0-6): no change, uniform color flip, horizontal flip, vertical flip, expansion (kron 2x2), contraction (subsample), other.

- Model persists to disk via `joblib.dump` after every `learn_from_task` call.
- `detect_concept_drift` compares rolling 10-step mean accuracy windows; returns `True` if delta > 0.1.
- `adapt_to_drift` prunes task memory to 100 entries and re-fits a fresh `MLPClassifier`.

## Module Independence

Each module can be imported and used without any of the others. There are no cross-module imports in the codebase. The only shared dependency is `numpy` (universal) and `scipy.ndimage.label` (modules 2, 6, 8, 9).

## Grid Format

All modules operate on `np.ndarray` grids. The ARC challenge uses integer-valued grids (0-9 representing colors). Most modules assume binary (0/1) grids in their current implementations. Module 2 uses connected component labeling on `grid > 0`, which works for any integer grid.
