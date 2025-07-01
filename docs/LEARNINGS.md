# Learnings

Notes from v0.0.1 development - what was tried, what worked, what didn't, and what to do differently next time.

## Architecture decisions

### 10 independent modules with no shared imports

This was the right call. Each module can be developed, tested, and extended in isolation. Module 4 can pull in 700 MB of PyTorch while everything else stays lightweight. Adding module 11 won't risk breaking any of the existing 10.

The cost: with no shared interface, composing modules requires custom glue code. There's no standard way to run "all modules and pick the best answer" without writing it yourself. Next version needs a common `Solver` protocol.

### Simulated AI models (tanh/sin/cos as stand-ins)

Gets the ensemble architecture in place without API keys, latency, or cost during development. The slot is clearly defined - swapping in a real API client is a one-file change per model.

The downside is that the simulation produces meaningless output. The three functions generate decorrelated values but none of them are doing anything related to grid reasoning. Don't confuse "the architecture works" with "it solves tasks."

### scipy.ndimage.label for object detection

Correct choice. Used in 4 of 10 modules. Handles variable grid sizes, arbitrary color counts, configurable connectivity (4 vs 8 neighbors). No reason to write a custom BFS/DFS when this exists.

## Module-specific findings

### Module 2: hardcoded 10x10 output

`apply_transformation` writes to `np.zeros((10, 10))`. This was a convenience shortcut. ARC grids go up to ~30x30. Anything larger than 10 silently clips. Fix by passing grid dimensions as an argument or inferring from the input.

### Module 4: VisualEncoder input size coupling

The FC layer `Linear(32 * 6 * 6, 128)` assumes 10x10 input after two MaxPool2d(2,2) operations. ARC grid sizes vary per task. This means the encoder is only usable on 10x10 grids without modification. Replacing the FC layer with adaptive average pooling (`nn.AdaptiveAvgPool2d`) would fix this cleanly.

### Module 7: composite rule explosion

At depth 3, `itertools.product` produces 6^3 = 216 rules. Scoring all of them via `np.vectorize` is fast enough for small grids but grows linearly with grid size. Many of the composite rules are redundant (e.g., `invert_invert` = identity, `double_half` near-identity). Pre-pruning trivially reversible chains would cut the search space significantly.

### Module 9: global variable leak

`ReasoningModule.infer_rule` and `AttentionMechanism.focus` reference `perception_module` as a global. It's set at the module level:

```python
perception_module = PerceptionModule()
```

This is a design error. It works when running the script directly but breaks on import into another module. The `PerceptionModule` instance should be passed to `ReasoningModule` and `AttentionMechanism` via their constructors.

### Module 10: drift detection parameters are arbitrary

The 0.1 threshold and 10-step window were chosen without empirical justification. A 10% accuracy drop over 10 tasks might be noise on simple benchmarks. The window size and threshold should be constructor parameters, not hardcoded.

The `adapt_to_drift` response (prune to 100 entries + re-fit fresh model) is aggressive. It discards potentially useful older examples. A more nuanced approach would weight recent examples more heavily rather than deleting old ones.

## What the main ensemble actually does

The `NEURON` class chains 5 ensembles of 1,000 randomly wired neurons. Each neuron applies tanh, sin, or cos to a weighted sum of its neighbors' previous activations. After 10 steps, the activations are decoded to a float array and rounded to int.

This produces output that has no semantic relationship to the input task. It's an architecture demonstration - the code shows that a neuromorphic ensemble can be built and run, not that it solves ARC.

## Core insight: ARC needs discrete search, not continuous activation

The modules that have real problem-solving potential are the ones doing discrete search: module 5 (exhaustive hypothesis testing), module 7 (rule search), module 1 (hypothesis generation). Continuous activation networks are not the right tool for tasks that require exact symbolic transformations.

The most promising research direction for ARC is program synthesis over a domain-specific language of grid operations, possibly guided by an LLM. The generative test framework (module 5) and rule inference (module 7) are early steps in that direction.

## What to prioritize

1. Fix the module 9 global variable bug - it's a real correctness issue.
2. Fix the module 2 hardcoded grid size.
3. Add a common interface so modules can be composed.
4. Load actual ARC tasks from the dataset JSON files.
5. Evaluate each module on real tasks to see which strategies work on which task types.
