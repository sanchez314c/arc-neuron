> **IN PROGRESS. USE AT YOUR OWN RISK.**
> This project is unfinished and changes without notice.

# NEURON ARC

**N.E.U.R.O.N.** stands for Neuromorphic Ensemble of Unified Responsive Operational Nodes. It's an experimental Python framework for tackling the [Abstraction and Reasoning Corpus (ARC)](https://github.com/fchollet/ARC) challenge.

The core idea: instead of one big monolithic model, build a swarm of tiny specialized processors that each handle one piece of the puzzle. They pass information between each other in ensemble chains, like neurons in a brain.

**Status: v0.0.1 beta, actively prototyping**

---

## What It Does

ARC tasks give you a few input/output grid examples and ask you to figure out the rule. The system approaches this from 10 different angles:

1. **System 2 Reasoning** - deliberate rule learning and hypothesis generation
2. **Object-Centric Analysis** - identifies discrete objects in grids, calculates size, position, bounding box, and inter-object distances
3. **Meta-Learning** - embeds task features with an MLP, then retrieves the most applicable learned transformation for new tasks
4. **Multimodal Fusion** - combines a CNN visual encoder with BERT text embeddings to predict transformations from both visual and descriptive inputs
5. **Generative Test Framework** - generates candidate hypotheses (flips, rotations, color inversion), scores each against the expected output, picks the winner
6. **Spatial Reasoning** - detects rotational/reflective symmetry, measures centroid distances and angles between objects
7. **Abstract Rule Inference** - tries primitive rules (invert, double, half, add_one) and composites up to depth 3 against grid pairs
8. **Analogical Reasoning** - builds a case base, extracts feature vectors (color distribution, object count, symmetry score, connectivity), finds similar past cases with cosine similarity
9. **Cognitive Architecture** - perception + reasoning + working memory (deque, capacity 5) + attention, all composed into a unified solver
10. **Continuous Learning** - online learning with `partial_fit`, concept drift detection (rolling 10-step performance delta), and model persistence via joblib

The main `neuron.py` entry point chains 5 `NeuronEnsemble` instances, each containing 1,000 `Neuron` nodes that are randomly assigned one of three simulated AI models (Anthropic/tanh, GPT/sin, Llama/cos). Data runs through 10 processing steps per ensemble.

---

## Quick Start

```bash
cd neuron_v0.0.1
pip install -r requirements.txt
python neuron.py
```

Or use the run script:

```bash
chmod +x run-neuron.sh
./run-neuron.sh
```

The CLI prompts you to enter an input grid (space-separated numbers, one row per line, blank line to end), then an expected output grid. It processes the task and prints the system's output alongside the expected result.

---

## Project Layout

```
neuron-arc/
  neuron_v0.0.1/
    neuron.py                         # Main entry point and CLI
    1_system_2_reasoning.py           # Rule learning and hypothesis testing
    2_object_centric_approach.py      # Object detection with scipy.ndimage
    3_meta_learning_adaptation.py     # MLPRegressor-based task embedding
    4_multimodal_ai_integration.py    # CNN + BERT fusion model
    5_generative_test_framework.py    # Hypothesis generation and scoring
    6_spatial_reasoning_enhancement.py # Symmetry detection and spatial analysis
    7_abstract_rule_inference.py      # Primitive and composite rule search
    8_analogical_reasoning.py         # Case-based reasoning with cosine similarity
    9_cognitive_architecture_integration.py # Unified perception/reasoning/memory
    10_continuous_learning_framework.py # Online learning with drift detection
    run-neuron.sh                     # Shell launcher
    requirements.txt                  # numpy, scipy, scikit-learn (+ optional deps)
    LICENSE                           # MIT
  docs/                               # Full documentation
  archive/                            # Displaced files
```

---

## Dependencies

Core (required):
- `numpy`
- `scipy`
- `scikit-learn`

Optional (for module 4):
- `torch` + `transformers` (for `VisualEncoder` + `SymbolicReasoner` in `4_multimodal_ai_integration.py`)
- `tiktoken` (for token estimation utilities)

---

## Author

Jason Paul Michaels ([@sanchez314c](https://github.com/sanchez314c))

---

## License

MIT. See [LICENSE](neuron_v0.0.1/LICENSE).
