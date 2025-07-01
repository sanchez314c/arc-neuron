# Product Requirements Document

## Project Name

NEURON ARC — Neuromorphic Ensemble of Unified Responsive Operational Nodes

## Version

v0.0.1 beta

## Author

J. Michaels ([@sanchez314c](https://github.com/sanchez314c))

## Problem Statement

The ARC challenge (Abstraction and Reasoning Corpus) requires a system to look at a small number of input/output grid examples, infer the underlying transformation rule, and apply it to a new input. Current large models struggle with this because it requires genuine abstraction, not pattern frequency.

Most approaches to ARC use a single model or a single technique. The hypothesis here is that no single technique is sufficient, because ARC tasks span a wide range of problem types: spatial transforms, color rule induction, object manipulation, analogical transfer, and more.

## Goal

Build a multi-module Python framework where each module implements a distinct reasoning strategy. The modules can run independently or be composed into an ensemble. The framework should be extensible enough that new modules can be added without touching existing ones.

## Non-goals (v0.0.1)

- Achieving competitive ARC benchmark scores (this is a research prototype)
- Real-time performance
- A web API or GUI
- Full ARC dataset integration
- Solving multi-step compositional tasks

## Requirements

### Functional

1. The main `NEURON` class accepts a grid pair as input and returns an output grid.
2. The CLI allows interactive grid entry and displays results.
3. Each of the 10 reasoning modules must be usable as a standalone script.
4. Module 10 persists its model state to disk and resumes from it on subsequent runs.
5. Module 7 supports configurable composite rule depth.
6. Module 8 supports a growable case base.
7. Module 5 supports pluggable transformation functions and evaluation functions.

### Technical

1. Core functionality requires only numpy, scipy, and scikit-learn.
2. Module 4 (multimodal) requires PyTorch and transformers as optional deps.
3. No cross-module imports. Each file is fully self-contained.
4. All modules operate on `np.ndarray` grids.
5. Python 3.8+ compatibility.

### Design principles

- Small, specialized modules over one large system.
- Each module should be explainable: it should be clear what reasoning strategy it uses.
- Extend by adding new modules, not by modifying existing ones.
- Simulated model backends (tanh/sin/cos) as stand-ins for real API calls, designed to be swapped out later.

## Module Inventory

| # | Module | Strategy |
|---|---|---|
| 1 | System 2 Reasoning | Meta-rule hypothesis generation |
| 2 | Object-Centric | Connected component detection + relation analysis |
| 3 | Meta-Learning | Task embedding + nearest-transform lookup |
| 4 | Multimodal | CNN visual encoder + BERT symbolic encoder + MLP fusion |
| 5 | Generative Test | Hypothesis generation + scored selection |
| 6 | Spatial Reasoning | 7 geometric transforms + symmetry detection |
| 7 | Abstract Rule Inference | Primitive + composite rule search |
| 8 | Analogical Reasoning | Case base + cosine similarity retrieval |
| 9 | Cognitive Architecture | Perception + reasoning + working memory + attention |
| 10 | Continuous Learning | Online MLP with partial_fit + drift detection |

## Success criteria for v0.0.1

- All 10 modules run without errors from their `__main__` blocks.
- `neuron.py` CLI accepts grid input and produces output.
- Module 10 saves and loads model state correctly.
- Module 4 runs end-to-end when optional deps are installed.
- Codebase is documented at the class and method level.

## Future versions

See [TODO.md](TODO.md) for planned work.
