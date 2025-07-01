# CLAUDE.md — NEURON ARC

This file tells Claude Code how this project is structured and how to work in it.

## Project Summary

NEURON ARC (N.E.U.R.O.N. = Neuromorphic Ensemble of Unified Responsive Operational Nodes) is an experimental Python framework for the [ARC challenge](https://github.com/fchollet/ARC). It approaches ARC tasks using 10 independent reasoning modules, each trying a different strategy, plus a main ensemble driver.

## Repo Structure

```
neuron-arc/
  neuron_v0.0.1/        <- All source code lives here
    neuron.py           <- Main entry + CLI
    1_ through 10_.py   <- Individual reasoning modules
    requirements.txt
    run-neuron.sh
  docs/                 <- All documentation
  archive/              <- Displaced files, do not delete
  .github/              <- Issue/PR templates
```

## Running the Project

```bash
cd neuron_v0.0.1
pip install -r requirements.txt
python neuron.py
```

The CLI reads grids interactively. Enter space-separated integers row by row, blank line to end each grid. Type `quit` to exit.

## Key Classes

- `NEURON` (`neuron.py`) - top-level orchestrator, 5 ensembles x 1,000 neurons
- `NeuronEnsemble` - runs 10 processing steps per ensemble
- `Neuron` - single node, assigned one of three AI model stubs (tanh/sin/cos)
- `System2Reasoner` (`1_`) - rule + meta-rule callbacks
- `ObjectCentricAnalyzer` (`2_`) - `scipy.ndimage.label` for connected components
- `MetaLearner` (`3_`) - `MLPRegressor`-based task embedding
- `MultimodalARC` (`4_`) - CNN + BERT fusion (optional, requires torch + transformers)
- `GenerativeTestFramework` (`5_`) - generate/score/pick hypothesis
- `SpatialReasoner` (`6_`) - 7 named transforms + symmetry detection
- `AbstractRuleInference` (`7_`) - primitive + composite rule search
- `AnalogicalReasoner` (`8_`) - case-based reasoning, cosine similarity
- `CognitiveArchitecture` (`9_`) - perception + reasoning + working memory (deque, cap 5) + attention
- `ContinuousLearningFramework` (`10_`) - `partial_fit`, drift detection, `joblib` persistence

## Dependencies

Core: `numpy`, `scipy`, `scikit-learn`
Optional (module 4 only): `torch`, `transformers`, `tiktoken`

## Things to Know

- The `AnthropicModel`, `GPTModel`, `LlamaModel` stubs in `neuron.py` use `tanh`/`sin`/`cos` as simulation functions. They don't make real API calls.
- `2_object_centric_approach.py` hardcodes a 10x10 grid in `apply_transformation`. That's a known limitation.
- `4_multimodal_ai_integration.py` won't run without torch/transformers. The rest of the system works without them.
- `9_cognitive_architecture_integration.py` references a module-level `perception_module` variable (line 143) - a global that `ReasoningModule.infer_rule` depends on. That's a design quirk to be aware of.
- Model files (`arc_model.joblib`) are written to the cwd by `10_continuous_learning_framework.py`. Don't load untrusted joblib files.
- No automated tests exist yet. All validation is manual.

## Conventions

- Python 3.10+
- Type hints preferred
- One class/concept per module
- Conventional commits: `feat:`, `fix:`, `refactor:`, `docs:`, `test:`, `chore:`

## Changelog and Docs

Update `CHANGELOG.md` for every functional change. Keep `docs/TODO.md` current.
