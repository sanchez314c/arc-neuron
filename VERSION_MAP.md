# Version Map

## Active Version

| Version | Location | Status | Notes |
|---------|----------|--------|-------|
| **1.0.0** | `/` (root) | ACTIVE | Flattened from neuron_v0.0.1 |

## Version History

| Version | Date | Location | Status | Notes |
|---------|------|----------|--------|-------|
| 1.0.0 | 2026-03-14 | `/` (root) | ACTIVE | Production-ready, flattened to root |
| 0.0.1 | 2026-03-14 | `legacy/neuron_v0.0.1/` | ARCHIVED | Initial prototype, 10 reasoning modules |

## Module Inventory (v1.0.0)

| File | Class | Deps | Status |
|------|-------|------|--------|
| `neuron.py` | `NEURON`, `NeuronEnsemble`, `Neuron` | numpy | Working |
| `1_system_2_reasoning.py` | `System2Reasoner` | numpy | Working |
| `2_object_centric_approach.py` | `ObjectCentricAnalyzer`, `Object` | numpy, scipy | Working |
| `3_meta_learning_adaptation.py` | `MetaLearner` | numpy, sklearn | Working |
| `4_multimodal_ai_integration.py` | `MultimodalARC` | torch, transformers | Optional |
| `5_generative_test_framework.py` | `GenerativeTestFramework` | numpy | Working |
| `6_spatial_reasoning_enhancement.py` | `SpatialReasoner` | numpy, scipy | Working |
| `7_abstract_rule_inference.py` | `AbstractRuleInference` | numpy, itertools | Working |
| `8_analogical_reasoning.py` | `AnalogicalReasoner` | numpy, scipy | Working |
| `9_cognitive_architecture_integration.py` | `CognitiveArchitecture` | numpy, scipy | Working |
| `10_continuous_learning_framework.py` | `ContinuousLearningFramework` | numpy, sklearn, joblib | Working |

## Versioning Plan

Versions follow semantic versioning: `MAJOR.MINOR.PATCH`.
Next planned milestone: v0.1.0 — real ARC dataset integration + test suite.

---
*Last Updated: 2026-03-14*
