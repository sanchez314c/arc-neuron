# Changelog

All notable changes to NEURON ARC are documented here.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [Unreleased]

---

## [0.0.1] - Initial Release

### Added
- `neuron.py` - Main entry point with `NEURON` class (5 ensembles x 1,000 neurons), CLI grid parser, and interactive solver loop
- `1_system_2_reasoning.py` - `System2Reasoner` with pluggable rule and meta-rule callbacks
- `2_object_centric_approach.py` - `ObjectCentricAnalyzer` using `scipy.ndimage.label` for connected component detection; `Object` class with bounding box and area properties
- `3_meta_learning_adaptation.py` - `MetaLearner` with `MLPRegressor`, task feature extraction (mean, std, diff ratio), and nearest-transformation lookup
- `4_multimodal_ai_integration.py` - `VisualEncoder` (2-layer CNN), `SymbolicReasoner` (BERT via HuggingFace transformers), `MultimodalFusion` (3-layer MLP), `MultimodalARC` orchestrator
- `5_generative_test_framework.py` - `GenerativeTestFramework` with pluggable transformations and evaluation functions; includes flip_horizontal, flip_vertical, rotate_90, invert_colors
- `6_spatial_reasoning_enhancement.py` - `SpatialReasoner` with 7 named transforms, symmetry detection (horizontal/vertical/diagonal/180), centroid-based spatial relation analysis
- `7_abstract_rule_inference.py` - `AbstractRuleInference` with 6 primitive rules and composite generation up to configurable depth; vectorized rule scoring
- `8_analogical_reasoning.py` - `AnalogicalReasoner` with case base, 4 feature extractors (color_distribution, object_count, symmetry_score, connectivity_score), cosine similarity search
- `9_cognitive_architecture_integration.py` - `CognitiveArchitecture` composing `PerceptionModule`, `ReasoningModule`, `WorkingMemory` (deque capacity 5), `AttentionMechanism`
- `10_continuous_learning_framework.py` - `ContinuousLearningFramework` with `partial_fit`, 7 transformation classes, joblib model persistence, concept drift detection (threshold 0.1 over 20-task window)
- `run-neuron.sh` - Shell launcher
- `requirements.txt` - numpy, scipy, scikit-learn core deps
- `.gitignore` - Python, ML artifacts, secrets

---

## [2026-03-14] - Documentation Standardization

### Added
- Full documentation suite: README.md, CHANGELOG.md, CONTRIBUTING.md, CODE_OF_CONDUCT.md, SECURITY.md, CLAUDE.md, AGENTS.md, VERSION_MAP.md, LICENSE (updated)
- GitHub templates: bug_report.md, feature_request.md, PULL_REQUEST_TEMPLATE.md
- docs/ directory with ARCHITECTURE.md, INSTALLATION.md, DEVELOPMENT.md, API.md, BUILD_COMPILE.md, DEPLOYMENT.md, FAQ.md, TROUBLESHOOTING.md, TECHSTACK.md, WORKFLOW.md, QUICK_START.md, LEARNINGS.md, PRD.md, TODO.md, README.md
