# Security Policy

## Supported Versions

This project is in early-stage development (v0.0.1). Only the latest version is actively maintained.

| Version | Supported |
|---------|-----------|
| 0.0.1   | Yes       |
| < 0.0.1 | No        |

## Scope

NEURON ARC is a research tool that runs locally. It doesn't serve network requests, expose APIs, or handle user authentication. The main attack surfaces are:

- **Grid input parsing** in `neuron.py` (`parse_grid`) - accepts arbitrary strings split by whitespace, then cast to `int`. Malformed input raises `ValueError`, which is caught.
- **Model file loading** in `10_continuous_learning_framework.py` - uses `joblib.load` to restore a persisted model from `arc_model.joblib`. Loading a crafted joblib file from an untrusted source can execute arbitrary code.
- **Dependency chain** - the optional PyTorch/transformers stack in `4_multimodal_ai_integration.py` pulls in large third-party packages. Keep them updated.

## Reporting a Vulnerability

Don't open a public issue for security reports. Instead, email or send a private message via GitHub to [@sanchez314c](https://github.com/sanchez314c).

Include:
- A description of the issue
- Steps to reproduce it
- What impact you think it has

I'll acknowledge the report within 72 hours and aim to release a fix or mitigation within 14 days for anything confirmed critical.

## Notes on joblib Model Files

Don't load `arc_model.joblib` files from sources you don't trust. The joblib format can embed arbitrary Python objects. If you're sharing model files between machines, verify their integrity first (e.g., compare checksums).
