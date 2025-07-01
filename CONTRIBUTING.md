# Contributing to NEURON ARC

Thanks for your interest. This is an experimental research project, so contributions are welcome as long as they're focused and practical.

---

## What We're Looking For

- Bug fixes in any of the 10 reasoning modules
- New transformation primitives for `7_abstract_rule_inference.py`
- Additional feature extractors for `8_analogical_reasoning.py`
- Actual ARC dataset integration (right now everything runs on synthetic grids)
- Performance improvements to the `NeuronEnsemble` processing loop in `neuron.py`
- Tests

## What We're Not Looking For

- Rewrites of the core architecture without discussion first
- Adding heavy dependencies without a strong reason
- Cosmetic-only changes

---

## Getting Started

1. Fork the repo on GitHub
2. Clone your fork
3. Create a feature branch: `git checkout -b feature/your-feature-name`
4. Install deps: `pip install -r neuron_v0.0.1/requirements.txt`
5. Make your changes
6. Test manually (no automated test suite yet, see [TODO.md](docs/TODO.md))
7. Commit with a clear message
8. Push and open a PR

---

## Code Style

- Python 3.10+
- Type hints where it makes sense
- Keep classes focused. Each module should do one thing
- No hardcoded grid sizes where avoidable (`2_object_centric_approach.py` has a `10x10` assumption that should eventually be dynamic)
- Comment non-obvious math/logic

---

## Commit Messages

Use the format: `<type>: <short description>`

Types: `feat`, `fix`, `refactor`, `docs`, `test`, `chore`

Example: `feat: add rotation-invariant feature extractor to analogical reasoner`

---

## Pull Requests

Fill out the PR template. Link any related issues. Keep PRs small and focused.

---

## Questions

Open an issue or reach out via GitHub: [@sanchez314c](https://github.com/sanchez314c)
