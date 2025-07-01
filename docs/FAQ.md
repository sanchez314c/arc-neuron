# FAQ

## What is the ARC challenge?

ARC (Abstraction and Reasoning Corpus) is a benchmark created by Francois Chollet. Each task gives you a few input/output grid examples (grids of integers 0-9 representing colors) and asks you to figure out the transformation rule, then apply it to a new input. The challenge is about generalizing from very few examples, the way humans do.

## Does this actually solve ARC tasks?

Not reliably. v0.0.1 is an experimental prototype. The main `neuron.py` uses simulated AI models (tanh/sin/cos math functions) rather than real reasoning. The individual modules implement real approaches, but none of them are tuned or validated against the ARC benchmark yet. The README calls it "demonstrates the architecture and flow, not true ARC-solving capability."

## Why 10 separate modules instead of one model?

The bet is that no single approach covers all ARC task types. Some tasks require spatial transformations (module 6). Some require rule induction from a single example (module 7). Some look like past problems (module 8). Running multiple specialized approaches and combining their outputs is more likely to work than one generalist.

## What does N.E.U.R.O.N. stand for?

Neuromorphic Ensemble of Unified Responsive Operational Nodes.

## Why are the module files named with numbers?

The numbers reflect the original development sequence and indicate the conceptual dependency order. Module 1 covers abstract reasoning fundamentals; later modules build on those concepts. In Python, files starting with numbers can't be imported using standard `import` syntax - use `importlib.import_module` or run them directly.

## Do the 10 modules call each other?

No. Each module is fully independent. There are no cross-module imports. They all operate on raw `np.ndarray` grids.

## Why are there three AIModel subclasses (Anthropic, GPT, Llama)?

They simulate the diversity of outputs you'd get from different real models. The simulation is very rough: tanh, sin, cos are just different nonlinear transforms. The intent is architectural - the code is structured so you can swap in real API calls later without changing the ensemble logic.

## Module 4 crashes on import. Why?

Module 4 requires `torch` and `transformers`, which are optional deps. Install them:

```bash
pip install torch transformers
```

On first run, it downloads `bert-base-uncased` (~440 MB). This requires internet access.

## Module 10 errors with "Need at least two distinct classes". Why?

`MLPClassifier.partial_fit` needs to have seen at least two different transformation classes before it can predict. Run a few training iterations with varied inputs/outputs before calling `predict_transformation`. The example at the bottom of the file handles this correctly.

## The output grid doesn't look anything like the expected output. Why?

The main `neuron.py` ensemble is not doing intelligent reasoning - it's running random-weighted neural activations. The output values are continuous floats that get rounded to int. For a meaningful solution to an ARC task, use the individual modules (especially 5, 6, 7) which implement real problem-solving approaches.

## Can I use multiple modules together?

Yes. They're all independent Python classes. Import what you need, run each one, and aggregate results however you like. See [DEVELOPMENT.md](DEVELOPMENT.md) for a voting ensemble example.

## Is this related to the official ARC evaluation framework?

No. This is an independent project. It doesn't use the official ARC dataset loader or evaluation scripts. To use it on real ARC tasks, you'd need to load the JSON task files from the ARC dataset and convert them to numpy arrays.
