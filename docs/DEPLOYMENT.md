# Deployment

NEURON ARC v0.0.1 is a local Python framework, not a web service. There's no HTTP server to deploy. "Deployment" here means getting it running reliably in a non-dev context.

## Running the CLI

The simplest way to run it anywhere:

```bash
cd /path/to/neuron-arc/neuron_v0.0.1
pip install -r requirements.txt
python neuron.py
```

Or with the launcher:

```bash
./neuron_v0.0.1/run-neuron.sh
```

## Running as a script with arguments

`run-neuron.sh` passes `$@` to `neuron.py`. To extend the CLI to accept a task file as an argument instead of interactive input, modify `neuron.py` to check `sys.argv`.

## Docker

A minimal Dockerfile for reproducible environments:

```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY neuron_v0.0.1/ ./neuron_v0.0.1/
RUN pip install --no-cache-dir -r neuron_v0.0.1/requirements.txt

WORKDIR /app/neuron_v0.0.1
CMD ["python", "neuron.py"]
```

Build and run:

```bash
docker build -t neuron-arc .
docker run -it neuron-arc
```

The `-it` flag is needed for the interactive CLI (stdin).

## Module 4 in Docker

Module 4 requires torch and transformers. Use the PyTorch base image:

```dockerfile
FROM pytorch/pytorch:latest

WORKDIR /app
COPY neuron_v0.0.1/ ./neuron_v0.0.1/
RUN pip install transformers
```

The BERT model download happens on first run. To bake it into the image, add after the pip install:

```dockerfile
RUN python -c "from transformers import BertTokenizer, BertModel; BertTokenizer.from_pretrained('bert-base-uncased'); BertModel.from_pretrained('bert-base-uncased')"
```

## Module 10 model persistence

Module 10 saves `arc_model.joblib` to the working directory. In Docker or any containerized setup, mount a volume to persist it:

```bash
docker run -it -v /host/models:/app/neuron_v0.0.1 neuron-arc
```

Or pass a custom path:

```python
learner = ContinuousLearningFramework(model_path='/data/arc_model.joblib')
```

## CI usage

To validate the core modules load and run without error:

```yaml
# GitHub Actions example
- name: Test core modules
  run: |
    pip install -r neuron_v0.0.1/requirements.txt
    cd neuron_v0.0.1
    python 1_system_2_reasoning.py
    python 2_object_centric_approach.py
    python 5_generative_test_framework.py
    python 6_spatial_reasoning_enhancement.py
    python 7_abstract_rule_inference.py
    python 8_analogical_reasoning.py
    python 10_continuous_learning_framework.py
```

Exclude module 4 from CI unless torch/transformers are in the CI environment.

## No production considerations yet

This is a research prototype. There's no authentication, no rate limiting, no logging infrastructure, and no monitoring. Those are future concerns if the framework ever becomes a service.
