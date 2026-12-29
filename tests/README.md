# Tests

## Setup

```bash
pip install -e ".[test]"
```

## Commands

**Windows:** `zeromodels-test <command>` &nbsp;|&nbsp; **Linux/macOS:** `make test-<command>`

| Command | What it tests | Backend |
|---------|--------------|---------|
| `all` | Full suite (excludes slow/link/gpu) | torch |
| `backend-torch` | Forward pass, 43 models | torch |
| `backend-jax` | Forward pass, 43 models | jax |
| `backend-tf` | Forward pass, 43 models | tensorflow |
| `sas-torch` | Serialization + saving | torch |
| `sas-tf` | Serialization + saving | tensorflow |
| `sas-jax` | Serialization + saving | jax |
| `df-torch` | Data format (channels_first/last) | torch |
| `df-tf` | Data format (channels_last + channels_first auto-skips without GPU) | tensorflow |
| `df-jax` | Data format (channels_first/last) | jax |
| `gpu` | GPU-marked tests only | torch + tf |
| `gpu-all` | **Full test suite on GPU** (torch + tf) | torch, tf |

## Weight conversion

`tests/zeroload` tests the engine behind `from_weights("hf:...")`, and
`tests/integration/test_weight_conversion.py` loads a tiny version of every model with
it. Neither needs the network.

```bash
pytest tests/zeroload tests/integration/test_weight_conversion.py -k "not every_model"
pytest tests/integration/test_weight_conversion.py -k "every_model and Qwen3"
```

## CI/CD (automatic, CPU)

| Job | Backends | Trigger |
|-----|----------|---------|
| Lint & Format |: | PR, release |
| Test the code | torch, tf, jax | PR, release |

## Local GPU (manual)

```bash
zeromodels-test data-format-gpu    # TF channels_first (needs cuDNN)
zeromodels-test gpu                # All GPU-marked tests
```

## Adding a new model

Add one entry to `tests/base/model_test_registry.py`: all integration tests pick it up automatically.
