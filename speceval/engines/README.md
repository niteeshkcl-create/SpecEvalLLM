# Speculative Decoding Engines

This directory contains the implementations of various speculative decoding strategies.

## Engines Included

- `base.py`: Defines the `BaseEngine` abstract class and `InferenceResult` data structure.
- `standard.py`: Implements the baseline speculative decoding using Hugging Face's `assistant_model`.
- `medusa.py`: Wrapper for the Medusa multi-head speculative decoding strategy.
- `eagle.py`: Wrapper for the EAGLE tree-based speculative decoding strategy.
- `spectr.py`: Wrapper for the SpecTr (Stochastic Tree) strategy.
- `rest.py`: Wrapper for the REST (Retrieval-based) strategy.
- `adaptive.py`: The `AdaptiveEngine` that routes prompts to the optimal strategy.

## How to add a new engine

To add a new strategy, inherit from `BaseEngine` in `base.py` and implement the `generate` method. Ensure you register it in `__init__.py`.
