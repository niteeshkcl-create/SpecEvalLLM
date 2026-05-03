# Speceval Package

This is the core library for the SpecEvalLLM project. It contains all the logic for speculative decoding engines, strategy selection, benchmarking, and utilities.

## Directory Structure

- `engines/`: Implementation of different speculative decoding strategies.
- `selector/`: Feature extraction and strategy prediction models.
- `benchmarks/`: Evaluation harness and dataset loading logic.
- `utils/`: Profiling, serving, and configuration helpers.

## How it works

The library follows a modular design. The `engines` module provides a common interface for different decoding methods, while the `selector` module uses machine learning to choose the best engine for a given input. The `benchmarks` module is used to evaluate the performance of these engines on standard datasets.
