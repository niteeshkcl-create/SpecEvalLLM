# Benchmarking Framework

This directory contains utilities for evaluating the performance and quality of speculative decoding strategies.

## Contents

- `evaluator.py`: The `BenchmarkEvaluator` class, which runs engines on datasets, collects performance metrics (TPS, latency, acceptance rate), and generates summary reports.
- `datasets.py`: Pre-processors for loading standard benchmarks like MMLU and HumanEval via the Hugging Face `datasets` library.

## Metrics Tracked

- **Tokens per Second (TPS)**: Measurement of wall-clock speedup.
- **Latency Percentiles (p50, p95, p99)**: Analysis of tail latency and consistency.
- **Task Quality**: Accuracy (MMLU) or Pass@1 (HumanEval) to ensure speculative decoding doesn't degrade performance.
