# Execution Scripts

This directory contains entry-point scripts for running benchmarks and interacting with the library.

## Main Scripts

- `run_benchmarks.py`: The primary CLI tool for running head-to-head evaluations.
  
  **Example Usage:**
  ```bash
  python scripts/run_benchmarks.py --strategies standard eagle medusa --benchmarks mmlu --num-samples 100
  ```

## How to use

All scripts should be run from the project root directory to ensure the `speceval` package is correctly imported.
