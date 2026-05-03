# Unit Tests

This directory contains unit tests to ensure the reliability of the framework.

## Test Structure

- `test_engines.py`: Validates the initialization and generation interface of all engines.
- `test_selector.py`: Tests the feature extractor and strategy predictor logic.
- `test_benchmarks.py`: Ensures dataset loaders and evaluators function as expected.

## Running Tests

Tests are designed to be run with `pytest`:
```bash
pytest tests/
```
