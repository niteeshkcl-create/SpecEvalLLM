# Input-Adaptive Strategy Selector

This module contains the research core of the project: the adaptive routing logic.

## Components

- `features.py`: Extracts linguistic and structural features from input prompts (e.g., token entropy, code detection, domain heuristics).
- `predictor.py`: Implements a machine learning classifier (StrategyPredictor) that takes prompt features and predicts which speculative decoding strategy will yield the highest throughput.

## Workflow

1.  **Extract**: A prompt is passed through the `FeatureExtractor`.
2.  **Predict**: The `StrategyPredictor` uses a trained model to choose a strategy.
3.  **Route**: The `AdaptiveEngine` delegates the generation task to the chosen engine.
