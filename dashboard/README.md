# Performance Dashboard

This directory contains the Streamlit-based visualization app for the benchmark suite.

## Contents

- `app.py`: Main Streamlit application.

## Features

- **Real-time Metrics**: Displays TPS, latency percentiles, and acceptance rates.
- **Strategy Comparison**: Interactive charts comparing different speculative decoding methods.
- **Model Filtering**: View results for different target models (Llama-3, Mistral, etc.).

## How to run

Ensure `streamlit` and `plotly` are installed, then run:
```bash
streamlit run dashboard/app.py
```
