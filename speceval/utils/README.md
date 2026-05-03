# Utilities

This directory contains helper modules for profiling, serving, and configuration.

## Modules

- `config.py`: Centralized configuration management for model paths, default parameters, and benchmark settings.
- `profiler.py`: Automation script for NVIDIA Nsight Systems (`nsys`) to profile GPU kernels and generate latency breakdowns.
- `serving.py`: Wrapper for launching `vLLM` servers with speculative decoding enabled.

## Integration

Use these utilities to bridge the gap between core research logic and production-ready NVIDIA infrastructure.
