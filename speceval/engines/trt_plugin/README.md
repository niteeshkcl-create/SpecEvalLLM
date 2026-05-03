# TensorRT-LLM Plugins

This directory contains C++/CUDA source code for custom TensorRT-LLM plugins used to optimize speculative decoding kernels.

## Contents

- `verification_kernel.cu`: A CUDA kernel for parallel verification of draft tokens against target model logits.

## Building and Integration

These plugins are designed to be compiled and registered with the TensorRT-LLM registry. Use the provided CUDA code as a starting point for implementing hardware-optimized speculative verification logic.
