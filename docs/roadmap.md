# Roadmap

This project follows the supplied CUDA Auto Optimization Platform roadmap.

## Stage 1: Automated CUDA Tuner

Implemented in this repository:

- Generate variants
- Compile with `nvcc`
- Benchmark
- Validate via benchmark output
- Select fastest valid variant
- Produce Markdown and JSON reports

## Later Stages

- Static CUDA analyzer with libclang, LLVM AST, or Tree-sitter
- Nsight Compute, Nsight Systems, and CUPTI profiler integration
- Rule-based CUDA source rewriting
- Validation engine with numerical tolerances and randomized tests
- Search-based optimization with Optuna or evolutionary search
- LLM optimization agent
- Multi-agent optimizer
- GPU architecture knowledge base
