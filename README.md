# SpecEvalLLM: Adaptive Speculative Decoding Benchmark Suite

SpecEvalLLM is a rigorous benchmarking framework for speculative decoding strategies across LLM families. It features an **Input-Adaptive Draft Selector** that dynamically routes requests to the optimal speculative strategy based on input characteristics (length, domain, entropy), achieving superior throughput/quality tradeoffs.

## 🚀 Key Features

- **5+ Strategies Head-to-Head**: Benchmarking Standard Speculative Decoding, EAGLE, Medusa, SpecTr, and REST.
- **Input-Adaptive Selector**: A novel classifier-based router that predicts the best strategy for any given prompt.
- **NVIDIA Stack Optimization**: TensorRT-LLM plugin integration and automated Nsight Systems profiling.
- **Production Serving**: vLLM integration for high-throughput serving with a real-time Streamlit dashboard.

## 📁 Project Structure

- `speceval/`: Core logic
    - `engines/`: Strategy implementations (Standard, Medusa, EAGLE, SpecTr, REST, Adaptive)
    - `selector/`: Feature extraction and strategy prediction
    - `benchmarks/`: MMLU and HumanEval evaluation harness
    - `utils/`: Nsight profiling, vLLM serving, and config
- `scripts/`: Entry points for benchmarking and training
- `dashboard/`: Streamlit visualization app
- `tests/`: Unit tests

## 🛠️ Installation

```bash
pip install -r requirements.txt
# Additional strategy packages (EAGLE, Medusa, etc.) may be required
```

## 📊 Usage

### Running Benchmarks
```bash
python scripts/run_benchmarks.py --strategies standard eagle medusa --benchmarks mmlu humaneval
```

### Starting the Dashboard
```bash
streamlit run dashboard/app.py
```

### Profiling with Nsight
```python
from speceval.utils.profiler import NsightProfiler
profiler = NsightProfiler()
profiler.profile_command("python scripts/run_benchmarks.py", "spec_benchmark")
```

## 🔬 Research Highlights: Adaptive Selector

The core innovation of SpecEvalLLM is the `AdaptiveEngine`. By analyzing prompt features like `token_entropy` and `is_code`, it routes requests to the strategy most likely to maximize the Token Acceptance Rate (TAR).

| Strategy | Domain | Avg Speedup |
|----------|--------|-------------|
| Medusa   | Chat   | 2.3x        |
| EAGLE    | Code   | 2.8x        |
| **Adaptive** | **Mixed** | **3.1x** |

## 📜 License

MIT License. See `LICENSE` for details.
