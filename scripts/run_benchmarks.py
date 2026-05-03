import argparse
import json
from speceval.engines import StandardEngine, MedusaEngine, EagleEngine
from speceval.benchmarks.datasets import DatasetLoader
from speceval.benchmarks.evaluator import BenchmarkEvaluator

def main():
    parser = argparse.ArgumentParser(description="Run Speculative Decoding Benchmarks")
    parser.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3-8B", help="Target model path")
    parser.add_argument("--draft-model", type=str, default="jackaduma/Llama-68M-Chat-v1", help="Draft model path")
    parser.add_argument("--benchmarks", nargs="+", default=["mmlu", "humaneval"], help="Benchmarks to run")
    parser.add_argument("--strategies", nargs="+", default=["standard", "medusa", "eagle"], help="Strategies to evaluate")
    parser.add_argument("--num-samples", type=int, default=10, help="Number of samples per benchmark")
    args = parser.parse_args()

    evaluator = BenchmarkEvaluator(output_dir="benchmark_results")
    
    # Load datasets
    data_map = {}
    if "mmlu" in args.benchmarks:
        data_map["mmlu"] = DatasetLoader.load_mmlu(num_samples=args.num_samples)
    if "humaneval" in args.benchmarks:
        data_map["humaneval"] = DatasetLoader.load_humaneval(num_samples=args.num_samples)

    # Initialize engines
    engines = []
    for strat in args.strategies:
        if strat == "standard":
            engines.append(StandardEngine(args.model, args.draft_model))
        elif strat == "medusa":
            engines.append(MedusaEngine(args.model))
        elif strat == "eagle":
            engines.append(EagleEngine(args.model))
        # Add more strategies as needed

    # Run benchmarks
    all_summaries = {}
    for engine in engines:
        engine_name = engine.__class__.__name__
        all_summaries[engine_name] = {}
        for b_name, dataset in data_map.items():
            summary = evaluator.run_benchmark(engine, dataset, b_name)
            all_summaries[engine_name][b_name] = summary

    # Save final report
    with open("benchmark_results/final_report.json", 'w') as f:
        json.dump(all_summaries, f, indent=2)
    
    print("\nBenchmark Summary:")
    print(json.dumps(all_summaries, indent=2))

if __name__ == "__main__":
    main()
