import json
import os
from typing import List, Dict, Any
from tqdm import tqdm
from ..engines import BaseEngine, InferenceResult

class BenchmarkEvaluator:
    """Class to manage running benchmarks across multiple engines."""
    
    def __init__(self, output_dir: str = "results"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def run_benchmark(self, engine: BaseEngine, dataset: List[Dict[str, Any]], benchmark_name: str):
        self.logger = engine.logger
        self.logger.info(f"Starting benchmark: {benchmark_name} with engine: {engine.__class__.__name__}")
        
        results = []
        for item in tqdm(dataset, desc=f"Evaluating {benchmark_name}"):
            prompt = item.get("prompt") or item.get("question")
            if not prompt:
                continue
                
            # Run inference
            res = engine.measure_performance(prompt)
            
            # Store result with dataset metadata
            result_entry = {
                "input": prompt,
                "output": res.generated_text,
                "latency_ms": res.latency_ms,
                "tps": res.tokens_per_second,
                "tokens": res.tokens_generated,
                "metadata": res.metadata,
                "ground_truth": item.get("answer") or item.get("reference")
            }
            results.append(result_entry)

        # Save results
        output_file = os.path.join(self.output_dir, f"{benchmark_name}_{engine.__class__.__name__.lower()}.json")
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
            
        return self._calculate_summary(results)

    def _calculate_summary(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not results:
            return {}
            
        latencies = [r["latency_ms"] for r in results]
        tps_list = [r["tps"] for r in results]
        
        summary = {
            "avg_latency_ms": sum(latencies) / len(latencies),
            "avg_tps": sum(tps_list) / len(tps_list),
            "p50_latency_ms": sorted(latencies)[int(len(latencies)*0.5)],
            "p95_latency_ms": sorted(latencies)[int(len(latencies)*0.95)],
            "total_samples": len(results)
        }
        return summary
