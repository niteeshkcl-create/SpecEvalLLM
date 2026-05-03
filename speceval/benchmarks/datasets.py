from datasets import load_dataset
from typing import List, Dict, Any

class DatasetLoader:
    """Utility to load and preprocess benchmark datasets."""
    
    @staticmethod
    def load_mmlu(subset: str = "all", num_samples: int = 100) -> List[Dict[str, Any]]:
        """Loads MMLU dataset."""
        try:
            # Note: MMLU has many subsets like 'abstract_algebra', etc.
            dataset = load_dataset("cais/mmlu", subset, split="test", streaming=True)
            samples = []
            for i, item in enumerate(dataset):
                if i >= num_samples:
                    break
                prompt = f"Question: {item['question']}\nOptions:\n"
                for idx, opt in enumerate(item['choices']):
                    prompt += f"{chr(65+idx)}. {opt}\n"
                prompt += "Answer:"
                samples.append({
                    "prompt": prompt,
                    "answer": chr(65 + item['answer'])
                })
            return samples
        except Exception as e:
            print(f"Error loading MMLU: {e}")
            return []

    @staticmethod
    def load_humaneval(num_samples: int = 50) -> List[Dict[str, Any]]:
        """Loads HumanEval dataset."""
        try:
            dataset = load_dataset("openai_humaneval", split="test", streaming=True)
            samples = []
            for i, item in enumerate(dataset):
                if i >= num_samples:
                    break
                samples.append({
                    "prompt": item['prompt'],
                    "reference": item['canonical_solution'],
                    "task_id": item['task_id']
                })
            return samples
        except Exception as e:
            print(f"Error loading HumanEval: {e}")
            return []
