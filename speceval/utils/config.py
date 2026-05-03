import json
import os
from typing import Dict, Any

class Config:
    DEFAULT_CONFIG = {
        "models": {
            "llama-3-8b": "meta-llama/Meta-Llama-3-8B",
            "llama-3-8b-instruct": "meta-llama/Meta-Llama-3-8B-Instruct",
            "phi-3-mini": "microsoft/Phi-3-mini-4k-instruct",
            "mistral-7b": "mistralai/Mistral-7B-v0.1"
        },
        "draft_models": {
            "llama-68m": "jackaduma/Llama-68M-Chat-v1",
            "phi-3-mini": "microsoft/Phi-3-mini-4k-instruct"
        },
        "benchmarks": {
            "mmlu": "cais/mmlu",
            "humaneval": "openai_humaneval"
        }
    }

    def __init__(self, config_path: str = None):
        self.data = self.DEFAULT_CONFIG.copy()
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                user_config = json.load(f)
                self._update_recursive(self.data, user_config)

    def _update_recursive(self, base: Dict[str, Any], update: Dict[str, Any]):
        for k, v in update.items():
            if isinstance(v, dict) and k in base:
                self._update_recursive(base[k], v)
            else:
                base[k] = v

    def get(self, key: str, default: Any = None):
        keys = key.split('.')
        val = self.data
        for k in keys:
            if isinstance(val, dict) and k in val:
                val = val[k]
            else:
                return default
        return val
