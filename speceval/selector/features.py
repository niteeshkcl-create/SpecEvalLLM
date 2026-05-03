import re
import numpy as np
from typing import Dict, Any

class FeatureExtractor:
    """Extracts features from input prompts to guide strategy selection."""
    
    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer

    def extract(self, prompt: str) -> Dict[str, Any]:
        features = {}
        
        # Basic features
        features["length_chars"] = len(prompt)
        features["num_words"] = len(prompt.split())
        
        # Tokenizer-based features if available
        if self.tokenizer:
            tokens = self.tokenizer.encode(prompt)
            features["length_tokens"] = len(tokens)
            # Rough entropy calculation on tokens
            _, counts = np.unique(tokens, return_counts=True)
            probs = counts / len(tokens)
            features["token_entropy"] = -np.sum(probs * np.log2(probs + 1e-10))
        else:
            features["length_tokens"] = features["num_words"] * 1.3 # Rough estimate
            features["token_entropy"] = 0.0

        # Heuristic domain detection
        features["is_code"] = self._detect_code(prompt)
        features["has_math"] = 1.0 if re.search(r'[\+\-\*\/=^]', prompt) else 0.0
        
        # Keyword-based domain (could be expanded)
        domains = {
            "creative": ["write", "story", "poem", "imagine"],
            "analytical": ["analyze", "explain", "why", "compare"],
            "instructional": ["how to", "steps", "guide"]
        }
        
        for domain, keywords in domains.items():
            features[f"domain_{domain}"] = 1.0 if any(kw in prompt.lower() for kw in keywords) else 0.0

        return features

    def _detect_code(self, prompt: str) -> float:
        code_indicators = [
            r'def\s+\w+\(.*\):',
            r'import\s+\w+',
            r'class\s+\w+:',
            r'for\s+\w+\s+in\s+',
            r'if\s+.*\s*:',
            r'\{.*\}',
            r'\;\s*$'
        ]
        score = sum(1 for pattern in code_indicators if re.search(pattern, prompt, re.MULTILINE))
        return min(1.0, score / 3.0) # Normalize
