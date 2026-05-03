from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
import time

@dataclass
class InferenceResult:
    """Data class to hold the results of a single inference call."""
    generated_text: str
    tokens_generated: int
    latency_ms: float
    tokens_per_second: float
    acceptance_rate: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None

class BaseEngine(ABC):
    """Abstract Base Class for all speculative decoding engines."""
    
    def __init__(self, model_name: str, device: str = "cuda"):
        self.model_name = model_name
        self.device = device
        self.logger = self._setup_logger()

    @abstractmethod
    def generate(self, prompt: str, max_new_tokens: int = 128, **kwargs) -> InferenceResult:
        """Generates text using the specific strategy."""
        pass

    def _setup_logger(self):
        import logging
        logger = logging.getLogger(self.__class__.__name__)
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger

    def measure_performance(self, prompt: str, max_new_tokens: int = 128, **kwargs) -> InferenceResult:
        """Wrapper to measure performance metrics for a generation call."""
        start_time = time.perf_counter()
        result = self.generate(prompt, max_new_tokens, **kwargs)
        end_time = time.perf_counter()
        
        # Override timing if necessary (some engines might provide internal timing)
        if result.latency_ms == 0:
            result.latency_ms = (end_time - start_time) * 1000
            result.tokens_per_second = result.tokens_generated / (end_time - start_time)
            
        return result
