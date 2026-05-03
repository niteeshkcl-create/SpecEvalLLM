import torch
from .base import BaseEngine, InferenceResult
import time

class SpecTrEngine(BaseEngine):
    """
    Engine wrapper for SpecTr (Stochastic Tree) speculative decoding.
    Reference: https://github.com/shreyashankar/spectr
    """
    
    def __init__(self, model_name: str, draft_model_name: str, device: str = "cuda"):
        super().__init__(model_name, device)
        try:
            from spectr.model import SpecTrModel
            self.model = SpecTrModel.from_pretrained(
                model_name,
                draft_model_name=draft_model_name,
                torch_dtype=torch.float16,
                device_map=device
            )
            self.tokenizer = self.model.tokenizer
            self.logger.info(f"Loaded SpecTr model with draft: {draft_model_name}")
        except ImportError:
            self.logger.warning("SpecTr package not found. Using placeholder.")
            self.model = None

    def generate(self, prompt: str, max_new_tokens: int = 128, **kwargs) -> InferenceResult:
        if self.model is None:
            return InferenceResult(
                generated_text="[Mock SpecTr Output]",
                tokens_generated=0,
                latency_ms=0,
                tokens_per_second=0,
                metadata={"error": "SpecTr package not installed"}
            )

        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        
        start_time = time.perf_counter()
        outputs = self.model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            **kwargs
        )
        end_time = time.perf_counter()
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        tokens_generated = len(outputs[0]) - len(input_ids[0])
        latency_ms = (end_time - start_time) * 1000
        tps = tokens_generated / (end_time - start_time)
        
        return InferenceResult(
            generated_text=generated_text,
            tokens_generated=tokens_generated,
            latency_ms=latency_ms,
            tokens_per_second=tps,
            metadata={"strategy": "spectr"}
        )
