import torch
from .base import BaseEngine, InferenceResult
import time

class MedusaEngine(BaseEngine):
    """
    Engine wrapper for Medusa speculative decoding.
    Reference: https://github.com/FasterDecoding/Medusa
    """
    
    def __init__(self, model_name: str, device: str = "cuda"):
        super().__init__(model_name, device)
        try:
            from medusa.model.medusa_model import MedusaModel
            self.model = MedusaModel.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map=device
            )
            self.tokenizer = self.model.get_tokenizer()
            self.logger.info(f"Loaded Medusa model: {model_name}")
        except ImportError:
            self.logger.warning("Medusa package not found. Using placeholder for MedusaEngine.")
            self.model = None

    def generate(self, prompt: str, max_new_tokens: int = 128, **kwargs) -> InferenceResult:
        if self.model is None:
            return InferenceResult(
                generated_text="[Mock Medusa Output]",
                tokens_generated=0,
                latency_ms=0,
                tokens_per_second=0,
                metadata={"error": "Medusa package not installed"}
            )

        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        
        start_time = time.perf_counter()
        # Medusa's generate implementation
        outputs = self.model.medusa_generate(
            input_ids,
            max_steps=max_new_tokens,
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
            metadata={"strategy": "medusa"}
        )
