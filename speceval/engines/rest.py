import torch
from .base import BaseEngine, InferenceResult
import time

class RestEngine(BaseEngine):
    """
    Engine wrapper for REST (Retrieval-based Speculative Decoding).
    Reference: https://github.com/FasterDecoding/REST
    """
    
    def __init__(self, model_name: str, datastore_path: str, device: str = "cuda"):
        super().__init__(model_name, device)
        try:
            from rest.model import RestModel
            self.model = RestModel.from_pretrained(
                model_name,
                datastore_path=datastore_path,
                torch_dtype=torch.float16,
                device_map=device
            )
            self.tokenizer = self.model.tokenizer
            self.logger.info(f"Loaded REST model with datastore: {datastore_path}")
        except ImportError:
            self.logger.warning("REST package not found. Using placeholder.")
            self.model = None

    def generate(self, prompt: str, max_new_tokens: int = 128, **kwargs) -> InferenceResult:
        if self.model is None:
            return InferenceResult(
                generated_text="[Mock REST Output]",
                tokens_generated=0,
                latency_ms=0,
                tokens_per_second=0,
                metadata={"error": "REST package not installed"}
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
            metadata={"strategy": "rest"}
        )
