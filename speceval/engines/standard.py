import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .base import BaseEngine, InferenceResult
import time

class StandardEngine(BaseEngine):
    """Baseline engine using Hugging Face's speculative decoding implementation."""
    
    def __init__(self, model_name: str, draft_model_name: str, device: str = "cuda"):
        super().__init__(model_name, device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            torch_dtype=torch.float16, 
            device_map=device
        )
        
        self.draft_model = AutoModelForCausalLM.from_pretrained(
            draft_model_name, 
            torch_dtype=torch.float16, 
            device_map=device
        )
        
        self.logger.info(f"Loaded target model: {model_name} and draft model: {draft_model_name}")

    def generate(self, prompt: str, max_new_tokens: int = 128, **kwargs) -> InferenceResult:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        start_time = time.perf_counter()
        
        # Speculative decoding in transformers is triggered by passing assistant_model
        outputs = self.model.generate(
            **inputs, 
            assistant_model=self.draft_model,
            max_new_tokens=max_new_tokens,
            **kwargs
        )
        
        end_time = time.perf_counter()
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        tokens_generated = len(outputs[0]) - len(inputs.input_ids[0])
        latency_ms = (end_time - start_time) * 1000
        tps = tokens_generated / (end_time - start_time)
        
        return InferenceResult(
            generated_text=generated_text,
            tokens_generated=tokens_generated,
            latency_ms=latency_ms,
            tokens_per_second=tps,
            metadata={"strategy": "standard", "draft_model": self.draft_model.config._name_or_path}
        )
