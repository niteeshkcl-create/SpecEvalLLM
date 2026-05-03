import subprocess
import os

class VLLMServer:
    """Wrapper to launch vLLM server with speculative decoding enabled."""
    
    def __init__(self, model: str, draft_model: str = None, tensor_parallel_size: int = 1):
        self.model = model
        self.draft_model = draft_model
        self.tp_size = tensor_parallel_size

    def start(self, port: int = 8000):
        """Starts the vLLM server."""
        cmd = [
            "python", "-m", "vllm.entrypoints.openai.api_server",
            "--model", self.model,
            "--tensor-parallel-size", str(self.tp_size),
            "--port", str(port)
        ]
        
        if self.draft_model:
            # Speculative decoding flags for vLLM
            cmd += [
                "--speculative-model", self.draft_model,
                "--num-speculative-tokens", "5",
                "--use-v2-block-manager"
            ]
            
        print(f"Starting vLLM server: {' '.join(cmd)}")
        # In a real scenario, we might use subprocess.Popen to run in background
        # subprocess.Popen(cmd)

    @staticmethod
    def get_client(base_url: str = "http://localhost:8000/v1"):
        """Returns an OpenAI-compatible client to interact with the server."""
        from openai import OpenAI
        return OpenAI(base_url=base_url, api_key="EMPTY")
