# src/models.py
import os
import time
from typing import Dict, Any, Tuple, Optional

# Optional imports
try:
    import openai
except Exception:
    openai = None

try:
    from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
except Exception:
    pipeline = None

class ModelAdapter:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg

    def generate(self, prompt: str, max_tokens: int = 256) -> Tuple[str, Dict]:
        raise NotImplementedError

class OpenAIAdapter(ModelAdapter):
    def __init__(self, cfg):
        super().__init__(cfg)
        api_key_env = cfg.get("api_key_env")
        api_key = os.environ.get(api_key_env)
        if openai and api_key:
            openai.api_key = api_key
        self.model_name = cfg.get("model_name")

    def generate(self, prompt, max_tokens=256):
        if not openai:
            return ("[openai sdk not installed]", {"error": "sdk_missing"})
        start = time.time()
        res = openai.ChatCompletion.create(
            model=self.model_name,
            messages=[{"role":"user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.0
        )
        latency = time.time() - start
        text = res["choices"][0]["message"]["content"].strip()
        return text, {"latency": latency, "raw": res}

class TransformersAdapter(ModelAdapter):
    def __init__(self, cfg):
        super().__init__(cfg)
        model_id = cfg.get("model_id")
        # Simple pipeline; for production use optimized inference
        if pipeline:
            self.nlp = pipeline("text-generation", model=model_id, device=0 if cfg.get("use_gpu", False) else -1)
        else:
            self.nlp = None

    def generate(self, prompt, max_tokens=128):
        if not self.nlp:
            return ("[transformers not installed or model not loaded]", {"error": "sdk_missing"})
        import time
        start = time.time()
        out = self.nlp(prompt, max_length=max_tokens, do_sample=False)
        latency = time.time() - start
        text = out[0]["generated_text"]
        return text, {"latency": latency, "raw": out}

def get_adapter(cfg):
    provider = cfg.get("provider")
    if provider == "openai":
        return OpenAIAdapter(cfg)
    if provider == "local_transformers":
        return TransformersAdapter(cfg)
    # add other providers
    raise ValueError(f"Unknown provider {provider}")
