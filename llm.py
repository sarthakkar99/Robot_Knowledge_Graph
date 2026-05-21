import json
import requests
from typing import Iterator

class OllamaLLM:
    DEFAULT_SYSTEM = (
        "You are a cognitive AI agent running on a laptop. "
        "You have a memory system and remember conversations. "
        "Be natural, concise, and conversational. "
        "Keep responses under 3 sentences unless the user needs more detail."
    )

    def __init__(
        self,
        model:    str = "llama3.1:8b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.7,
        num_ctx:  int = 4096,
    ):
        self.model       = model
        self.base_url    = base_url.rstrip("/")
        self.temperature = temperature
        self.num_ctx     = num_ctx
        self.system_prompt = self.DEFAULT_SYSTEM
    
    def chat(self, messages: list[list], stream:bool = True) -> Iterator[str]:

        payload = {
            "model":   self.model,
            "messages": messages,
            "stream":  stream,
            "options": {
                "temperature": self.temperature,
                "num_ctx":     self.num_ctx,
            },
        }

        with requests.post(f"{self.base_url}/api/chat", json = payload, stream = True, timeout = 120) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines():
                if not raw_line:
                    continue
                chunk = json.loads(raw_line)
                token = chunk.get("message", {}).get("contact", "")
                if token:
                    yield token
    
    def check_connection(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=3)
            return r.status_code == 200
        except Exception:
            return False
    
    def list_models(self) -> list[str]:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            r.raise_for_status()
            return [m["name"] for m in r.json().get("models", [])]
        except Exception:
            return []
