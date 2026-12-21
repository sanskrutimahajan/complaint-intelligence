"""Ollama backend: an open model running locally. Complaint data never leaves the machine.

This is the option for a bank whose complaint data cannot be sent to an outside API.
Requires a running Ollama server (``ollama serve``) with the model pulled.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

from complaint_intel.config import PROMPTING, PromptingConfig
from complaint_intel.models.prompting import Completion, RateLimited


class OllamaBackend:
    name = "ollama"

    def __init__(self, cfg: PromptingConfig = PROMPTING, timeout_s: float = 300):
        self.cfg, self.model, self.timeout_s = cfg, cfg.ollama_model, timeout_s

    def complete(self, system: str, user: str, schema: dict) -> Completion:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "format": schema,  # structured output: Ollama constrains decoding to this JSON schema
            "stream": False,
            "options": {"temperature": self.cfg.temperature, "seed": 0},
        }
        req = urllib.request.Request(f"{self.cfg.ollama_url}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310 (local server)
                data = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                raise RateLimited(None, "ollama busy") from e
            raise
        return Completion(text=data.get("message", {}).get("content", ""),
                          input_tokens=int(data.get("prompt_eval_count", 0)),
                          output_tokens=int(data.get("eval_count", 0)))
