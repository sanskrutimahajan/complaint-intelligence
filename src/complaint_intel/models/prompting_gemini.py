"""Gemini backend (Google AI free tier): a hosted model, used as an upper-bound reference.

DATA NOTE: on the free tier, Google may use requests to improve its products. That is acceptable
here ONLY because CFPB complaint narratives are already public. Never send non-public data
(real customer complaints, account details) through the free tier.

The API key is read from the GEMINI_API_KEY environment variable and is never written to disk.
"""
from __future__ import annotations

import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request

from complaint_intel.config import PROMPTING, PromptingConfig
from complaint_intel.models.prompting import Completion, RateLimited


def _parse_429(err: urllib.error.HTTPError) -> RateLimited:
    """Turn a 429 into RateLimited: the suggested wait (Retry-After header or RetryInfo ``retryDelay``),
    and whether it is the per-day quota (the QuotaFailure names a ``...PerDay...`` quota)."""
    retry_after = None
    header = err.headers.get("Retry-After") if err.headers else None
    if header:
        try:
            retry_after = float(header)
        except ValueError:
            pass
    try:
        body = err.read().decode()
    except Exception:
        body = ""
    m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', body)
    if retry_after is None and m:
        retry_after = float(m.group(1))
    daily = bool(re.search(r"PerDay", body))
    return RateLimited(retry_after, "gemini daily quota reached" if daily else "gemini 429", daily=daily)

def _key_from_dotenv() -> str:
    """Read GEMINI_API_KEY from the project's git-ignored .env, if present. The key is never logged."""
    from complaint_intel.config import ROOT

    env = ROOT / ".env"
    if not env.exists():
        return ""
    for line in env.read_text().splitlines():
        if line.strip().startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


class GeminiBackend:
    name = "gemini"

    def __init__(self, cfg: PromptingConfig = PROMPTING, api_key: str | None = None, timeout_s: float = 120):
        self.cfg, self.model, self.timeout_s = cfg, cfg.gemini_model, timeout_s
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "") or _key_from_dotenv()
        if not self.api_key:
            raise RuntimeError("Set GEMINI_API_KEY (see .env.example). The free tier needs no billing account.")
        self._last_call = 0.0

    def pace(self) -> None:
        """Optional client-side pacing from GEMINI_RPM; 429s are handled by the caller either way.

        Called by PromptRouter *before* it starts the latency timer, so the wait is not counted as latency.
        """
        if self.cfg.gemini_rpm:
            gap = 60.0 / self.cfg.gemini_rpm - (time.monotonic() - self._last_call)
            if gap > 0:
                time.sleep(gap)
        self._last_call = time.monotonic()

    def request_body(self, system: str, user: str, schema: dict) -> dict:
        return {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": self.cfg.temperature,
                "responseMimeType": "application/json",
                "responseJsonSchema": schema,  # same JSON schema as Ollama: product limited to the training labels
            },
        }

    def complete(self, system: str, user: str, schema: dict) -> Completion:
        url = f"{self.cfg.gemini_url}/models/{self.model}:generateContent"
        req = urllib.request.Request(url, data=json.dumps(self.request_body(system, user, schema)).encode(),
                                     headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310 (fixed Google endpoint)
                data = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                raise _parse_429(e) from e
            if e.code in (500, 502, 503, 504):  # temporary server trouble, e.g. "model overloaded": back off, retry
                raise RateLimited(None, f"gemini HTTP {e.code} (temporary)", kind="server") from e
            raise RuntimeError(f"Gemini HTTP {e.code}: {e.read().decode()[:500]}") from e
        # Dropped connection or timeout: back off, retry. RemoteDisconnected (an http.client.HTTPException) and
        # ConnectionResetError are not URLErrors, so they are listed explicitly.
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError) as e:
            raise RateLimited(None, f"gemini network error: {e}", kind="network") from e
        parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
        usage = data.get("usageMetadata", {})
        return Completion(
            text="".join(p.get("text", "") for p in parts if not p.get("thought")),
            input_tokens=int(usage.get("promptTokenCount", 0)),
            # Thinking tokens are billed as output on the paid tier, so they count toward the cost estimate.
            output_tokens=int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0)),
        )
