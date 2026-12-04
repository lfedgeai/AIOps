"""OpenAI-compatible LLM client with deterministic fallback.

Agents talk to the routing gateway (LiteLLM) at SUPERBP_LLM_URL. When the gateway is
unreachable (offline demo, tests), callers fall back to deterministic output via
chat_with_fallback — the reference implementation must run fully offline.
"""

from __future__ import annotations

import httpx

from .config import env_str


class LLMError(Exception):
    """Raised when the LLM gateway cannot be reached or returns an error."""


class LLMClient:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 20.0,
    ):
        self.base_url = (base_url or env_str("SUPERBP_LLM_URL", "http://127.0.0.1:4000")).rstrip("/")
        self.model = model or env_str("SUPERBP_LLM_MODEL", "stub-1")
        self.api_key = api_key if api_key is not None else env_str("SUPERBP_LLM_API_KEY", "")
        self.timeout = timeout

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            resp = httpx.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                headers=headers,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except LLMError:
            raise
        except Exception as exc:
            raise LLMError(f"LLM gateway call failed: {exc}") from exc

    def chat_with_fallback(self, messages: list[dict], fallback: str) -> str:
        """Try the gateway; return the deterministic fallback string on any failure."""
        try:
            return self.chat(messages)
        except LLMError:
            return fallback
