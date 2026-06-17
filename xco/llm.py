"""Local vLLM client for OpenAI-compatible chat completions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import requests


class BaseLLM(ABC):
    """Minimal LLM interface used by experiments."""

    @abstractmethod
    def list_models(self) -> list[str]:
        """Return available model ids."""

    @abstractmethod
    def chat(self, messages: list[dict[str, Any]]) -> str:
        """Generate a chat response."""

    @abstractmethod
    def complete(self, prompt: str) -> str:
        """Generate from a plain prompt."""


class VLLMClient(BaseLLM):
    """Client for the fixed local vLLM OpenAI-compatible API."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:18001",
        model: str = "qwen25-14b-local",
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 1024,
        timeout: int = 120,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.session = requests.Session()
        self.session.trust_env = False

    @property
    def headers(self) -> dict[str, str]:
        """Return OpenAI-compatible request headers."""

        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def list_models(self) -> list[str]:
        """List model ids from GET /v1/models."""

        response = self.session.get(
            f"{self.base_url}/v1/models",
            headers=self.headers,
            timeout=self.timeout,
        )
        if not response.ok:
            raise RuntimeError(
                f"GET /v1/models failed with status {response.status_code}: "
                f"{response.text}"
            )

        data = response.json()
        return [item["id"] for item in data.get("data", []) if "id" in item]

    def chat(self, messages: list[dict[str, Any]]) -> str:
        """Call POST /v1/chat/completions and return assistant content."""

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
        response = self.session.post(
            f"{self.base_url}/v1/chat/completions",
            headers=self.headers,
            json=payload,
            timeout=self.timeout,
        )
        if not response.ok:
            raise RuntimeError(
                "POST /v1/chat/completions failed with status "
                f"{response.status_code}: {response.text}"
            )

        data = response.json()
        return data["choices"][0]["message"]["content"]

    def complete(self, prompt: str) -> str:
        """Generate a response for a single user prompt."""

        return self.chat([{"role": "user", "content": prompt}])
