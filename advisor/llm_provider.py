"""Environment-configured LLM provider abstraction with fallback and timeouts."""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import httpx
from dotenv import load_dotenv

logger = logging.getLogger("logpulse.advisor.llm")

PROVIDER_BASE_URLS: Dict[str, str] = {
    "groq": "https://api.groq.com/openai/v1",
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
}


class LLMProviderError(RuntimeError):
    """Raised when an LLM completion attempt fails or times out."""


@dataclass
class LLMCompletionResult:
    content: str
    provider: str
    model_used: str


class BaseLLMProvider(ABC):
    """Abstract LLM completion provider."""

    provider_name: str

    @abstractmethod
    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 1200,
    ) -> LLMCompletionResult:
        """Generate a JSON text completion from structured prompts."""


class OpenAICompatibleLLMProvider(BaseLLMProvider):
    """OpenAI-compatible REST provider supporting Groq, OpenAI, OpenRouter, and Ollama."""

    def __init__(
        self,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ) -> None:
        env_path = Path(__file__).resolve().parents[1] / ".env"
        if env_path.exists():
            load_dotenv(env_path, override=False)

        self.provider_name = (provider or os.getenv("LLM_PROVIDER", "groq")).strip().lower()
        self.api_key = api_key if api_key is not None else os.getenv("LLM_API_KEY", "").strip()
        self.model = (model or os.getenv("LLM_MODEL", "openai/gpt-oss-120b")).strip()
        self.fallback_model = (
            fallback_model or os.getenv("LLM_FALLBACK_MODEL", "openai/gpt-oss-20b")
        ).strip()
        self.base_url = (
            base_url
            or os.getenv("LLM_BASE_URL")
            or PROVIDER_BASE_URLS.get(self.provider_name, PROVIDER_BASE_URLS["openai"])
        ).rstrip("/")
        self.timeout_seconds = float(
            timeout_seconds if timeout_seconds is not None else os.getenv("LLM_TIMEOUT_SECONDS", "20")
        )

    def _call_model(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        if self.provider_name != "ollama" and not self.api_key:
            raise LLMProviderError(f"LLM_API_KEY is not configured for provider {self.provider_name!r}.")

        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.TimeoutException as exc:
            raise LLMProviderError(f"LLM request timed out after {self.timeout_seconds}s on {model_id}.") from exc
        except httpx.HTTPError as exc:
            raise LLMProviderError(f"LLM HTTP error on {model_id}: {exc}") from exc
        except ValueError as exc:
            raise LLMProviderError(f"Invalid JSON envelope from LLM endpoint on {model_id}.") from exc

        try:
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMProviderError(f"Unexpected completion structure from {self.provider_name}: {data}") from exc

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 1200,
    ) -> LLMCompletionResult:
        models_to_try = [m for m in (self.model, self.fallback_model) if m]
        last_err: Optional[Exception] = None
        for idx, model_id in enumerate(dict.fromkeys(models_to_try)):
            try:
                content = self._call_model(
                    model_id=model_id,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return LLMCompletionResult(
                    content=content,
                    provider=self.provider_name,
                    model_used=model_id,
                )
            except LLMProviderError as exc:
                last_err = exc
                if idx == 0 and len(models_to_try) > 1:
                    logger.warning("Primary LLM model '%s' failed (%s); trying fallback...", model_id, exc)
        raise LLMProviderError(str(last_err or "All configured LLM models failed."))


class MockLLMProvider(BaseLLMProvider):
    """Deterministic test provider returning caller-supplied JSON or simulating errors."""

    def __init__(self, canned_json: Optional[str] = None, raise_error: Optional[Exception] = None) -> None:
        self.provider_name = "mock"
        self.canned_json = canned_json
        self.raise_error = raise_error

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 1200,
    ) -> LLMCompletionResult:
        if self.raise_error is not None:
            raise LLMProviderError(str(self.raise_error)) from self.raise_error
        return LLMCompletionResult(
            content=self.canned_json or "{}",
            provider="mock",
            model_used="mock-json-model",
        )
