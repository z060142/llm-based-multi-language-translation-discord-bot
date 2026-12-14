"""LLM backends. Each provider performs a single attempt; retries/fallback live in the engine."""
from __future__ import annotations

import asyncio
import json
import logging
from abc import ABC, abstractmethod

import aiohttp
import openai
from openai import AsyncAzureOpenAI, AsyncOpenAI

from ..config import ServiceConfig
from .prompt import PromptStyle, build_messages, parse_translations, response_schema

logger = logging.getLogger(__name__)

DEFAULT_AZURE_API_VERSION = "2024-10-21"


class ProviderError(Exception):
    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


class Provider(ABC):
    def __init__(self, config: ServiceConfig) -> None:
        self.config = config
        self.name = config.label

    @abstractmethod
    async def translate(self, text: str, source_lang: str, target_langs: list[str], style: PromptStyle) -> dict[str, str]:
        """Return the translations that succeeded (possibly a subset). Raise ProviderError on failure."""

    async def aclose(self) -> None:  # pragma: no cover - trivial
        return None


class OpenAICompatibleProvider(Provider):
    """Any OpenAI-compatible Chat Completions API (OpenAI, OpenRouter, Azure, vLLM, LM Studio, ...)."""

    # Structured-output modes, best first. A backend that rejects one is downgraded permanently.
    _MODES = ("json_schema", "json_object", "none")

    def __init__(self, config: ServiceConfig) -> None:
        super().__init__(config)
        api_key = config.resolved_api_key()
        if config.provider == "azure":
            if not api_key:
                raise ValueError(f"{self.name}: Azure requires an API key")
            self.client: AsyncOpenAI = AsyncAzureOpenAI(
                azure_endpoint=config.base_url,
                api_key=api_key,
                api_version=config.api_version or DEFAULT_AZURE_API_VERSION,
                timeout=config.timeout,
                max_retries=0,
            )
            self.model = config.deployment_name or config.model
        else:
            if not api_key:
                logger.warning("%s has no API key configured; assuming a local server that needs none.", self.name)
            self.client = AsyncOpenAI(
                base_url=config.base_url, api_key=api_key or "not-needed", timeout=config.timeout, max_retries=0
            )
            self.model = config.model
        self._mode_index = 0

    def _response_format(self, target_langs: list[str]) -> dict | None:
        mode = self._MODES[self._mode_index]
        if mode == "json_schema":
            return {
                "type": "json_schema",
                "json_schema": {"name": "translations", "strict": True, "schema": response_schema(target_langs)},
            }
        if mode == "json_object":
            return {"type": "json_object"}
        return None

    async def translate(self, text, source_lang, target_langs, style):
        messages = build_messages(text, source_lang, target_langs, style)
        while True:
            kwargs = dict(
                model=self.model,
                messages=messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            response_format = self._response_format(target_langs)
            if response_format:
                kwargs["response_format"] = response_format
            try:
                response = await self.client.chat.completions.create(**kwargs)
            except openai.BadRequestError as exc:
                # Most likely the backend does not support this response_format: downgrade and retry.
                if self._mode_index < len(self._MODES) - 1:
                    self._mode_index += 1
                    logger.info("%s rejected the request (%s); falling back to response mode '%s'.",
                                self.name, exc.status_code, self._MODES[self._mode_index])
                    continue
                raise ProviderError(f"bad request: {exc}", retryable=False) from exc
            except (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError) as exc:
                raise ProviderError(f"{type(exc).__name__}: {exc}", retryable=False) from exc
            except (openai.APITimeoutError, openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError) as exc:
                raise ProviderError(f"{type(exc).__name__}: {exc}") from exc
            except openai.APIError as exc:
                raise ProviderError(f"{type(exc).__name__}: {exc}") from exc
            break

        if not response.choices:
            raise ProviderError("response contained no choices")
        choice = response.choices[0]
        if choice.finish_reason == "length":
            logger.warning("%s: output was truncated (max_tokens=%s).", self.name, self.config.max_tokens)
        result = parse_translations(choice.message.content, target_langs)
        if not result:
            raise ProviderError("response did not contain any requested translation")
        return result

    async def aclose(self) -> None:
        await self.client.close()


class OllamaProvider(Provider):
    """Native Ollama /api/chat endpoint with structured output (JSON Schema, falling back to 'json')."""

    def __init__(self, config: ServiceConfig, session: aiohttp.ClientSession) -> None:
        super().__init__(config)
        self.session = session
        self.endpoint = f"{config.base_url.rstrip('/')}/api/chat"
        self._use_schema = True

    async def translate(self, text, source_lang, target_langs, style):
        payload = {
            "model": self.config.model,
            "messages": build_messages(text, source_lang, target_langs, style),
            "stream": False,
            "options": {"temperature": self.config.temperature, "num_predict": self.config.max_tokens},
        }
        timeout = aiohttp.ClientTimeout(total=self.config.timeout)
        while True:
            payload["format"] = response_schema(target_langs) if self._use_schema else "json"
            try:
                async with self.session.post(self.endpoint, json=payload, timeout=timeout) as resp:
                    body = await resp.text()
                    status = resp.status
            except asyncio.TimeoutError as exc:
                raise ProviderError(f"timed out after {self.config.timeout}s") from exc
            except aiohttp.ClientError as exc:
                raise ProviderError(f"connection error: {exc}") from exc
            if status in (400, 500) and self._use_schema and "format" in body.lower():
                self._use_schema = False  # Older Ollama: only format="json" is supported
                continue
            break

        if status == 404:
            raise ProviderError(f"model or endpoint not found: {body[:200]}", retryable=False)
        if status != 200:
            raise ProviderError(f"HTTP {status}: {body[:200]}", retryable=status >= 500 or status == 429)
        try:
            content = json.loads(body).get("message", {}).get("content")
        except (json.JSONDecodeError, AttributeError):
            content = body
        result = parse_translations(content, target_langs)
        if not result:
            raise ProviderError("response did not contain any requested translation")
        return result


def create_provider(config: ServiceConfig, session: aiohttp.ClientSession) -> Provider:
    if config.is_ollama:
        return OllamaProvider(config, session)
    return OpenAICompatibleProvider(config)
