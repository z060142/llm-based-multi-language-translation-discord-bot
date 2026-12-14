"""Translation engine: provider chain with retries, circuit breaking, caching and concurrency limits."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import random
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import aiohttp

from ..config import ServiceConfig, Settings
from ..text import effective_length, truncate
from .prompt import PromptStyle
from .providers import Provider, ProviderError, create_provider

logger = logging.getLogger(__name__)

MAX_BACKOFF_SECONDS = 60.0


@dataclass
class TranslationResult:
    translations: dict[str, str] = field(default_factory=dict)
    failed: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.failed


class _LRUCache:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._data: OrderedDict[str, str] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> str | None:
        if key in self._data:
            self._data.move_to_end(key)
            self.hits += 1
            return self._data[key]
        self.misses += 1
        return None

    def put(self, key: str, value: str) -> None:
        if self.capacity <= 0:
            return
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self.capacity:
            self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)


@dataclass
class _Breaker:
    threshold: int
    cooldown: float
    failures: int = 0
    open_until: float = 0.0

    def is_open(self, now: float) -> bool:
        return now < self.open_until

    def record_success(self) -> None:
        self.failures = 0
        self.open_until = 0.0

    def record_failure(self, now: float) -> None:
        self.failures += 1
        if self.failures >= self.threshold:
            self.open_until = now + self.cooldown


class TranslationEngine:
    def __init__(self, services: list[ServiceConfig], settings: Settings, session: aiohttp.ClientSession, *,
                 providers: list[Provider] | None = None) -> None:
        self.settings = settings
        self.style = PromptStyle(settings.translation_tone, settings.special_instructions)
        if providers is None:
            providers = []
            for cfg in services:
                try:
                    providers.append(create_provider(cfg, session))
                except Exception as exc:  # misconfigured service must not take the bot down
                    logger.error("Could not initialise translation service %s: %s", cfg.label, exc)
        self.providers = providers
        self._breakers = [_Breaker(settings.circuit_breaker_threshold, settings.circuit_breaker_cooldown) for _ in providers]
        self._semaphore = asyncio.Semaphore(settings.max_concurrent_translations)
        self._cache = _LRUCache(settings.cache_size)
        logger.info("Translation chain: %s", [p.name for p in providers] or "(empty)")

    # --- public API ---------------------------------------------------------------------------

    @property
    def available(self) -> bool:
        return bool(self.providers)

    async def translate(self, text: str, source_lang: str, target_langs: list[str]) -> TranslationResult:
        targets = list(dict.fromkeys(lang for lang in target_langs if lang))
        if not text or not text.strip() or not targets:
            return TranslationResult()
        text = truncate(text, self.settings.max_input_chars)

        translations: dict[str, str] = {}
        pending = []
        for lang in targets:
            cached = self._cache.get(self._cache_key(text, source_lang, lang))
            if cached is not None:
                translations[lang] = cached
            else:
                pending.append(lang)

        if pending and self.providers:
            if len(pending) > 1 and effective_length(text) > self.settings.language_separation_threshold:
                logger.info("Long text: translating %d languages separately and in parallel.", len(pending))
                parts = await asyncio.gather(*(self._translate_via_chain(text, source_lang, [lang]) for lang in pending))
                fresh = {k: v for part in parts for k, v in part.items()}
            else:
                fresh = await self._translate_via_chain(text, source_lang, pending)
            for lang, value in fresh.items():
                self._cache.put(self._cache_key(text, source_lang, lang), value)
            translations.update(fresh)

        failed = [lang for lang in targets if lang not in translations]
        if failed:
            logger.error("Translation failed for languages %s", failed)
        return TranslationResult(translations, failed)

    def status(self) -> list[dict]:
        now = time.monotonic()
        return [
            {
                "name": provider.name,
                "healthy": not breaker.is_open(now),
                "consecutive_failures": breaker.failures,
                "cooldown_remaining": max(0.0, breaker.open_until - now),
            }
            for provider, breaker in zip(self.providers, self._breakers)
        ]

    @property
    def cache_stats(self) -> dict[str, int]:
        return {"size": len(self._cache), "hits": self._cache.hits, "misses": self._cache.misses}

    async def aclose(self) -> None:
        await asyncio.gather(*(p.aclose() for p in self.providers), return_exceptions=True)

    # --- internals ----------------------------------------------------------------------------

    def _cache_key(self, text: str, source_lang: str, target_lang: str) -> str:
        return hashlib.sha256(f"{source_lang}\x00{target_lang}\x00{text}".encode()).hexdigest()

    async def _translate_via_chain(self, text: str, source_lang: str, langs: list[str]) -> dict[str, str]:
        results: dict[str, str] = {}
        remaining = list(langs)
        now = time.monotonic()
        # If every service is cooling down, try them anyway rather than failing outright.
        all_open = all(b.is_open(now) for b in self._breakers)
        for provider, breaker in zip(self.providers, self._breakers):
            if not remaining:
                break
            if breaker.is_open(now) and not all_open:
                logger.debug("Skipping %s (circuit open)", provider.name)
                continue
            try:
                partial = await self._call_with_retries(provider, text, source_lang, remaining)
            except ProviderError as exc:
                breaker.record_failure(time.monotonic())
                logger.warning("Service %s failed for %s: %s", provider.name, remaining, exc)
                continue
            breaker.record_success()
            results.update(partial)
            remaining = [lang for lang in remaining if lang not in results]
            if remaining:
                logger.warning("Service %s did not return %s; trying the next service.", provider.name, remaining)
        return results

    async def _call_with_retries(self, provider: Provider, text: str, source_lang: str, langs: list[str]) -> dict[str, str]:
        attempts = self.settings.max_retries + 1
        for attempt in range(attempts):
            try:
                async with self._semaphore:
                    return await provider.translate(text, source_lang, langs, self.style)
            except ProviderError as exc:
                if not exc.retryable or attempt == attempts - 1:
                    raise
                delay = min(MAX_BACKOFF_SECONDS, self.settings.retry_delay * (2 ** attempt)) * random.uniform(0.8, 1.2)
                logger.info("%s attempt %d/%d failed (%s); retrying in %.1fs", provider.name, attempt + 1, attempts, exc, delay)
                await asyncio.sleep(delay)
            except Exception as exc:  # unexpected bug in a provider: don't retry, don't crash
                logger.exception("Unexpected error from %s", provider.name)
                raise ProviderError(str(exc), retryable=False) from exc
        raise ProviderError("no attempts made")  # pragma: no cover
