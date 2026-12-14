"""Configuration loading and validation.

The YAML layout is backwards compatible with the original ``config.yaml``; new keys are optional.
Secrets can be supplied through environment variables instead of being stored in the file:

* ``DISCORD_BOT_TOKEN`` overrides ``api_keys.discord_token``.
* Each translation service may set ``api_key_env: SOME_VAR`` to read its key from ``$SOME_VAR``.
"""
from __future__ import annotations

import logging
import os
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator, model_validator

logger = logging.getLogger(__name__)

ChannelType = Literal["standard", "read_only", "write_only"]
READABLE_TYPES = frozenset({"standard", "read_only"})
WRITABLE_TYPES = frozenset({"standard", "write_only"})
PLACEHOLDER_PREFIX = "YOUR_"
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0", "host.docker.internal"})


class ConfigError(Exception):
    """Raised when the configuration file is missing or invalid."""


def _is_placeholder(value: str | None) -> bool:
    return not value or value.strip().upper().startswith(PLACEHOLDER_PREFIX)


class ServiceConfig(BaseModel):
    """One LLM translation backend."""

    model_config = ConfigDict(extra="ignore")

    provider: str = "openai"
    base_url: str | None = None
    model: str | None = None
    api_key: SecretStr | None = None
    api_key_env: str | None = None
    api_version: str | None = None
    deployment_name: str | None = None
    name: str | None = None
    timeout: float = Field(60.0, gt=0, le=600)
    temperature: float = Field(0.3, ge=0, le=2)
    max_tokens: int = Field(4000, ge=64, le=128_000)

    @field_validator("provider", mode="before")
    @classmethod
    def _normalise_provider(cls, value: Any) -> str:
        return str(value or "openai").strip().lower()

    @field_validator("base_url")
    @classmethod
    def _check_url(cls, value: str | None) -> str | None:
        if not value:
            return None
        value = value.strip()
        parsed = urlparse(value)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"base_url must be an http(s) URL, got {value!r}")
        return value

    @model_validator(mode="after")
    def _check_required(self) -> "ServiceConfig":
        if not self.base_url:
            raise ValueError(f"{self.provider}: base_url is required")
        if not (self.model or self.deployment_name):
            raise ValueError(f"{self.provider}: model is required")
        parsed = urlparse(self.base_url)
        if parsed.scheme == "http" and parsed.hostname not in LOCAL_HOSTS and self.resolved_api_key():
            logger.warning("Service %s sends its API key over plain HTTP (%s). Use https.", self.label, self.base_url)
        return self

    def resolved_api_key(self) -> str | None:
        """API key from ``api_key_env`` (preferred) or ``api_key``; placeholders count as missing."""
        if self.api_key_env:
            env_value = os.getenv(self.api_key_env)
            if env_value:
                return env_value
        raw = self.api_key.get_secret_value() if self.api_key else None
        return None if _is_placeholder(raw) else raw

    @property
    def label(self) -> str:
        return self.name or f"{self.provider}:{self.deployment_name or self.model}"

    @property
    def is_ollama(self) -> bool:
        return self.provider == "ollama"


class TranslationServicesConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    primary: ServiceConfig | None = None
    enable_remote_fallback: bool = False
    remote_fallbacks: list[ServiceConfig] = Field(default_factory=list)
    enable_ollama_fallback: bool = False

    @field_validator("remote_fallbacks", mode="before")
    @classmethod
    def _none_to_list(cls, value: Any) -> Any:
        return value or []

    def service_chain(self) -> list[ServiceConfig]:
        """Services in the order they are tried.

        Non-Ollama fallbacks require ``enable_remote_fallback``; Ollama fallbacks are enabled by
        ``enable_ollama_fallback`` (or ``enable_remote_fallback`` for backwards compatibility).
        """
        chain = [self.primary] if self.primary else []
        for svc in self.remote_fallbacks:
            if svc.is_ollama and (self.enable_ollama_fallback or self.enable_remote_fallback):
                chain.append(svc)
            elif not svc.is_ollama and self.enable_remote_fallback:
                chain.append(svc)
        return chain


class Settings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    translation_tone: str = ""
    special_instructions: str = ""
    max_retries: int = Field(2, ge=0, le=10)
    retry_delay: float = Field(3, ge=0, le=120)
    language_separation_threshold: int = Field(1200, ge=1)
    # --- added in 2.0 ---
    max_concurrent_translations: int = Field(4, ge=1, le=64)
    max_input_chars: int = Field(6000, ge=1)
    user_rate_limit_per_minute: int = Field(0, ge=0)  # 0 = unlimited
    message_retention_days: int = Field(90, ge=0)  # 0 = keep forever
    cache_size: int = Field(512, ge=0)
    circuit_breaker_threshold: int = Field(3, ge=1)
    circuit_breaker_cooldown: float = Field(60, ge=0)
    enable_translate_command: bool = True
    log_level: str = "INFO"

    @field_validator("translation_tone", "special_instructions", mode="before")
    @classmethod
    def _none_to_empty(cls, value: Any) -> str:
        return "" if value is None else str(value)

    @field_validator("log_level", mode="before")
    @classmethod
    def _check_level(cls, value: Any) -> str:
        level = str(value or "INFO").upper()
        if level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            raise ValueError(f"invalid log_level {value!r}")
        return level


def _coerce_channel_section(value: Any) -> dict[str, list[int]]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("expected a mapping of language code -> channel id(s)")
    result: dict[str, list[int]] = {}
    for lang, ids in value.items():
        if ids is None:
            continue
        ids = ids if isinstance(ids, list) else [ids]
        try:
            result[str(lang).strip()] = [int(i) for i in ids]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid channel id under language {lang!r}: {ids!r}") from exc
    return result


class ChannelsConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    standard: dict[str, list[int]] = Field(default_factory=dict)
    read_only: dict[str, list[int]] = Field(default_factory=dict)
    write_only: dict[str, list[int]] = Field(default_factory=dict)

    _coerce = field_validator("standard", "read_only", "write_only", mode="before")(
        lambda cls, v: _coerce_channel_section(v)
    )


@dataclass(frozen=True)
class ChannelMap:
    """Resolved channel routing table."""

    language_of: dict[int, str] = field(default_factory=dict)
    type_of: dict[int, ChannelType] = field(default_factory=dict)

    def is_readable(self, channel_id: int) -> bool:
        return self.type_of.get(channel_id) in READABLE_TYPES

    def is_writable(self, channel_id: int) -> bool:
        return self.type_of.get(channel_id) in WRITABLE_TYPES

    def targets_for(self, source_channel_id: int) -> dict[str, list[int]]:
        """Writable channels (grouped by language) that should receive messages from the source."""
        targets: dict[str, list[int]] = defaultdict(list)
        for channel_id, lang in self.language_of.items():
            if channel_id != source_channel_id and self.is_writable(channel_id):
                targets[lang].append(channel_id)
        return dict(targets)


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    api_keys: dict[str, Any] = Field(default_factory=dict)
    channels: ChannelsConfig = Field(default_factory=ChannelsConfig)
    translation_services: TranslationServicesConfig = Field(default_factory=TranslationServicesConfig)
    settings: Settings = Field(default_factory=Settings)

    @field_validator("api_keys", "channels", "translation_services", "settings", mode="before")
    @classmethod
    def _none_to_default(cls, value: Any) -> Any:
        return {} if value is None else value

    def discord_token(self) -> str | None:
        token = os.getenv("DISCORD_BOT_TOKEN") or self.api_keys.get("discord_token")
        token = str(token).strip() if token else None
        return None if _is_placeholder(token) else token

    def channel_map(self) -> ChannelMap:
        language_of: dict[int, str] = {}
        type_of: dict[int, ChannelType] = {}
        for channel_type in ("standard", "read_only", "write_only"):
            for lang, ids in getattr(self.channels, channel_type).items():
                for channel_id in ids:
                    if channel_id in language_of:
                        logger.warning(
                            "Channel %s is configured more than once (%s/%s and %s/%s); the last entry wins.",
                            channel_id, type_of[channel_id], language_of[channel_id], channel_type, lang,
                        )
                    language_of[channel_id] = lang
                    type_of[channel_id] = channel_type  # type: ignore[assignment]
        return ChannelMap(language_of, type_of)


def _format_validation_error(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors():
        location = ".".join(str(part) for part in err["loc"])
        lines.append(f"  - {location}: {err['msg']}")
    return "\n".join(lines)


def load_config(path: str | os.PathLike[str]) -> AppConfig:
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError as exc:
        raise ConfigError(f"Configuration file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Could not parse {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a YAML mapping at the top level")
    try:
        return AppConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration in {path}:\n{_format_validation_error(exc)}") from exc


EXAMPLE_CONFIG: dict[str, Any] = {
    "api_keys": {"discord_token": "YOUR_DISCORD_BOT_TOKEN"},
    "channels": {
        "standard": {"en": [123456789012345678], "zh-TW": [987654321098765432]},
        "read_only": {"ja": [111111111111111111]},
        "write_only": {"ko": [222222222222222222]},
    },
    "translation_services": {
        "primary": {
            "provider": "openai",
            "base_url": "https://openrouter.ai/api/v1",
            "model": "google/gemma-3-27b-it",
            "api_key_env": "OPENROUTER_API_KEY",
            "api_key": "YOUR_OPENROUTER_API_KEY",
        },
        "enable_remote_fallback": False,
        "remote_fallbacks": [
            {
                "provider": "ollama",
                "base_url": "http://localhost:11434",
                "model": "gemma3:4b-it-qat",
                "timeout": 90,
            }
        ],
        "enable_ollama_fallback": False,
    },
    "settings": Settings().model_dump(),
}


def write_secure_yaml(path: str | os.PathLike[str], data: dict[str, Any]) -> None:
    """Atomically write YAML readable only by the current user (the file holds secrets)."""
    path = Path(path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".config-", suffix=".yaml", dir=path.parent or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            yaml.safe_dump(data, fh, allow_unicode=True, sort_keys=False, default_flow_style=False, indent=2)
        try:
            os.chmod(tmp_name, 0o600)
        except OSError:  # pragma: no cover - e.g. some Windows filesystems
            pass
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def write_example_config(path: str | os.PathLike[str]) -> None:
    write_secure_yaml(path, EXAMPLE_CONFIG)
