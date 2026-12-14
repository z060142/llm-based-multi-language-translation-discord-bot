import os
import stat
import sys

import pytest

from translator_bot.config import AppConfig, ConfigError, load_config, write_example_config, write_secure_yaml


def legacy_config():
    """Shape written by the original bot / UI."""
    return {
        "api_keys": {"discord_token": "abc"},
        "channels": {"standard": {"en": [1], "zh-TW": 2}, "read_only": {"ja": [3]}, "write_only": {"ko": [4]}},
        "translation_services": {
            "primary": {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1", "model": "m", "api_key": "k"},
            "enable_remote_fallback": False,
            "remote_fallbacks": [
                {"provider": "openai", "base_url": "https://x/v1", "model": "m2", "api_key": "k2"},
                {"provider": "ollama", "base_url": "http://localhost:11434", "model": "llama3", "api_key": None, "timeout": 90},
            ],
            "enable_ollama_fallback": True,
        },
        "settings": {"translation_tone": None, "special_instructions": "", "max_retries": 2, "retry_delay": 3,
                     "language_separation_threshold": 1200},
    }


def test_legacy_config_loads_and_routes():
    cfg = AppConfig.model_validate(legacy_config())
    channels = cfg.channel_map()
    assert channels.language_of == {1: "en", 2: "zh-TW", 3: "ja", 4: "ko"}
    assert channels.targets_for(1) == {"zh-TW": [2], "ko": [4]}
    assert channels.is_readable(3) and not channels.is_writable(3)
    assert channels.is_writable(4) and not channels.is_readable(4)
    assert cfg.settings.translation_tone == ""


def test_service_chain_gating():
    cfg = AppConfig.model_validate(legacy_config())
    chain = cfg.translation_services.service_chain()
    assert [s.provider for s in chain] == ["openrouter", "ollama"]  # ollama-only fallback works
    cfg.translation_services.enable_remote_fallback = True
    assert [s.provider for s in cfg.translation_services.service_chain()] == ["openrouter", "openai", "ollama"]


def test_secrets_from_environment(monkeypatch):
    data = legacy_config()
    data["api_keys"]["discord_token"] = "YOUR_DISCORD_BOT_TOKEN"
    data["translation_services"]["primary"].update(api_key="YOUR_KEY", api_key_env="MY_LLM_KEY")
    cfg = AppConfig.model_validate(data)
    assert cfg.discord_token() is None
    assert cfg.translation_services.primary.resolved_api_key() is None
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "from-env")
    monkeypatch.setenv("MY_LLM_KEY", "secret")
    assert cfg.discord_token() == "from-env"
    assert cfg.translation_services.primary.resolved_api_key() == "secret"


def test_api_key_not_in_repr():
    cfg = AppConfig.model_validate(legacy_config())
    assert "k2" not in repr(cfg.translation_services.remote_fallbacks[0])


@pytest.mark.parametrize("patch, message", [
    ({"base_url": "ftp://x"}, "base_url"),
    ({"model": None}, "model"),
])
def test_invalid_service(tmp_path, patch, message):
    data = legacy_config()
    data["translation_services"]["primary"].update(patch)
    path = tmp_path / "c.yaml"
    write_secure_yaml(path, data)
    with pytest.raises(ConfigError, match=message):
        load_config(path)


def test_invalid_channel_id(tmp_path):
    data = legacy_config()
    data["channels"]["standard"]["en"] = ["not-a-number"]
    path = tmp_path / "c.yaml"
    write_secure_yaml(path, data)
    with pytest.raises(ConfigError, match="channel id"):
        load_config(path)


def test_example_config_round_trip(tmp_path):
    path = tmp_path / "sub" / "config.yaml"
    write_example_config(path)
    cfg = load_config(path)
    assert cfg.discord_token() is None  # placeholder
    if sys.platform != "win32":
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")
