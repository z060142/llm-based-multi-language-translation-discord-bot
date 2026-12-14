import json

import aiohttp
import openai
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from translator_bot.config import ServiceConfig
from translator_bot.llm.prompt import PromptStyle
from translator_bot.llm.providers import OllamaProvider, OpenAICompatibleProvider, ProviderError


async def test_openai_provider_downgrades_response_format(monkeypatch):
    provider = OpenAICompatibleProvider(ServiceConfig(base_url="https://x/v1", model="m", api_key="k"))
    seen = []

    async def create(**kwargs):
        seen.append(kwargs.get("response_format", {}).get("type"))
        if kwargs.get("response_format", {}).get("type") == "json_schema":
            raise openai.BadRequestError("unsupported", response=_response(400), body=None)
        message = type("M", (), {"content": '{"ja": "こんにちは"}'})
        choice = type("C", (), {"message": message, "finish_reason": "stop"})
        return type("R", (), {"choices": [choice]})

    monkeypatch.setattr(provider.client.chat.completions, "create", create)
    assert await provider.translate("hi", "en", ["ja"], PromptStyle()) == {"ja": "こんにちは"}
    assert await provider.translate("hi", "en", ["ja"], PromptStyle()) == {"ja": "こんにちは"}
    assert seen == ["json_schema", "json_object", "json_object"]  # downgrade is remembered
    await provider.aclose()


async def test_openai_auth_error_is_not_retryable(monkeypatch):
    provider = OpenAICompatibleProvider(ServiceConfig(base_url="https://x/v1", model="m", api_key="k"))

    async def create(**kwargs):
        raise openai.AuthenticationError("bad key", response=_response(401), body=None)

    monkeypatch.setattr(provider.client.chat.completions, "create", create)
    with pytest.raises(ProviderError) as info:
        await provider.translate("hi", "en", ["ja"], PromptStyle())
    assert info.value.retryable is False
    await provider.aclose()


def _response(status):
    """Build an HTTP response object for the installed openai SDK (httpx or its successor)."""
    try:
        import httpx2 as http
    except ImportError:  # openai < 3
        import httpx as http
    return http.Response(status, request=http.Request("POST", "https://x/v1/chat/completions"))


@pytest.fixture
async def ollama_server():
    requests = []

    async def chat(request):
        body = await request.json()
        requests.append(body)
        if isinstance(body["format"], dict):
            return web.Response(status=400, text='{"error": "invalid format"}')
        return web.json_response({"message": {"content": json.dumps({"ja": "やあ"})}})

    app = web.Application()
    app.router.add_post("/api/chat", chat)
    server = TestServer(app)
    await server.start_server()
    yield server, requests
    await server.close()


async def test_ollama_provider_falls_back_to_plain_json(ollama_server):
    server, requests = ollama_server
    async with aiohttp.ClientSession() as session:
        provider = OllamaProvider(ServiceConfig(provider="ollama", base_url=str(server.make_url("/")), model="llama3"), session)
        assert await provider.translate("hi", "en", ["ja"], PromptStyle()) == {"ja": "やあ"}
    assert isinstance(requests[0]["format"], dict) and requests[1]["format"] == "json"


async def test_ollama_connection_error_is_provider_error():
    async with aiohttp.ClientSession() as session:
        provider = OllamaProvider(ServiceConfig(provider="ollama", base_url="http://127.0.0.1:9", model="m", timeout=2), session)
        with pytest.raises(ProviderError):
            await provider.translate("hi", "en", ["ja"], PromptStyle())
