import asyncio


from translator_bot.config import Settings
from translator_bot.llm.engine import TranslationEngine
from translator_bot.llm.providers import Provider, ProviderError


class FakeProvider(Provider):
    def __init__(self, name, behaviour):
        self.name = name
        self.behaviour = behaviour  # callable(langs) -> dict | raises
        self.calls = []

    async def translate(self, text, source_lang, target_langs, style):
        self.calls.append(list(target_langs))
        return self.behaviour(target_langs)


def make_engine(*providers, **settings):
    base = dict(max_retries=0, retry_delay=0, circuit_breaker_threshold=2, circuit_breaker_cooldown=60)
    base.update(settings)
    return TranslationEngine([], Settings(**base), session=None, providers=list(providers))


def fail(retryable=True):
    def _raise(langs):
        raise ProviderError("boom", retryable=retryable)
    return _raise


async def test_partial_result_falls_back_for_missing_languages():
    primary = FakeProvider("p", lambda langs: {"en": "E"} if "en" in langs else (_ for _ in ()).throw(ProviderError("x")))
    fallback = FakeProvider("f", lambda langs: {lang: lang.upper() for lang in langs})
    result = await make_engine(primary, fallback).translate("hola", "es", ["en", "ja"])
    assert result.translations == {"en": "E", "ja": "JA"} and result.complete
    assert fallback.calls == [["ja"]]


async def test_all_fail_reports_failed_languages():
    result = await make_engine(FakeProvider("p", fail())).translate("hola", "es", ["en"])
    assert result.translations == {} and result.failed == ["en"]


async def test_retries_only_retryable_errors():
    flaky = FakeProvider("p", fail(retryable=True))
    await make_engine(flaky, max_retries=2).translate("a", "es", ["en"])
    assert len(flaky.calls) == 3
    fatal = FakeProvider("p", fail(retryable=False))
    await make_engine(fatal, max_retries=2).translate("a", "es", ["en"])
    assert len(fatal.calls) == 1


async def test_circuit_breaker_skips_failing_service():
    bad = FakeProvider("bad", fail(retryable=False))
    good = FakeProvider("good", lambda langs: {lang: "ok" for lang in langs})
    engine = make_engine(bad, good, cache_size=0)
    for _ in range(3):
        await engine.translate("a", "es", ["en"])
    assert len(bad.calls) == 2  # opened after 2 failures
    assert engine.status()[0]["healthy"] is False


async def test_cache_avoids_repeat_calls():
    provider = FakeProvider("p", lambda langs: {lang: "x" for lang in langs})
    engine = make_engine(provider)
    await engine.translate("same", "es", ["en"])
    await engine.translate("same", "es", ["en"])
    assert len(provider.calls) == 1 and engine.cache_stats["hits"] == 1


async def test_long_text_translates_languages_separately_in_parallel():
    active, peak = 0, 0

    class Slow(Provider):
        name = "slow"

        def __init__(self):
            pass

        async def translate(self, text, source_lang, target_langs, style):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            assert len(target_langs) == 1
            return {target_langs[0]: "t"}

    engine = make_engine(Slow(), language_separation_threshold=5)
    result = await engine.translate("long enough text", "en", ["ja", "ko", "fr"])
    assert set(result.translations) == {"ja", "ko", "fr"} and peak > 1


async def test_empty_input_and_unexpected_exceptions():
    assert (await make_engine().translate("  ", "en", ["ja"])).translations == {}
    buggy = FakeProvider("p", lambda langs: 1 / 0)
    result = await make_engine(buggy).translate("x", "en", ["ja"])
    assert result.failed == ["ja"]
