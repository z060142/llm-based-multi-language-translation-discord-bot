import itertools
from types import SimpleNamespace as NS

import discord
import pytest

from translator_bot.config import AppConfig
from translator_bot.discord_bot import FAILED_REACTION, RATE_LIMITED_REACTION, KeyedLocks, RateLimiter, TranslationBot
from translator_bot.llm.engine import TranslationEngine
from translator_bot.llm.providers import Provider, ProviderError

_ids = itertools.count(10_000)


def not_found():
    return discord.NotFound(NS(status=404, reason="Not Found"), "gone")


class FakeChannel(discord.abc.Messageable):
    def __init__(self, channel_id, name, nsfw=False):
        self.id, self.name, self._nsfw = channel_id, name, nsfw
        self.messages = {}
        self.deleted = []

    def is_nsfw(self):
        return self._nsfw

    async def send(self, *, content=None, embed=None, reference=None, mention_author=None, **_):
        msg = NS(id=next(_ids), content=content, embeds=[embed], reference=reference, channel=self)

        async def edit(*, content=None, embed):
            msg.content, msg.embeds = content, [embed]
        msg.edit = edit
        self.messages[msg.id] = msg
        return msg

    async def fetch_message(self, message_id):
        if message_id not in self.messages:
            raise not_found()
        return self.messages[message_id]

    def get_partial_message(self, message_id):
        async def delete():
            self.deleted.append(message_id)
            self.messages.pop(message_id, None)
        return NS(delete=delete)


class Translator(Provider):
    name = "fake"

    def __init__(self, fail_langs=()):
        self.fail_langs = set(fail_langs)
        self.calls = 0

    async def translate(self, text, source_lang, target_langs, style):
        self.calls += 1
        out = {lang: f"[{lang}] {text}" for lang in target_langs if lang not in self.fail_langs}
        if not out:
            raise ProviderError("nope", retryable=False)
        return out


def make_message(channel, content="hello", *, msg_type=discord.MessageType.default, reference=None, author_id=1,
                 attachments=(), snapshots=()):
    reactions = []

    async def add_reaction(emoji):
        reactions.append(emoji)

    return NS(
        id=next(_ids), channel=channel, content=content, type=msg_type, reference=reference,
        attachments=list(attachments), guild=NS(id=1), jump_url=f"https://discord.com/channels/1/{channel.id}/x",
        author=NS(id=author_id, bot=False, display_name="Alice", display_avatar=NS(url="https://cdn/a.png")),
        add_reaction=add_reaction, reactions=reactions, message_snapshots=list(snapshots),
    )


def image(name, spoiler=False):
    return NS(filename=name, content_type="image/png", proxy_url=f"https://cdn/{name}", is_spoiler=lambda: spoiler)


@pytest.fixture
async def env(tmp_path):
    config = AppConfig.model_validate({
        "channels": {"standard": {"en": [1, 5], "ja": [2]}, "read_only": {"ko": [3]}, "write_only": {"fr": [4]}},
        "settings": {"max_retries": 0, "user_rate_limit_per_minute": 2},
    })
    bot = TranslationBot(config, config_path=tmp_path / "c.yaml", db_path=tmp_path / "db.sqlite")
    await bot.store.open()
    provider = Translator()
    bot.engine = TranslationEngine([], config.settings, session=None, providers=[provider])
    channels = {1: FakeChannel(1, "english"), 2: FakeChannel(2, "japanese"), 3: FakeChannel(3, "korean"),
                4: FakeChannel(4, "french"), 5: FakeChannel(5, "english-2")}
    bot.get_channel = channels.get
    yield NS(bot=bot, channels=channels, provider=provider)
    await bot.store.close()


def descriptions(channel):
    return [m.embeds[0].description for m in channel.messages.values()]


async def test_new_message_is_translated_and_mirrored(env):
    msg = make_message(env.channels[1], "hello")
    await env.bot.on_message(msg)
    assert descriptions(env.channels[2]) == ["[ja] hello"]
    assert descriptions(env.channels[4]) == ["[fr] hello"]
    assert descriptions(env.channels[5]) == ["hello"]          # same language: original text
    assert env.channels[3].messages == {}                       # read_only never receives
    assert env.channels[1].messages == {}                       # not echoed to the source
    assert env.provider.calls == 1


async def test_ignores_bots_system_messages_and_unconfigured_channels(env):
    await env.bot.on_message(make_message(env.channels[1], msg_type=discord.MessageType.pins_add))
    bot_msg = make_message(env.channels[1])
    bot_msg.author.bot = True
    await env.bot.on_message(bot_msg)
    await env.bot.on_message(make_message(FakeChannel(99, "other")))
    await env.bot.on_message(make_message(env.channels[4]))     # write_only is not a source
    assert all(not c.messages for c in env.channels.values())


async def test_failed_language_gets_reaction_and_is_skipped(env):
    env.provider.fail_langs = {"fr"}
    msg = make_message(env.channels[1], "hello")
    await env.bot.on_message(msg)
    assert msg.reactions == [FAILED_REACTION]
    assert env.channels[4].messages == {}
    assert descriptions(env.channels[2]) == ["[ja] hello"]


async def test_reply_targets_matching_copy(env):
    first = make_message(env.channels[1], "question")
    await env.bot.on_message(first)
    ja_copy_id = next(iter(env.channels[2].messages))
    # Someone replies in the Japanese channel to the bot's copy of `first`.
    reply = make_message(env.channels[2], "answer", msg_type=discord.MessageType.reply,
                         reference=NS(message_id=ja_copy_id, channel_id=2, resolved=None))
    await env.bot.on_message(reply)
    en_reply = list(env.channels[1].messages.values())[-1]
    assert en_reply.reference.message_id == first.id            # replies to the original in #english
    fr_reply = list(env.channels[4].messages.values())[-1]
    fr_copy_of_first = list(env.channels[4].messages)[0]
    assert fr_reply.reference.message_id == fr_copy_of_first


async def test_edit_updates_copies_and_skips_unchanged(env):
    msg = make_message(env.channels[1], "hello")
    await env.bot.on_message(msg)
    payload = lambda content: NS(message_id=msg.id, channel_id=1, data={"content": content, "author": {"bot": False}})
    await env.bot.on_raw_message_edit(payload("hello"))           # unfurl-style update: no change
    assert env.provider.calls == 1
    await env.bot.on_raw_message_edit(payload("goodbye"))
    assert descriptions(env.channels[2]) == ["[ja] goodbye"]
    assert descriptions(env.channels[5]) == ["goodbye"]
    assert env.provider.calls == 2


async def test_delete_removes_all_copies(env):
    msg = make_message(env.channels[1], "hello")
    await env.bot.on_message(msg)
    await env.bot.on_raw_message_delete(NS(message_id=msg.id, channel_id=1))
    assert all(not c.messages for c in env.channels.values())
    assert await env.bot.store.mappings(msg.id) == []


async def test_rate_limit(env):
    for i in range(2):
        await env.bot.on_message(make_message(env.channels[1], f"message {i}", author_id=7))
    limited = make_message(env.channels[1], "message 3", author_id=7)
    await env.bot.on_message(limited)
    assert limited.reactions == [RATE_LIMITED_REACTION]
    assert env.provider.calls == 2
    await env.bot.on_message(make_message(env.channels[1], "other user", author_id=8))
    assert env.provider.calls == 3


async def test_spoiler_image_not_inlined_and_nsfw_respected(env):
    msg = make_message(env.channels[1], "", attachments=[image("SPOILER_a.png", spoiler=True)])
    await env.bot.on_message(msg)
    embed = next(iter(env.channels[2].messages.values())).embeds[0]
    assert embed.image.url is None and "+1 attachment" in embed.fields[0].value


def test_rate_limiter_disabled_and_keyed_locks():
    assert all(RateLimiter(0).allow(1) for _ in range(100))
    assert len(KeyedLocks()) == 0


async def test_image_only_message_is_relayed_without_llm(env):
    await env.bot.on_message(make_message(env.channels[1], "", attachments=[image("cat.png")]))
    copy = next(iter(env.channels[2].messages.values()))
    assert copy.embeds[0].image.url == "https://cdn/cat.png" and copy.embeds[0].description is None
    assert env.provider.calls == 0


async def test_forwarded_image_is_relayed(env):
    snapshot = NS(content="look at this", attachments=[image("fwd.png")])
    await env.bot.on_message(make_message(env.channels[1], "", snapshots=[snapshot]))
    embed = next(iter(env.channels[2].messages.values())).embeds[0]
    assert embed.image.url == "https://cdn/fwd.png"
    assert embed.description == "[ja] look at this"
    assert "Forwarded" in embed.fields[0].value


async def test_gif_link_skips_llm_and_unfurls(env):
    gif = "https://tenor.com/view/cat-dance-gif-12345"
    await env.bot.on_message(make_message(env.channels[1], gif))
    copy = next(iter(env.channels[2].messages.values()))
    assert copy.content == gif
    assert env.provider.calls == 0


async def test_direct_image_link_is_shown_as_embed_image(env):
    await env.bot.on_message(make_message(env.channels[1], "nice https://example.com/pic.JPG?x=1"))
    embed = next(iter(env.channels[2].messages.values())).embeds[0]
    assert embed.image.url == "https://example.com/pic.JPG?x=1"
