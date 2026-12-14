"""Discord client: relays, translates, edits and deletes mirrored messages."""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import aiohttp
import discord
from discord import app_commands

from .config import AppConfig, ChannelMap, ConfigError, load_config
from .formatting import build_embed, original_author_from_embed, unfurl_content
from .llm import TranslationEngine, TranslationResult
from .llm.prompt import AUTO_DETECT
from .store import Mapping, MessageStore
from .text import content_hash, fit_embed_description, needs_translation

logger = logging.getLogger(__name__)

TRANSLATABLE_TYPES = frozenset({discord.MessageType.default, discord.MessageType.reply})
FAILED_REACTION = "⚠️"
RATE_LIMITED_REACTION = "⏳"
PRUNE_INTERVAL_SECONDS = 24 * 3600
ENGINE_DRAIN_SECONDS = 120


class KeyedLocks:
    """One asyncio.Lock per key, created on demand and discarded when unused."""

    def __init__(self) -> None:
        self._entries: dict[int, list] = {}

    @asynccontextmanager
    async def __call__(self, key: int):
        entry = self._entries.setdefault(key, [asyncio.Lock(), 0])
        entry[1] += 1
        try:
            async with entry[0]:
                yield
        finally:
            entry[1] -= 1
            if entry[1] == 0:
                self._entries.pop(key, None)

    def __len__(self) -> int:
        return len(self._entries)


class RateLimiter:
    """Per-user token bucket: ``per_minute`` messages, refilled continuously. 0 disables it."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._buckets: dict[int, tuple[float, float]] = {}

    def allow(self, user_id: int) -> bool:
        if self.per_minute <= 0:
            return True
        now = time.monotonic()
        tokens, last = self._buckets.get(user_id, (float(self.per_minute), now))
        tokens = min(self.per_minute, tokens + (now - last) * self.per_minute / 60)
        if tokens < 1:
            self._buckets[user_id] = (tokens, now)
            return False
        self._buckets[user_id] = (tokens - 1, now)
        if len(self._buckets) > 10_000:  # bound memory
            self._buckets.pop(next(iter(self._buckets)))
        return True


@dataclass(frozen=True)
class MessagePayload:
    """What to relay: the message's own content, or the forwarded message's content."""

    content: str
    attachments: list
    forwarded: bool = False


def message_payload(message: discord.Message) -> MessagePayload:
    snapshots = getattr(message, "message_snapshots", None) or []
    if snapshots and not message.content and not message.attachments:
        snapshot = snapshots[0]
        return MessagePayload(snapshot.content or "", list(snapshot.attachments or []), forwarded=True)
    return MessagePayload(message.content or "", list(message.attachments))


@dataclass(frozen=True)
class ReplyContext:
    origin_id: int
    origin_channel_id: int | None
    author: str | None
    jump_url: str


class TranslationBot(discord.Client):
    def __init__(self, config: AppConfig, *, config_path: str | Path, db_path: str | Path) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents, allowed_mentions=discord.AllowedMentions.none())
        self.config_path = Path(config_path)
        self.store = MessageStore(str(db_path))
        self.tree = app_commands.CommandTree(self)
        self.engine: TranslationEngine | None = None
        self._http: aiohttp.ClientSession | None = None
        self._locks = KeyedLocks()
        self._background: set[asyncio.Task] = set()
        self._apply_config(config)

    # --- lifecycle ----------------------------------------------------------------------------

    def _apply_config(self, config: AppConfig) -> None:
        self.config = config
        self.channels: ChannelMap = config.channel_map()
        self.rate_limiter = RateLimiter(config.settings.user_rate_limit_per_minute)
        logging.getLogger("translator_bot").setLevel(config.settings.log_level)

    def _build_engine(self) -> TranslationEngine:
        assert self._http is not None
        return TranslationEngine(self.config.translation_services.service_chain(), self.config.settings, self._http)

    async def setup_hook(self) -> None:
        await self.store.open()
        self._http = aiohttp.ClientSession()
        self.engine = self._build_engine()
        if not self.engine.available:
            logger.error("No usable translation service is configured; messages will only be mirrored.")
        self._register_commands()
        try:
            await self.tree.sync()
        except discord.HTTPException as exc:
            logger.warning("Could not sync application commands: %s", exc)
        self._spawn(self._prune_loop())
        logger.info("Watching %d readable channel(s).", sum(1 for c in self.channels.type_of if self.channels.is_readable(c)))

    async def close(self) -> None:
        for task in list(self._background):
            task.cancel()
        await super().close()
        if self.engine:
            await self.engine.aclose()
        if self._http:
            await self._http.close()
        await self.store.close()
        logger.info("Bot shut down.")

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _prune_loop(self) -> None:
        while True:
            try:
                removed = await self.store.prune(self.config.settings.message_retention_days)
                if removed:
                    logger.info("Pruned %d old message mapping(s).", removed)
            except Exception:
                logger.exception("Pruning old message mappings failed")
            await asyncio.sleep(PRUNE_INTERVAL_SECONDS)

    async def reload_config(self) -> str:
        """Reload config.yaml without restarting. Raises ConfigError if the file is invalid."""
        new_config = load_config(self.config_path)
        old_engine = self.engine
        self._apply_config(new_config)
        self.engine = self._build_engine()
        if old_engine:
            async def _drain():
                await asyncio.sleep(ENGINE_DRAIN_SECONDS)  # let in-flight requests finish
                await old_engine.aclose()
            self._spawn(_drain())
        return f"Reloaded: {len(self.channels.language_of)} channel(s), {len(self.engine.providers)} service(s)."

    async def on_ready(self) -> None:
        logger.info("Logged in as %s (ID: %s)", self.user, self.user.id if self.user else "?")

    # --- new messages -------------------------------------------------------------------------

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot or message.type not in TRANSLATABLE_TYPES:
            return
        if not self.channels.is_readable(message.channel.id):
            return
        payload = message_payload(message)
        if not payload.content and not payload.attachments:
            return
        if not self.rate_limiter.allow(message.author.id):
            logger.info("Rate limit hit by user %s", message.author.id)
            await self._react(message, RATE_LIMITED_REACTION)
            return
        async with self._locks(message.id):
            await self._relay_new(message, payload)

    async def _relay_new(self, message: discord.Message, payload: MessagePayload) -> None:
        source_lang = self.channels.language_of[message.channel.id]
        targets = self.channels.targets_for(message.channel.id)
        if not targets:
            return
        translate_langs = [lang for lang in targets if lang != source_lang]

        content = payload.content
        result = TranslationResult()
        if not needs_translation(content):
            # Links / emoji / mentions only: nothing for the LLM to do, relay as-is.
            result = TranslationResult({lang: content for lang in translate_langs} if content.strip() else {})
        elif translate_langs and self.engine:
            logger.info("Translating message %s (%s -> %s)", message.id, source_lang, translate_langs)
            result = await self.engine.translate(content, source_lang, translate_langs)
            if result.failed:
                await self._react(message, FAILED_REACTION)

        texts: dict[str, str] = {}
        for lang in targets:
            if lang == source_lang:
                texts[lang] = content
            elif lang in result.translations:
                texts[lang] = result.translations[lang]
            elif payload.attachments:
                texts[lang] = ""

        reply = await self._reply_context(message)
        sends = [
            self._send_copy(message, payload, channel_id, lang, texts[lang], source_lang, reply)
            for lang, channel_ids in targets.items() if lang in texts
            for channel_id in channel_ids
        ]
        mappings = [m for m in await asyncio.gather(*sends) if m]
        await self.store.record(message.id, message.channel.id, mappings,
                                message.content if result.complete else None)
        logger.info("Relayed message %s to %d channel(s).", message.id, len(mappings))

    async def _send_copy(self, message: discord.Message, payload: MessagePayload, channel_id: int, lang: str, text: str,
                         source_lang: str, reply: ReplyContext | None) -> Mapping | None:
        channel = self.get_channel(channel_id)
        if not isinstance(channel, discord.abc.Messageable):
            logger.warning("Target channel %s not found or not messageable.", channel_id)
            return None
        source_nsfw = getattr(message.channel, "is_nsfw", lambda: False)()
        target_nsfw = getattr(channel, "is_nsfw", lambda: False)()
        show_media = target_nsfw or not source_nsfw

        reference, reply_link = None, None
        if reply:
            counterpart = await self._counterpart(reply, channel_id)
            if counterpart:
                reference = discord.MessageReference(message_id=counterpart, channel_id=channel_id, fail_if_not_exists=False)
            else:
                reply_link = f"↪ [Replying to {reply.author or 'a message'}]({reply.jump_url})"

        embed = build_embed(
            text=text,
            author_name=message.author.display_name,
            author_icon=message.author.display_avatar.url,
            source_channel_name=getattr(message.channel, "name", "?"),
            source_lang=source_lang,
            jump_url=message.jump_url,
            attachments=payload.attachments,
            reply_link=reply_link,
            show_media=show_media,
            forwarded=payload.forwarded,
        )
        try:
            sent = await channel.send(content=unfurl_content(text) if show_media else None,
                                      embed=embed, reference=reference, mention_author=False)
        except discord.Forbidden:
            logger.error("Missing permission to send in channel %s.", channel_id)
            return None
        except discord.HTTPException as exc:
            logger.error("Failed to send to channel %s: %s", channel_id, exc)
            return None
        return Mapping(lang, channel_id, sent.id)

    async def _reply_context(self, message: discord.Message) -> ReplyContext | None:
        ref = message.reference
        if not ref or not ref.message_id or message.type != discord.MessageType.reply:
            return None
        replied_channel_id = ref.channel_id or message.channel.id
        author = None
        if isinstance(ref.resolved, discord.Message):
            author = original_author_from_embed(ref.resolved) if ref.resolved.author.bot else ref.resolved.author.display_name
        origin = await self.store.original_of(ref.message_id)
        origin_id, origin_channel = origin if origin else (ref.message_id, replied_channel_id)
        guild_id = message.guild.id if message.guild else "@me"
        return ReplyContext(origin_id, origin_channel, author,
                            f"https://discord.com/channels/{guild_id}/{replied_channel_id}/{ref.message_id}")

    async def _counterpart(self, reply: ReplyContext, channel_id: int) -> int | None:
        if reply.origin_channel_id == channel_id:
            return reply.origin_id
        return await self.store.copy_in_channel(reply.origin_id, channel_id)

    # --- edits --------------------------------------------------------------------------------

    async def on_raw_message_edit(self, payload: discord.RawMessageUpdateEvent) -> None:
        if not self.channels.is_readable(payload.channel_id):
            return
        content = payload.data.get("content")
        if content is None or payload.data.get("author", {}).get("bot"):
            return
        async with self._locks(payload.message_id):
            await self._relay_edit(payload.message_id, payload.channel_id, content)

    async def _relay_edit(self, message_id: int, channel_id: int, content: str) -> None:
        mappings = await self.store.mappings(message_id)
        if not mappings:
            return
        if await self.store.content_hash(message_id) == content_hash(content):
            return  # embed unfurl / pin / flag change: text is unchanged
        source_lang = self.channels.language_of[channel_id]
        langs = sorted({m.language for m in mappings if m.language != source_lang})

        texts = {source_lang: content}
        complete = True
        if langs:
            if not needs_translation(content):
                texts.update({lang: content for lang in langs})
            elif self.engine:
                result = await self.engine.translate(content, source_lang, langs)
                texts.update(result.translations)
                complete = result.complete
        await asyncio.gather(*(self._edit_copy(message_id, m, texts[m.language]) for m in mappings if m.language in texts))
        # Only remember the new text if everything was updated, so a failed language is retried next time.
        if complete:
            await self.store.set_content(message_id, content)
        logger.info("Updated copies of edited message %s.", message_id)

    async def _edit_copy(self, original_id: int, mapping: Mapping, text: str) -> None:
        channel = self.get_channel(mapping.channel_id)
        if not isinstance(channel, discord.abc.Messageable):
            await self.store.remove_mapping(original_id, mapping.channel_id)
            return
        try:
            copy = await channel.fetch_message(mapping.message_id)
            if not copy.embeds:
                return
            embed = copy.embeds[0].copy()
            embed.description = fit_embed_description(text)
            # Only copies that were relayed as link previews carry content; keep those links in sync.
            await copy.edit(content=unfurl_content(text) if copy.content else None, embed=embed)
        except discord.NotFound:
            await self.store.remove_mapping(original_id, mapping.channel_id)
        except discord.HTTPException as exc:
            logger.error("Failed to edit copy %s in channel %s: %s", mapping.message_id, mapping.channel_id, exc)

    # --- deletes ------------------------------------------------------------------------------

    async def on_raw_message_delete(self, payload: discord.RawMessageDeleteEvent) -> None:
        if payload.channel_id in self.channels.language_of:
            async with self._locks(payload.message_id):
                await self._delete_copies([payload.message_id])

    async def on_raw_bulk_message_delete(self, payload: discord.RawBulkMessageDeleteEvent) -> None:
        if payload.channel_id in self.channels.language_of:
            await self._delete_copies(sorted(payload.message_ids))

    async def _delete_copies(self, message_ids: list[int]) -> None:
        copies = await self.store.forget(message_ids)

        async def _delete(mapping: Mapping) -> None:
            channel = self.get_channel(mapping.channel_id)
            if not isinstance(channel, discord.abc.Messageable):
                return
            try:
                await channel.get_partial_message(mapping.message_id).delete()
            except discord.NotFound:
                pass
            except discord.HTTPException as exc:
                logger.error("Failed to delete copy %s: %s", mapping.message_id, exc)

        await asyncio.gather(*(_delete(m) for m in copies))

    # --- helpers ------------------------------------------------------------------------------

    @staticmethod
    async def _react(message: discord.Message, emoji: str) -> None:
        try:
            await message.add_reaction(emoji)
        except discord.HTTPException:
            pass

    # --- application commands -----------------------------------------------------------------

    def _register_commands(self) -> None:
        self.tree.clear_commands(guild=None)
        group = app_commands.Group(
            name="translator",
            description="Translation bot administration",
            default_permissions=discord.Permissions(manage_guild=True),
            guild_only=True,
        )

        @group.command(name="status", description="Show translation services and channel status")
        async def status(interaction: discord.Interaction) -> None:
            await interaction.response.send_message(embed=self._status_embed(), ephemeral=True)

        @group.command(name="reload", description="Reload config.yaml (bot owner only)")
        async def reload(interaction: discord.Interaction) -> None:
            if not await self.is_owner(interaction.user):
                await interaction.response.send_message("Only the bot owner can reload the configuration.", ephemeral=True)
                return
            try:
                message = await self.reload_config()
            except ConfigError as exc:
                message = f"Reload failed:\n```\n{str(exc)[:1800]}\n```"
            await interaction.response.send_message(message, ephemeral=True)

        self.tree.add_command(group)
        if self.config.settings.enable_translate_command:
            self.tree.add_command(app_commands.ContextMenu(name="Translate", callback=self._translate_for_me))

    def _status_embed(self) -> discord.Embed:
        embed = discord.Embed(title="Translator status", color=discord.Color.blurple())
        services = self.engine.status() if self.engine else []
        lines = [
            f"{'🟢' if s['healthy'] else '🔴'} `{s['name']}`"
            + (f" — cooling down {s['cooldown_remaining']:.0f}s" if not s["healthy"] else "")
            for s in services
        ]
        embed.add_field(name="Services (in order)", value="\n".join(lines) or "None configured", inline=False)
        counts: dict[str, int] = {}
        for channel_type in self.channels.type_of.values():
            counts[channel_type] = counts.get(channel_type, 0) + 1
        embed.add_field(name="Channels", value=", ".join(f"{k}: {v}" for k, v in counts.items()) or "None", inline=False)
        if self.engine:
            stats = self.engine.cache_stats
            embed.add_field(name="Cache", value=f"{stats['size']} entries, {stats['hits']} hits / {stats['misses']} misses")
        embed.add_field(name="Latency", value=f"{self.latency * 1000:.0f} ms")
        return embed

    async def _translate_for_me(self, interaction: discord.Interaction, message: discord.Message) -> None:
        """Message context menu: privately translate any message into the user's Discord language."""
        text = message.content or (message.embeds[0].description if message.embeds and message.embeds[0].description else "")
        if not text.strip():
            await interaction.response.send_message("There is no text to translate.", ephemeral=True)
            return
        if not self.engine or not self.engine.available:
            await interaction.response.send_message("No translation service is available.", ephemeral=True)
            return
        if not self.rate_limiter.allow(interaction.user.id):
            await interaction.response.send_message("You're translating too fast; try again in a moment.", ephemeral=True)
            return
        target = str(interaction.locale)
        source = self.channels.language_of.get(message.channel.id, AUTO_DETECT)
        await interaction.response.defer(ephemeral=True, thinking=True)
        result = await self.engine.translate(text, source, [target])
        translated = result.translations.get(target)
        if translated:
            embed = discord.Embed(description=fit_embed_description(translated), color=discord.Color.blue())
            embed.set_footer(text=f"{source} → {target}")
            await interaction.followup.send(embed=embed, ephemeral=True)
        else:
            await interaction.followup.send("Translation failed. Please try again later.", ephemeral=True)
