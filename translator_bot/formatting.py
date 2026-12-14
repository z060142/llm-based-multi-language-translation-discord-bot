"""Building the embeds that carry translated messages."""
from __future__ import annotations

from collections.abc import Sequence
from urllib.parse import urlparse

import discord

from .text import find_urls, fit_embed_description, needs_translation

EMBED_COLOR = discord.Color.blue()
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".webp")
SOURCE_SEPARATOR = " (from #"
MAX_UNFURL_LINKS = 5


def direct_image_url(text: str | None) -> str | None:
    """First link in the text that points straight at an image file (can be shown as the embed image)."""
    if not text or "||" in text:  # never reveal links hidden in spoilers
        return None
    for url in find_urls(text):
        if urlparse(url).path.lower().endswith(IMAGE_EXTENSIONS):
            return url
    return None


def unfurl_content(text: str | None) -> str | None:
    """
    For link-only messages (GIF picker / Tenor / Giphy / YouTube links, ...), return the links as plain
    message content so Discord renders their previews, exactly like the original. Embeds can't show them.
    """
    if not text or "||" in text or needs_translation(text):
        return None
    urls = [u for u in find_urls(text) if not urlparse(u).path.lower().endswith(IMAGE_EXTENSIONS)]
    return "\n".join(urls[:MAX_UNFURL_LINKS]) or None


def is_inline_image(attachment: discord.Attachment) -> bool:
    if attachment.is_spoiler():  # never reveal spoilered images inline
        return False
    if attachment.content_type:
        return attachment.content_type.startswith("image/")
    return attachment.filename.lower().endswith(IMAGE_EXTENSIONS)


def build_embed(
    *,
    text: str | None,
    author_name: str,
    author_icon: str | None,
    source_channel_name: str,
    source_lang: str,
    jump_url: str,
    attachments: Sequence[discord.Attachment] = (),
    reply_link: str | None = None,
    show_media: bool = True,
    forwarded: bool = False,
) -> discord.Embed:
    embed = discord.Embed(description=fit_embed_description(text), color=EMBED_COLOR)
    embed.set_author(name=f"{author_name}{SOURCE_SEPARATOR}{source_channel_name})"[:256], icon_url=author_icon)

    links = []
    if forwarded:
        links.append("↪ *Forwarded*")
    if reply_link:
        links.append(reply_link)
    links.append(f"[Original Message ({source_lang.upper()})]({jump_url})")

    inline_image = next((a for a in attachments if is_inline_image(a)), None) if show_media else None
    if inline_image:
        embed.set_image(url=inline_image.proxy_url)
    elif show_media and (linked_image := direct_image_url(text)):
        embed.set_image(url=linked_image)
    others = len(attachments) - (1 if inline_image else 0)
    if others > 0:
        links.append(f"[+{others} attachment{'s' if others > 1 else ''}]({jump_url})")
    embed.add_field(name="", value="\n".join(links), inline=False)
    return embed


def original_author_from_embed(message: discord.Message) -> str | None:
    """Recover the original author's name from one of our translated copies."""
    if message.embeds and message.embeds[0].author and message.embeds[0].author.name:
        return message.embeds[0].author.name.split(SOURCE_SEPARATOR)[0]
    return None
