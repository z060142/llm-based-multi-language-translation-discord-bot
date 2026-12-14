"""Building the embeds that carry translated messages."""
from __future__ import annotations

from collections.abc import Sequence

import discord

from .text import fit_embed_description

EMBED_COLOR = discord.Color.blue()
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".webp")
SOURCE_SEPARATOR = " (from #"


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
) -> discord.Embed:
    embed = discord.Embed(description=fit_embed_description(text), color=EMBED_COLOR)
    embed.set_author(name=f"{author_name}{SOURCE_SEPARATOR}{source_channel_name})"[:256], icon_url=author_icon)

    links = []
    if reply_link:
        links.append(reply_link)
    links.append(f"[Original Message ({source_lang.upper()})]({jump_url})")

    inline_image = next((a for a in attachments if is_inline_image(a)), None) if show_media else None
    if inline_image:
        embed.set_image(url=inline_image.proxy_url)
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
