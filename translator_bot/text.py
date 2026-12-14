"""Pure text helpers (no Discord / network dependencies)."""
from __future__ import annotations

import hashlib
import re
import unicodedata

EMBED_DESCRIPTION_LIMIT = 4096
ELLIPSIS = "…"

# Ranges whose characters typically cost more tokens / expand more in translation.
_WIDE_RANGES = (
    (0x1100, 0x11FF),    # Hangul Jamo
    (0x2E80, 0x2FDF),    # CJK radicals
    (0x3000, 0x303F),    # CJK symbols & punctuation
    (0x3040, 0x30FF),    # Hiragana + Katakana
    (0x3400, 0x4DBF),    # CJK Extension A
    (0x4E00, 0x9FFF),    # CJK Unified Ideographs
    (0xAC00, 0xD7AF),    # Hangul syllables
    (0xF900, 0xFAFF),    # CJK compatibility ideographs
    (0xFF00, 0xFFEF),    # Half/full-width forms
    (0x20000, 0x2FA1F),  # CJK Extensions B+
)


def effective_length(text: str) -> int:
    """Length where CJK / Hangul characters count double (roughly tracks token usage)."""
    total = 0
    for char in text:
        code = ord(char)
        total += 2 if any(lo <= code <= hi for lo, hi in _WIDE_RANGES) else 1
    return total


def content_hash(text: str | None) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - len(ELLIPSIS)] + ELLIPSIS


def fit_embed_description(text: str | None) -> str | None:
    """Discord embed descriptions must be non-empty and at most 4096 characters."""
    if not text or not text.strip():
        return None
    return truncate(text, EMBED_DESCRIPTION_LIMIT)


# Tokens that never need translating: URLs, Discord mentions / channels / roles, custom emoji, timestamps.
URL_RE = re.compile(r"https?://[^\s<>|]+", re.IGNORECASE)
_DISCORD_TOKEN_RE = re.compile(r"<(?:@[!&]?\d+|#\d+|a?:\w+:\d+|t:\d+(?::[a-zA-Z])?|/[\w -]+:\d+)>")


def needs_translation(text: str | None) -> bool:
    """False when the text has no words to translate (only links, mentions, emoji, numbers, punctuation)."""
    if not text:
        return False
    stripped = _DISCORD_TOKEN_RE.sub(" ", URL_RE.sub(" ", text))
    return any(unicodedata.category(char).startswith("L") for char in stripped)


def find_urls(text: str | None) -> list[str]:
    return [url.rstrip(".,;:!?)]}'\"") for url in URL_RE.findall(text or "")]
