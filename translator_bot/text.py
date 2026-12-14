"""Pure text helpers (no Discord / network dependencies)."""
from __future__ import annotations

import hashlib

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
