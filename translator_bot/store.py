"""Persistent mapping between original messages and their translated copies (SQLite)."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, Sequence

import aiosqlite

from .text import content_hash

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 2
DISCORD_EPOCH_MS = 1420070400000


def snowflake_at(moment: datetime) -> int:
    """Smallest Discord snowflake that could have been created at ``moment``."""
    return max(0, int(moment.timestamp() * 1000) - DISCORD_EPOCH_MS) << 22


@dataclass(frozen=True, slots=True)
class Mapping:
    language: str
    channel_id: int
    message_id: int


class MessageStore:
    def __init__(self, path: str) -> None:
        self.path = path
        self._db: aiosqlite.Connection | None = None

    @property
    def db(self) -> aiosqlite.Connection:
        if self._db is None:
            raise RuntimeError("MessageStore is not open")
        return self._db

    async def open(self) -> None:
        self._db = await aiosqlite.connect(self.path)
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.execute("PRAGMA synchronous=NORMAL")
        await self._migrate()
        logger.info("Message store ready at %s", self.path)

    async def close(self) -> None:
        if self._db is not None:
            await self._db.commit()
            await self._db.close()
            self._db = None

    async def _migrate(self) -> None:
        db = self.db
        async with db.execute("PRAGMA user_version") as cur:
            (version,) = await cur.fetchone()
        async with db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='message_map'") as cur:
            has_table = await cur.fetchone() is not None

        legacy = version < 2 and has_table
        if legacy:
            logger.info("Migrating message_map to schema v2")
            await db.execute("ALTER TABLE message_map RENAME TO message_map_v1")
        await db.execute(
            """CREATE TABLE IF NOT EXISTS message_map (
                original_message_id INTEGER NOT NULL,
                original_channel_id INTEGER,
                target_language TEXT NOT NULL,
                target_channel_id INTEGER NOT NULL,
                translated_message_id INTEGER NOT NULL,
                PRIMARY KEY (original_message_id, target_channel_id)
            )"""
        )
        if legacy:
            await db.execute(
                """INSERT OR IGNORE INTO message_map
                   (original_message_id, original_channel_id, target_language, target_channel_id, translated_message_id)
                   SELECT original_message_id, NULL, target_language, target_channel_id, translated_message_id
                   FROM message_map_v1"""
            )
            await db.execute("DROP TABLE message_map_v1")
        await db.execute("CREATE INDEX IF NOT EXISTS idx_original_message_id ON message_map (original_message_id)")
        await db.execute("CREATE INDEX IF NOT EXISTS idx_translated_message_id ON message_map (translated_message_id)")
        await db.execute(
            "CREATE TABLE IF NOT EXISTS source_messages (message_id INTEGER PRIMARY KEY, content_hash TEXT NOT NULL)"
        )
        await db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        await db.commit()

    # --- writes -------------------------------------------------------------------------------

    async def record(self, original_id: int, original_channel_id: int, mappings: Iterable[Mapping], content: str | None) -> None:
        rows = [(original_id, original_channel_id, m.language, m.channel_id, m.message_id) for m in mappings]
        if rows:
            await self.db.executemany(
                """INSERT OR REPLACE INTO message_map
                   (original_message_id, original_channel_id, target_language, target_channel_id, translated_message_id)
                   VALUES (?, ?, ?, ?, ?)""",
                rows,
            )
        await self.db.execute(
            "INSERT OR REPLACE INTO source_messages (message_id, content_hash) VALUES (?, ?)",
            (original_id, content_hash(content)),
        )
        await self.db.commit()

    async def set_content(self, original_id: int, content: str | None) -> None:
        await self.db.execute(
            "INSERT OR REPLACE INTO source_messages (message_id, content_hash) VALUES (?, ?)",
            (original_id, content_hash(content)),
        )
        await self.db.commit()

    async def remove_mapping(self, original_id: int, channel_id: int) -> None:
        await self.db.execute(
            "DELETE FROM message_map WHERE original_message_id = ? AND target_channel_id = ?", (original_id, channel_id)
        )
        await self.db.commit()

    async def forget(self, message_ids: Sequence[int]) -> list[Mapping]:
        """Forget deleted messages. Returns the translated copies of any deleted originals."""
        if not message_ids:
            return []
        marks = ",".join("?" * len(message_ids))
        async with self.db.execute(
            f"SELECT target_language, target_channel_id, translated_message_id FROM message_map "
            f"WHERE original_message_id IN ({marks})",
            tuple(message_ids),
        ) as cur:
            copies = [Mapping(*row) for row in await cur.fetchall()]
        await self.db.execute(f"DELETE FROM message_map WHERE original_message_id IN ({marks})", tuple(message_ids))
        await self.db.execute(f"DELETE FROM message_map WHERE translated_message_id IN ({marks})", tuple(message_ids))
        await self.db.execute(f"DELETE FROM source_messages WHERE message_id IN ({marks})", tuple(message_ids))
        await self.db.commit()
        return copies

    async def prune(self, older_than_days: int) -> int:
        """Delete mappings for originals older than the retention window (age derived from the snowflake)."""
        if older_than_days <= 0:
            return 0
        cutoff = snowflake_at(datetime.now(timezone.utc) - timedelta(days=older_than_days))
        cur = await self.db.execute("DELETE FROM message_map WHERE original_message_id < ?", (cutoff,))
        removed = cur.rowcount
        await self.db.execute("DELETE FROM source_messages WHERE message_id < ?", (cutoff,))
        await self.db.commit()
        return removed

    # --- reads --------------------------------------------------------------------------------

    async def mappings(self, original_id: int) -> list[Mapping]:
        async with self.db.execute(
            "SELECT target_language, target_channel_id, translated_message_id FROM message_map WHERE original_message_id = ?",
            (original_id,),
        ) as cur:
            return [Mapping(*row) for row in await cur.fetchall()]

    async def content_hash(self, original_id: int) -> str | None:
        async with self.db.execute("SELECT content_hash FROM source_messages WHERE message_id = ?", (original_id,)) as cur:
            row = await cur.fetchone()
        return row[0] if row else None

    async def original_of(self, translated_id: int) -> tuple[int, int | None] | None:
        async with self.db.execute(
            "SELECT original_message_id, original_channel_id FROM message_map WHERE translated_message_id = ? LIMIT 1",
            (translated_id,),
        ) as cur:
            row = await cur.fetchone()
        return (row[0], row[1]) if row else None

    async def copy_in_channel(self, original_id: int, channel_id: int) -> int | None:
        async with self.db.execute(
            "SELECT translated_message_id FROM message_map WHERE original_message_id = ? AND target_channel_id = ?",
            (original_id, channel_id),
        ) as cur:
            row = await cur.fetchone()
        return row[0] if row else None
