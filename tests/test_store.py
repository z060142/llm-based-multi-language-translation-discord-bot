import sqlite3
from datetime import datetime, timedelta, timezone

from translator_bot.store import Mapping, MessageStore, snowflake_at


async def test_migrates_v1_schema(tmp_path):
    path = tmp_path / "db.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE message_map (original_message_id INTEGER NOT NULL, target_language TEXT NOT NULL,"
                " translated_message_id INTEGER NOT NULL, target_channel_id INTEGER NOT NULL,"
                " PRIMARY KEY (original_message_id, target_language))")
    con.execute("INSERT INTO message_map VALUES (1, 'en', 11, 100)")
    con.commit()
    con.close()
    store = MessageStore(str(path))
    await store.open()
    assert await store.mappings(1) == [Mapping("en", 100, 11)]
    await store.close()
    await store.open()  # idempotent
    assert await store.mappings(1) == [Mapping("en", 100, 11)]
    await store.close()


async def test_record_lookup_and_forget(tmp_path):
    store = MessageStore(str(tmp_path / "db.sqlite"))
    await store.open()
    await store.record(1, 10, [Mapping("ja", 20, 201), Mapping("ja", 21, 211)], "hello")
    assert await store.copy_in_channel(1, 21) == 211
    assert await store.original_of(201) == (1, 10)
    assert await store.content_hash(1) is not None
    copies = await store.forget([1])
    assert {c.message_id for c in copies} == {201, 211}
    assert await store.mappings(1) == [] and await store.content_hash(1) is None
    await store.close()


async def test_prune_uses_snowflake_age(tmp_path):
    store = MessageStore(str(tmp_path / "db.sqlite"))
    await store.open()
    old = snowflake_at(datetime.now(timezone.utc) - timedelta(days=100))
    new = snowflake_at(datetime.now(timezone.utc))
    await store.record(old, 1, [Mapping("ja", 2, 3)], "a")
    await store.record(new, 1, [Mapping("ja", 2, 4)], "b")
    assert await store.prune(90) == 1
    assert await store.mappings(old) == [] and await store.mappings(new)
    assert await store.prune(0) == 0
    await store.close()
