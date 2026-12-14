# -*- coding: utf-8 -*-
import discord
import os
import yaml
import logging
import asyncio
import json
import openai
from openai import AsyncOpenAI, AsyncAzureOpenAI
import re
from collections import defaultdict
import aiosqlite
import aiohttp
import hashlib
import sys
from contextlib import asynccontextmanager

# --- Configuration ---
CONFIG_FILE = 'config.yaml'
DB_FILE = 'translator_data.db'
# Configure logging (Set back to INFO or keep DEBUG if preferred)
logging.basicConfig(level=logging.INFO, format='%(asctime)s:%(levelname)s:%(name)s: %(message)s')
logger = logging.getLogger('TranslationBot')

# OpenAI compatible base URL for OpenRouter
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Discord limit for an embed description
EMBED_DESCRIPTION_LIMIT = 4096
# Message types that carry user-authored content (skip pins, joins, thread-created notices, ...)
TRANSLATABLE_MESSAGE_TYPES = (discord.MessageType.default, discord.MessageType.reply)


def content_hash(text: str | None) -> str:
    return hashlib.sha256((text or "").encode('utf-8')).hexdigest()


def fit_embed_description(text: str | None) -> str | None:
    """Embed descriptions must be non-empty and at most 4096 characters."""
    if not text or not text.strip():
        return None
    if len(text) > EMBED_DESCRIPTION_LIMIT:
        return text[:EMBED_DESCRIPTION_LIMIT - 1] + "…"
    return text

# --- Core Bot Class ---
class TranslationBot(discord.Client):
    """
    Translation bot class inheriting from discord.Client.
    Includes message edit tracking (using SQLite via on_raw_message_edit)
    and channel type support. Features improved message format and fallback translation.
    """
    def __init__(self, *, intents: discord.Intents, config_path: str):
        if not intents.messages:
             logger.warning("discord.Intents.messages is not enabled. Bot might miss message events.")
        if not intents.message_content:
             logger.warning("discord.Intents.message_content is not enabled. Bot cannot read message content.")

        super().__init__(intents=intents)
        self.config_path = config_path
        self.channel_language_map = {}
        self.channel_type_map = {}
        self.language_channel_map = defaultdict(list)
        self.api_keys = {} # Still used for discord_token
        self.settings = { # General settings, model moved to service config
            'max_retries': 2,
            'retry_delay': 3,
            'language_separation_threshold': 1200 # Default value, will be overwritten by config
        }
        # New attributes for translation services
        self.translation_services = {}  # Stores service configurations from config.yaml
        self.translation_clients = {}   # Stores initialized API clients (AsyncOpenAI instances)
        self.enable_remote_fallback = False
        self.enable_ollama_fallback = False
        self.db: aiosqlite.Connection | None = None
        # Per-original-message locks: serialise create / edit / delete handling of the same message,
        # so an edit or delete arriving while the first translation is still running is not lost.
        self._message_locks: dict[int, list] = {}

    @asynccontextmanager
    async def _message_lock(self, message_id: int):
        entry = self._message_locks.get(message_id)
        if entry is None:
            entry = self._message_locks[message_id] = [asyncio.Lock(), 0]
        entry[1] += 1
        try:
            async with entry[0]:
                yield
        finally:
            entry[1] -= 1
            if entry[1] == 0:
                self._message_locks.pop(message_id, None)

    async def setup_hook(self) -> None:
        """Initialize database and load config."""
        await self.initialize_database()
        self.load_config()

        readable_channels = [cid for cid, type in self.channel_type_map.items() if type in ['standard', 'read_only']]
        logger.info(f'Configuration loaded. Listening for messages in {len(readable_channels)} channels.')

        # --- Initialize Translation Clients ---
        self.translation_clients = {} # Ensure it's clean before init
        initialized_clients = 0

        # Initialize primary service
        primary_config = self.translation_services.get('primary')
        if primary_config:
            if self._init_openai_client('primary', primary_config):
                initialized_clients += 1
        else:
            logger.warning("No primary translation service configured.")

        # Initialize every configured fallback; _service_chain() decides which ones are used
        # (remote ones need enable_remote_fallback, Ollama ones enable_ollama_fallback).
        for i, fallback_config in enumerate(self.translation_services.get('remote_fallbacks', [])):
            if isinstance(fallback_config, dict) and self._init_openai_client(f"fallback_{i}", fallback_config):
                initialized_clients += 1
        chain = self._service_chain()
        logger.info(f"Translation service chain: {chain}")

        if not chain:
            logger.error("CRITICAL: No usable translation services are configured. Bot will not translate.")
        else:
            logger.info(f"Successfully initialized {initialized_clients} translation client(s).")

        # Remove old client attribute reference if it exists (optional cleanup)
        if hasattr(self, 'openai_client'):
            del self.openai_client
            logger.debug("Removed legacy 'openai_client' attribute.")


    async def close(self) -> None:
        """Close database connection and shut down."""
        if self.db:
            try:
                await self.db.commit()
                logger.info("Final database commit before closing.")
            except Exception as e_commit:
                 logger.error(f"Error during final commit: {e_commit}")
            await self.db.close()
            logger.info("Database connection closed.")
        await super().close()
        logger.info("Bot is shutting down.")

    async def initialize_database(self):
        """Connects to the SQLite database and creates tables if they don't exist."""
        try:
            self.db = await aiosqlite.connect(DB_FILE)
            await self.db.execute("PRAGMA journal_mode=WAL;")
            # Schema v2: one row per *target channel* (a language may have several channels),
            # and the original channel is stored so replies / deletions can be resolved.
            async with self.db.execute("PRAGMA user_version") as cur:
                (user_version,) = await cur.fetchone()
            async with self.db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='message_map'") as cur:
                has_legacy_table = await cur.fetchone() is not None

            if user_version < 2 and has_legacy_table:
                logger.info("Migrating message_map table to schema v2...")
                await self.db.execute("ALTER TABLE message_map RENAME TO message_map_v1")

            await self.db.execute("""
                CREATE TABLE IF NOT EXISTS message_map (
                    original_message_id INTEGER NOT NULL,
                    original_channel_id INTEGER,
                    target_language TEXT NOT NULL,
                    target_channel_id INTEGER NOT NULL,
                    translated_message_id INTEGER NOT NULL,
                    PRIMARY KEY (original_message_id, target_channel_id)
                )
            """)
            if user_version < 2 and has_legacy_table:
                await self.db.execute("""
                    INSERT OR IGNORE INTO message_map
                        (original_message_id, original_channel_id, target_language, target_channel_id, translated_message_id)
                    SELECT original_message_id, NULL, target_language, target_channel_id, translated_message_id
                    FROM message_map_v1
                """)
                await self.db.execute("DROP TABLE message_map_v1")
                logger.info("Migration to schema v2 complete.")
            await self.db.execute("CREATE INDEX IF NOT EXISTS idx_original_message_id ON message_map (original_message_id)")
            await self.db.execute("CREATE INDEX IF NOT EXISTS idx_translated_message_id ON message_map (translated_message_id)")
            # Content hash of each translated original, to skip MESSAGE_UPDATE events that don't change text
            # (Discord sends one when link previews / embeds are resolved).
            await self.db.execute("""
                CREATE TABLE IF NOT EXISTS source_messages (
                    message_id INTEGER PRIMARY KEY,
                    content_hash TEXT NOT NULL
                )
            """)
            await self.db.execute("PRAGMA user_version = 2")
            await self.db.commit()
            logger.info(f"Successfully connected to database '{DB_FILE}' and ensured table exists.")
        except Exception as e:
            logger.critical(f"Failed to initialize database: {e}", exc_info=True)
            self.db = None

    def load_config(self):
        """Load settings from the YAML file."""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config_data = yaml.safe_load(f)
                if not config_data:
                    logger.error(f"Configuration file '{self.config_path}' is empty.")
                    self.create_example_config()
                    logger.critical("Example configuration file created. Please fill in your information and restart the Bot.")
                    return

                # Load channel settings
                self.channel_language_map = {}
                self.channel_type_map = {}
                self.language_channel_map = defaultdict(list)
                total_channels_loaded = 0

                if 'channels' in config_data and isinstance(config_data['channels'], dict):
                    channel_configs = config_data['channels']
                    for channel_type, languages in channel_configs.items():
                        if channel_type not in ['standard', 'read_only', 'write_only']:
                            logger.warning(f"Unknown channel type '{channel_type}' in config. Skipping.")
                            continue
                        if not isinstance(languages, dict):
                             logger.warning(f"Expected dictionary for languages under channel type '{channel_type}', got {type(languages)}. Skipping.")
                             continue

                        logger.info(f"Loading '{channel_type}' channels...")
                        for lang_code, channel_ids in languages.items():
                            if not isinstance(channel_ids, list):
                                channel_ids = [channel_ids]

                            for channel_id in channel_ids:
                                try:
                                    ch_id_int = int(channel_id)
                                    if ch_id_int in self.channel_language_map:
                                        logger.warning(f"Channel ID {ch_id_int} was already configured as language '{self.channel_language_map[ch_id_int]}' (type: {self.channel_type_map.get(ch_id_int, 'unknown')}). Overwriting with language '{lang_code}' (type: {channel_type}).")
                                    self.channel_language_map[ch_id_int] = lang_code
                                    self.channel_type_map[ch_id_int] = channel_type
                                    self.language_channel_map[lang_code].append(ch_id_int)
                                    total_channels_loaded += 1
                                except ValueError:
                                    logger.warning(f"Invalid channel ID '{channel_id}' found under language '{lang_code}' (type: {channel_type}). Skipping.")
                    logger.info(f"Successfully loaded {total_channels_loaded} channel configurations across all types.")
                else:
                    logger.warning(f"Missing or invalid 'channels' section in configuration file '{self.config_path}'. No channels loaded.")

                # Load API keys
                if 'api_keys' in config_data and isinstance(config_data['api_keys'], dict):
                    self.api_keys = config_data['api_keys']
                    logger.info("Successfully loaded API key settings.")
                else: logger.warning(f"Missing or invalid 'api_keys' section in configuration file '{self.config_path}'.")

                # Load other settings
                if 'settings' in config_data and isinstance(config_data['settings'], dict):
                    # self.settings['translation_model'] = config_data['settings'].get('translation_model', self.settings['translation_model']) # Removed as model is per-service
                    raw_settings = config_data['settings']
                    for key in ('max_retries', 'retry_delay', 'language_separation_threshold'):
                        if raw_settings.get(key) is None:
                            continue
                        try:
                            self.settings[key] = max(0, int(raw_settings[key]))
                        except (TypeError, ValueError):
                            logger.warning(f"Invalid value for settings.{key}: {raw_settings[key]!r}. Using default {self.settings[key]}.")
                    self.settings['translation_tone'] = str(raw_settings.get('translation_tone') or '')
                    self.settings['special_instructions'] = str(raw_settings.get('special_instructions') or '')
                    logger.info(f"Successfully loaded general settings (Threshold: {self.settings['language_separation_threshold']}).")
                else: logger.info(f"No 'settings' section found, using default settings (Threshold: {self.settings['language_separation_threshold']}).")

                # Load translation services configuration
                if 'translation_services' in config_data and isinstance(config_data['translation_services'], dict):
                    ts_config = config_data['translation_services']
                    logger.info("Loading translation services configuration...")

                    # Load primary service
                    if 'primary' in ts_config and isinstance(ts_config['primary'], dict):
                        self.translation_services['primary'] = ts_config['primary']
                        logger.info(f"Loaded primary translation service: {ts_config['primary'].get('provider', 'N/A')}")
                    else:
                        logger.warning("Primary translation service configuration ('primary') is missing or invalid.")

                    # Load fallback list (always; enable flags are applied in _service_chain)
                    fallbacks = ts_config.get('remote_fallbacks') or []
                    if not isinstance(fallbacks, list):
                        logger.warning("'remote_fallbacks' must be a list. Ignoring it.")
                        fallbacks = []
                    self.translation_services['remote_fallbacks'] = fallbacks
                    self.enable_remote_fallback = bool(ts_config.get('enable_remote_fallback', False))
                    self.enable_ollama_fallback = bool(ts_config.get('enable_ollama_fallback', False))
                    has_ollama = any(isinstance(c, dict) and c.get('provider') == 'ollama' for c in fallbacks)
                    logger.info(f"Loaded {len(fallbacks)} fallback configuration(s). Remote fallback: {self.enable_remote_fallback}, Ollama fallback: {self.enable_ollama_fallback}.")
                    if self.enable_ollama_fallback and not has_ollama:
                        logger.warning("Ollama fallback is enabled but no Ollama provider found in remote_fallbacks. It won't be available.")
                else:
                    logger.warning("Missing or invalid 'translation_services' section in configuration. No translation services loaded.")


        except FileNotFoundError:
            logger.error(f"Configuration file not found: {self.config_path}.")
            self.create_example_config()
            logger.critical("Example configuration file created. Please fill in your Discord Token, OpenRouter Key, and channel IDs, then restart the Bot.")
        except yaml.YAMLError as e: logger.error(f"Error parsing configuration file '{self.config_path}': {e}")
        except Exception as e: logger.error(f"Unexpected error loading configuration: {e}", exc_info=True)


    def create_example_config(self):
        """Create an example configuration file with the new structure."""
        default_config = {
            'api_keys': {
                'discord_token': 'YOUR_DISCORD_BOT_TOKEN'
                # API keys for translation services are now under 'translation_services'
            },
            'channels': {
                # Keep the existing channel structure example
                'standard': {
                    'en': [123456789012345678], # Example English channel
                    'zh-TW': [987654321098765432] # Example Traditional Chinese channel
                },
                'read_only': {
                    'ja': [111111111111111111] # Example Japanese read-only channel
                },
                'write_only': {
                    'ko': [222222222222222222] # Example Korean write-only channel
                }
            },
            'translation_services': {
                'primary': {
                    'provider': 'openrouter',
                    'base_url': 'https://openrouter.ai/api/v1',
                    'model': 'google/gemma-3-27b-it',
                    'api_key': 'YOUR_OPENROUTER_API_KEY' # Moved here from api_keys
                },
                'enable_remote_fallback': False,
                'remote_fallbacks': [
                    {
                        'provider': 'openrouter',
                        'base_url': 'https://openrouter.ai/api/v1',
                        'model': 'google/gemma-3-12b-it:free',
                        'api_key': 'YOUR_OPENROUTER_API_KEY'
                    },
                    {
                        'provider': 'ollama',
                        'base_url': 'http://localhost:11434',
                        'model': 'llama3',
                        'api_key': None,  # Ollama doesn't need API key
                        'timeout': 90
                    }
                    # Add more fallback services here if needed
                    # {
                    #     'provider': 'azure',
                    #     'base_url': 'https://your-resource.openai.azure.com',
                    #     'model': 'gpt-35-turbo', # Or your deployment name
                    #     'api_key': 'YOUR_AZURE_API_KEY',
                    #     'api_version': '2023-05-15',
                    #     'deployment_name': 'your-deployment'
                    # }
                ],
                'enable_ollama_fallback': False  # 現在Ollama通過remote_fallbacks管理
            },
            'settings': {
                'translation_tone': '', # casual, formal, professional, friendly
                'special_instructions': '', # Additional translation instructions
                'max_retries': 2, # General retry setting (can be overridden per service if needed later)
                'retry_delay': 3, # General retry delay
                'language_separation_threshold': 1200 # Character count threshold
            }
        }
        try:
            config_dir = os.path.dirname(self.config_path)
            if config_dir:  # os.makedirs('') raises, so only create when there is a directory part
                os.makedirs(config_dir, exist_ok=True)
            with open(self.config_path, 'w', encoding='utf-8') as f:
                yaml.dump(default_config, f, allow_unicode=True, default_flow_style=False, sort_keys=False, indent=2)
            logger.info(f"Example configuration file '{self.config_path}' created with the new translation service structure. Please fill in your information.")
        except Exception as e:
            logger.error(f"Error creating example configuration file '{self.config_path}': {e}")


    async def on_ready(self):
        """Called when the Bot is ready."""
        logger.info(f'Logged in successfully as {self.user} (ID: {self.user.id})')
        logger.info('Bot is ready.')

    async def on_message(self, message: discord.Message):
        """Handle new message events, considering channel types."""
        if message.channel.id not in self.channel_language_map:
            return
        async with self._message_lock(message.id):
            await self._handle_new_message(message)

    async def _handle_new_message(self, message: discord.Message):
        # Initial checks
        if message.author == self.user or message.author.bot: return
        if message.type not in TRANSLATABLE_MESSAGE_TYPES: return
        source_channel_id = message.channel.id
        if source_channel_id not in self.channel_language_map: return
        source_channel_type = self.channel_type_map.get(source_channel_id)
        if source_channel_type == 'write_only': return
        if source_channel_type not in ['standard', 'read_only']:
            logger.warning(f"Message received from channel {source_channel_id} with unknown type '{source_channel_type}'. Treating as readable.")
        if not message.content and not message.attachments: return
        source_language = self.channel_language_map.get(source_channel_id)
        if not source_language:
            logger.warning(f"Internal error: Could not find language for channel ID {source_channel_id}.")
            return

        # Determine writable target channels (every writable channel except the source itself).
        # Channels sharing the source language receive the original text untranslated.
        writable_target_channels = defaultdict(list)
        for lang_code, channel_ids in self.language_channel_map.items():
            for channel_id in channel_ids:
                if channel_id == source_channel_id:
                    continue
                if self.channel_type_map.get(channel_id) in ['standard', 'write_only']:
                    writable_target_channels[lang_code].append(channel_id)
        target_language_codes = [lang for lang in writable_target_channels if lang != source_language]

        if not writable_target_channels:
            logger.info(f"No writable target channels for message from {message.channel.name} ({source_language}).")
            return

        text_to_translate = message.content
        if not text_to_translate or not target_language_codes:
             logger.info(f"Message {message.id} needs no translation (attachments only or same-language targets only). Syncing.")
             await self.distribute_translations(message, source_language, {}, writable_target_channels)
             return

        logger.info(f"Detected message from channel '{message.channel.name}' ({source_channel_id}, Type: {source_channel_type}, Lang: {source_language}), Author: {message.author.display_name}")
        log_content = text_to_translate[:100] + ('...' if len(text_to_translate) > 100 else '')
        logger.info(f"Preparing to translate content to languages (for writable channels): {target_language_codes}")

        # --- Perform Translation using Fallback System ---
        translations = await self.translate_with_fallback(
            text=text_to_translate,
            source_lang=source_language,
            target_langs=target_language_codes
        )

        # Check if translation failed completely after all fallbacks
        if translations is None:
            logger.error(f"All translation attempts failed for message {message.id}.")
            await self._mark_failed(message)
            translations = {}
            # Still mirror to same-language channels / attachments, if any.

        elif len(translations) < len(target_language_codes):
            await self._mark_failed(message)

        # --- Distribute Translation Results ---
        # Pass the potentially empty dict {} if translation resulted in missing languages
        await self.distribute_translations(message, source_language, translations, writable_target_channels)

    async def _mark_failed(self, message: discord.Message):
        """React with a warning sign so the author knows some translations failed."""
        try:
            await message.add_reaction("⚠️")
        except discord.HTTPException:
            pass

    async def on_message_edit(self, before: discord.Message, after: discord.Message):
        """Handle message edit events if message is cached (Fallback)."""
        logger.debug(f"on_message_edit triggered for message ID {after.id} (might be ignored).")
        if after.author.bot: return
        source_channel_id = after.channel.id
        source_channel_type = self.channel_type_map.get(source_channel_id)
        if source_channel_type == 'write_only' or source_channel_id not in self.channel_language_map: return
        if before and before.content is not None and before.content == after.content:
             logger.debug(f"[on_message_edit] Content of message {after.id} did not change. Skipping.")
             return
        logger.info(f"[on_message_edit] Processing edit for message {after.id} (potentially redundant, check raw handler logs).")


    async def on_raw_message_edit(self, payload: discord.RawMessageUpdateEvent):
        """Handles raw message edit events directly from the gateway (Primary Handler)."""
        logger.debug(f"on_raw_message_edit triggered for message ID {payload.message_id}")

        if not payload.channel_id or not payload.message_id:
            logger.debug("Raw edit ignored: Missing channel_id or message_id.")
            return

        # Check Channel Configuration
        source_channel_id = payload.channel_id
        source_channel_type = self.channel_type_map.get(source_channel_id)
        if source_channel_type == 'write_only': return
        if source_channel_id not in self.channel_language_map: return

        # Extract Edited Content
        new_content = payload.data.get('content', None)
        if new_content is None: return # Only handle content edits

        # Check if Author is Bot
        author_data = payload.data.get('author', {})
        if author_data.get('bot', False): return

        if not self.db: logger.error("Database not available in on_raw_message_edit."); return
        async with self._message_lock(payload.message_id):
            await self._handle_edit(payload, source_channel_id, new_content)

    async def _handle_edit(self, payload: discord.RawMessageUpdateEvent, source_channel_id: int, new_content: str):
        # Skip updates that don't change the text (embed unfurls, pins, flags...).
        new_hash = content_hash(new_content)
        try:
            async with self.db.execute("SELECT content_hash FROM source_messages WHERE message_id = ?", (payload.message_id,)) as cur:
                row = await cur.fetchone()
            if row and row[0] == new_hash:
                logger.debug(f"Edit of {payload.message_id} did not change content. Skipping.")
                return
        except Exception as e:
            logger.error(f"Error reading content hash for {payload.message_id}: {e}")

        tracked_translations = []
        try:
            query = "SELECT target_language, translated_message_id, target_channel_id FROM message_map WHERE original_message_id = ?"
            params = (payload.message_id,)
            async with self.db.execute(query, params) as cursor:
                tracked_translations = await cursor.fetchall()
        except Exception as e:
            logger.error(f"Error querying database for message map of {payload.message_id}: {e}", exc_info=True)
            return

        if not tracked_translations: return # Not tracking this message
        # --- End Database Check ---

        # --- Proceed with Re-translation and Update ---
        source_language = self.channel_language_map.get(source_channel_id)
        if not source_language: logger.warning(f"Internal error: Could not find language for tracked message {payload.message_id}."); return

        logger.info(f"Detected edit via raw event in tracked message {payload.message_id} in channel {source_channel_id} ({source_language}).")

        # Languages that need re-translation (same-language mirrors just copy the new text)
        target_language_codes = sorted({row[0] for row in tracked_translations if row[0] != source_language})

        logger.info(f"Re-translating edited content to languages: {target_language_codes}")

        new_translations = {lang: "" for lang in target_language_codes}  # Text removed: clear translations
        if target_language_codes and new_content.strip():
            # --- Perform Re-translation using Fallback System ---
            new_translations = await self.translate_with_fallback(
                text=new_content,
                source_lang=source_language,
                target_langs=target_language_codes
            )
            if new_translations is None:
                logger.error(f"Failed to re-translate content for edited message {payload.message_id} after trying all fallbacks.")
                return # Stop if re-translation failed
            logger.info(f"Successfully received updated translation results (potentially via fallback) for edited message {payload.message_id}.")
        new_translations = dict(new_translations)
        new_translations[source_language] = new_content

        # Update the messages using the fetched tracking info
        await self.update_translated_messages(payload.message_id, new_translations, tracked_translations)
        await self._store_content_hash(payload.message_id, new_content)

    async def _store_content_hash(self, message_id: int, text: str | None):
        if not self.db:
            return
        try:
            await self.db.execute("INSERT OR REPLACE INTO source_messages (message_id, content_hash) VALUES (?, ?)",
                                  (message_id, content_hash(text)))
            await self.db.commit()
        except Exception as e:
            logger.error(f"Failed to store content hash for {message_id}: {e}")


    async def on_raw_message_delete(self, payload: discord.RawMessageDeleteEvent):
        """When an original message is deleted, delete all of its translated copies."""
        if payload.channel_id not in self.channel_language_map:
            return
        async with self._message_lock(payload.message_id):
            await self.delete_translated_messages([payload.message_id])

    async def on_raw_bulk_message_delete(self, payload: discord.RawBulkMessageDeleteEvent):
        """Bulk deletes (e.g. moderation purges) also remove translated copies."""
        if payload.channel_id not in self.channel_language_map:
            return
        await self.delete_translated_messages(list(payload.message_ids))

    async def delete_translated_messages(self, original_message_ids: list[int]):
        """Delete translated copies of the given original messages and forget their mappings."""
        if not self.db or not original_message_ids:
            return
        placeholders = ",".join("?" for _ in original_message_ids)
        try:
            # A deleted message may itself be one of our translated copies: just forget it.
            await self.db.execute(f"DELETE FROM message_map WHERE translated_message_id IN ({placeholders})", original_message_ids)
            await self.db.execute(f"DELETE FROM source_messages WHERE message_id IN ({placeholders})", original_message_ids)
            await self.db.commit()
        except Exception as e:
            logger.error(f"Failed to clean up mappings for deleted messages: {e}")
        try:
            async with self.db.execute(
                f"SELECT original_message_id, translated_message_id, target_channel_id FROM message_map WHERE original_message_id IN ({placeholders})",
                original_message_ids) as cur:
                rows = await cur.fetchall()
        except Exception as e:
            logger.error(f"Failed to query message map for deleted messages: {e}", exc_info=True)
            return
        if not rows:
            return

        async def _delete(translated_message_id: int, target_channel_id: int):
            channel = self.get_channel(target_channel_id)
            if not channel:
                return
            try:
                await channel.get_partial_message(translated_message_id).delete()
                logger.info(f"Deleted translated message {translated_message_id} in channel {target_channel_id}.")
            except discord.NotFound:
                pass  # Already gone
            except discord.Forbidden:
                logger.error(f"Permission denied deleting message {translated_message_id} in channel {target_channel_id}.")
            except discord.HTTPException as e:
                logger.error(f"HTTP error deleting message {translated_message_id}: {e}")

        await asyncio.gather(*(_delete(row[1], row[2]) for row in rows))
        try:
            await self.db.execute(f"DELETE FROM message_map WHERE original_message_id IN ({placeholders})", original_message_ids)
            await self.db.commit()
        except Exception as e:
            logger.error(f"Failed to remove mappings for deleted messages: {e}", exc_info=True)

    async def _resolve_reply_context(self, original_message: discord.Message) -> dict | None:
        """
        If the original message is a reply, work out what it replies to so that each
        translated copy can reply to the *matching* message in its own channel.
        Returns {'message_id', 'channel_id', 'origin_id', 'origin_channel_id', 'author', 'jump_url'} or None.
        """
        ref = original_message.reference
        if not ref or not ref.message_id:
            return None
        replied_id = ref.message_id
        replied_channel_id = ref.channel_id or original_message.channel.id
        author_name = None
        resolved = ref.resolved if isinstance(ref.resolved, discord.Message) else None
        if resolved:
            if resolved.author.bot and resolved.embeds and resolved.embeds[0].author and resolved.embeds[0].author.name:
                author_name = resolved.embeds[0].author.name.split(' (from #')[0]
            else:
                author_name = resolved.author.display_name

        # Default: the replied-to message is itself an original message.
        origin_id, origin_channel_id = replied_id, replied_channel_id
        if self.db:
            try:
                # Was the replied-to message one of our translated copies? Then use its original.
                async with self.db.execute(
                    "SELECT original_message_id, original_channel_id FROM message_map WHERE translated_message_id = ? LIMIT 1",
                    (replied_id,)) as cur:
                    row = await cur.fetchone()
                if row:
                    origin_id, origin_channel_id = row[0], row[1]
            except Exception as e:
                logger.error(f"Failed to resolve reply context for message {original_message.id}: {e}")
        guild_id = original_message.guild.id if original_message.guild else '@me'
        return {
            'origin_id': origin_id,
            'origin_channel_id': origin_channel_id,
            'author': author_name,
            'jump_url': f"https://discord.com/channels/{guild_id}/{replied_channel_id}/{replied_id}",
        }

    async def _find_counterpart(self, reply_ctx: dict, target_channel_id: int) -> int | None:
        """Find the message in target_channel_id that corresponds to the replied-to message."""
        if not reply_ctx:
            return None
        if reply_ctx['origin_channel_id'] == target_channel_id:
            return reply_ctx['origin_id']
        if not self.db:
            return None
        try:
            async with self.db.execute(
                "SELECT translated_message_id FROM message_map WHERE original_message_id = ? AND target_channel_id = ?",
                (reply_ctx['origin_id'], target_channel_id)) as cur:
                row = await cur.fetchone()
            return row[0] if row else None
        except Exception as e:
            logger.error(f"Failed to look up reply counterpart: {e}")
            return None

    async def distribute_translations(self, original_message: discord.Message, source_language: str, translations: dict, writable_target_map: dict):
        """
        Send the translated (or mirrored) copy of a message to every writable target channel
        and store the mapping in the database.
        - Channels whose language differs from the source receive the translation.
        - Channels sharing the source language receive the original text.
        - Attachment-only messages are mirrored to all target channels.
        """
        original_author = original_message.author
        original_channel = original_message.channel
        reply_ctx = await self._resolve_reply_context(original_message)

        async def _send_translation(target_channel_id, lang_code, translated_text):
            sent_msg_id = None
            try:
                target_channel = self.get_channel(target_channel_id)
                channel_type = self.channel_type_map.get(target_channel_id)
                if target_channel and isinstance(target_channel, discord.TextChannel) and channel_type in ['standard', 'write_only']:
                    # Create embed with translated text (or None if no text)
                    embed_to_send = discord.Embed(
                        description=fit_embed_description(translated_text),
                        color=discord.Color.blue()
                    )
                    # Set author field
                    embed_to_send.set_author(
                        name=f"{original_author.display_name} (from #{original_channel.name})",
                        icon_url=original_author.display_avatar.url if original_author.display_avatar else None
                    )

                    # Reply handling: reply natively to the matching message in this channel if we know it,
                    # otherwise add a link to the replied-to message.
                    reference = None
                    link_lines = []
                    if reply_ctx:
                        counterpart_id = await self._find_counterpart(reply_ctx, target_channel_id)
                        if counterpart_id:
                            reference = discord.MessageReference(
                                message_id=counterpart_id, channel_id=target_channel_id, fail_if_not_exists=False)
                        else:
                            who = reply_ctx['author'] or 'a message'
                            link_lines.append(f"↪ [Replying to {who}]({reply_ctx['jump_url']})")
                    link_lines.append(f"[Original Message ({source_language.upper()})]({original_message.jump_url})")
                    embed_to_send.add_field(name="", value="\n".join(link_lines), inline=False)

                    # Handle image attachment directly in embed if present
                    if original_message.attachments:
                        first_att = original_message.attachments[0]
                        filename_lower = first_att.filename.lower()
                        # Check for common image extensions
                        if any(filename_lower.endswith(ext) for ext in ['.jpg', '.jpeg', '.png', '.gif', '.webp']):
                            embed_to_send.set_image(url=first_att.proxy_url) # Use proxy_url

                        # If multiple attachments, add compact reference link
                        if len(original_message.attachments) > 1:
                            att_count = len(original_message.attachments)
                            # Add a field linking back to the original message for other attachments
                            embed_to_send.add_field(
                                name="", # Keep name empty
                                value=f"[+{att_count-1} more attachment{'s' if att_count > 2 else ''}]({original_message.jump_url})",
                                inline=False
                            )

                    sent_msg = await target_channel.send(
                        embed=embed_to_send,
                        reference=reference,
                        mention_author=False,
                        allowed_mentions=discord.AllowedMentions.none(),
                    )
                    sent_msg_id = sent_msg.id
                    logger.info(f"Sent translation ({lang_code}) to {channel_type} channel '{target_channel.name}' ({target_channel_id}) - Msg ID: {sent_msg_id}")
                elif not target_channel or not isinstance(target_channel, discord.TextChannel): logger.warning(f"Could not find target channel ID {target_channel_id}.")
                elif channel_type == 'read_only': logger.warning(f"Attempted send to read_only channel {target_channel_id}. Skipping.")
            except discord.errors.Forbidden: logger.error(f"Permission denied: Cannot send message to channel ID {target_channel_id}.")
            except discord.errors.HTTPException as e: logger.error(f"HTTP error sending message to channel ID {target_channel_id} (Status: {e.status}): {e.text}")
            except Exception as e: logger.error(f"Unexpected error distributing translation to channel ID {target_channel_id}: {e}", exc_info=True)
            return (lang_code, target_channel_id, sent_msg_id) if sent_msg_id else None

        # Build one send task per target channel.
        distribution_tasks = []
        for lang_code, target_channel_ids in writable_target_map.items():
            if lang_code == source_language:
                text_for_lang = original_message.content          # same language: mirror original
            elif lang_code in translations:
                text_for_lang = translations[lang_code]
            elif original_message.attachments:
                text_for_lang = ""                                # attachments only
            else:
                continue
            for target_channel_id in target_channel_ids:
                distribution_tasks.append(_send_translation(target_channel_id, lang_code, text_for_lang))

        if not distribution_tasks:
            logger.warning("No translation results and no attachments to distribute.")
            return

        results = await asyncio.gather(*distribution_tasks)
        if not self.db: logger.error("Database not available, cannot store message map."); return

        insert_data_list = [
            (original_message.id, original_channel.id, lang_code, channel_id, msg_id)
            for (lang_code, channel_id, msg_id) in filter(None, results)
        ]
        if insert_data_list:
            try:
                await self.db.executemany(
                    "INSERT OR REPLACE INTO message_map (original_message_id, original_channel_id, target_language, target_channel_id, translated_message_id) VALUES (?, ?, ?, ?, ?)",
                    insert_data_list
                )
                await self.db.commit()
                logger.info(f"Successfully stored/updated {len(insert_data_list)} mappings in database for original message {original_message.id}.")
            except Exception as e:
                logger.error(f"Failed to store message mappings in database for original message {original_message.id}: {e}", exc_info=True)
                try: await self.db.rollback()
                except Exception as e_roll: logger.error(f"Database rollback failed: {e_roll}")

            await self._store_content_hash(original_message.id, original_message.content)

        logger.info(f"Finished distributing messages for original message {original_message.id}.")

    def calculate_effective_length(self, text: str) -> int:
        """
        Calculates the 'effective' length of the text, giving higher weight to CJK characters.
        This helps estimate potential token usage more accurately for separation logic.
        """
        effective_length = 0
        for char in text:
            # Check if character is CJK (Unicode ranges)
            # CJK Unified Ideographs: U+4E00 to U+9FFF
            # Hangul Syllables: U+AC00 to U+D7AF
            # Hiragana: U+3040 to U+309F
            # Katakana: U+30A0 to U+30FF
            # CJK Symbols and Punctuation: U+3000 to U+303F
            # Halfwidth and Fullwidth Forms: U+FF00 to U+FFEF (includes fullwidth Latin chars)
            if (
                '\u4e00' <= char <= '\u9fff' or
                '\uac00' <= char <= '\ud7af' or
                '\u3040' <= char <= '\u309f' or
                '\u30a0' <= char <= '\u30ff' or
                '\u3000' <= char <= '\u303f' or
                '\uff00' <= char <= '\uffef'
            ):
                effective_length += 2 # Assign double weight
            else:
                effective_length += 1 # Assign single weight
        return effective_length

    async def update_translated_messages(self, original_message_id: int, new_translations: dict, tracked_translations: list):
        """
        Finds and edits translated messages, preserving the new format.
        """
        update_tasks = []

        async def _edit_translation(lang_code, translated_message_id: int, target_channel_id: int, new_text):
            try:
                target_channel = self.get_channel(target_channel_id)
                if not target_channel:
                     logger.warning(f"Could not find target channel {target_channel_id} for message {translated_message_id} (lang {lang_code}). Removing entry from map.")
                     if self.db:
                         try:
                             await self.db.execute("DELETE FROM message_map WHERE original_message_id = ? AND target_channel_id = ?", (original_message_id, target_channel_id))
                             await self.db.commit()
                             logger.info(f"Removed missing channel entry from DB for original {original_message_id}, lang {lang_code}")
                         except Exception as e_del: logger.error(f"Failed to remove DB entry for missing channel: {e_del}")
                     return

                translated_message = await target_channel.fetch_message(translated_message_id)

                if translated_message.embeds:
                    original_embed = translated_message.embeds[0]
                    # --- Modified: Only update description ---
                    # Create a new embed by copying, ensuring other fields (author, image, links) are preserved
                    new_embed = original_embed.copy()
                    # Update only the description with the new translation (or None if no text)
                    new_embed.description = fit_embed_description(new_text)
                    # --- End Modification ---
                    await translated_message.edit(embed=new_embed)
                    logger.info(f"Successfully edited translated message {translated_message_id} in channel '{target_channel.name}' for language {lang_code}.")
                else:
                    logger.warning(f"Translated message {translated_message_id} has no embed to edit.")

            except discord.NotFound:
                logger.warning(f"Translated message {translated_message_id} not found in channel {target_channel_id} (likely deleted). Removing from map.")
                if self.db:
                    try:
                        await self.db.execute("DELETE FROM message_map WHERE original_message_id = ? AND target_channel_id = ?", (original_message_id, target_channel_id))
                        await self.db.commit()
                        logger.info(f"Removed deleted message entry from DB for original {original_message_id}, lang {lang_code}")
                    except Exception as e_del: logger.error(f"Failed to remove DB entry for deleted message: {e_del}")
            except discord.Forbidden:
                logger.error(f"Permission error editing message {translated_message_id} in channel {target_channel_id}.")
            except Exception as e:
                logger.error(f"Unexpected error editing translated message {translated_message_id}: {e}", exc_info=True)

        # Create tasks to edit each translated message
        for lang, msg_id, chan_id in tracked_translations:
            if lang in new_translations:
                update_tasks.append(
                    _edit_translation(lang, msg_id, chan_id, new_translations[lang])
                )
            else:
                 logger.warning(f"New translation missing for language {lang} during update for original message {original_message_id}.")

        # Run update tasks
        if update_tasks:
            await asyncio.gather(*update_tasks)
            logger.info(f"Finished updating translations for original message {original_message_id}.")

    # --- New Translation Service Methods ---

    def _init_openai_client(self, service_id, config):
        """Initializes an OpenAI-compatible client based on config."""
        try:
            provider = config.get('provider', 'unknown')
            base_url = config.get('base_url')
            api_key = config.get('api_key')
            
            # Ollama不需要實際初始化OpenAI client，只需要儲存config
            if provider == 'ollama':
                self.translation_clients[service_id] = {
                    'client': None,  # Ollama不使用OpenAI client
                    'provider': provider,
                    'model': config.get('model'),
                    'config': config
                }
                logger.info(f"Initialized Ollama configuration for service ID: {service_id} (Model: {config.get('model')})")
                return True

            if not base_url or not api_key:
                logger.error(f"Missing base_url or api_key for {provider} service ({service_id}). Cannot initialize.")
                return False

            model = config.get('model')
            if provider == 'azure':
                # Azure OpenAI: base_url is the resource endpoint; the deployment name is used as the model.
                client = AsyncAzureOpenAI(
                    azure_endpoint=base_url,
                    api_key=api_key,
                    api_version=config.get('api_version') or '2024-10-21',
                )
                model = config.get('deployment_name') or model
            else:
                client = AsyncOpenAI(base_url=base_url, api_key=api_key)

            self.translation_clients[service_id] = {
                'client': client,
                'provider': provider,
                'model': model,
                'config': config # Store original config for reference
            }

            logger.info(f"Initialized {provider} client for service ID: {service_id} (Model: {config.get('model')})")
            return True
        except Exception as e:
            logger.error(f"Failed to initialize {service_id} client ({config.get('provider', 'unknown')}): {e}", exc_info=True)
            return False

    def _service_chain(self) -> list[str]:
        """
        Ordered list of service IDs to try: primary first, then the configured fallbacks in order.
        Non-Ollama fallbacks are gated by enable_remote_fallback; Ollama fallbacks by
        enable_ollama_fallback (or enable_remote_fallback, for backwards compatibility).
        Each service appears at most once.
        """
        chain = []
        if 'primary' in self.translation_clients:
            chain.append('primary')
        for i, cfg in enumerate(self.translation_services.get('remote_fallbacks', [])):
            service_id = f"fallback_{i}"
            if service_id not in self.translation_clients:
                continue
            is_ollama = isinstance(cfg, dict) and cfg.get('provider') == 'ollama'
            if is_ollama and (self.enable_ollama_fallback or self.enable_remote_fallback):
                chain.append(service_id)
            elif not is_ollama and self.enable_remote_fallback:
                chain.append(service_id)
        return chain

    async def _translate_langs_via_chain(self, text: str, source_lang: str, target_langs: list[str]) -> dict:
        """Walk the service chain; each next service is asked only for the languages still missing."""
        results = {}
        remaining = list(target_langs)
        for service_id in self._service_chain():
            if not remaining:
                break
            provider = self.translation_clients[service_id].get('provider', 'unknown')
            logger.info(f"Attempting translation of {remaining} with service '{service_id}' ({provider})...")
            result = await self._translate_with_service(service_id, text, source_lang, remaining)
            if result:
                results.update(result)
                remaining = [lang for lang in remaining if lang not in results]
                if remaining:
                    logger.warning(f"Service '{service_id}' ({provider}) did not return: {remaining}. Trying next service.")
            else:
                logger.warning(f"Service '{service_id}' ({provider}) failed.")
        return results

    async def translate_with_fallback(self, text: str, source_lang: str, target_langs: list[str]) -> dict | None:
        """
        Translate text into target_langs using primary -> remote fallbacks -> Ollama.
        Returns a dict containing ONLY the languages that were translated successfully
        (no placeholder strings), {} for empty input, or None if every language failed.
        """
        if not text or not text.strip() or not target_langs:
            return {}

        if not self._service_chain():
            logger.error("No translation services are available.")
            return None

        effective_length = self.calculate_effective_length(text)
        threshold = self.settings.get('language_separation_threshold', 1200)
        logger.debug(f"Effective length: {effective_length}, Threshold: {threshold}")

        if effective_length > threshold:
            logger.info(f"Text effective length ({effective_length}) exceeds threshold ({threshold}). Processing languages separately.")
            results = {}
            for lang in target_langs:
                results.update(await self._translate_langs_via_chain(text, source_lang, [lang]))
        else:
            results = await self._translate_langs_via_chain(text, source_lang, target_langs)

        failed = [lang for lang in target_langs if lang not in results]
        if failed:
            logger.error(f"All translation services failed for languages: {failed}")
        if not results:
            return None
        return results

    async def _translate_with_service(self, service_id: str, text: str, source_lang: str, target_langs: list[str]) -> dict | None:
        """Calls one service, retrying up to settings.max_retries times with settings.retry_delay seconds between attempts."""
        max_retries = max(0, int(self.settings.get('max_retries', 0)))
        retry_delay = max(0, float(self.settings.get('retry_delay', 0)))
        for attempt in range(max_retries + 1):
            result = await self._translate_once(service_id, text, source_lang, target_langs)
            if result:
                return result
            if attempt < max_retries:
                logger.info(f"Service '{service_id}' attempt {attempt + 1}/{max_retries + 1} failed. Retrying in {retry_delay}s...")
                await asyncio.sleep(retry_delay)
        return None

    def _build_system_prompt(self, source_lang: str, target_langs: list[str]) -> str:
        example = ", ".join(f'"{lang}": "translation for {lang}"' for lang in target_langs[:2])
        prompt = f"""You are an expert multilingual translator. Translate the user's text from {source_lang} into the following languages: {', '.join(target_langs)}.
Respond ONLY with a valid JSON object containing the translations. The JSON object should have language codes (exactly as provided: {', '.join(target_langs)}) as keys and the corresponding translated text as string values.
Example format: {{ {example} }}
Ensure the output is nothing but the JSON object. Do not include any explanations, markdown formatting around the JSON, or introductory text. Preserve original formatting like markdown (e.g., bold, italics), Discord mentions (<@123>, <#123>, <:emoji:123>), URLs and code blocks unchanged within the translated strings where appropriate, but prioritize accurate translation."""
        if self.settings.get('translation_tone'):
            prompt += f"\n\nTone requirement: {self.settings['translation_tone']}"
        if self.settings.get('special_instructions'):
            prompt += f"\n\nAdditional instructions: {self.settings['special_instructions']}"
        return prompt

    @staticmethod
    def _parse_translation_json(content_str: str, target_langs: list[str], service_label: str) -> dict | None:
        """
        Parse a model response into {lang: translation}. Tolerates ```json fences and leading/trailing
        chatter. Returns only valid, non-empty string translations for requested languages, or None.
        """
        if not content_str:
            logger.error(f"Empty response content from {service_label}.")
            return None
        cleaned = content_str.strip()
        cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned)
        cleaned = re.sub(r'\s*```$', '', cleaned).strip()

        translations = None
        try:
            translations = json.loads(cleaned)
        except json.JSONDecodeError:
            # Fall back to the outermost {...} block in the text.
            start, end = cleaned.find('{'), cleaned.rfind('}')
            if start != -1 and end > start:
                try:
                    translations = json.loads(cleaned[start:end + 1])
                except json.JSONDecodeError as e:
                    logger.error(f"Failed to parse JSON from {service_label}: {e}")
            else:
                logger.error(f"No JSON object found in response from {service_label}.")
        if not isinstance(translations, dict):
            if translations is not None:
                logger.error(f"Response from {service_label} is not a JSON object.")
            logger.debug(f"Raw response from {service_label}: {content_str}")
            return None

        final = {lang: translations[lang] for lang in target_langs
                 if isinstance(translations.get(lang), str) and translations[lang].strip()}
        missing = [lang for lang in target_langs if lang not in final]
        if missing:
            logger.warning(f"{service_label} response missing or invalid translations for: {missing}")
        return final or None

    async def _translate_once(self, service_id: str, text: str, source_lang: str, target_langs: list[str]) -> dict | None:
        """Single translation attempt with one service. Returns the successfully translated subset, or None."""
        if service_id not in self.translation_clients:
            logger.error(f"Translation service '{service_id}' not initialized or found.")
            return None

        service_info = self.translation_clients[service_id]
        client = service_info['client']
        model = service_info['model']
        provider = service_info['provider']
        label = f"service '{service_id}' ({provider})"

        if provider == 'ollama':
            return await self._translate_with_ollama_logic(service_info, text, source_lang, target_langs)

        if not client or not model:
            logger.error(f"Client or model missing for {label}.")
            return None

        try:
            response = await client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": self._build_system_prompt(source_lang, target_langs)},
                          {"role": "user", "content": text}],
                response_format={"type": "json_object"},
                temperature=0.5,
                max_tokens=4000,
            )
            if not response.choices:
                logger.error(f"No choices returned by {label}.")
                return None
            return self._parse_translation_json(response.choices[0].message.content, target_langs, label)
        except (openai.APIError, openai.APIConnectionError, openai.RateLimitError, openai.AuthenticationError, openai.APITimeoutError, openai.BadRequestError) as e:
            logger.error(f"API error with {label}: {type(e).__name__} - Status: {getattr(e, 'status_code', 'N/A')} - {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error during translation with {label}: {e}", exc_info=True)
            return None

    async def _translate_with_ollama_logic(self, service_info: dict, text: str, source_lang: str, target_langs: list[str]) -> dict | None:
        """Translation via Ollama's native /api/generate endpoint."""
        config = service_info['config']
        base_url = config.get('base_url')
        model = config.get('model')
        timeout_seconds = config.get('timeout', 90)

        if not base_url or not model:
            logger.error("Ollama base_url or model is not configured.")
            return None

        full_prompt = f"{self._build_system_prompt(source_lang, target_langs)}\n\nText to translate:\n{text}"
        api_endpoint = f"{base_url.rstrip('/')}/api/generate"
        logger.debug(f"Sending request to Ollama: Endpoint={api_endpoint}, Model={model}")

        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_seconds)) as session:
                async with session.post(
                    api_endpoint,
                    json={"model": model, "prompt": full_prompt, "stream": False, "format": "json"},
                ) as response:
                    response_text = await response.text()
                    if response.status != 200:
                        logger.error(f"Ollama API error: Status {response.status}, Response: {response_text[:500]}")
                        return None
            try:
                inner = json.loads(response_text).get('response')
            except (json.JSONDecodeError, AttributeError):
                inner = response_text
            return self._parse_translation_json(inner, target_langs, f"Ollama ({model})")
        except aiohttp.ClientConnectorError as e:
            logger.error(f"Ollama connection error: Could not connect to {api_endpoint}. Is Ollama running? Error: {e}")
        except asyncio.TimeoutError:
            logger.error(f"Ollama request timed out after {timeout_seconds} seconds.")
        except aiohttp.ClientError as e:
            logger.error(f"Ollama client error: {e}")
        except Exception as e:
            logger.error(f"Unexpected error during Ollama translation: {e}", exc_info=True)
        return None


# --- Main Entry Point ---
if __name__ == "__main__":
    # Read config temporarily
    temp_config = {}
    try:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f: temp_config = yaml.safe_load(f) or {}
    except FileNotFoundError:
        logger.critical(f"Error: Configuration file {CONFIG_FILE} not found. Please create it first.")
        try: TranslationBot(intents=discord.Intents.default(), config_path=CONFIG_FILE).create_example_config()
        except Exception as e_create: logger.error(f"Failed to create example config: {e_create}")
        sys.exit(1)
    except yaml.YAMLError as e: logger.critical(f"Error: Failed to parse configuration file {CONFIG_FILE}: {e}"); sys.exit(1)

    # Validate config (Updated for new structure)
    api_keys = temp_config.get('api_keys', {})
    channels_config = temp_config.get('channels', {})
    translation_services_config = temp_config.get('translation_services', {})
    discord_token = os.getenv('DISCORD_BOT_TOKEN') or api_keys.get('discord_token')

    config_valid = True
    # Check Discord Token
    if not discord_token or discord_token == 'YOUR_DISCORD_BOT_TOKEN':
        logger.critical("Error: Valid Discord Bot Token not configured in api_keys.")
        config_valid = False

    # Check Channels Config
    if not isinstance(channels_config, dict) or not channels_config:
        logger.critical("Error: 'channels' section missing, invalid, or empty in config.yaml.")
        config_valid = False
    elif not any(langs for type_data in channels_config.values() if isinstance(type_data, dict) for langs in type_data.values()):
        logger.critical("Error: No channels defined under standard, read_only, or write_only in config.yaml.")
        config_valid = False

    # Check Translation Services Config (Basic checks)
    if not isinstance(translation_services_config, dict) or not translation_services_config:
         logger.critical("Error: 'translation_services' section missing or invalid in config.yaml.")
         config_valid = False
    else:
        primary_config = translation_services_config.get('primary')
        needs_key = isinstance(primary_config, dict) and primary_config.get('provider') != 'ollama'
        if not isinstance(primary_config, dict) or (needs_key and (not primary_config.get('api_key') or primary_config['api_key'] == 'YOUR_OPENROUTER_API_KEY')):
             logger.critical("Error: Primary translation service ('primary') is not configured correctly (missing or default api_key).")
             # We don't strictly make this False yet, as fallback might be intended, but it's a critical warning.
             # config_valid = False # Uncomment if primary MUST be valid

        # Add more checks here if needed (e.g., for fallback keys if enabled)

    if not config_valid:
        logger.critical("Configuration validation failed. Please check config.yaml and restart.")
        sys.exit(1)

    # Set up Intents
    intents = discord.Intents.default()
    intents.message_content = True
    intents.guilds = True
    intents.messages = True
    logger.info("Configuring Intents...")
    if not intents.message_content:
        logger.critical("CRITICAL: Message Content Intent is NOT enabled in the client code or Developer Portal!")
    else:
         logger.info("Message Content Intent is enabled.")

    # Initialize and run Bot
    bot = TranslationBot(intents=intents, config_path=CONFIG_FILE)
    logger.info("Starting Bot...")
    try:
        bot.run(discord_token, log_handler=None)
    except discord.LoginFailure: logger.critical("Login Failed: Invalid Discord Token.")
    except discord.PrivilegedIntentsRequired: logger.critical("Login Failed: Missing necessary Privileged Intents.")
    except Exception as e: logger.critical(f"Critical error during Bot startup: {e}", exc_info=True)
    finally:
        pass
