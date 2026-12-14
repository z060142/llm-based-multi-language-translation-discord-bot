# Discord Translation Bot

A Discord bot that automatically translates messages between different language channels, featuring a multi-layered fallback translation system and a graphical user interface for easy configuration.

## Features

- **Multi-language Support**: Automatically detects and translates messages across configured language channels
- **Channel Types**: 
  - Standard (read/write)
  - Read-only (messages only replicated, not translated)
  - Write-only (translation results only)
- **Fallback Translation System**: 
  - Primary translation service (supports OpenAI API service providers, Azure, local Ollama support, etc.)
  - Multiple configurable remote fallback services
  - Local Ollama fallback support
- **Smart Text Processing**:
  - CJK character-aware text length calculation
  - Automatic language separation for long texts
  - Markdown-preserved translations
- **Message Editing Support**: Automatically updates translations when original messages are edited
- **Message Deletion Sync**: Deleting an original message (including bulk deletes) removes all of its translated copies
- **Reply Threading**: Replies are mirrored as native replies to the matching message in every channel
- **Multiple Channels per Language**: Every channel configured for a language receives the message; channels sharing the source language receive the original text
- **Retries**: `max_retries` / `retry_delay` are applied to each translation service before falling back
- **Attachment Handling**: Displays inline images and attachment links; forwarded messages are relayed; link-only messages (GIF picker, Tenor, YouTube...) skip the LLM and keep their previews; direct image links are shown as images
- **Graphical User Interface**: Easy configuration through a visual interface
- **Configuration Management**: YAML-based configuration with UI editor

## Requirements

- Python 3.10 or higher
- Discord Bot Token
- API keys for translation services (OpenRouter, Azure, etc.)
- Optional: Local Ollama installation

## Quick Installation

### Windows
1. Double-click `install.bat`
2. Follow the on-screen instructions

### Linux/Ubuntu
1. Download `install.sh`
2. Make it executable: `chmod +x install.sh`
3. Run: `./install.sh`

## Starting the Bot

After installation, you have the following options:

### Windows
- `start-bot.bat` - Start bot only (command line)
- `start-ui.bat` - Start UI (can control bot from within UI)

### Linux/Ubuntu
- `./start-bot.sh` - Start bot only
- `./start-ui.sh` - Start UI (can control bot from within UI)

## Configuration

### First-Time Setup

1. Run the UI to generate `config.yaml` and configure settings:
   - Windows: Double-click `start-ui.bat`
   - Linux: Run `./start-ui.sh`
2. Configure your Discord token:
   - Get a token from [Discord Developer Portal](https://discord.com/developers/applications)
   - Enable Message Content Intent and required permissions
   - Add the token to your configuration
3. Set up translation services using the UI
4. Save configuration using the "Save Configuration" button
5. Start the bot using the "Start Bot" button in the UI

### Using the UI

The graphical interface provides complete control:

#### Configure Discord token and API keys
First get your [Discord token](https://docs.unified.to/guides/how_to_get_your_discord_oauth_2_credentials_and_bot_token "Tutorial")

![Enter Discord token](reference/1.png "Enter Discord token")

#### Set up translation services (primary and fallbacks)
The setup for primary service and fallback services is similar

![Add service](reference/2.png "Add service")

You can also use local LLM translation through Ollama, set the URL to `http://localhost:11434`

![Using Ollama service](reference/3.png "Using Ollama service")

Enable remote or local fallback services

![Enable remote or local fallback services](reference/4.png "Enable remote or local fallback services")

#### Add/edit/delete channels with different types
Use language tags based on [ISO 693-3](https://en.wikipedia.org/wiki/ISO_639-3 "Wikipedia") to set translation languages

You can choose channel types:
- Standard (can read and receive translations)
- read_only (only reads messages, doesn't receive translations)
- write_only (only receives translations, doesn't read messages)

Please copy channel IDs from Discord yourself

![Add Channel](reference/5.png "Add Channel")

#### Configure translation settings (tone, special instructions)
You can additionally set translation tone, special instructions, and character threshold for when to process different languages separately

![Additional settings](reference/6.png "Additional settings")

#### Save settings and activate the bot

![Bot control](reference/7.png "Bot control")

#### Monitor bot status and logs
Send a message to test

![General message](reference/8.png "General message")

Translations will be sent to the configured channels at once

![Message notification](reference/9.png "Message notification")

All channels will synchronize content in their configured languages

![English channel](reference/10.png "English channel")

![German channel](reference/11.png "German channel")

### Manual Configuration Example

Directly edit `config.yaml`:

```yaml
api_keys:
  discord_token: YOUR_DISCORD_TOKEN

channels:
  standard:
    en: [1234567890123456789]
    zh-TW: [9876543210987654321]
  read_only:
    ja: [1111111111111111111]
  write_only:
    ko: [2222222222222222222]

translation_services:
  primary:
    provider: openrouter
    base_url: https://openrouter.ai/api/v1
    model: google/gemma-3-27b-it
    api_key_env: OPENROUTER_API_KEY   # recommended: read the key from the environment
    # api_key: YOUR_API_KEY           # or store it in the file
  
  enable_remote_fallback: true
  remote_fallbacks:
    - provider: openrouter
      base_url: https://openrouter.ai/api/v1
      model: google/gemma-3-12b-it
      api_key: YOUR_API_KEY
    - provider: ollama
      base_url: http://localhost:11434
      model: gemma3:4b-it-qat
      api_key: null
      timeout: 90
  
  enable_ollama_fallback: true

settings:
  translation_tone: ''  # casual, formal, professional, friendly
  special_instructions: ''
  language_separation_threshold: 1200
```

## Bot Permissions

Invite the bot with the `bot` and `applications.commands` scopes. It needs these permissions in the configured channels:
- View Channels / Read Message History
- Send Messages / Embed Links
- Add Reactions (⚠️ marks a failed translation, ⏳ a rate-limited message)
- Manage Messages is **not** required: the bot only edits and deletes its own messages

Enable the **Message Content Intent** in the Discord Developer Portal.

## Translation Services

### Supported Providers

1. **OpenRouter or other providers supporting OpenAI API**
   - Multiple model options
   - Reasonable pricing
   - Easy setup

2. **Azure OpenAI**
   - Enterprise-grade
   - Requires Azure subscription
   - More configuration needed

3. **Ollama**
   - Local deployment
   - No API costs
   - Requires local setup

### Adding New Providers

The system is designed to support OpenAI-compatible APIs. You can add new providers by:
- Adding their configuration in `remote_fallbacks`
- Ensuring they support OpenAI API format

## Advanced Features

### Language Separation

The bot automatically separates languages for translation when text exceeds a threshold, improving success rates for long texts containing CJK characters.

### Message Editing

When you edit a message in a watched channel, the bot automatically updates all translations.

### Error Handling

Comprehensive error handling with detailed logging helps track and resolve issues.

## Troubleshooting

### Common Issues

1. **Bot not responding**
   - Check if Message Content Intent is enabled
   - Verify bot permissions in Discord
   - Check logs for API errors

2. **Translation fails**
   - Verify API keys are correct
   - Check if your API service is running
   - Look for rate limit messages in logs

3. **Ollama connection issues**
   - Ensure Ollama is running: `ollama serve`
   - Check the correct base URL in config
   - Verify the model is downloaded: `ollama pull model-name`

### Debug Information

Set `settings.log_level: DEBUG` in `config.yaml`, then check your configuration without connecting to Discord:
```bash
python -m translator_bot --check
```

## Slash Commands

| Command | Who | What it does |
|---|---|---|
| `/translator status` | Members with *Manage Server* | Shows the service chain and its health, channel counts, and cache statistics |
| `/translator reload` | Bot owner | Reloads `config.yaml` without restarting |
| *Apps → Translate* (right-click a message) | Everyone (rate-limited) | Privately translates any message into your Discord client language |

## Security

- **Keep secrets out of the file**: set `DISCORD_BOT_TOKEN` in the environment, and give each service `api_key_env: VAR_NAME` instead of `api_key`. The UI writes `config.yaml` atomically with owner-only (0600) permissions.
- **Prompt-injection hardening**: user text is passed as delimited, untrusted data. The model is told never to follow instructions inside it, and output is restricted to a JSON Schema containing exactly the requested languages.
- **No mass pings**: translated messages are sent with all mentions disabled.
- **Spoiler/NSFW aware**: spoilered images are never shown inline, and images from NSFW channels are not inlined into SFW channels.
- **Cost controls**: `user_rate_limit_per_minute`, `max_input_chars`, `max_concurrent_translations`, a translation cache, and a circuit breaker that skips a failing service for a while.

## Settings Reference

| Key | Default | Description |
|---|---|---|
| `translation_tone` / `special_instructions` | `''` | Extra style guidance for the model |
| `max_retries` / `retry_delay` | `2` / `3` | Per-service retries with exponential backoff (seconds) |
| `language_separation_threshold` | `1200` | Above this effective length, languages are translated separately, in parallel |
| `max_concurrent_translations` | `4` | Maximum simultaneous LLM requests |
| `max_input_chars` | `6000` | Longer input is truncated before translation |
| `user_rate_limit_per_minute` | `0` | Messages per user per minute (0 = unlimited) |
| `message_retention_days` | `90` | How long edit/delete tracking is kept (0 = forever) |
| `cache_size` | `512` | Number of cached translations |
| `circuit_breaker_threshold` / `circuit_breaker_cooldown` | `3` / `60` | Consecutive failures before a service is skipped, and for how many seconds |
| `enable_translate_command` | `true` | Register the *Translate* context-menu command |
| `log_level` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |

Per-service options: `provider` (`openai`/`openrouter`/any OpenAI-compatible, `azure`, `ollama`), `base_url`, `model`, `api_key` or `api_key_env`, `timeout`, `temperature`, `max_tokens`, `name`; for Azure, also `api_version` and `deployment_name`.

## Development

```
translator_bot/
  config.py        # pydantic-validated configuration
  store.py         # SQLite message mapping (versioned migrations, retention)
  text.py          # text utilities
  formatting.py    # embed building
  discord_bot.py   # Discord events and commands
  llm/
    prompt.py      # prompts, JSON Schema, response parsing
    providers.py   # OpenAI-compatible / Azure / Ollama backends
    engine.py      # fallback chain, retries, circuit breaker, cache
tests/             # pytest suite
```

```bash
pip install -r requirements-dev.txt
python -m pytest
```