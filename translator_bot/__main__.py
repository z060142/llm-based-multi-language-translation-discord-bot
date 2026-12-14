"""Command-line entry point: ``python -m translator_bot [--config PATH] [--db PATH] [--check]``."""
from __future__ import annotations

import argparse
import logging
import os
import sys

import discord

from .config import ConfigError, load_config, write_example_config

LOG_FORMAT = "%(asctime)s:%(levelname)s:%(name)s: %(message)s"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="translator_bot", description="LLM-based multi-language Discord translation bot")
    parser.add_argument("--config", default=os.getenv("TRANSLATOR_CONFIG", "config.yaml"), help="path to config.yaml")
    parser.add_argument("--db", default=os.getenv("TRANSLATOR_DB", "translator_data.db"), help="path to the SQLite database")
    parser.add_argument("--check", action="store_true", help="validate the configuration and exit")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    log = logging.getLogger("translator_bot")

    if not os.path.exists(args.config):
        write_example_config(args.config)
        log.critical("No configuration found. An example was written to %s; fill it in and start again.", args.config)
        return 1
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        log.critical("%s", exc)
        return 1

    logging.getLogger().setLevel(config.settings.log_level)
    token = config.discord_token()
    problems = []
    if not token:
        problems.append("No Discord token: set DISCORD_BOT_TOKEN or api_keys.discord_token.")
    if not config.channel_map().language_of:
        problems.append("No channels configured.")
    chain = config.translation_services.service_chain()
    if not chain:
        problems.append("No translation service configured (translation_services.primary).")
    for svc in chain:
        if not svc.is_ollama and not svc.resolved_api_key():
            log.warning("Service %s has no API key (set api_key or api_key_env).", svc.label)
    if problems:
        for problem in problems:
            log.critical(problem)
        return 1
    if args.check:
        log.info("Configuration OK: %d channel(s), service chain %s", len(config.channel_map().language_of),
                 [s.label for s in chain])
        return 0

    from .discord_bot import TranslationBot  # imported late so --check works without a gateway

    bot = TranslationBot(config, config_path=args.config, db_path=args.db)
    try:
        bot.run(token, log_handler=None)
    except discord.LoginFailure:
        log.critical("Login failed: the Discord token is invalid.")
        return 1
    except discord.PrivilegedIntentsRequired:
        log.critical("Login failed: enable the Message Content Intent in the Discord Developer Portal.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
