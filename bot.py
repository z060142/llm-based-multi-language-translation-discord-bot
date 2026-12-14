# -*- coding: utf-8 -*-
"""Backwards-compatible launcher. The implementation lives in the ``translator_bot`` package.

    python bot.py                 # same as: python -m translator_bot
    python bot.py --check         # validate config.yaml and exit
"""
import sys

from translator_bot.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
