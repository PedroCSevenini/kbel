# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""HTTP API for KBEL, built with FastAPI.

Install it with the ``api`` extra and start it with ``kbel-api`` (or
``python -m kbel.api``); the interactive documentation is served at
``/docs``.
"""

from kbel.api.app import create_app
from kbel.api.settings import Settings

__all__ = ['Settings', 'create_app']
