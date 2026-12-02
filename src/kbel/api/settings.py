# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""Server settings, read from ``KBEL_API_*`` environment variables."""

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

#: Pipeline used by requests that name none: no model to load, no cost.
DEFAULT_PIPELINE: dict[str, Any] = {'knowledge_base': 'wikidata', 'disambiguator': 'naive'}


@dataclass(frozen=True)
class Settings:
    """Settings of the API server.

    Attributes:
        host: Interface to listen on (``KBEL_API_HOST``).
        port: Port to listen on (``KBEL_API_PORT``).
        max_pipelines: Pipelines kept loaded at the same time; the least
            recently used one is closed when a new one is needed
            (``KBEL_API_MAX_PIPELINES``).
        default_pipeline: Configuration used by requests that give neither
            ``pipeline_id`` nor ``pipeline`` (``KBEL_API_DEFAULT_PIPELINE``,
            as JSON).
        cors_origins: Origins allowed to call the API from a browser
            (``KBEL_API_CORS_ORIGINS``, comma separated; none by default).
        log_level: Log level of the server (``KBEL_API_LOG_LEVEL``).
    """

    host: str = '127.0.0.1'
    port: int = 8000
    max_pipelines: int = 8
    default_pipeline: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_PIPELINE))
    cors_origins: tuple[str, ...] = ()
    log_level: str = 'info'

    def __post_init__(self) -> None:
        if self.max_pipelines < 1:
            raise ValueError('max_pipelines must be a positive integer.')

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> 'Settings':
        """The settings given by the ``KBEL_API_*`` variables of `environ`."""
        env = os.environ if environ is None else environ

        def get(name: str, default: Any) -> Any:
            value = env.get(f'KBEL_API_{name}', '').strip()
            return value if value else default

        raw = get('DEFAULT_PIPELINE', None)
        try:
            default_pipeline = json.loads(raw) if raw else dict(DEFAULT_PIPELINE)
        except json.JSONDecodeError as e:
            raise ValueError(f'KBEL_API_DEFAULT_PIPELINE is not valid JSON: {e}') from e
        origins = tuple(o.strip() for o in get('CORS_ORIGINS', '').split(',') if o.strip())
        return cls(
            host=get('HOST', cls.host),
            port=int(get('PORT', cls.port)),
            max_pipelines=int(get('MAX_PIPELINES', cls.max_pipelines)),
            default_pipeline=default_pipeline,
            cors_origins=origins,
            log_level=str(get('LOG_LEVEL', cls.log_level)).lower(),
        )
