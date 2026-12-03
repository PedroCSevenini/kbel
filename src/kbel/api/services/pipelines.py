# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""Configured `KBEL` instances, built once and shared between requests."""

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from kif_lib.search import Search

from kbel.api.errors import (
    APIError,
    InvalidRequestError,
    MissingDependencyError,
    NotFoundError,
)
from kbel.api.schemas import Component, PipelineConfig
from kbel.constructors import Constructor
from kbel.core.kbel import KBEL
from kbel.coreference import CoreferenceResolver
from kbel.disambiguators import Disambiguator
from kbel.extractors import TripleExtractor

LOG = logging.getLogger(__name__)

_ENV_REF = re.compile(r'^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$')
_SECRET_KEY = re.compile(r'(^|_)(api_?key|apikey|key|token|secret|password)s?$', re.IGNORECASE)


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass(eq=False)
class Pipeline:
    """A configured `KBEL` and its bookkeeping."""

    id: str
    config: PipelineConfig
    kbel: KBEL
    created_at: datetime
    last_used_at: datetime
    active: int = 0           # requests using it right now
    removed: bool = False     # no longer in the store; closed once idle
    closed: bool = False

    def info(self) -> dict[str, Any]:
        return {
            'id': self.id,
            'config': mask_secrets(self.config.model_dump(mode='json')),
            'created_at': self.created_at,
            'last_used_at': self.last_used_at,
        }


def pipeline_id(config: PipelineConfig) -> str:
    """The id of a configuration: equal configurations share it."""
    canonical = json.dumps(config.model_dump(mode='json'), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def resolve_env(value: Any) -> Any:
    """`value` with every ``"${VAR}"`` string replaced by the variable VAR."""
    if isinstance(value, str):
        match = _ENV_REF.match(value)
        if match is None:
            return value
        name = match.group(1)
        if name not in os.environ:
            raise InvalidRequestError(f'The environment variable {name} is not set on the server.')
        return os.environ[name]
    if isinstance(value, dict):
        return {k: resolve_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_env(v) for v in value]
    return value


def mask_secrets(value: Any) -> Any:
    """`value` with the strings under secret-looking keys replaced by ``***``.

    ``"${VAR}"`` references are kept: they name a variable, not a secret.
    """
    if isinstance(value, dict):
        return {
            k: ('***' if _SECRET_KEY.search(k) and isinstance(v, str) and v
                and not _ENV_REF.match(v) else mask_secrets(v))
            for k, v in value.items()}
    if isinstance(value, list):
        return [mask_secrets(v) for v in value]
    return value


def _create(label: str, component: Component, factory: Callable[[str, dict], Any]) -> Any:
    options = resolve_env(component.options)
    try:
        return factory(component.name, options)
    except APIError:
        raise
    except ImportError as e:
        raise MissingDependencyError(
            f'The {label} "{component.name}" cannot run on this server: {e}') from e
    except (ValueError, TypeError) as e:
        raise InvalidRequestError(f'Invalid {label} "{component.name}": {e}') from e
    except Exception as e:
        raise APIError(
            f'Could not create the {label} "{component.name}": {type(e).__name__}: {e}') from e


def build_kbel(config: PipelineConfig) -> KBEL:
    """A `KBEL` made of the components of `config` (may load models: blocking)."""
    knowledge_base = _create(
        'knowledge base', config.knowledge_base,
        lambda name, options: Search(name, **{'limit': config.search_limit, **options}))
    parts: dict[str, Any] = {}
    if config.disambiguator is not None:
        parts['disambiguator'] = _create(
            'disambiguator', config.disambiguator,
            lambda name, options: Disambiguator(name, **options))
    if config.extractor is not None:
        parts['extractor'] = _create(
            'extractor', config.extractor,
            lambda name, options: TripleExtractor(name, **options))
    if config.coreference is not None:
        parts['coreference'] = _create(
            'coreference resolver', config.coreference,
            lambda name, options: CoreferenceResolver(name, **options))
    if config.constructor is not None:
        parts['constructor'] = _create(
            'constructor', config.constructor,
            lambda name, options: Constructor(name, **options))
    return KBEL(knowledge_base, search_limit=config.search_limit, **parts)


def close_kbel(kbel: KBEL) -> None:
    """Releases what the components hold (servers, worker processes)."""
    for component in (kbel.extractor, kbel.coreference, kbel.disambiguator, kbel.constructor):
        close = getattr(component, 'close', None)
        if callable(close):
            try:
                close()
            except Exception as e:  # noqa: BLE001 - closing must not stop the others
                LOG.warning(f'Could not close {type(component).__name__}: {e}')


class PipelineStore:
    """The pipelines loaded on the server, least recently used first.

    Building a pipeline may load models, so equal configurations share one
    pipeline (its id is derived from the configuration), and at most
    `max_pipelines` are kept: the least recently used one is closed when a
    new one is needed, as soon as no request is using it.
    """

    def __init__(self, max_pipelines: int = 8,
                 builder: Callable[[PipelineConfig], KBEL] = build_kbel):
        self.max_pipelines = max_pipelines
        self._builder = builder
        self._pipelines: OrderedDict[str, Pipeline] = OrderedDict()
        self._building: dict[str, asyncio.Future] = {}

    def __len__(self) -> int:
        return len(self._pipelines)

    def list(self) -> list[Pipeline]:
        return list(self._pipelines.values())

    def get(self, id: str) -> Pipeline:
        pipeline = self._pipelines.get(id)
        if pipeline is None:
            raise NotFoundError(f'No pipeline "{id}" (it may have been closed to make room '
                                'for others). Create it again with POST /pipelines.')
        self._pipelines.move_to_end(id)
        pipeline.last_used_at = _now()
        return pipeline

    async def get_or_create(self, config: PipelineConfig) -> tuple[Pipeline, bool]:
        """The pipeline of `config`, built if needed; and whether it was built."""
        id = pipeline_id(config)
        if id in self._pipelines:
            return self.get(id), False
        task = self._building.get(id)
        if task is None:
            task = asyncio.ensure_future(asyncio.to_thread(self._builder, config))
            self._building[id] = task
            task.add_done_callback(lambda _: self._building.pop(id, None))
        # Shielded: a request that gives up does not cancel the others' build.
        kbel = await asyncio.shield(task)
        created = id not in self._pipelines
        if created:
            now = _now()
            self._pipelines[id] = Pipeline(id, config, kbel, now, now)
            self._evict()
        return self.get(id), created

    async def delete(self, id: str) -> None:
        pipeline = self._pipelines.pop(id, None)
        if pipeline is None:
            raise NotFoundError(f'No pipeline "{id}".')
        pipeline.removed = True
        if pipeline.active == 0:
            await self._close(pipeline)

    def acquire(self, pipeline: Pipeline) -> KBEL:
        """Marks `pipeline` as in use (see `release`)."""
        pipeline.active += 1
        return pipeline.kbel

    def release(self, pipeline: Pipeline) -> None:
        pipeline.active -= 1
        if pipeline.removed and pipeline.active == 0:
            self._close_later(pipeline)

    @contextlib.asynccontextmanager
    async def use(self, pipeline: Pipeline) -> AsyncIterator[KBEL]:
        kbel = self.acquire(pipeline)
        try:
            yield kbel
        finally:
            self.release(pipeline)

    async def aclose(self) -> None:
        """Closes every pipeline (on shutdown)."""
        pipelines = list(self._pipelines.values())
        self._pipelines.clear()
        for pipeline in pipelines:
            pipeline.removed = True
            await self._close(pipeline)

    def _evict(self) -> None:
        while len(self._pipelines) > self.max_pipelines:
            _, oldest = self._pipelines.popitem(last=False)
            LOG.info(f'Closing pipeline {oldest.id} to make room for a new one.')
            oldest.removed = True
            if oldest.active == 0:
                self._close_later(oldest)

    async def _close(self, pipeline: Pipeline) -> None:
        if not pipeline.closed:
            pipeline.closed = True
            await asyncio.to_thread(close_kbel, pipeline.kbel)

    def _close_later(self, pipeline: Pipeline) -> None:
        if not pipeline.closed:
            pipeline.closed = True
            asyncio.get_running_loop().run_in_executor(None, close_kbel, pipeline.kbel)
