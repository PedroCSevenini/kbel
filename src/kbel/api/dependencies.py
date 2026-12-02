# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""Shared request helpers of the routers."""

import json
import logging
from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import Request
from fastapi.responses import StreamingResponse

from kbel.api.schemas import PipelineConfig, PipelineSelector
from kbel.api.services.pipelines import Pipeline, PipelineStore
from kbel.core.kbel import KBEL

LOG = logging.getLogger(__name__)


def get_store(request: Request) -> PipelineStore:
    return request.app.state.store


async def resolve_pipeline(request: Request, selector: PipelineSelector) -> Pipeline:
    """The pipeline a request asks for: by id, inline, or the server default."""
    store = get_store(request)
    if selector.pipeline_id is not None:
        return store.get(selector.pipeline_id)
    config: PipelineConfig = selector.pipeline or request.app.state.default_pipeline
    pipeline, _ = await store.get_or_create(config)
    return pipeline


def stream_ndjson(
    store: PipelineStore,
    pipeline: Pipeline,
    start: Callable[[KBEL], AsyncIterator[dict[str, Any]]],
) -> StreamingResponse:
    """Streams the items of ``start(kbel)`` as NDJSON, one JSON object per line.

    `start` runs before the response begins, so its errors (an incomplete
    pipeline, say) get a proper status code. An error in the middle of the
    stream is sent as a last line ``{"error": ...}``.
    """
    kbel = store.acquire(pipeline)
    try:
        items = start(kbel)
    except BaseException:
        store.release(pipeline)
        raise

    async def lines() -> AsyncIterator[str]:
        try:
            async for item in items:
                yield json.dumps(item, ensure_ascii=False) + '\n'
        except Exception as e:
            LOG.exception('Streaming failed')
            yield json.dumps({'error': f'{type(e).__name__}: {e}'}, ensure_ascii=False) + '\n'
        finally:
            await items.aclose()
            store.release(pipeline)

    return StreamingResponse(lines(), media_type='application/x-ndjson',
                             headers={'X-Pipeline-Id': pipeline.id})
