# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""The FastAPI application."""

import contextlib
import logging
from collections.abc import AsyncIterator
from importlib.metadata import PackageNotFoundError, version

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from kbel.api.errors import APIError
from kbel.api.routers import components, execution, pipelines
from kbel.api.schemas import Health, PipelineConfig
from kbel.api.services.pipelines import PipelineStore
from kbel.api.settings import Settings

LOG = logging.getLogger(__name__)

DESCRIPTION = """
HTTP interface to [KBEL](https://github.com/lapic-ufjf/kbel): extract triples
from text and link them to a knowledge base (Wikidata by default).

1. Pick the components: `GET /extractors`, `/disambiguators`,
   `/coreference-resolvers`, `/knowledge-bases` and `/constructors` list
   them, and `GET /<kind>/<name>` shows the options of one. A constructor
   is an end-to-end solution that replaces extraction, search and
   disambiguation in `/construct`.
2. Create a pipeline with `POST /pipelines` (or send the configuration inline
   in each request as `pipeline`). Models are loaded once per configuration.
3. Run a step: `/extract`, `/construct`, `/coreference`, `/search` or `/link`.

Requests without a pipeline use the server default (Wikidata search and the
`naive` disambiguator).
"""


def _version() -> str:
    try:
        return version('kbel')
    except PackageNotFoundError:
        return '0.0.0'


def create_app(settings: Settings | None = None) -> FastAPI:
    """The API, configured by `settings` (default: from the environment)."""
    settings = settings or Settings.from_env()
    default_pipeline = PipelineConfig.model_validate(settings.default_pipeline)
    store = PipelineStore(settings.max_pipelines)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        await store.aclose()

    app = FastAPI(title='KBEL API', version=_version(), description=DESCRIPTION,
                  lifespan=lifespan)
    app.state.settings = settings
    app.state.store = store
    app.state.default_pipeline = default_pipeline

    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins),
                           allow_methods=['*'], allow_headers=['*'],
                           expose_headers=['X-Pipeline-Id'])

    @app.exception_handler(APIError)
    async def api_error(request: Request, exc: APIError) -> JSONResponse:
        return JSONResponse({'detail': exc.detail}, status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        LOG.exception('Unexpected error on %s %s', request.method, request.url.path)
        return JSONResponse({'detail': f'Internal error: {type(exc).__name__}: {exc}'},
                            status_code=500)

    @app.get('/', include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse('/docs')

    @app.get('/health', response_model=Health, tags=['Server'], summary='Check the server')
    async def health() -> dict:
        return {'status': 'ok', 'version': app.version, 'pipelines': len(store)}

    app.include_router(components.router)
    app.include_router(pipelines.router)
    app.include_router(execution.router)
    return app
