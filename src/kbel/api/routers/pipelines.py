# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""Routes that configure pipelines: a knowledge base plus the chosen plugins."""

from typing import Annotated

from fastapi import APIRouter, Body, Request, Response, status

from kbel.api import examples
from kbel.api.dependencies import get_store
from kbel.api.schemas import PipelineConfig, PipelineInfo

router = APIRouter(prefix='/pipelines', tags=['Pipelines'])


@router.post('', response_model=PipelineInfo, status_code=status.HTTP_201_CREATED,
             summary='Create (or reuse) a pipeline',
             responses={200: {'model': PipelineInfo,
                              'description': 'A pipeline with this configuration already exists.'}})
async def create_pipeline(
    config: Annotated[PipelineConfig, Body(openapi_examples=examples.PIPELINES)],
    request: Request,
    response: Response,
) -> dict:
    """Loads the components of `config` once, so that later requests reuse them.

    The id is derived from the configuration: creating the same
    configuration again returns the existing pipeline (status 200).
    """
    pipeline, created = await get_store(request).get_or_create(config)
    if not created:
        response.status_code = status.HTTP_200_OK
    return pipeline.info()


@router.get('', response_model=list[PipelineInfo], summary='List the loaded pipelines')
async def list_pipelines(request: Request) -> list[dict]:
    return [p.info() for p in get_store(request).list()]


@router.get('/{pipeline_id}', response_model=PipelineInfo, summary='Get a pipeline')
async def get_pipeline(pipeline_id: str, request: Request) -> dict:
    return get_store(request).get(pipeline_id).info()


@router.delete('/{pipeline_id}', status_code=status.HTTP_204_NO_CONTENT,
               summary='Close a pipeline and free its resources')
async def delete_pipeline(pipeline_id: str, request: Request) -> Response:
    await get_store(request).delete(pipeline_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
