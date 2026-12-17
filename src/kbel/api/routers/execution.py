# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""Routes that run the steps of KBEL on a text or on mentions."""

import contextlib
from typing import Annotated, Literal

from fastapi import APIRouter, Body, Query, Request, Response

from kbel.api import examples
from kbel.api.dependencies import get_store, resolve_pipeline, stream_ndjson
from kbel.api.errors import APIError, InvalidRequestError
from kbel.api.schemas import (
    ConstructRequest,
    ConstructResponse,
    CoreferenceRequest,
    CoreferenceResponse,
    ExtractRequest,
    ExtractResponse,
    LinkRequest,
    LinkResponse,
    LinkTriplesRequest,
    LinkTriplesResponse,
    SearchRequest,
    SearchResponse,
)
from kbel.api.serializers import (
    RDF_MEDIA_TYPES,
    candidate_to_dict,
    linked_triple_to_dict,
    mention_links_to_dict,
    statement_to_dict,
    statements_to_rdf,
    triple_to_dict,
)
from kbel.api.services import runner

router = APIRouter(tags=['Execution'])

STREAM = Query(False, description='Stream the results as NDJSON (one JSON object per line) '
                                  'as soon as each one is ready.')
NDJSON = {'application/x-ndjson': {'schema': {'type': 'string'}}}

# Request bodies, with the examples offered by the docs (see kbel.api.examples).
ExtractBody = Annotated[ExtractRequest, Body(openapi_examples=examples.EXTRACT)]
ConstructBody = Annotated[ConstructRequest, Body(openapi_examples=examples.CONSTRUCT)]
CoreferenceBody = Annotated[CoreferenceRequest, Body(openapi_examples=examples.COREFERENCE)]
SearchBody = Annotated[SearchRequest, Body(openapi_examples=examples.SEARCH)]
LinkBody = Annotated[LinkRequest, Body(openapi_examples=examples.LINK)]
LinkTriplesBody = Annotated[LinkTriplesRequest, Body(openapi_examples=examples.LINK_TRIPLES)]


@router.post('/extract', response_model=ExtractResponse, summary='Extract triples from a text',
             responses={200: {'content': NDJSON}})
async def extract(body: ExtractBody, request: Request, stream: bool = STREAM):
    """Splits the text into units (sentences or paragraphs, see `unit`) and
    extracts their triples, in text order.

    Coreferences are resolved first if the pipeline has a resolver. Needs a
    pipeline with an extractor.
    """
    store = get_store(request)
    pipeline = await resolve_pipeline(request, body)
    if stream:
        return stream_ndjson(store, pipeline, lambda kbel: runner.amap(
            triple_to_dict, runner.extract(kbel, body)))
    async with store.use(pipeline) as kbel:
        triples = [triple_to_dict(t) async for t in runner.extract(kbel, body)]
    return {'pipeline_id': pipeline.id, 'triples': triples}


@router.post('/construct', response_model=ConstructResponse,
             summary='Build knowledge-base statements from a text',
             responses={200: {'content': {**NDJSON, **{t: {'schema': {'type': 'string'}}
                                                       for t in RDF_MEDIA_TYPES.values()}}}})
async def construct(
    body: ConstructBody,
    request: Request,
    format: Literal['json', 'turtle', 'ntriples'] = Query(
        'json', description='"turtle" or "ntriples" answer with the statements in RDF '
                            "(Wikidata's model, via KIF)."),
    stream: bool = STREAM,
):
    """The whole pipeline: coreferences (optional), extraction, linking of every
    part of each triple, and one KIF statement per resolved triple.

    Triples with a part that cannot be linked are left out. Needs a pipeline
    with an extractor and a disambiguator, or with a constructor, which then
    builds the statements by itself.
    """
    if stream and format != 'json':
        raise InvalidRequestError('Streaming is only available with format=json.')
    store = get_store(request)
    pipeline = await resolve_pipeline(request, body)
    if stream:
        return stream_ndjson(store, pipeline, lambda kbel: runner.amap(
            statement_to_dict, runner.construct(kbel, body)))
    async with store.use(pipeline) as kbel:
        items = runner.construct(kbel, body)
        async with contextlib.aclosing(items):
            statements = [s async for s in items]
    if format == 'json':
        return {'pipeline_id': pipeline.id,
                'statements': [statement_to_dict(s) for s in statements]}
    try:
        rdf = statements_to_rdf(statements, format)
    except Exception as e:
        raise APIError(f'Could not encode the statements as RDF: {e}') from e
    return Response(rdf, media_type=RDF_MEDIA_TYPES[format],
                    headers={'X-Pipeline-Id': pipeline.id})


@router.post('/coreference', response_model=CoreferenceResponse,
             summary='Resolve the coreferences of a text')
async def coreference(body: CoreferenceBody, request: Request) -> dict:
    """The text with its references made explicit (*She* → *Marie Curie*).
    Needs a pipeline with a coreference resolver."""
    store = get_store(request)
    pipeline = await resolve_pipeline(request, body)
    async with store.use(pipeline) as kbel:
        resolved = await runner.resolve_coreference(kbel, body)
    return {'pipeline_id': pipeline.id, 'text': body.text, 'resolved_text': resolved,
            'changed': resolved != body.text}


@router.post('/search', response_model=SearchResponse,
             summary='Search candidates in the knowledge base')
async def search(body: SearchBody, request: Request) -> dict:
    """The entities of the pipeline's knowledge base that match a term, in the
    order of the search (no disambiguation)."""
    store = get_store(request)
    pipeline = await resolve_pipeline(request, body)
    async with store.use(pipeline) as kbel:
        candidates = await runner.search(kbel, body)
    return {'pipeline_id': pipeline.id,
            'candidates': [candidate_to_dict(c) for c in candidates]}


@router.post('/link', response_model=LinkResponse,
             summary='Link mentions to knowledge-base entities (disambiguation)',
             responses={200: {'content': NDJSON}})
async def link(body: LinkBody, request: Request, stream: bool = STREAM):
    """Searches the candidates of each mention and ranks them with the
    pipeline's disambiguator, using the sentence and context of the mention."""
    store = get_store(request)
    pipeline = await resolve_pipeline(request, body)
    if stream:
        return stream_ndjson(store, pipeline, lambda kbel: runner.amap(
            mention_links_to_dict, runner.link(kbel, body)))
    async with store.use(pipeline) as kbel:
        results = [mention_links_to_dict(r) async for r in runner.link(kbel, body)]
    return {'pipeline_id': pipeline.id, 'results': results}


@router.post('/link-triples', response_model=LinkTriplesResponse,
             summary='Link triples extracted elsewhere',
             responses={200: {'content': NDJSON}})
async def link_triples(body: LinkTriplesBody, request: Request, stream: bool = STREAM):
    """For applications that extract triples themselves: links the subject,
    predicate and object of each triple, with its sentence and context. The
    object follows the datatype of the linked predicate (an item is linked, a
    date or number is parsed in the text's `language`), and with `candidates`
    each part also carries its search results."""
    store = get_store(request)
    pipeline = await resolve_pipeline(request, body)
    if stream:
        return stream_ndjson(store, pipeline, lambda kbel: runner.amap(
            linked_triple_to_dict, runner.link_triples(kbel, body)))
    async with store.use(pipeline) as kbel:
        results = [linked_triple_to_dict(r) async for r in runner.link_triples(kbel, body)]
    return {'pipeline_id': pipeline.id, 'results': results}
