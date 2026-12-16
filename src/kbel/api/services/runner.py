# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""The steps of KBEL, run on a configured pipeline.

Each function checks that the pipeline has the components the step needs
*before* returning, so that an incomplete pipeline is reported as a client
error even when the results are streamed.
"""

import contextlib
from collections.abc import AsyncIterator, Callable
from typing import TypeVar

from kif_lib import Statement

from kbel.api.errors import InvalidRequestError
from kbel.api.schemas import (
    ConstructRequest,
    CoreferenceRequest,
    ExtractRequest,
    LinkRequest,
    LinkTriplesRequest,
    SearchRequest,
)
from kbel.core.candidate import Candidate
from kbel.core.kbel import KBEL
from kbel.core.mention import Mention
from kbel.core.results import LinkResult
from kbel.core.triple import Triple

T = TypeVar('T')
U = TypeVar('U')

_PARTS = {
    'extractor': 'an extractor',
    'disambiguator': 'a disambiguator',
    'coreference': 'a coreference resolver',
}


def require(kbel: KBEL, *parts: str) -> None:
    """Raises `InvalidRequestError` if `kbel` lacks one of `parts`."""
    missing = [part for part in parts if getattr(kbel, part) is None]
    if missing:
        needs = ' and '.join(_PARTS[part] for part in missing)
        fields = ', '.join(f'"{part}"' for part in missing)
        raise InvalidRequestError(
            f'This step needs {needs}; set {fields} in the pipeline configuration.')


async def amap(fn: Callable[[T], U], items: AsyncIterator[T]) -> AsyncIterator[U]:
    """`fn` applied to each item; closing it closes `items` (cancelling its work)."""
    async with contextlib.aclosing(items):
        async for item in items:
            yield fn(item)


def extract(kbel: KBEL, request: ExtractRequest) -> AsyncIterator[Triple]:
    require(kbel, 'extractor')
    return kbel.aextract(request.text, max_concurrency=request.max_concurrency,
                         prompt=request.prompt, graph=False, unit=request.unit)


def construct(kbel: KBEL, request: ConstructRequest) -> AsyncIterator[Statement]:
    if kbel.constructor is None:  # a constructor replaces the stages below
        require(kbel, 'extractor', 'disambiguator')
    return kbel.aconstruct(request.text, language=request.language,
                           search_limit=request.search_limit,
                           max_concurrency=request.max_concurrency, unit=request.unit)


async def resolve_coreference(kbel: KBEL, request: CoreferenceRequest) -> str:
    require(kbel, 'coreference')
    return await kbel.aresolve_coreference(request.text)


async def search(kbel: KBEL, request: SearchRequest) -> list[Candidate]:
    mention = Mention(term=request.term, text=request.term,
                      entity_type=request.entity_type, language=request.language)
    return await kbel.acandidates_lookup(mention, request.limit)


def link(kbel: KBEL, request: LinkRequest) -> AsyncIterator[tuple[Mention, list[LinkResult]]]:
    require(kbel, 'disambiguator')
    return kbel.alink_many([m.to_mention() for m in request.mentions],
                           search_limit=request.search_limit, limit=request.limit,
                           max_concurrency=request.max_concurrency)


def link_triples(kbel: KBEL, request: LinkTriplesRequest) -> AsyncIterator:
    """The `_Linked` of each triple, in order (see `KBEL.alink_triples`)."""
    require(kbel, 'disambiguator')
    items = [(Triple(t.subject, t.predicate, t.object), t.text, t.context) for t in request.triples]
    return kbel._alink_triples(items, request.language, kbel._limit(request.search_limit),
                               request.limit, request.max_concurrency,
                               with_candidates=request.candidates)
