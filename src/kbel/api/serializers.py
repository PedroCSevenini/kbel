# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""JSON and RDF renderings of KBEL and KIF objects."""

import json
import re
from collections.abc import Iterable
from typing import Any, Literal

import rdflib
from kif_lib import (
    IRI,
    ExternalId,
    Graph,
    Item,
    Lexeme,
    Property,
    Quantity,
    SomeValueSnak,
    Statement,
    String,
    Text,
    Time,
    ValueSnak,
)

from kbel.core.candidate import Candidate
from kbel.core.mention import Mention
from kbel.core.results import LinkResult
from kbel.core.triple import Triple

#: Prefixes of the Wikidata RDF vocabulary, used to keep Turtle readable.
RDF_PREFIXES = {
    'wd': 'http://www.wikidata.org/entity/',
    'wds': 'http://www.wikidata.org/entity/statement/',
    'wdv': 'http://www.wikidata.org/value/',
    'wdref': 'http://www.wikidata.org/reference/',
    'wdt': 'http://www.wikidata.org/prop/direct/',
    'p': 'http://www.wikidata.org/prop/',
    'ps': 'http://www.wikidata.org/prop/statement/',
    'psv': 'http://www.wikidata.org/prop/statement/value/',
    'pq': 'http://www.wikidata.org/prop/qualifier/',
    'pqv': 'http://www.wikidata.org/prop/qualifier/value/',
    'pr': 'http://www.wikidata.org/prop/reference/',
    'prv': 'http://www.wikidata.org/prop/reference/value/',
    'wdno': 'http://www.wikidata.org/prop/novalue/',
    'wikibase': 'http://wikiba.se/ontology#',
    'schema': 'http://schema.org/',
    'prov': 'http://www.w3.org/ns/prov#',
}

RDF_MEDIA_TYPES = {'turtle': 'text/turtle', 'ntriples': 'application/n-triples'}


def snake_case(name: str) -> str:
    """``ExternalId`` → ``external_id``, ``IRI`` → ``iri``."""
    return re.sub(r'(?<=[a-z0-9])(?=[A-Z])', '_', name.strip('_')).lower()


def datatype_name(datatype: Any) -> str | None:
    """The name of a KIF datatype: ``item``, ``time``, ``quantity``, ..."""
    if datatype is None:
        return None
    return snake_case(type(datatype).__name__.removesuffix('Datatype'))


def value_to_dict(value: Any) -> dict[str, Any]:
    """A KIF value (entity or literal) as JSON."""
    if isinstance(value, Property):
        return {'type': 'property', 'iri': value.iri.content,
                'datatype': datatype_name(value.range)}
    if isinstance(value, (Item, Lexeme)):
        return {'type': snake_case(type(value).__name__), 'iri': value.iri.content}
    if isinstance(value, Time):
        out: dict[str, Any] = {'type': 'time', 'value': value.time.isoformat()}
        if value.precision is not None:
            out['precision'] = value.precision.name.lower()
        if value.timezone is not None:
            out['timezone'] = value.timezone
        if value.calendar is not None:
            out['calendar'] = value.calendar.iri.content
        return out
    if isinstance(value, Quantity):
        out = {'type': 'quantity', 'amount': str(value.amount)}
        if value.unit is not None:
            out['unit'] = value.unit.iri.content
        if value.lower_bound is not None:
            out['lower_bound'] = str(value.lower_bound)
        if value.upper_bound is not None:
            out['upper_bound'] = str(value.upper_bound)
        return out
    if isinstance(value, Text):
        return {'type': 'text', 'value': value.content, 'language': value.language}
    if isinstance(value, ExternalId):
        return {'type': 'external_id', 'value': value.content}
    if isinstance(value, String):
        return {'type': 'string', 'value': value.content}
    if isinstance(value, IRI):
        return {'type': 'iri', 'iri': value.content}
    return {'type': snake_case(type(value).__name__), 'kif': json.loads(value.to_json())}


def triple_to_dict(triple: Triple) -> dict[str, str]:
    return {'subject': triple.subject, 'predicate': triple.predicate, 'object': triple.object}


def statement_to_dict(statement: Statement) -> dict[str, Any]:
    snak = statement.snak
    if isinstance(snak, ValueSnak):
        kind, value = 'value', value_to_dict(snak.value)
    else:
        kind, value = ('some_value' if isinstance(snak, SomeValueSnak) else 'no_value'), None
    return {
        'subject': value_to_dict(statement.subject),
        'property': value_to_dict(snak.property),
        'snak': kind,
        'value': value,
        'kif': json.loads(statement.to_json()),
    }


def candidate_to_dict(candidate: Candidate) -> dict[str, Any]:
    return {
        'iri': candidate.iri,
        'id': candidate.id,
        'label': candidate.label,
        'description': candidate.description,
        'aliases': list(candidate.aliases),
        'datatype': datatype_name(getattr(candidate, 'datatype', None)),
    }


def link_to_dict(link: LinkResult) -> dict[str, Any]:
    return {
        'entity': value_to_dict(link.entity),
        'candidate': candidate_to_dict(link.candidate) if link.candidate is not None else None,
        'score': float(link.score) if link.score is not None else None,
        'is_literal': link.is_literal,
    }


def mention_to_dict(mention: Mention) -> dict[str, Any]:
    return {
        'term': mention.term,
        'text': mention.text,
        'context': mention.context,
        'entity_type': mention.entity_type.value,
        'language': mention.language,
    }


def mention_links_to_dict(item: tuple[Mention, list[LinkResult]]) -> dict[str, Any]:
    mention, links = item
    return {'mention': mention_to_dict(mention), 'links': [link_to_dict(r) for r in links]}


def linked_triple_to_dict(linked: Any) -> dict[str, Any]:
    """A triple linked by `KBEL._alink_triples` (subject, predicate and object links)."""
    from kbel.core.values import NO_VALUE, SOME_VALUE
    candidates = linked.candidates or ([], [], [])

    def part(links: list[LinkResult], found: list[Candidate]) -> dict[str, Any]:
        return {'links': [link_to_dict(r) for r in links],
                'candidates': [candidate_to_dict(c) for c in found]}

    return {
        'triple': triple_to_dict(linked.triple),
        'subject': part(linked.subject, candidates[0]),
        'predicate': part(linked.predicate, candidates[1]),
        'object': part(linked.object, candidates[2]),
        'snak': {SOME_VALUE: 'some_value', NO_VALUE: 'no_value'}.get(linked.snak, 'value'),
    }


def statements_to_rdf(
        statements: Iterable[Statement], fmt: Literal['turtle', 'ntriples']) -> str:
    """The statements in Wikidata's RDF model, as Turtle or N-Triples."""
    statements = list(statements)
    if not statements:
        return ''
    ntriples = Graph(*statements).to_rdf()
    if fmt == 'ntriples':
        return ntriples
    graph = rdflib.Graph(bind_namespaces='core')
    for prefix, namespace in RDF_PREFIXES.items():
        graph.bind(prefix, namespace, override=True, replace=True)
    graph.parse(data=ntriples, format='nt')
    return graph.serialize(format='turtle')
