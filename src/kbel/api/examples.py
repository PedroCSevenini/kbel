# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""Ready-to-run request bodies, listed in the interactive docs (/docs).

The options of a component depend on the plugin (``GET /<kind>/<name>``
lists them), so the request schemas cannot spell them out; these examples
are where the docs show them. Swagger UI offers them in a menu above each
request body, and fills the body with the first one.
"""

from typing import Any

TEXT = ('Alan Turing was born in London on 23 June 1912. '
        "Turing studied at King's College, Cambridge. "
        'Turing worked at Bletchley Park during the Second World War.')
PRONOUN_TEXT = ('Marie Curie was born in Warsaw. She moved to Paris in 1891, '
                'where her husband Pierre worked.')

#: The API key is read from the server's environment, never sent.
LLM_OPTIONS = {
    'model_name': 'openai/gpt-4o-mini',
    'model_provider': 'openai',
    'model_endpoint': 'https://openrouter.ai/api/v1',
    'model_apikey': '${OPENROUTER_API_KEY}',
    'model_params': {'temperature': 0},
}
LLM_EXTRACTOR = {'name': 'llm', 'options': LLM_OPTIONS}
COREFERENCE_ALL = {'name': 'fastcoref', 'options': {'replace': 'all'}}

FULL_PIPELINE = {
    'knowledge_base': 'wikidata',
    'coreference': COREFERENCE_ALL,
    'extractor': LLM_EXTRACTOR,
    'disambiguator': 'naive',
}
LLM_PIPELINE = {'knowledge_base': 'wikidata', 'extractor': LLM_EXTRACTOR,
                'disambiguator': 'naive'}
LLM_CONSTRUCTOR = {'name': 'llm', 'options': LLM_OPTIONS}
WIKONTIC_EXTRACTOR = {'name': 'wikontic', 'options': {
    'model': 'openai/gpt-4o-mini', 'api_key': '${OPENROUTER_API_KEY}'}}
WIKONTIC_PIPELINE = {'knowledge_base': 'wikidata', 'extractor': WIKONTIC_EXTRACTOR,
                     'disambiguator': 'naive'}
WIKONTIC_NOTE = ('Needs the `wikontic` extra on the server. Slow: the first pipeline embeds '
                 'the Wikidata ontology (a few minutes), and each paragraph takes several '
                 'LLM calls.')
CONSTRUCTOR_NOTE = ('The LLM writes the statements itself, with the Wikidata identifiers it '
                    'knows: no extractor, search or disambiguator. Other options: '
                    '`vocabulary` ("wikidata" or "dbpedia"), `instructions`, `unit`.')

PIPELINE_ID = {
    'summary': 'Use a pipeline created with POST /pipelines',
    'description': 'Replace the value of `pipeline_id` by the `id` that POST /pipelines '
                   'returned. Send either `pipeline_id` or `pipeline`, not both.',
}


def _example(summary: str, value: dict[str, Any], description: str | None = None) -> dict:
    example: dict[str, Any] = {'summary': summary, 'value': value}
    if description:
        example['description'] = description
    return example


def _by_id(**fields: Any) -> dict:
    return {**PIPELINE_ID, 'value': {'pipeline_id': 'paste-the-id-here', **fields}}


PIPELINES = {
    'full': _example(
        'Coreference + LLM extractor + naive disambiguator', FULL_PIPELINE,
        'Runs every step: /extract, /construct, /coreference, /search and /link. '
        '`replace: "all"` also turns short names into the full one ("Turing" → "Alan Turing").'),
    'llm': _example('LLM extractor + naive disambiguator (no coreference)', LLM_PIPELINE),
    'wikontic': _example('Wikontic extractor + naive disambiguator', WIKONTIC_PIPELINE,
                         WIKONTIC_NOTE),
    'constructor': _example('LLM constructor (end to end)', {'constructor': LLM_CONSTRUCTOR},
                            CONSTRUCTOR_NOTE),
    'coreference': _example(
        'Coreference only', {'coreference': COREFERENCE_ALL},
        'For /coreference. Options of fastcoref: `replace` ("pronouns" or "all"), '
        '`representative` ("first" or "longest"), `model_name` ("fcoref" or the slower, '
        'more accurate "lingmess"); see GET /coreference-resolvers/fastcoref.'),
    'search': _example(
        'Knowledge base only', {'knowledge_base': 'wikidata', 'disambiguator': 'naive',
                                'search_limit': 5},
        'For /search and /link.'),
}

EXTRACT = {
    'llm': _example('LLM extractor', {'pipeline': {'extractor': LLM_EXTRACTOR}, 'text': TEXT}),
    'coreference': _example(
        'Coreference first, then the LLM extractor',
        {'pipeline': {'coreference': COREFERENCE_ALL, 'extractor': LLM_EXTRACTOR},
         'text': TEXT}),
    'prompt': _example(
        'Own prompt', {
            'pipeline': {'extractor': LLM_EXTRACTOR},
            'text': TEXT,
            'prompt': (
                'Extract only where the person was born, studied and worked, as triples. '
                'Use these predicates: place of birth, date of birth, educated at, employer. '
                'Return one triple per line, in the format: '
                'subject: <subject> | predicate: <predicate> | object: <object>'),
        },
        'The prompt replaces the default system prompt of the LLM extractor; the text is '
        'sent separately. Ask for one triple per line as above, or for a JSON list of '
        '{"subject", "predicate", "object"} objects.'),
    'sentence': _example(
        'One sentence at a time', {'pipeline': {'extractor': LLM_EXTRACTOR}, 'text': TEXT,
                                   'unit': 'sentence'},
        'LLM extractors get a paragraph at a time by default; `unit: "sentence"` sends '
        'each sentence on its own (more calls, less context).'),
    'wikontic': _example('Wikontic extractor',
                         {'pipeline': {'extractor': WIKONTIC_EXTRACTOR}, 'text': TEXT},
                         WIKONTIC_NOTE),
    'by_id': _by_id(text=TEXT),
}

CONSTRUCT = {
    'full': _example(
        'Coreference + LLM extractor + naive disambiguator',
        {'pipeline': FULL_PIPELINE, 'text': TEXT, 'language': 'en'}),
    'llm': _example('Without coreference',
                    {'pipeline': LLM_PIPELINE, 'text': TEXT, 'language': 'en'}),
    'wikontic': _example('Wikontic extractor + naive disambiguator',
                         {'pipeline': WIKONTIC_PIPELINE, 'text': TEXT, 'language': 'en'},
                         WIKONTIC_NOTE),
    'constructor': _example('LLM constructor (end to end)',
                            {'pipeline': {'constructor': LLM_CONSTRUCTOR}, 'text': TEXT,
                             'language': 'en'}, CONSTRUCTOR_NOTE),
    'by_id': _by_id(text=TEXT, language='en'),
}

COREFERENCE = {
    'pronouns': _example(
        'Replace pronouns (default)', {'pipeline': {'coreference': 'fastcoref'},
                                       'text': PRONOUN_TEXT},
        '"She" → "Marie Curie", "her husband" → "Marie Curie\'s husband".'),
    'all': _example(
        'Replace every later mention', {'pipeline': {'coreference': COREFERENCE_ALL},
                                         'text': TEXT},
        '`replace: "all"` also replaces names and descriptions: "Turing" → "Alan Turing".'),
    'longest': _example(
        'Name each entity by its longest mention',
        {'pipeline': {'coreference': {'name': 'fastcoref', 'options': {
            'replace': 'all', 'representative': 'longest'}}},
         'text': TEXT}),
    'by_id': _by_id(text=PRONOUN_TEXT),
}

SEARCH = {
    'item': _example('Search an item', {'term': 'Alan Turing'},
                     'Without a pipeline, the server default (Wikidata) answers.'),
    'property': _example('Search a property', {'term': 'educated at',
                                               'entity_type': 'property'}),
    'limit': _example('Fewer candidates', {'term': 'Cambridge', 'limit': 3}),
    'by_id': _by_id(term='Alan Turing'),
}

_MENTIONS = [
    {'term': 'Turing', 'text': "Turing studied at King's College, Cambridge.", 'context': TEXT},
    {'term': 'educated at', 'text': "Turing studied at King's College, Cambridge.",
     'entity_type': 'property'},
]

LINK = {
    'naive': _example(
        'Naive disambiguator (server default)', {'mentions': _MENTIONS, 'limit': 3},
        'Keeps the order of the search.'),
    'llm': _example(
        'LLM disambiguator', {
            'pipeline': {'knowledge_base': 'wikidata',
                         'disambiguator': {'name': 'llm', 'options': LLM_OPTIONS}},
            'mentions': _MENTIONS, 'limit': 3},
        'The LLM picks the candidates that fit the sentence and its context.'),
    'by_id': _by_id(mentions=_MENTIONS, limit=3),
}


_TRIPLES = [
    {'subject': 'Marie Curie', 'predicate': 'place of birth', 'object': 'Varsóvia',
     'text': 'Marie Curie nasceu em Varsóvia, em 7 de novembro de 1867.'},
    {'subject': 'Marie Curie', 'predicate': 'date of birth', 'object': '7 de novembro de 1867',
     'text': 'Marie Curie nasceu em Varsóvia, em 7 de novembro de 1867.'},
]

LINK_TRIPLES = {
    'naive': _example(
        'Triples extracted elsewhere (server default)', {'triples': _TRIPLES, 'language': 'pt',
                                                         'limit': 1},
        'The object follows the datatype of the linked predicate: a place is linked, the '
        'date is read in Portuguese.'),
    'llm': _example(
        'LLM disambiguator that may refuse', {
            'pipeline': {'knowledge_base': 'wikidata',
                         'disambiguator': {'name': 'llm',
                                           'options': {**LLM_OPTIONS, 'allow_none': True}}},
            'triples': _TRIPLES, 'language': 'pt', 'limit': 1},
        'With allow_none the LLM may answer that no candidate fits; the part then has no links.'),
}
