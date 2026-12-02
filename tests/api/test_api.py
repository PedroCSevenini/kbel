# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""End-to-end tests of the HTTP API, offline (fake plugins, scripted search)."""

import json
import re
import threading

import pytest

pytest.importorskip('fastapi')

from fastapi.testclient import TestClient
from kif_lib import ItemDatatype, TimeDatatype

from kbel.api import Settings, create_app
from kbel.core.candidate import Candidate
from kbel.core.kbel import KBEL
from kbel.core.triple import Triple
from kbel.coreference import CoreferenceResolver
from kbel.extractors import TripleExtractor

WD = 'http://www.wikidata.org/entity/'

SCRIPT = {
    'Marie Curie was born in Warsaw.': [Triple('Marie Curie', 'place of birth', 'Warsaw')],
    'She was a physicist.': [Triple('She', 'occupation', 'physicist')],
    'Marie Curie was a physicist.': [Triple('Marie Curie', 'occupation', 'physicist')],
    'Alan Turing was born on 23 June 1912.': [
        Triple('Alan Turing', 'date of birth', '23 June 1912')],
}
TEXT = 'Marie Curie was born in Warsaw. She was a physicist.'

KB = {  # term -> (id, datatype of a property); "She" is deliberately missing
    'Marie Curie': ('Q7186', None), 'Warsaw': ('Q270', None), 'physicist': ('Q169470', None),
    'Alan Turing': ('Q7251', None),
    'place of birth': ('P19', ItemDatatype()), 'occupation': ('P106', ItemDatatype()),
    'date of birth': ('P569', TimeDatatype()),
}


class ScriptedExtractor(TripleExtractor, strategy_name='test-api-scripted'):
    """Returns the scripted triples of each sentence."""

    def __init__(self, strategy_name, label: str = 'scripted', api_key: str | None = None,
                 **kwargs):
        super().__init__(**kwargs)
        self.label = label
        self.api_key = api_key
        self.prompts: list = []
        self.closed = threading.Event()

    def _extract(self, text, prompt=None):
        self.prompts.append(prompt)
        return list(SCRIPT.get(text, []))

    def close(self):
        self.closed.set()


class NeedsExtraExtractor(TripleExtractor, strategy_name='test-api-needs-extra'):
    """Stands for a plugin whose optional dependencies are missing."""

    def __init__(self, strategy_name, **kwargs):
        raise ImportError("This plugin requires something: pip install 'kbel[something]'")

    def _extract(self, text, prompt=None):
        return []


class PronounResolver(CoreferenceResolver, strategy_name='test-api-pronouns'):
    """Replaces "She" by a fixed name."""

    def __init__(self, strategy_name, name: str = 'Marie Curie', **kwargs):
        super().__init__(**kwargs)
        self.name = name

    def _clusters(self, texts):
        return [[] for _ in texts]

    def _resolve_batch(self, texts):
        return [re.sub(r'\bShe\b', self.name, t) for t in texts]


DEFAULT = {'knowledge_base': 'empty', 'disambiguator': 'naive', 'extractor': 'test-api-scripted'}


def make_client(**settings) -> TestClient:
    settings.setdefault('default_pipeline', DEFAULT)
    return TestClient(create_app(Settings(**settings)))


@pytest.fixture
def client():
    with make_client() as c:
        yield c


@pytest.fixture
def searches(monkeypatch):
    """Scripted knowledge base; records the searches (term, entity type)."""
    calls = []

    def lookup(self, mention, limit=None):
        calls.append((mention.term, mention.entity_type.value))
        found = KB.get(mention.term)
        if found is None:
            return []
        qid, datatype = found
        return [Candidate(iri=WD + qid, id=qid, label=mention.term,
                          description=f'about {mention.term}', datatype=datatype)]

    monkeypatch.setattr(KBEL, 'candidates_lookup', lookup)
    return calls


def ndjson(response) -> list[dict]:
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def pipeline_of(client, pipeline_id):
    return client.app.state.store.get(pipeline_id)


# -- server ---------------------------------------------------------------------

def test_health(client):
    body = client.get('/health').json()
    assert body['status'] == 'ok' and body['pipelines'] == 0


def test_openapi_documents_every_route(client):
    paths = client.get('/openapi.json').json()['paths']
    for path in ('/extractors', '/disambiguators', '/coreference-resolvers', '/knowledge-bases',
                 '/pipelines', '/extract', '/construct', '/coreference', '/search', '/link'):
        assert path in paths


# -- components -----------------------------------------------------------------

def test_lists_the_shipped_extractors_with_their_extra(client):
    extractors = {e['name']: e for e in client.get('/extractors').json()}
    assert set(TripleExtractor.builtin) <= set(extractors)
    assert extractors['mrebel']['extra'] == 'mrebel'
    assert extractors['test-api-scripted']['description'] == (
        'Returns the scripted triples of each sentence.')


def test_lists_disambiguators_coreference_resolvers_and_knowledge_bases(client):
    assert {'naive', 'sim', 'llm'} <= {d['name'] for d in client.get('/disambiguators').json()}
    assert 'fastcoref' in {c['name'] for c in client.get('/coreference-resolvers').json()}
    assert {'wikidata', 'wikidata-vdb', 'empty'} <= {
        k['name'] for k in client.get('/knowledge-bases').json()}


def test_component_options_come_from_the_constructor(client):
    params = {p['name']: p for p in client.get('/extractors/mrebel').json()['parameters']}
    assert params['num_beams'] == {'name': 'num_beams', 'type': 'int', 'required': False,
                                   'default': 3, 'choices': None}
    assert 'graph' not in params and 'strategy_name' not in params


def test_options_that_only_python_can_pass_are_left_out(client):
    params = {p['name']: p for p in client.get('/extractors/llm').json()['parameters']}
    assert 'model' not in params                       # a LangChain object
    assert params['model_provider']['choices'] == ['ibm', 'openai', 'ollama']


def test_options_forwarded_to_the_base_class_are_listed(client):
    names = [p['name'] for p in
             client.get('/coreference-resolvers/test-api-pronouns').json()['parameters']]
    assert names == ['name', 'replace', 'representative', 'max_words', 'batch_size']


def test_knowledge_base_limit_comes_from_the_pipeline(client):
    names = [p['name'] for p in client.get('/knowledge-bases/wikidata-vdb').json()['parameters']]
    assert 'rerank' in names and 'limit' not in names


def test_unknown_component_is_404(client):
    response = client.get('/disambiguators/nope')
    assert response.status_code == 404
    assert 'nope' in response.json()['detail']


# -- pipelines ------------------------------------------------------------------

def test_equal_configurations_share_a_pipeline(client):
    first = client.post('/pipelines', json={'knowledge_base': 'empty'})
    again = client.post('/pipelines', json={'knowledge_base': {'name': 'empty', 'options': {}}})
    assert first.status_code == 201 and again.status_code == 200
    assert first.json()['id'] == again.json()['id']
    assert [p['id'] for p in client.get('/pipelines').json()] == [first.json()['id']]


def test_get_and_delete_a_pipeline(client):
    created = client.post('/pipelines', json=DEFAULT).json()
    assert client.get(f'/pipelines/{created["id"]}').json()['config']['extractor']['name'] == (
        'test-api-scripted')
    extractor = pipeline_of(client, created['id']).kbel.extractor

    assert client.delete(f'/pipelines/{created["id"]}').status_code == 204
    assert extractor.closed.is_set()
    assert client.get(f'/pipelines/{created["id"]}').status_code == 404
    assert client.delete(f'/pipelines/{created["id"]}').status_code == 404


def test_options_reach_the_plugin(client):
    config = {**DEFAULT, 'extractor': {'name': 'test-api-scripted', 'options': {'label': 'x'}}}
    created = client.post('/pipelines', json=config).json()
    assert pipeline_of(client, created['id']).kbel.extractor.label == 'x'


@pytest.mark.parametrize('config, message', [
    ({'disambiguator': 'nope'}, 'Invalid disambiguator "nope"'),
    ({'knowledge_base': 'nope'}, 'Invalid knowledge base "nope"'),
    ({'extractor': {'name': 'test-api-scripted', 'options': {'bogus': 1}}}, 'bogus'),
])
def test_invalid_components_are_422(client, config, message):
    response = client.post('/pipelines', json=config)
    assert response.status_code == 422
    assert message in response.json()['detail']


def test_unknown_configuration_fields_are_422(client):
    assert client.post('/pipelines', json={'extractors': 'llm'}).status_code == 422


def test_plugin_with_missing_dependencies_is_501(client):
    response = client.post('/pipelines', json={'extractor': 'test-api-needs-extra'})
    assert response.status_code == 501
    assert "kbel[something]" in response.json()['detail']


def test_environment_references_are_resolved_on_the_server(client, monkeypatch):
    monkeypatch.setenv('KBEL_TEST_KEY', 'sk-from-env')
    config = {**DEFAULT, 'extractor': {'name': 'test-api-scripted',
                                       'options': {'api_key': '${KBEL_TEST_KEY}'}}}
    created = client.post('/pipelines', json=config).json()
    assert pipeline_of(client, created['id']).kbel.extractor.api_key == 'sk-from-env'
    assert created['config']['extractor']['options']['api_key'] == '${KBEL_TEST_KEY}'


def test_missing_environment_variable_is_422(client, monkeypatch):
    monkeypatch.delenv('KBEL_TEST_MISSING', raising=False)
    config = {'extractor': {'name': 'test-api-scripted',
                            'options': {'api_key': '${KBEL_TEST_MISSING}'}}}
    response = client.post('/pipelines', json=config)
    assert response.status_code == 422
    assert 'KBEL_TEST_MISSING' in response.json()['detail']


def test_secrets_are_masked(client):
    config = {**DEFAULT, 'extractor': {'name': 'test-api-scripted',
                                       'options': {'api_key': 'sk-secret', 'label': 'shown'}}}
    created = client.post('/pipelines', json=config).json()
    options = client.get(f'/pipelines/{created["id"]}').json()['config']['extractor']['options']
    assert options == {'api_key': '***', 'label': 'shown'}
    assert 'sk-secret' not in client.get('/pipelines').text


def test_least_recently_used_pipeline_is_closed():
    with make_client(max_pipelines=1) as client:
        first = client.post('/pipelines', json=DEFAULT).json()['id']
        extractor = pipeline_of(client, first).kbel.extractor
        client.post('/pipelines', json={**DEFAULT, 'search_limit': 5})
        assert client.get(f'/pipelines/{first}').status_code == 404
        assert extractor.closed.wait(5)


# -- extract --------------------------------------------------------------------

def test_extract_uses_the_default_pipeline(client):
    body = client.post('/extract', json={'text': TEXT}).json()
    assert body['triples'] == [
        {'subject': 'Marie Curie', 'predicate': 'place of birth', 'object': 'Warsaw'},
        {'subject': 'She', 'predicate': 'occupation', 'object': 'physicist'},
    ]
    assert body['pipeline_id'] == client.get('/pipelines').json()[0]['id']


def test_extract_forwards_the_prompt(client):
    body = client.post('/extract', json={'text': TEXT, 'prompt': 'only births'}).json()
    assert set(pipeline_of(client, body['pipeline_id']).kbel.extractor.prompts) == {'only births'}


def test_extract_with_a_pipeline_id_and_inline(client):
    pipeline_id = client.post('/pipelines', json=DEFAULT).json()['id']
    by_id = client.post('/extract', json={'text': TEXT, 'pipeline_id': pipeline_id}).json()
    inline = client.post('/extract', json={'text': TEXT, 'pipeline': DEFAULT}).json()
    assert by_id['pipeline_id'] == inline['pipeline_id'] == pipeline_id


def test_extract_with_coreference_resolves_first(client):
    config = {**DEFAULT, 'coreference': 'test-api-pronouns'}
    body = client.post('/extract', json={'text': TEXT, 'pipeline': config}).json()
    assert body['triples'][1]['subject'] == 'Marie Curie'


def test_extract_streams_ndjson(client):
    response = client.post('/extract?stream=true', json={'text': TEXT})
    assert response.headers['content-type'].startswith('application/x-ndjson')
    assert [t['subject'] for t in ndjson(response)] == ['Marie Curie', 'She']
    assert response.headers['x-pipeline-id']


def test_extract_without_an_extractor_is_422(client):
    for stream in ('false', 'true'):
        response = client.post(f'/extract?stream={stream}',
                               json={'text': TEXT, 'pipeline': {'knowledge_base': 'empty'}})
        assert response.status_code == 422
        assert '"extractor"' in response.json()['detail']


def test_pipeline_id_and_pipeline_together_are_422(client):
    response = client.post('/extract', json={'text': TEXT, 'pipeline_id': 'x', 'pipeline': {}})
    assert response.status_code == 422


def test_unknown_pipeline_id_is_404(client):
    assert client.post('/extract', json={'text': TEXT, 'pipeline_id': 'nope'}).status_code == 404


# -- construct ------------------------------------------------------------------

def test_construct_returns_statements(client, searches):
    body = client.post('/construct', json={'text': TEXT}).json()
    assert len(body['statements']) == 1       # ("She", ...) cannot be linked
    statement = body['statements'][0]
    assert statement['subject'] == {'type': 'item', 'iri': WD + 'Q7186'}
    assert statement['property'] == {'type': 'property', 'iri': WD + 'P19', 'datatype': 'item'}
    assert statement['snak'] == 'value'
    assert statement['value'] == {'type': 'item', 'iri': WD + 'Q270'}
    assert statement['kif']['class'] == 'Statement'


def test_construct_parses_literals(client, searches):
    body = client.post('/construct', json={'text': 'Alan Turing was born on 23 June 1912.'}).json()
    value = body['statements'][0]['value']
    assert value['type'] == 'time' and value['value'].startswith('1912-06-23')
    assert value['precision'] == 'day'


def test_construct_as_turtle_and_ntriples(client, searches):
    turtle = client.post('/construct?format=turtle', json={'text': TEXT})
    assert turtle.headers['content-type'].startswith('text/turtle')
    assert 'wd:Q7186' in turtle.text and 'wdt:P19' in turtle.text

    ntriples = client.post('/construct?format=ntriples', json={'text': TEXT})
    assert ntriples.headers['content-type'].startswith('application/n-triples')
    assert f'<{WD}Q7186>' in ntriples.text


def test_construct_streams_ndjson(client, searches):
    response = client.post('/construct?stream=true', json={'text': TEXT})
    assert [s['value']['iri'] for s in ndjson(response)] == [WD + 'Q270']


def test_construct_streams_only_json(client):
    assert client.post('/construct?stream=true&format=turtle',
                       json={'text': TEXT}).status_code == 422


def test_construct_without_a_disambiguator_is_422(client):
    config = {'knowledge_base': 'empty', 'extractor': 'test-api-scripted'}
    response = client.post('/construct', json={'text': TEXT, 'pipeline': config})
    assert response.status_code == 422
    assert 'disambiguator' in response.json()['detail']


# -- coreference ----------------------------------------------------------------

def test_coreference(client):
    config = {'knowledge_base': 'empty', 'coreference': 'test-api-pronouns'}
    body = client.post('/coreference', json={'text': TEXT, 'pipeline': config}).json()
    assert body['resolved_text'] == 'Marie Curie was born in Warsaw. Marie Curie was a physicist.'
    assert body['changed'] is True and body['text'] == TEXT


def test_coreference_without_a_resolver_is_422(client):
    assert client.post('/coreference', json={'text': TEXT}).status_code == 422


# -- search and link ------------------------------------------------------------

def test_search(client, searches):
    body = client.post('/search', json={'term': 'place of birth', 'entity_type': 'property'}).json()
    assert body['candidates'] == [{
        'iri': WD + 'P19', 'id': 'P19', 'label': 'place of birth',
        'description': 'about place of birth', 'aliases': [], 'datatype': 'item'}]
    assert searches == [('place of birth', 'property')]


def test_link(client, searches):
    mentions = [{'term': 'Warsaw', 'text': 'Marie Curie was born in Warsaw.'}, {'term': 'She'}]
    body = client.post('/link', json={'mentions': mentions}).json()
    first, second = body['results']
    assert first['mention']['term'] == 'Warsaw'
    assert first['links'][0]['entity'] == {'type': 'item', 'iri': WD + 'Q270'}
    assert first['links'][0]['candidate']['label'] == 'Warsaw'
    assert first['links'][0]['is_literal'] is False
    assert second == {'mention': {'term': 'She', 'text': 'She', 'context': None,
                                  'entity_type': 'item', 'language': None}, 'links': []}


def test_link_streams_ndjson(client, searches):
    response = client.post('/link?stream=true', json={'mentions': [{'term': 'Warsaw'}]})
    assert [r['mention']['term'] for r in ndjson(response)] == ['Warsaw']


def test_link_needs_mentions(client):
    assert client.post('/link', json={'mentions': []}).status_code == 422
