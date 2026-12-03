# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

import asyncio
import sys
import threading

import pytest

from kbel import Triple, TripleExtractor
from kbel.extractors.wikontic import WikonticTripleExtractor

ANSWER = {'triplets': [
    {'subject': 'Steven Paul Jobs', 'relation': 'date of birth', 'object': 'February 24, 1955',
     'subject_type': 'human', 'object_type': 'calendar date', 'qualifiers': []},
    {'subject': 'Steven Paul Jobs', 'relation': 'position held', 'object': 'chairman',
     'subject_type': 'human', 'object_type': 'corporate title',
     'qualifiers': [{'relation': 'organization', 'object': 'Pixar'}]},
    {'subject': 'Steven  Paul Jobs', 'relation': 'date of birth', 'object': 'February 24, 1955'},
    {'subject': 'Apple', 'relation': '', 'object': 'x'},
    'garbage',
]}


class FakeLLM:
    prompts = {'triplet_extraction': 'DEFAULT PROMPT'}

    def __init__(self, answer=ANSWER):
        self.answer = answer
        self.calls = []

    def get_completion(self, system_prompt, user_prompt, transform_to_json=True):
        self.calls.append((system_prompt, user_prompt))
        return self.answer


class FakeInference:
    """Stands for Wikontic's StructuredInferenceWithDB / InferenceWithDB."""

    def __init__(self):
        self.calls = []
        self.active = self.peak = 0
        self._guard = threading.Lock()
        self.extractor = FakeLLM()

    def _work(self):
        with self._guard:
            self.active += 1
            self.peak = max(self.peak, self.active)
        threading.Event().wait(0.02)
        with self._guard:
            self.active -= 1

    def extract_triplets_with_ontology_filtering(
            self, text, sample_id=None, source_text_id=None, use_unidecode=None):
        self._work()
        self.calls.append(('structured', text, sample_id, source_text_id, use_unidecode))
        t = {'relation': 'place of birth', 'subject_type': 'human', 'object_type': 'city'}
        final = [{**t, 'subject': 'Ada', 'object': 'London'}] if 'London' in text else []
        invalid = [{**t, 'subject': 'Ada', 'object': 'Paris', 'exception_text': 'x'}]
        return [{**t}], final, [], invalid

    def extract_triplets_and_add_to_db(self, text, source_text_id, sample_id=None):
        self._work()
        self.calls.append(('dynamic', text, sample_id, source_text_id))
        return [], [{'subject': 'Ada', 'relation': 'born in', 'object': 'London'}], []


def with_inference(**options):
    inference = FakeInference()
    return TripleExtractor('wikontic', inference=inference, **options), inference




def raw(answer=ANSWER):
    extractor, inference = with_inference()
    inference.extractor.answer = answer
    return extractor, inference.extractor


def test_it_is_a_builtin_extractor():
    assert TripleExtractor.builtin['wikontic'] == 'kbel.extractors.wikontic'
    extractor, _ = with_inference()
    assert isinstance(extractor, WikonticTripleExtractor)


def test_the_raw_answer_keeps_types_and_qualifiers():
    extractor, llm = raw()
    answer = extractor.extract_raw('Jobs text.')
    assert answer[1]['subject_type'] == 'human'
    assert answer[1]['qualifiers'] == [{'relation': 'organization', 'object': 'Pixar'}]
    assert all(isinstance(t, dict) for t in answer) and len(answer) == 4
    assert llm.calls == [('DEFAULT PROMPT', 'Text: "Jobs text."')]


def test_a_custom_prompt_replaces_the_default_for_the_raw_answer():
    extractor, llm = raw()
    extractor.extract_raw('Jobs text.', prompt='MY PROMPT')
    assert llm.calls[0][0] == 'MY PROMPT'


@pytest.mark.parametrize('answer', ['not json', {'other': 1}, None, {'triplets': 'x'}])
def test_an_unexpected_raw_answer_gives_no_triplets(answer):
    extractor, _ = raw(answer)
    assert extractor.extract_raw('Jobs text.') == []


def test_an_api_key_is_required(monkeypatch):
    pytest.importorskip('wikontic')
    monkeypatch.setattr('kbel.extractors.wikontic.API_KEY_ENV_VARS', ('NO_KEY_1', 'NO_KEY_2'))
    with pytest.raises(ValueError, match='API key'):
        TripleExtractor('wikontic')


def test_batch_size_is_validated():
    with pytest.raises(ValueError, match='batch_size'):
        TripleExtractor('wikontic', inference=FakeInference(), batch_size=0)


def test_duplicated_and_incomplete_triples_are_dropped():
    class Messy(FakeInference):
        def extract_triplets_with_ontology_filtering(self, text, **kwargs):
            same = {'subject': 'A  B', 'relation': 'r', 'object': 'C', 'subject_type': 'x'}
            return [], [same, {**same, 'subject': 'A B'}, {**same, 'object': ''}], [], []

    extractor = TripleExtractor('wikontic', inference=Messy())
    assert list(extractor.extract('Text.')) == [Triple('A B', 'r', 'C')]

def test_structured_is_the_default_and_uses_the_ontology_pipeline():
    extractor, inference = with_inference()
    assert extractor.structured is True
    assert list(extractor.extract('Ada was born in London.')) == [Triple('Ada', 'place of birth', 'London')]
    kind, text, sample_id, source_text_id, unidecode = inference.calls[0]
    assert (kind, text, source_text_id, unidecode) == ('structured', 'Ada was born in London.', '0', False)
    assert list(extractor.extract('Nothing here.')) == []


def test_the_ontology_filtered_triples_are_optional():
    extractor, _ = with_inference(include_ontology_filtered=True)
    assert [t.object for t in list(extractor.extract('Ada was born in London.'))] == ['London', 'Paris']


def test_structured_false_uses_the_dynamic_mode():
    extractor, inference = with_inference(structured=False)
    assert list(extractor.extract('Ada was born in London.')) == [Triple('Ada', 'born in', 'London')]
    assert inference.calls[0][0] == 'dynamic'
    assert inference.calls[0][3] == '0'


def test_the_sentences_of_a_batch_share_a_sample_and_batches_do_not():
    extractor, inference = with_inference(batch_size=2)
    list(extractor.extract_batch(['A London.', 'B London.']))
    list(extractor.extract_batch(['C London.']))
    samples = [c[2] for c in inference.calls]
    assert samples[0] == samples[1] != samples[2]
    assert [c[3] for c in inference.calls] == ['0', '1', '0']

async def acollect(iterator):
    return [item async for item in iterator]



def test_wikontic_calls_are_serialized_even_when_sentences_run_concurrently():
    extractor, inference = with_inference(batch_size=1)

    async def run():
        return await asyncio.gather(*(acollect(extractor.aextract(f'S{i} London.')) for i in range(6)))

    assert all(len(r) == 1 for r in asyncio.run(run()))
    assert inference.peak == 1


def test_the_extractor_takes_the_llm_from_the_inference_when_given():
    extractor, inference = with_inference()
    assert extractor.extractor is inference.extractor
    assert extractor.inference is inference
    assert extractor.extract_raw('Jobs text.')[0]['subject'] == 'Steven Paul Jobs'


def test_it_works_in_the_construction_pipeline(monkeypatch):
    from kif_lib import Item, Property, Statement, ValueSnak

    from kbel import KBEL, Candidate, DisambiguationResult, Disambiguator

    class First(Disambiguator, strategy_name='test-wikontic-first'):
        def __init__(self, strategy_name):
            pass

        def _disambiguate(self, mention, candidates, limit, *args, **kwargs):
            return [DisambiguationResult(candidate=candidates[0], score=1.0)]

    wd = 'http://www.wikidata.org/entity/'
    ids = {'Ada': 'Q1', 'London': 'Q2', 'place of birth': 'P19'}
    monkeypatch.setattr(KBEL, 'candidates_lookup', lambda self, m, limit=None: [
        Candidate(iri=wd + ids[m.term], id=ids[m.term], label=m.term)] if m.term in ids else [])
    extractor, _ = with_inference()
    kbel = KBEL('empty', disambiguator=Disambiguator('test-wikontic-first'), extractor=extractor)
    assert list(kbel.construct('Ada was born in London.')) == [Statement(
        Item(wd + 'Q1'), ValueSnak(Property(wd + 'P19'), Item(wd + 'Q2')))]


def test_the_install_hint_names_the_extra(monkeypatch):
    import sys
    for name in list(sys.modules):
        if name.startswith('wikontic'):
            monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, 'wikontic', None)
    with pytest.raises(ImportError, match=r'kbel\[wikontic\]'):
        TripleExtractor('wikontic')


class FakeDB:
    def upsert_many(self, *args, **kwargs):
        pass


@pytest.fixture
def fake_wikontic(monkeypatch):
    pytest.importorskip('wikontic')
    monkeypatch.setattr('wikontic.create_wikidata_ontology_db.create_wikidata_ontology_database',
                        lambda **kwargs: FakeDB())
    monkeypatch.setattr('wikontic.create_ontological_triplets_db.create_ontological_triplets_database',
                        lambda **kwargs: FakeDB())
    monkeypatch.setattr('wikontic.utils.structured_aligner.Aligner',
                        lambda **kwargs: object())
    built = []

    def llm(*args):
        built.append(args)
        return FakeLLM()

    monkeypatch.setattr(WikonticTripleExtractor, '_llm', staticmethod(llm))
    return built


def test_the_parallel_pipeline_is_the_default_in_structured_mode(fake_wikontic):
    from wikontic.utils.structured_inference_with_db import StructuredInferenceWithDB
    from wikontic.utils.structured_inference_with_db_doc_parallelized import (
        ParallelStructuredInferenceWithDB,
    )

    extractor = TripleExtractor('wikontic')
    assert extractor.workers == 8
    assert isinstance(extractor.inference, ParallelStructuredInferenceWithDB)
    assert extractor.inference.max_workers == 8
    assert TripleExtractor('wikontic', workers=3).inference.max_workers == 3
    sequential = TripleExtractor('wikontic', workers=1).inference
    assert type(sequential) is StructuredInferenceWithDB


def test_each_worker_thread_gets_its_own_llm(fake_wikontic):
    extractor = TripleExtractor('wikontic', workers=4, api_key='k')
    first = extractor.inference.extractor_factory()
    second = extractor.inference.extractor_factory()
    assert first is not second and isinstance(first, FakeLLM)
    assert len(fake_wikontic) == 3


def test_a_ready_llm_is_copied_for_the_workers(fake_wikontic):
    llm = FakeLLM()
    extractor = TripleExtractor('wikontic', extractor=llm)
    copy = extractor.inference.extractor_factory()
    assert copy is not llm and copy.answer is llm.answer
    assert extractor.extractor is llm


def test_workers_are_validated():
    with pytest.raises(ValueError, match='workers'):
        TripleExtractor('wikontic', inference=FakeInference(), workers=0)


def test_with_the_parallel_pipeline_different_samples_run_concurrently():
    inference = FakeInference()
    inference.max_workers = 4
    extractor = TripleExtractor('wikontic', inference=inference, batch_size=1)
    assert extractor._parallel

    async def run():
        return await asyncio.gather(*(acollect(extractor.aextract(f'S{i} London.')) for i in range(6)))

    assert all(len(r) == 1 for r in asyncio.run(run()))
    assert inference.peak > 1


def test_the_embedding_model_is_used_one_call_at_a_time(fake_wikontic, monkeypatch):
    seen = []

    class Aligner:
        active = peak = 0

        def get_embeddings(self, texts):
            Aligner.active += 1
            Aligner.peak = max(Aligner.peak, Aligner.active)
            threading.Event().wait(0.02)
            Aligner.active -= 1
            return texts

    monkeypatch.setattr('wikontic.utils.structured_aligner.Aligner', lambda **kwargs: Aligner())
    extractor = TripleExtractor('wikontic', workers=4)
    aligner = extractor.inference.aligner
    threads = [threading.Thread(target=aligner.get_embeddings, args=(['a'],)) for _ in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert Aligner.peak == 1
