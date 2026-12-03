# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest

from kbel.core.candidate import Candidate
from kbel.core.kbel import KBEL
from kbel.core.results import DisambiguationResult
from kbel.core.triple import Triple
from kbel.disambiguators import Disambiguator
from kbel.extractors import TripleExtractor

WD = 'http://www.wikidata.org/entity/'
TEXT = 'Ada was born in London. Ada wrote notes.\n\nBob lived in Paris. Bob left.'


class Recorder(TripleExtractor, strategy_name='test-unit-recorder'):
    def __init__(self, strategy_name, **kwargs):
        super().__init__(**kwargs)
        self.calls = []

    def _extract(self, text, prompt=None):
        self.calls.append(text)
        return [Triple(text.split()[0], 'is', 'seen')]


class Paragraphs(Recorder, strategy_name='test-unit-paragraphs'):
    unit = 'paragraph'


class First(Disambiguator, strategy_name='test-unit-first'):
    def __init__(self, strategy_name):
        pass

    def _disambiguate(self, mention, candidates, limit, *args, **kwargs):
        return [DisambiguationResult(candidate=c, score=1.0) for c in candidates[:limit]]


@pytest.fixture(autouse=True)
def search(monkeypatch):
    monkeypatch.setattr(KBEL, 'candidates_lookup', lambda self, m, limit=None: [
        Candidate(iri=WD + 'Q1', id='Q1', label=m.term)])


def test_sentence_extractors_get_sentences():
    e = TripleExtractor('test-unit-recorder')
    list(KBEL('empty', extractor=e).extract(TEXT))
    assert sorted(e.calls) == ['Ada was born in London.', 'Ada wrote notes.',
                               'Bob left.', 'Bob lived in Paris.']


def test_paragraph_extractors_get_paragraphs():
    e = TripleExtractor('test-unit-paragraphs')
    list(KBEL('empty', extractor=e).extract(TEXT))
    assert sorted(e.calls) == ['Ada was born in London. Ada wrote notes.',
                               'Bob lived in Paris. Bob left.']


def test_unit_can_be_chosen_per_call():
    e = TripleExtractor('test-unit-recorder')
    list(KBEL('empty', extractor=e).extract(TEXT, unit='paragraph'))
    assert len(e.calls) == 2
    e = TripleExtractor('test-unit-paragraphs')
    list(KBEL('empty', extractor=e).extract(TEXT, unit='sentence'))
    assert len(e.calls) == 4


def test_unit_is_validated_when_called():
    kbel = KBEL('empty', extractor=TripleExtractor('test-unit-recorder'))
    with pytest.raises(ValueError, match='unit'):
        kbel.extract(TEXT, unit='word')


def test_llm_based_extractors_default_to_paragraphs():
    from kbel.extractors.kggen import KGGenTripleExtractor
    from kbel.extractors.llm.llm_extractor import LLMTripleExtractor
    from kbel.extractors.wikontic import WikonticTripleExtractor
    for cls in (LLMTripleExtractor, KGGenTripleExtractor, WikonticTripleExtractor):
        assert cls.unit == 'paragraph' and cls.max_unit_words
    assert TripleExtractor.unit == 'sentence'


def test_paragraph_mentions_have_no_separate_context():
    seen = []

    class Spy(First, strategy_name='test-unit-spy'):
        def _disambiguate(self, mention, candidates, limit, *args, **kwargs):
            seen.append((mention.text, mention.context))
            return super()._disambiguate(mention, candidates, limit)

    kbel = KBEL('empty', disambiguator=Disambiguator('test-unit-spy'),
                extractor=TripleExtractor('test-unit-paragraphs'))
    list(kbel.construct('Ada was born in London. Ada wrote notes.'))
    assert {text for text, _ in seen} == {'Ada was born in London. Ada wrote notes.'}
    assert {context for _, context in seen} == {None}


def test_long_paragraphs_are_cut_between_sentences():
    text = 'One two three. Four five six. Seven eight nine.'
    assert KBEL.units_of(text, 'paragraph', max_words=6) == [
        ('One two three. Four five six.', None), ('Seven eight nine.', None)]
    assert KBEL.units_of(text, 'paragraph') == [(text, None)]
    assert KBEL.units_of(text, 'paragraph', max_words=1) == [
        ('One two three.', None), ('Four five six.', None), ('Seven eight nine.', None)]


def test_triples_of_a_batch_are_linked_before_the_batch_ends():
    events = []

    class Streaming(TripleExtractor, strategy_name='test-unit-streaming'):
        batch_size = 2

        def __init__(self, strategy_name, **kwargs):
            super().__init__(**kwargs)

        def _extract(self, text, prompt=None):
            raise AssertionError('batch expected')

        async def _aextract_batch(self, texts, prompt=None):
            yield [Triple('Ada', 'is', 'first')]
            events.append('first extracted')
            await asyncio.sleep(0.3)
            events.append('second extracted')
            yield [Triple('Bob', 'is', 'second')]

    class Watching(First, strategy_name='test-unit-watching'):
        async def _adisambiguate(self, mention, candidates, limit, *args, **kwargs):
            events.append(f'linked {mention.term}')
            return self._disambiguate(mention, candidates, limit)

    kbel = KBEL('empty', disambiguator=Disambiguator('test-unit-watching'),
                extractor=TripleExtractor('test-unit-streaming'))
    list(kbel.construct('Ada is. Bob is.'))
    assert events.index('linked Ada') < events.index('second extracted')
