# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest
from kif_lib import Item, Property, Statement, TimeDatatype, ValueSnak

from kbel import KBEL, Candidate, DisambiguationResult, Disambiguator, Triple

WD = 'http://www.wikidata.org/entity/'


class First(Disambiguator, strategy_name='test-with-first'):
    def __init__(self, strategy_name):
        self.mentions = []

    def _disambiguate(self, mention, candidates, limit, *args, **kwargs):
        self.mentions.append(mention)
        return [DisambiguationResult(candidate=candidates[0], score=1.0)]


@pytest.fixture
def kbel(monkeypatch):
    def lookup(self, mention, limit=None):
        found = {'Ada': ('Q1', None), 'London': ('Q2', None), 'place of birth': ('P19', None),
                 'date of birth': ('P569', TimeDatatype())}.get(mention.term)
        if not found:
            return []
        return [Candidate(iri=WD + found[0], id=found[0], label=mention.term, datatype=found[1])]

    monkeypatch.setattr(KBEL, 'candidates_lookup', lookup)
    return KBEL('empty', disambiguator=Disambiguator('test-with-first'))


TEXT = 'Ada was born in London.\n\nAda was born in 1815.'


def test_own_extraction_with_kbel_linking(kbel):
    seen = []

    def extract(texts):
        seen.append(list(texts))
        if 'London' in texts[0]:
            return [[Triple('Ada', 'place of birth', 'London')]]
        return [[Triple('Ada', 'date of birth', '1815')]]

    statements = list(kbel.construct_with(TEXT, extract))
    assert sorted(seen) == [['Ada was born in 1815.'], ['Ada was born in London.']]
    assert [type(s.snak.value).__name__ for s in statements] == ['Item', 'Time']
    assert statements[0] == Statement(Item(WD + 'Q1'), ValueSnak(
        Property(WD + 'P19'), Item(WD + 'Q2')))
    assert 'Ada was born in London.' in [m.text for m in kbel.disambiguator.mentions]


def test_async_extraction_sentence_units_and_no_extractor_needed(kbel):
    async def extract(texts):
        return [[Triple('Ada', 'place of birth', 'London')] for _ in texts]

    async def run():
        return [s async for s in kbel.aconstruct_with(
            'Ada left. Ada returned.', extract, unit='sentence')]

    assert len(asyncio.run(run())) == 1


def test_validation(kbel):
    with pytest.raises(ValueError, match='unit'):
        kbel.construct_with('x', lambda texts: [[]], unit='word')
    with pytest.raises(RuntimeError, match='No disambiguator'):
        KBEL('empty').construct_with('x', lambda texts: [[]])
