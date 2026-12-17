# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""KBEL.link_triples: triples extracted elsewhere, linked like extract_and_link."""

from kif_lib import ItemDatatype, QuantityDatatype, TimeDatatype

from kbel import KBEL, Disambiguator
from kbel.core.candidate import Candidate
from kbel.core.triple import Triple

WD = 'http://www.wikidata.org/entity/'
KB = {'Marie Curie': ('Q7186', None), 'Warsaw': ('Q270', None), 'metre': ('Q11573', None),
      'place of birth': ('P19', ItemDatatype()), 'date of birth': ('P569', TimeDatatype()),
      'height': ('P2048', QuantityDatatype()), 'metros': ('Q11573', None)}


def kbel(monkeypatch) -> KBEL:
    k = KBEL('empty', disambiguator=Disambiguator('naive'))

    def lookup(mention, limit=None):
        found = KB.get(mention.term)
        if found is None:
            return []
        id_, datatype = found
        return [Candidate(iri=WD + id_, label=mention.term, description='', datatype=datatype)]

    monkeypatch.setattr(k, 'candidates_lookup', lookup)
    return k


def test_links_parts_and_reads_the_object_by_the_predicate(monkeypatch):
    triples = [(Triple('Marie Curie', 'place of birth', 'Warsaw'), 'Marie Curie was born in Warsaw.', None),
               (Triple('Marie Curie', 'date of birth', '7 de novembro de 1867'), None, None),
               (Triple('Marie Curie', 'height', '1,5 metros'), None, None)]
    born, date, height = list(kbel(monkeypatch).link_triples(triples, language='pt', limit=1))
    assert born[1][2][0].entity.iri.content == WD + 'Q270'
    assert str(date[1][2][0].entity.time.date()) == '1867-11-07'
    quantity = height[1][2][0].entity
    assert float(quantity.amount) == 1.5 and quantity.unit.iri.content == WD + 'Q11573'


def test_unknown_parts_get_no_links(monkeypatch):
    [(_, (subject, predicate, obj))] = list(kbel(monkeypatch).link_triples(
        [(Triple('She', 'place of birth', 'Warsaw'), None, None)]))
    assert subject == [] and predicate[0].entity.iri.content == WD + 'P19' and obj


def test_candidates_of_a_portuguese_mention_keep_the_english_label():
    from kif_lib import IRI, Item, Text

    from kbel import EntityType, Mention

    class Search:
        def item_descriptor(self, search, limit):
            yield Item(IRI(WD + 'Q270')), {'labels': {'en': Text('Warsaw', 'en')},
                                            'descriptions': {'en': Text('capital of Poland', 'en')}}

    k = KBEL('empty')
    k._knowledge_base = Search()
    [c] = k._candidates(Mention(term='Varsóvia', text='Varsóvia', entity_type=EntityType.ITEM,
                                language='pt'), 5)
    assert (c.label, c.description) == ('Warsaw', 'capital of Poland')
