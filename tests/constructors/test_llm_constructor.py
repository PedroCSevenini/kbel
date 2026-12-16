# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json

import pytest
from kif_lib import (
    ExternalId,
    Item,
    NoValueSnak,
    Property,
    Quantity,
    SomeValueSnak,
    Statement,
    String,
    Text,
    Time,
    ValueSnak,
)

from kbel import KBEL, Constructor
from kbel.constructors.llm import (
    LLMConstructor,
    StatementList,
    StatementSpec,
    ValueSpec,
    sliding_windows,
    to_statement,
)

pytest.importorskip('langchain_core')

from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402

WD = 'http://www.wikidata.org/entity/'


def item(n):
    return Item(f'{WD}Q{n}')


def prop(n):
    return Property(f'{WD}P{n}')


class ScriptedModel(BaseChatModel):
    answer: object = {'statements': []}
    calls: list = []

    @property
    def _llm_type(self):
        return 'scripted'

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append([m.content for m in messages])
        text = self.answer if isinstance(self.answer, str) else json.dumps(self.answer)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def spec(subject='Q7186', property='P19', value=None, snak='value', **kw):
    out = {'subject': WD + subject, 'property': WD + property, 'snak': snak}
    if value is not None:
        out['value'] = value
    return {**out, **kw}


def build(statements, **options):
    model = ScriptedModel(answer={'statements': statements}, calls=[])
    options.setdefault('vocabulary', 'Wikidata')
    return KBEL(constructor=Constructor('llm', model=model, **options)), model


def test_one_prompt_per_paragraph_and_no_knowledge_base_is_needed():
    kbel, model = build([spec(value={'type': 'item', 'value': WD + 'Q270'})], unit='paragraph')
    statements = list(kbel.construct('Marie Curie was born in Warsaw. She won.\n\nOther paragraph.'))
    assert statements == [Statement(item(7186), ValueSnak(prop(19), item(270)))]
    assert len(model.calls) == 2
    assert 'Marie Curie was born in Warsaw. She won.' in model.calls[0][1] or \
        'Marie Curie was born in Warsaw. She won.' in model.calls[1][1]


def test_the_prompt_names_the_vocabulary_and_carries_the_schema():
    kbel, model = build([], vocabulary='wikidata', instructions='Only birth places.')
    list(kbel.construct('Text.'))
    system = model.calls[0][0]
    assert 'Wikidata' in system and 'http://www.wikidata.org/entity/Q' in system
    assert '"subject"' in system and 'Only birth places.' in system


def test_dbpedia_and_unknown_vocabularies():
    _, model = build([], vocabulary='dbpedia')
    kbel, model = build([], vocabulary='dbpedia')
    list(kbel.construct('Text.'))
    assert 'http://dbpedia.org/ontology/birthPlace' in model.calls[0][0]
    kbel, model = build([], vocabulary='MyBase')
    list(kbel.construct('Text.'))
    assert 'full IRI in MyBase' in model.calls[0][0]


def test_the_vocabulary_defaults_to_the_name_of_the_knowledge_base(monkeypatch):
    model = ScriptedModel(calls=[])
    kbel = KBEL('empty', constructor=Constructor('llm', model=model))
    list(kbel.construct('Text.'))
    assert 'empty' in model.calls[0][0]


def test_a_vocabulary_is_required_without_a_knowledge_base():
    model = ScriptedModel(calls=[])
    with pytest.raises(ValueError, match='vocabulary'):
        list(KBEL(constructor=Constructor('llm', model=model)).construct('Text.'))


@pytest.mark.parametrize('value, expected', [
    ({'type': 'item', 'value': WD + 'Q270'}, item(270)),
    ({'type': 'string', 'value': 'Manya'}, String('Manya')),
    ({'type': 'text', 'value': 'Maria', 'language': 'pt'}, Text('Maria', 'pt')),
    ({'type': 'text', 'value': 'Maria'}, Text('Maria', 'en')),
    ({'type': 'external_id', 'value': 'abc'}, ExternalId('abc')),
    ({'type': 'time', 'value': '1867-11-07'}, Time('1867-11-07', Time.DAY)),
    ({'type': 'time', 'value': '1867'}, Time('1867-01-01', Time.YEAR)),
    ({'type': 'quantity', 'value': '1,060'}, Quantity(1060)),
    ({'type': 'quantity', 'value': '60', 'unit': WD + 'Q11570'}, Quantity(60, item(11570))),
])
def test_values_follow_the_kif_value_types(value, expected):
    kbel, _ = build([spec(value=value)])
    [statement] = kbel.construct('Text.')
    assert statement.snak.value == expected


def test_some_value_and_no_value_snaks():
    kbel, _ = build([spec(property='P26', snak='some_value'),
                     spec(property='P27', snak='no_value')])
    some, none = kbel.construct('Text.')
    assert some == Statement(item(7186), SomeValueSnak(prop(26)))
    assert none == Statement(item(7186), NoValueSnak(prop(27)))


@pytest.mark.parametrize('bad', [
    {**spec(value={'type': 'item', 'value': WD + 'Q1'}), 'subject': 'Marie Curie'},
    spec(value={'type': 'item', 'value': 'Warsaw'}),
    spec(value={'type': 'time', 'value': 'sometime'}),
    spec(value={'type': 'quantity', 'value': 'many'}),
    spec(value={'type': 'quantity', 'value': '5', 'unit': 'kilograms'}),
    spec(value={'type': 'string', 'value': '  '}),
    spec(),
])
def test_invalid_answers_are_dropped(bad):
    good = spec(property='P20', value={'type': 'item', 'value': WD + 'Q90'})
    kbel, _ = build([bad, good])
    assert list(kbel.construct('Text.')) == [Statement(item(7186), ValueSnak(prop(20), item(90)))]


def test_iri_prefixes_keep_the_statements_inside_the_vocabulary():
    kbel, _ = build(
        [spec(value={'type': 'item', 'value': 'http://dbpedia.org/resource/Warsaw'}),
         spec(value={'type': 'item', 'value': WD + 'Q270'})],
        iri_prefixes=['http://www.wikidata.org/'])
    assert [s.snak.value for s in kbel.construct('Text.')] == [item(270)]


def test_the_answer_is_parsed_into_the_pydantic_schema():
    parsed = StatementList.model_validate(
        {'statements': [spec(value={'type': 'string', 'value': 'x'})]})
    assert isinstance(parsed.statements[0], StatementSpec)
    assert isinstance(parsed.statements[0].value, ValueSpec)
    assert to_statement(parsed.statements[0]) is not None


def test_the_answer_may_come_in_a_code_fence():
    text = '```json\n' + json.dumps(
        {'statements': [spec(value={'type': 'item', 'value': WD + 'Q270'})]}) + '\n```'
    model = ScriptedModel(answer=text, calls=[])
    kbel = KBEL(constructor=Constructor('llm', model=model, vocabulary='Wikidata'))
    assert len(list(kbel.construct('Text.'))) == 1


def test_repeated_statements_are_yielded_once():
    kbel, model = build([spec(value={'type': 'item', 'value': WD + 'Q270'})], unit='paragraph')
    assert len(list(kbel.construct('One.\n\nTwo.\n\nThree.'))) == 1
    assert len(model.calls) == 3


def test_sentences_can_be_the_unit_and_long_paragraphs_are_cut():
    kbel, model = build([], unit='sentence')
    list(kbel.construct('First one. Second one.'))
    assert len(model.calls) == 2
    kbel, model = build([], unit='paragraph', max_unit_words=3)
    list(kbel.construct('One two three. Four five six.'))
    assert len(model.calls) == 2


def test_the_async_api():
    kbel, _ = build([spec(value={'type': 'item', 'value': WD + 'Q270'})])

    async def run():
        return [s async for s in kbel.aconstruct('One.\n\nTwo.')]

    assert len(asyncio.run(run())) == 1


def test_a_failing_model_raises():
    class Broken(ScriptedModel):
        def _generate(self, *args, **kwargs):
            raise RuntimeError('boom')

    kbel = KBEL(constructor=Constructor('llm', model=Broken(calls=[]), vocabulary='Wikidata'))
    with pytest.raises(RuntimeError, match='boom'):
        list(kbel.construct('Text.'))


def test_options_are_validated_and_it_is_builtin():
    model = ScriptedModel(calls=[])
    for options in ({'max_concurrency': 0}, {'unit': 'word'}, {'overlap': -1}, {'max_unit_words': 0}):
        with pytest.raises(ValueError):
            Constructor('llm', model=model, **options)
    assert Constructor.is_known('llm') and LLMConstructor.unit == 'window'


def test_a_short_text_is_a_single_call_even_with_several_paragraphs():
    kbel, model = build([])
    list(kbel.construct('One.\n\nTwo.\n\nThree.'))
    [[_, human]] = model.calls
    assert human == 'Text:\nOne.\n\nTwo.\n\nThree.'


def test_windows_are_packed_and_slide_with_the_previous_sentences_as_context():
    text = 'A b c d. E f g h.\n\nI j k l. M n o p. Q r s t.'
    assert sliding_windows(text, 8, overlap=1) == [
        (None, 'A b c d. E f g h.'),
        ('g h.', 'I j k l. M n o p.'),
        ('o p.', 'Q r s t.'),
    ]
    assert [c for c, _ in sliding_windows(text, 8, overlap=0)] == [None, None, None]
    assert sliding_windows('', 8) == []


def test_a_sentence_longer_than_a_window_is_cut():
    assert [w for _, w in sliding_windows('a b c d e f g', 3, overlap=0)] == [
        'a b c', 'd e f', 'g']


def test_the_context_reaches_the_prompt_apart_from_the_text():
    kbel, model = build([], max_unit_words=16, max_concurrency=1)
    list(kbel.construct(
        'Marie Curie was born in Warsaw in Poland. '
        'She later moved to Paris and studied there for years.'))
    second = model.calls[1][1]
    assert len(model.calls) == 2
    assert second.startswith('Context') and 'in Poland.' in second.split('Text:')[0]
    assert second.endswith('Text:\nShe later moved to Paris and studied there for years.')
