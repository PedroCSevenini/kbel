# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

import pytest
from kif_lib import Item, Property, Statement, ValueSnak

from kbel import KBEL, Constructor

pytest.importorskip('langchain.agents')

from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langchain_core.tools import tool  # noqa: E402

WD = 'http://www.wikidata.org/entity/'


@tool
def search_items(query: str) -> str:
    """Search items."""
    return 'Q7186: Marie Curie\nQ270: Warsaw'


@tool
def search_properties(query: str) -> str:
    """Search properties."""
    return 'P19: place of birth'


def call(name, args, n):
    return AIMessage(content='', tool_calls=[{'name': name, 'args': args, 'id': f'call-{n}'}])


def answer(*statements):
    return call('StatementList', {'statements': list(statements)}, 99)


def spec(subject, property, value):
    return {'subject': subject, 'property': property, 'value': {'type': 'item', 'value': value}}


class Scripted(BaseChatModel):
    script: list
    seen: list = []

    @property
    def _llm_type(self):
        return 'scripted'

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        turn = sum(m.type == 'ai' for m in messages)
        return ChatResult(generations=[ChatGeneration(
            message=self.script[min(turn, len(self.script) - 1)])])


SEARCH = [call('search_items', {'query': 'Marie Curie'}, 1),
          call('search_properties', {'query': 'place of birth'}, 2)]
BORN = Statement(Item(WD + 'Q7186'), ValueSnak(Property(WD + 'P19'), Item(WD + 'Q270')))


def build(script, **options):
    model = Scripted(script=script, seen=[])
    options.setdefault('tools', [search_items, search_properties])
    constructor = Constructor('mcp-agent', model=model, **options)
    return KBEL('wikidata', constructor=constructor), constructor, model


def test_the_agent_searches_and_answers_with_statements():
    kbel, constructor, model = build(
        [*SEARCH, answer(spec(WD + 'Q7186', WD + 'P19', WD + 'Q270'))])
    assert list(kbel.construct('Marie Curie was born in Warsaw.')) == [BORN]
    [trace] = constructor.traces
    assert [m.name for m in trace['messages'] if m.type == 'tool'][:2] == [
        'search_items', 'search_properties']
    assert 'Wikidata' in model.seen[0][0].content


def test_bare_ids_are_expanded():
    kbel, _, _ = build([*SEARCH, answer(spec('Q7186', 'wdt:P19', 'wd:Q270'))])
    assert list(kbel.construct('Text.')) == [BORN]


def test_ids_that_no_tool_returned_are_dropped_unless_not_grounded():
    script = [*SEARCH, answer(spec('Q7186', 'P19', 'Q270'), spec('Q7186', 'P19', 'Q999'))]
    kbel, constructor, _ = build(script)
    assert list(kbel.construct('Text.')) == [BORN]
    assert [s.value.value for s in constructor.traces[0]['dropped']] == [WD + 'Q999']
    kbel, _, _ = build(script, grounded=False)
    assert len(list(kbel.construct('Text.'))) == 2


def test_an_agent_that_does_not_finish_gives_no_statements():
    kbel, _, _ = build([call('search_items', {'query': 'x'}, 1)], max_steps=4)
    assert list(kbel.construct('Text.')) == []


def test_tools_can_be_restricted_and_unknown_ones_are_refused():
    kbel, constructor, _ = build([answer()], tool_names=['search_items'])
    list(kbel.construct('Text.'))
    kbel, _, _ = build([answer()], tool_names=['nope'])
    with pytest.raises(ValueError, match='nope'):
        list(kbel.construct('Text.'))


def test_only_the_default_server_is_limited_to_search_by_default():
    model = Scripted(script=[answer()])
    default = Constructor('mcp-agent', model=model)
    assert default.tool_names == ['search_items', 'search_properties']
    assert Constructor('mcp-agent', model=model, tool_names='all').tool_names is None
    other = Constructor('mcp-agent', model=model, mcp_url='http://localhost/mcp/')
    assert other.tool_names is None


def test_it_is_builtin_and_validates_options():
    assert Constructor.is_known('mcp-agent')
    with pytest.raises(ValueError):
        build([answer()], max_steps=0)
