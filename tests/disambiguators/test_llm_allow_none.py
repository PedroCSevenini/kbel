# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""allow_none: the LLM disambiguator may answer that no candidate fits."""

import pytest

pytest.importorskip('langchain_core')

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from kbel import Disambiguator, Mention
from kbel.core.candidate import Candidate

CANDIDATES = [Candidate(iri='http://www.wikidata.org/entity/Q1', label='Night',
                        description='2019 film')]
MENTION = Mention(term='night', text='The lion hunts mostly at night.')


def test_allow_none_uses_the_no_guessing_prompt_and_returns_no_link():
    d = Disambiguator('llm', model=FakeListChatModel(responses=['NONE']), allow_none=True)
    system = d._chain(False).first.messages[0].prompt.template
    assert 'No Guessing' in system and 'Always Answer' not in system
    assert d.disambiguate(MENTION, CANDIDATES) == []


def test_default_prompt_still_forces_an_answer():
    d = Disambiguator('llm', model=FakeListChatModel(responses=['C1']))
    system = d._chain(False).first.messages[0].prompt.template
    assert 'Always Answer' in system
    assert d.disambiguate(MENTION, CANDIDATES)[0].candidate.label == 'Night'
