# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

import asyncio
import threading
import time

import pytest
from kif_lib import Item, Property, Statement, ValueSnak

from kbel import KBEL, Constructor, Mention
from kbel.core.candidate import Candidate

WD = 'http://www.wikidata.org/entity/'


def statement(n):
    return Statement(Item(f'{WD}Q{n}'), ValueSnak(Property(f'{WD}P{n}'), Item(f'{WD}Q{n + 1}')))


class Sync(Constructor, strategy_name='test-sync-solution'):
    def __init__(self, strategy_name, count=3):
        super().__init__()
        self.count = count
        self.produced = 0
        self.languages = []
        self.threads = set()

    def _construct(self, text, language=None):
        self.languages.append(language)
        for n in range(self.count):
            self.threads.add(threading.current_thread().name)
            self.produced += 1
            yield statement(n)


class Async(Constructor, strategy_name='test-async-solution'):
    def __init__(self, strategy_name):
        super().__init__()

    async def _aconstruct(self, text, language=None):
        for n in range(2):
            await asyncio.sleep(0)
            yield statement(n + 10)


def test_a_complete_solution_is_used_by_name_and_needs_no_knowledge_base():
    kbel = KBEL('test-sync-solution')
    assert isinstance(kbel.constructor, Sync) and kbel.constructor.kbel is kbel
    assert list(kbel.construct('Some text.', language='pt')) == [statement(n) for n in range(3)]
    assert kbel.constructor.languages == ['pt']


def test_it_can_also_be_given_as_an_instance_or_keyword():
    solution = Sync('test-sync-solution', count=1)
    assert list(KBEL(solution).construct('x')) == [statement(0)]
    assert list(KBEL(constructor='test-sync-solution').construct('x')) == [statement(n) for n in range(3)]
    kbel = KBEL('empty')
    assert kbel.constructor is None
    kbel.constructor = 'test-async-solution'
    assert list(kbel.construct('x')) == [statement(10), statement(11)]
    kbel.constructor = None
    with pytest.raises(RuntimeError, match='No extractor'):
        kbel.construct('x')


def test_a_search_name_is_still_a_knowledge_base():
    kbel = KBEL('empty')
    assert kbel.constructor is None and kbel.knowledge_base is not None


def test_statements_are_delivered_lazily():
    kbel = KBEL('test-sync-solution')
    iterator = kbel.construct('x')
    assert kbel.constructor.produced == 0
    assert next(iterator) == statement(0)
    iterator.close()
    assert kbel.constructor.produced == 1


def test_the_async_iterator_pulls_a_sync_solution_from_a_worker_thread():
    kbel = KBEL('test-sync-solution')

    async def first():
        stream = kbel.aconstruct('x')
        item = await stream.__anext__()
        await stream.aclose()
        return item

    assert asyncio.run(first()) == statement(0)
    assert kbel.constructor.produced == 1
    assert threading.main_thread().name not in kbel.constructor.threads


def test_async_iteration_and_native_async_solutions():
    async def collect(kbel):
        return [s async for s in kbel.aconstruct('x')]

    assert asyncio.run(collect(KBEL('test-sync-solution'))) == [statement(n) for n in range(3)]
    assert asyncio.run(collect(KBEL('test-async-solution'))) == [statement(10), statement(11)]
    assert list(KBEL('test-async-solution').construct('x')) == [statement(10), statement(11)]


def test_the_event_loop_is_not_blocked_by_a_sync_solution():
    class Slow(Constructor, strategy_name='test-slow-solution'):
        def __init__(self, strategy_name):
            super().__init__()

        def _construct(self, text, language=None):
            time.sleep(0.2)
            yield statement(1)

    async def run():
        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        task = asyncio.ensure_future(ticker())
        result = [s async for s in KBEL('test-slow-solution').aconstruct('x')]
        task.cancel()
        return result, ticks

    result, ticks = asyncio.run(run())
    assert result == [statement(1)] and ticks > 5


def test_a_solution_can_use_the_instance_it_is_bound_to(monkeypatch):
    class UsesKB(Constructor, strategy_name='test-hybrid-solution'):
        def __init__(self, strategy_name):
            super().__init__()

        def _construct(self, text, language=None):
            for result in self.kbel.link(Mention(term=text, text=text), limit=1):
                yield statement(int(result.candidate.id))

    monkeypatch.setattr(KBEL, 'candidates_lookup', lambda self, m, limit=None: [
        Candidate(iri=WD + 'Q5', id='5', label=m.term)])
    kbel = KBEL('empty', constructor='test-hybrid-solution', disambiguator='naive')
    assert list(kbel.construct('Ada')) == [statement(5)]


def test_validation():
    with pytest.raises(ValueError, match='no such constructor'):
        Constructor('nope')
    with pytest.raises(AssertionError):
        list(KBEL('test-sync-solution').construct('  '))

    class Nothing(Constructor, strategy_name='test-empty-solution'):
        def __init__(self, strategy_name):
            super().__init__()

    with pytest.raises(NotImplementedError, match='_construct'):
        list(KBEL('test-empty-solution').construct('x'))
    with pytest.raises(RuntimeError, match='No knowledge base'):
        KBEL('test-sync-solution').candidates_lookup(Mention(term='x', text='x'))
    with pytest.raises(AssertionError):
        KBEL()
