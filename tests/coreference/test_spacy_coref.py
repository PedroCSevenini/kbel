# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""The spaCy coreference resolver against a fake `spacy` package run through the real worker."""

import asyncio
import os
import sys
import textwrap

import pytest

from kbel.coreference import CoreferenceResolver
from kbel.coreference import spacy_coref
from kbel.coreference.spacy_coref import SpacyCorefError, SpacyCorefResolver, SpacyCorefWorker

FAKE_SPACY = '''
import types

class Span:
    def __init__(self, start, end):
        self.start_char, self.end_char = start, end

class Doc:
    def __init__(self, text):
        self.spans = {}
        if 'fail' in text:
            raise ValueError('pipeline exploded')
        first = text.split()[0]
        pronoun = text.find('She')
        if pronoun >= 0:
            self.spans['coref_clusters_2'] = [Span(0, len(first)), Span(pronoun, pronoun + 3)]
            self.spans['coref_clusters_10'] = [Span(0, 1), Span(1, 2)]
            self.spans['other_key'] = [Span(5, 6)]

class Nlp:
    pipe_names = ['transformer', 'coref', 'span_resolver']

    def pipe(self, texts):
        for text in texts:
            yield Doc(text)

def load(name):
    if name == 'broken':
        raise OSError("Can't find model 'broken'")
    print('noise on stdout that must not break the protocol')
    return Nlp()

def prefer_gpu():
    return False
'''


@pytest.fixture
def fake_spacy(tmp_path, monkeypatch):
    package = tmp_path / 'spacy'
    package.mkdir()
    (package / '__init__.py').write_text(textwrap.dedent(FAKE_SPACY))
    monkeypatch.setenv('PYTHONPATH', os.pathsep.join(
        [str(tmp_path), *filter(None, [os.environ.get('PYTHONPATH')])]))
    monkeypatch.setattr(spacy_coref, 'has_model', lambda python, model: True)
    return sys.executable


def test_it_is_a_builtin_resolver():
    assert CoreferenceResolver.builtin['spacy'] == 'kbel.coreference.spacy_coref'


def test_clusters_come_back_as_character_spans_in_order(fake_spacy):
    resolver = CoreferenceResolver('spacy', python=fake_spacy, model='fake')
    assert isinstance(resolver, SpacyCorefResolver)
    text = 'Ann arrived. She sat.'
    assert resolver.clusters(text) == [[(0, 3), (13, 16)], [(0, 1), (1, 2)]]
    assert resolver.clusters('Nothing here.') == []
    resolver.close()


def test_pronouns_are_replaced_by_the_name_of_the_cluster(fake_spacy):
    resolver = CoreferenceResolver('spacy', python=fake_spacy, model='fake')
    assert resolver.resolve('Ann arrived. She sat.') == 'Ann arrived. Ann sat.'
    assert resolver.resolve_batch(['Ann arrived. She sat.', 'Bob left.']) == [
        'Ann arrived. Ann sat.', 'Bob left.']
    assert list(resolver.iter_resolve(['Ann arrived. She sat.'])) == ['Ann arrived. Ann sat.']
    resolver.close()


def test_the_async_version_and_threads_share_one_worker(fake_spacy):
    resolver = CoreferenceResolver('spacy', python=fake_spacy, model='fake')

    async def run():
        return await asyncio.gather(*(resolver.aresolve('Ann arrived. She sat.') for _ in range(5)))

    assert set(asyncio.run(run())) == {'Ann arrived. Ann sat.'}
    resolver.close()


def test_a_prefix_selects_the_span_groups(fake_spacy):
    resolver = CoreferenceResolver('spacy', python=fake_spacy, model='fake', prefix='other_key')
    assert resolver.clusters('Ann arrived. She sat.') == [[(5, 6)]]
    resolver.close()


def test_errors_of_the_pipeline_are_reported_and_the_worker_survives(fake_spacy):
    resolver = CoreferenceResolver('spacy', python=fake_spacy, model='fake')
    with pytest.raises(SpacyCorefError, match='ValueError: pipeline exploded'):
        resolver.clusters('this will fail')
    assert resolver.resolve('Ann arrived. She sat.') == 'Ann arrived. Ann sat.'
    resolver.close()


def test_a_model_that_does_not_load_is_reported(fake_spacy):
    with pytest.raises(SpacyCorefError, match="Can't find model 'broken'"):
        SpacyCorefWorker('broken', python=fake_spacy)


def test_a_worker_that_was_closed_is_reported(fake_spacy):
    worker = SpacyCorefWorker('fake', python=fake_spacy)
    worker.close()
    assert not worker.alive
    with pytest.raises(SpacyCorefError, match='not running'):
        worker.clusters(['x'])
    assert worker.clusters([]) == []


def test_a_ready_worker_can_be_shared(fake_spacy):
    worker = SpacyCorefWorker('fake', python=fake_spacy)
    one = CoreferenceResolver('spacy', worker=worker)
    two = CoreferenceResolver('spacy', worker=worker, batch_size=3)
    assert one.worker is two.worker is worker
    assert two.resolve('Ann arrived. She sat.') == 'Ann arrived. Ann sat.'
    worker.close()


def test_the_python_is_looked_up_in_a_fixed_order(monkeypatch, tmp_path):
    monkeypatch.setattr(spacy_coref, 'has_model', lambda python, model: str(python).endswith('ok'))
    assert spacy_coref.resolve_python('/x/ok') == spacy_coref.Path('/x/ok')
    with pytest.raises(SpacyCorefError, match='fails with /x/bad'):
        spacy_coref.resolve_python('/x/bad')
    monkeypatch.setenv(spacy_coref.PYTHON_ENV_VAR, '/y/ok')
    assert spacy_coref.resolve_python() == spacy_coref.Path('/y/ok')
    monkeypatch.delenv(spacy_coref.PYTHON_ENV_VAR)
    monkeypatch.setattr(spacy_coref, 'DEFAULT_ENV', tmp_path / 'missing')
    with pytest.raises(SpacyCorefError, match='not installed'):
        spacy_coref.resolve_python(auto_install=False)
    with pytest.raises(SpacyCorefError, match='Only en_coreference_web_trf'):
        spacy_coref.resolve_python(model='other_model')


def test_installing_needs_an_old_python(monkeypatch, tmp_path):
    monkeypatch.setattr(spacy_coref, 'find_base_python', lambda: None)
    with pytest.raises(SpacyCorefError, match='3.10 or 3.11'):
        spacy_coref.install(tmp_path / 'env')


def test_the_environment_is_created_with_the_model(monkeypatch, tmp_path):
    commands = []
    monkeypatch.setattr(spacy_coref.subprocess, 'run',
                        lambda command, check=True, **kw: commands.append(command))
    spacy_coref.install(tmp_path / 'env', base_python='/usr/bin/python3.11')
    flat = [' '.join(map(str, c)) for c in commands]
    assert flat[0].endswith('-m venv ' + str(tmp_path / 'env'))
    assert any('spacy-experimental' in c and 'spacy>=3.7,<3.8' in c for c in flat)
    assert flat[-1].endswith('--no-deps ' + spacy_coref.MODEL_WHEEL)
