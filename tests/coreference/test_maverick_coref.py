# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

"""The Maverick resolver against a fake `maverick` package run through the real worker."""

import asyncio
import os
import sys
import textwrap

import pytest

from kbel.coreference import CoreferenceResolver, maverick_coref
from kbel.coreference.maverick_coref import MaverickError, MaverickResolver, MaverickWorker
from kbel.coreference.worker import JsonLinesWorker

FAKE_MAVERICK = '''
class Inner:
    def __init__(self):
        self.casts = 0

    def float(self):
        self.casts += 1
        print('cast to float on stdout noise')
        return self

class Maverick:
    def __init__(self, hf_name_or_path='x', device='cuda'):
        if hf_name_or_path == 'broken':
            raise OSError('no such checkpoint')
        self.model = Inner()
        self.device = device

    def predict(self, text):
        if 'fail' in text:
            raise ValueError('model exploded')
        pronoun = text.find('She')
        if pronoun < 0:
            return {'clusters_char_offsets': []}
        first = len(text.split()[0])
        return {'clusters_char_offsets': [[(0, first - 1), (pronoun, pronoun + 2)]]}
'''


@pytest.fixture
def fake_maverick(tmp_path, monkeypatch):
    package = tmp_path / 'maverick'
    package.mkdir()
    (package / '__init__.py').write_text(textwrap.dedent(FAKE_MAVERICK))
    monkeypatch.setenv('PYTHONPATH', os.pathsep.join(
        [str(tmp_path), *filter(None, [os.environ.get('PYTHONPATH')])]))
    monkeypatch.setattr(maverick_coref, 'has_maverick', lambda python: True)
    return sys.executable


def test_it_is_a_builtin_resolver():
    assert CoreferenceResolver.builtin['maverick'] == 'kbel.coreference.maverick_coref'


def test_character_offsets_are_made_exclusive_like_the_other_resolvers(fake_maverick):
    resolver = CoreferenceResolver('maverick', python=fake_maverick, model='fake')
    assert isinstance(resolver, MaverickResolver)
    assert resolver.clusters('Ann arrived. She sat.') == [[(0, 3), (13, 16)]]
    assert resolver.clusters('Nothing here.') == []
    resolver.close()


def test_pronouns_are_replaced_by_the_name_of_the_cluster(fake_maverick):
    resolver = CoreferenceResolver('maverick', python=fake_maverick, model='fake')
    assert resolver.resolve('Ann arrived. She sat.') == 'Ann arrived. Ann sat.'
    assert resolver.resolve_batch(['Ann arrived. She sat.', 'Bob left.']) == [
        'Ann arrived. Ann sat.', 'Bob left.']
    resolver.close()


def test_the_async_version_and_threads_share_one_worker(fake_maverick):
    resolver = CoreferenceResolver('maverick', python=fake_maverick, model='fake')

    async def run():
        return await asyncio.gather(*(resolver.aresolve('Ann arrived. She sat.') for _ in range(5)))

    assert set(asyncio.run(run())) == {'Ann arrived. Ann sat.'}
    resolver.close()


def test_the_model_is_cast_to_float_off_the_gpu_and_the_device_is_reported(fake_maverick):
    worker = MaverickWorker('fake', python=fake_maverick)
    assert worker.device == 'cpu'
    worker.close()
    on_cpu = MaverickWorker('fake', python=fake_maverick, device='cpu')
    assert on_cpu.device == 'cpu'
    on_cpu.close()


def test_errors_of_the_model_are_reported_and_the_worker_survives(fake_maverick):
    resolver = CoreferenceResolver('maverick', python=fake_maverick, model='fake')
    with pytest.raises(MaverickError, match='ValueError: model exploded'):
        resolver.clusters('this will fail')
    assert resolver.resolve('Ann arrived. She sat.') == 'Ann arrived. Ann sat.'
    resolver.close()


def test_a_checkpoint_that_does_not_load_is_reported(fake_maverick):
    with pytest.raises(MaverickError, match='no such checkpoint'):
        MaverickWorker('broken', python=fake_maverick)


def test_a_worker_that_was_closed_is_reported(fake_maverick):
    worker = MaverickWorker('fake', python=fake_maverick)
    worker.close()
    assert not worker.alive
    with pytest.raises(MaverickError, match='not running'):
        worker.clusters(['x'])
    assert worker.clusters([]) == []


def test_a_worker_that_does_not_answer_times_out(tmp_path):
    script = tmp_path / 'silent.py'
    script.write_text('import sys, json\nprint(json.dumps({"ready": True}), flush=True)\n'
                      'sys.stdin.readline()\nimport time; time.sleep(30)\n')
    worker = JsonLinesWorker([sys.executable, str(script)], 'Silent', MaverickError)
    with pytest.raises(MaverickError, match='did not answer'):
        worker.call({'texts': ['x']}, timeout=0.3)
    assert not worker.alive


def test_the_python_is_looked_up_in_a_fixed_order(monkeypatch, tmp_path):
    monkeypatch.setattr(maverick_coref, 'has_maverick', lambda python: str(python).endswith('ok'))
    assert maverick_coref.resolve_python('/x/ok') == maverick_coref.Path('/x/ok')
    with pytest.raises(MaverickError, match='fails with /x/bad'):
        maverick_coref.resolve_python('/x/bad')
    monkeypatch.setenv(maverick_coref.PYTHON_ENV_VAR, '/y/ok')
    assert maverick_coref.resolve_python() == maverick_coref.Path('/y/ok')
    monkeypatch.delenv(maverick_coref.PYTHON_ENV_VAR)
    monkeypatch.setattr(maverick_coref, 'DEFAULT_ENV', tmp_path / 'missing')
    with pytest.raises(MaverickError, match='not installed'):
        maverick_coref.resolve_python(auto_install=False)


def test_installing_needs_an_old_python(monkeypatch, tmp_path):
    monkeypatch.setattr(maverick_coref, 'find_base_python', lambda: None)
    with pytest.raises(MaverickError, match='3.10 or 3.11'):
        maverick_coref.install(tmp_path / 'env')


def test_the_environment_is_created_with_maverick(monkeypatch, tmp_path):
    commands = []
    monkeypatch.setattr(maverick_coref.subprocess, 'run',
                        lambda command, check=True, **kw: commands.append(command))
    maverick_coref.install(tmp_path / 'env', base_python='/usr/bin/python3.11')
    flat = [' '.join(map(str, c)) for c in commands]
    assert flat[0].endswith('-m venv ' + str(tmp_path / 'env'))
    assert flat[-1].endswith('install -q maverick-coref')


def test_the_checkpoint_loader_is_allowed_the_classes_it_needs():
    from kbel.coreference import maverick_worker

    torch = pytest.importorskip('torch')
    pytest.importorskip('omegaconf')
    if not hasattr(torch.serialization, 'add_safe_globals'):
        pytest.skip('old torch')
    maverick_worker.allow_checkpoint_classes()
    from omegaconf import DictConfig
    assert DictConfig in torch.serialization.get_safe_globals()
