# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from kbel.extractors.relik.worker_client import env_python, find_base_python

from .abc import Cluster, CoreferenceResolver
from .worker import JsonLinesWorker

LOG = logging.getLogger(__name__)

WORKER = Path(__file__).with_name('maverick_worker.py')
DEFAULT_ENV = Path.home() / '.kbel' / 'maverick-venv'
PYTHON_ENV_VAR = 'KBEL_MAVERICK_PYTHON'
DEFAULT_MODEL = 'sapienzanlp/maverick-mes-ontonotes'


class MaverickError(RuntimeError):
    pass


def has_maverick(python: str | Path) -> bool:
    code = 'import importlib.util, sys; sys.exit(importlib.util.find_spec("maverick") is None)'
    try:
        return subprocess.run([str(python), '-c', code], capture_output=True,
                              timeout=120).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def install(env: Path = DEFAULT_ENV, base_python: str | None = None) -> Path:
    """Creates a virtual environment with `maverick-coref`; returns its interpreter."""
    base_python = base_python or find_base_python()
    if base_python is None:
        raise MaverickError(
            'maverick-coref pins protobuf 3.20, which has no build for recent Pythons, and no '
            'Python 3.10 or 3.11 was found. Install one (e.g. `pyenv install 3.11`), or point '
            f'{PYTHON_ENV_VAR} to an interpreter where `pip install maverick-coref` was run.')
    LOG.warning('Installing maverick-coref in %s (one time, ~2 GB) ...', env)
    env.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([base_python, '-m', 'venv', str(env)], check=True)
    python = env_python(env)
    subprocess.run([str(python), '-m', 'pip', 'install', '-q', '--upgrade', 'pip'], check=True)
    subprocess.run([str(python), '-m', 'pip', 'install', '-q', 'maverick-coref'], check=True)
    return python


def resolve_python(python: str | Path | None = None, auto_install: bool = True) -> Path:
    """The interpreter that runs Maverick.

    Order: `python`, the `KBEL_MAVERICK_PYTHON` variable,
    ``~/.kbel/maverick-venv`` and finally (if `auto_install`) a new
    environment in that directory.
    """
    explicit = python or os.environ.get(PYTHON_ENV_VAR)
    if explicit:
        if not has_maverick(explicit):
            raise MaverickError(f'`import maverick` fails with {explicit}.')
        return Path(explicit)
    default = env_python(DEFAULT_ENV)
    if default.exists() and has_maverick(default):
        return default
    if not auto_install:
        raise MaverickError(
            f'maverick-coref is not installed. Set {PYTHON_ENV_VAR} to an interpreter that has '
            'it, or use auto_install=True.')
    return install()


class MaverickWorker:
    """A Maverick model loaded in a separate process."""

    def __init__(self, model: str = DEFAULT_MODEL, python: str | Path | None = None,
                 device: str = 'auto', auto_install: bool = True, start_timeout: float = 1800):
        self.model = model
        self.python = resolve_python(python, auto_install)
        command = [str(self.python), str(WORKER), '--model', model, '--device', device]
        self._worker = JsonLinesWorker(command, 'Maverick', MaverickError, start_timeout)

    @property
    def alive(self) -> bool:
        return self._worker.alive

    @property
    def device(self) -> str | None:
        return self._worker.ready.get('device')

    def clusters(self, texts: list[str], timeout: float | None = None) -> list[list[Cluster]]:
        """The coreference clusters of each text, as character spans."""
        if not texts:
            return []
        message = self._worker.call({'texts': texts}, timeout)
        if len(message['clusters']) != len(texts):
            raise MaverickError('Unexpected answer from the Maverick worker.')
        return [[[(int(s), int(e)) for s, e in cluster] for cluster in text]
                for text in message['clusters']]

    def close(self) -> None:
        self._worker.close()


class MaverickResolver(CoreferenceResolver, strategy_name='maverick'):
    """Coreference resolution with Maverick (https://github.com/SapienzaNLP/maverick-coref).

    Maverick (*Maverick: Efficient and Accurate Coreference Resolution
    Defying Recent Trends*, ACL 2024) is a compact neural coreference model
    for English. KBEL substitutes the pronouns of each cluster by its name
    (see `CoreferenceResolver`).

    `maverick-coref` pins old versions of protobuf, nltk and sentencepiece, so,
    like ReLiK, it runs in its own Python 3.10 / 3.11 interpreter:
    ``~/.kbel/maverick-venv``, created on first use (about 2 GB, plus the
    model, downloaded from the Hugging Face Hub), or the one given by
    `python=` or the ``KBEL_MAVERICK_PYTHON`` variable.

    Note:
        The code and the checkpoints of Maverick are distributed under
        CC BY-NC 4.0 (non-commercial), independently of this library's
        license.

    Args:
        model: Hugging Face id or path of a checkpoint. The default is
            trained on OntoNotes (news, no singletons); there are also
            ``sapienzanlp/maverick-mes-preco`` (general text) and
            ``sapienzanlp/maverick-mes-litbank`` (literary).
        python: Interpreter that has `maverick-coref` installed.
        device: ``'auto'`` (CUDA if available, else CPU), ``'cpu'`` or ``'cuda:0'``.
        auto_install: Create the environment if none is found.
        request_timeout: Seconds to wait for one call (None: no limit).
        worker: An already running `MaverickWorker`.
        replace, representative, max_words, batch_size: See
            `CoreferenceResolver`.
    """

    def __init__(
        self,
        strategy_name: str,
        model: str = DEFAULT_MODEL,
        python: str | Path | None = None,
        device: str = 'auto',
        auto_install: bool = True,
        request_timeout: float | None = None,
        worker: MaverickWorker | None = None,
        **kwargs: Any,
    ):
        assert strategy_name == self.strategy_name
        super().__init__(**kwargs)
        self.request_timeout = request_timeout
        self._worker = worker or MaverickWorker(
            model, python=python, device=device, auto_install=auto_install)

    @property
    def worker(self) -> MaverickWorker:
        return self._worker

    def _clusters(self, texts: list[str]) -> list[list[Cluster]]:
        return self._worker.clusters(texts, timeout=self.request_timeout)

    def close(self) -> None:
        self._worker.close()


if __name__ == '__main__':
    print(resolve_python(sys.argv[1] if len(sys.argv) > 1 else None))
