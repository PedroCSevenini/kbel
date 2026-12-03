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

WORKER = Path(__file__).with_name('spacy_worker.py')
DEFAULT_ENV = Path.home() / '.kbel' / 'spacy-coref-venv'
PYTHON_ENV_VAR = 'KBEL_SPACY_COREF_PYTHON'
DEFAULT_MODEL = 'en_coreference_web_trf'
MODEL_WHEEL = ('https://github.com/explosion/spacy-experimental/releases/download/v0.6.1/'
               'en_coreference_web_trf-3.4.0a2-py3-none-any.whl')
REQUIREMENTS = ('spacy>=3.7,<3.8', 'spacy-experimental>=0.6.1', 'spacy-transformers<1.4',
                'click<8.2', 'typer')


class SpacyCorefError(RuntimeError):
    pass


def has_model(python: str | Path, model: str) -> bool:
    code = f'import importlib.util, sys; sys.exit(importlib.util.find_spec({model!r}) is None)'
    try:
        return subprocess.run([str(python), '-c', code], capture_output=True,
                              timeout=120).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def install(env: Path = DEFAULT_ENV, base_python: str | None = None) -> Path:
    """Creates a virtual environment with spaCy, spacy-experimental and the
    coreference model (about 500 MB); returns its interpreter."""
    base_python = base_python or find_base_python()
    if base_python is None:
        raise SpacyCorefError(
            "spaCy's coreference model needs spaCy 3.7 or older, which has no build for recent "
            'Pythons, and no Python 3.10 or 3.11 was found. Install one (e.g. `pyenv install 3.11`), '
            f'or point {PYTHON_ENV_VAR} to an interpreter that has the model.')
    LOG.warning('Installing the spaCy coreference model in %s (one time, ~1 GB) ...', env)
    env.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([base_python, '-m', 'venv', str(env)], check=True)
    python = env_python(env)
    pip = [str(python), '-m', 'pip', 'install', '-q']
    subprocess.run([*pip, '--upgrade', 'pip'], check=True)
    subprocess.run([*pip, *REQUIREMENTS], check=True)
    subprocess.run([*pip, '--no-deps', MODEL_WHEEL], check=True)
    return python


def resolve_python(python: str | Path | None = None, auto_install: bool = True,
                   model: str = DEFAULT_MODEL) -> Path:
    """The interpreter that runs the model.

    Order: `python`, the `KBEL_SPACY_COREF_PYTHON` variable,
    ``~/.kbel/spacy-coref-venv`` and finally (if `auto_install`) a new
    environment in that directory.
    """
    explicit = python or os.environ.get(PYTHON_ENV_VAR)
    if explicit:
        if not has_model(explicit, model):
            raise SpacyCorefError(f'`import {model}` fails with {explicit}.')
        return Path(explicit)
    default = env_python(DEFAULT_ENV)
    if default.exists() and has_model(default, model):
        return default
    if not auto_install:
        raise SpacyCorefError(
            f'The spaCy coreference model is not installed. Set {PYTHON_ENV_VAR} to an '
            'interpreter that has it, or use auto_install=True.')
    if model != DEFAULT_MODEL:
        raise SpacyCorefError(
            f'Only {DEFAULT_MODEL} is installed automatically: install {model!r} in an '
            f'environment and set {PYTHON_ENV_VAR}.')
    return install()


class SpacyCorefWorker:
    """A spaCy coreference pipeline loaded in a separate process."""

    def __init__(self, model: str = DEFAULT_MODEL, python: str | Path | None = None,
                 prefix: str = 'coref_clusters', gpu: bool = False, auto_install: bool = True,
                 start_timeout: float = 900):
        self.model = model
        self.python = resolve_python(python, auto_install, model)
        command = [str(self.python), str(WORKER), '--model', model, '--prefix', prefix]
        if gpu:
            command.append('--gpu')
        self._worker = JsonLinesWorker(command, 'spaCy', SpacyCorefError, start_timeout)

    @property
    def alive(self) -> bool:
        return self._worker.alive

    def clusters(self, texts: list[str], timeout: float | None = None) -> list[list[Cluster]]:
        """The coreference clusters of each text, as character spans."""
        if not texts:
            return []
        message = self._worker.call({'texts': texts}, timeout)
        if len(message['clusters']) != len(texts):
            raise SpacyCorefError('Unexpected answer from the spaCy worker.')
        return [[[(int(s), int(e)) for s, e in cluster] for cluster in text]
                for text in message['clusters']]

    def close(self) -> None:
        self._worker.close()


class SpacyCorefResolver(CoreferenceResolver, strategy_name='spacy'):
    """Coreference resolution with spaCy's experimental coreference model.

    spaCy's coreference component (``CoreferenceResolver``, with a
    ``SpanResolver``) is in the ``spacy-experimental`` package, and its
    pretrained pipeline `en_coreference_web_trf` (a transformer, English) is
    not on PyPI. It needs spaCy 3.7 or older, so, like ReLiK, it runs in its
    own Python 3.10 / 3.11 interpreter, created on first use in
    ``~/.kbel/spacy-coref-venv`` (about 1 GB) unless `python` or
    ``KBEL_SPACY_COREF_PYTHON`` is given. KBEL substitutes the pronouns of
    each cluster by its name (see `CoreferenceResolver`).

    Args:
        model: spaCy pipeline with the coreference components.
        python: Interpreter that has spaCy, spacy-experimental and the model.
        prefix: Key prefix of the cluster span groups in ``doc.spans``
            (``coref_clusters`` for the experimental component).
        gpu: Use the GPU if there is one.
        auto_install: Create the environment if none is found.
        request_timeout: Seconds to wait for one call (None: no limit).
        worker: An already running `SpacyCorefWorker`.
        replace, representative, max_words, batch_size: See
            `CoreferenceResolver`.
    """

    def __init__(
        self,
        strategy_name: str,
        model: str = DEFAULT_MODEL,
        python: str | Path | None = None,
        prefix: str = 'coref_clusters',
        gpu: bool = False,
        auto_install: bool = True,
        request_timeout: float | None = None,
        worker: SpacyCorefWorker | None = None,
        **kwargs: Any,
    ):
        assert strategy_name == self.strategy_name
        super().__init__(**kwargs)
        self.request_timeout = request_timeout
        self._worker = worker or SpacyCorefWorker(
            model, python=python, prefix=prefix, gpu=gpu, auto_install=auto_install)

    @property
    def worker(self) -> SpacyCorefWorker:
        return self._worker

    def _clusters(self, texts: list[str]) -> list[list[Cluster]]:
        return self._worker.clusters(texts, timeout=self.request_timeout)

    def close(self) -> None:
        self._worker.close()


if __name__ == '__main__':
    print(resolve_python(sys.argv[1] if len(sys.argv) > 1 else None))
